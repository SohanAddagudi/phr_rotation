"""Enformer with LoRA adapters in its last two transformer blocks, trained on the benchmark, and the adapted
embedding of every copy row (env mt_enformer, one GPU; ~3.5 h on an A30 for the five folds).

What is trained, per outer fold k (test fold k is never seen; lib/folds.py):
  backbone   Enformer, frozen below transformer block 9: the residual stream at the input of block 9 of every
             registered window and strand is read from the cache written by ../a_features/enformer_embed.py embed.
             Blocks 9 and 10 run here with LoRA adapters on the two maps of each block that WRITE to the residual
             stream (attention output projection, second feed-forward linear): W x + s B A x, rank 8, s = 16 / rank,
             B = 0 at the start (training starts from the frozen model). 122,880 adapter parameters.
  readout    per copy row: the block-10 output at the copy's bins (last block computed at those tokens only:
             subset_block.py, exact) -> final pointwise layer (frozen) -> overlap-weighted bins -> the frozen
             embedding's whitened PCA basis (512 PCs; <features>/enformer/pca.npz) -> linear skip + MLP (512, 256)
  loss       family-weighted squared error of every training copy's standardised level (accessibility and
             expression; pair copies and normal bins, weights of lib/folds.py)
  schedule   3 epochs over the fold's training windows, 4 windows per step, one random strand per window; AdamW,
             learning rate 1e-4 for the adapters (no weight decay), 3e-4 / weight decay 0.01 for the readout;
             seed 7. Fixed length: no early stopping, the final state is used.
What is kept: not the readout, but the adapted embedding. After training, every copy row (all folds' rows) is passed
through the fold's adapted blocks: z = the 512 PCs, mean of the forward and reverse-complement strand. The standard
readout (../c_readouts/train.py, features enformer_lora) is then trained on z_f<k> for fold k: run enformer-lora-probe.

The stored run used the one-person labels: PHR_SUBSET=iter4_v6_lcl (run.sh sets it).

Reads:  <features>/enformer/jobs.tsv, pca.npz, work/cache9/cache_s<shard>.f16.npy; the subset's tables
Writes: <features>/enformer_lora/z_f<k>.f16.npy (copy rows A, B, N x 512), adapters_f<k>.pt (LoRA A and B matrices);
        <features>/enformer/work/rowmap.npz (copy row -> window and bins; rebuilt when missing)
Usage:  PHR_SUBSET=iter4_v6_lcl CUDA_VISIBLE_DEVICES=g python finetune.py [<fold> ...]      (default: folds 0 1 2 3 4)
"""
import copy
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "a_features"))
import paths as P  # noqa: E402
from lib import folds as F  # noqa: E402
from lib import subset as dev  # noqa: E402
import enformer_embed as EE  # noqa: E402
import feat_config as C  # noqa: E402
import windows as W  # noqa: E402
from subset_block import block_rows  # noqa: E402

T, NT = F.T, F.NT
# the settings of the stored run
CFG = dict(blocks=2, rank=8, alpha=16.0, lr_adapter=1e-4, lr=3e-4, wd=1e-2, epochs=3, windows=4, seed=7,
           hidden=[512, 256], dropout=0.1, log_every=400)
DEV = torch.device("cuda")
NTOK, CROP = C.ENF_NTOK, C.ENF_CROP
OUT = P.FEAT_LORA


# ------------------------------------------------------------------------------------------- copy rows <-> windows
def make_window_map():
    """For every copy row (A, B, N concatenated): its window (job), 3 grid bins and overlap weights."""
    J = pd.read_csv(P.FEAT_ENF / "jobs.tsv", sep="\t")
    jrow = J.job.to_numpy() * 8192 + J.g0.to_numpy()
    jobs_, gbs, ws = [], [], []
    for side, part, hap, contig, s, e in W.copy_tables():
        R, Wt = W.copy_map(J, jrow, part, hap, contig, s, e, 0)
        assert (R >= 0).any(1).all(), side
        first = R[np.arange(len(R)), (R >= 0).argmax(1)]
        jobs_.append(first // 8192)
        gbs.append(np.where(R >= 0, R % 8192, 0))
        ws.append(Wt.astype(np.float32))
    return np.concatenate(jobs_), np.concatenate(gbs).astype(np.int16), np.concatenate(ws)


def window_map():
    """make_window_map(), cached in the work folder."""
    f = C.ENF_WORK / "rowmap.npz"
    if f.exists():
        z = np.load(f)
        return z["job"], z["gb"], z["w"]
    job, gb, w = make_window_map()
    np.savez(f, job=job, gb=gb, w=w)
    return job, gb, w


class Streams:
    """The block-9 cache: residual stream of every window (job) and strand, read with explicit large reads (os.pread
    of whole blocks) instead of memory-map page faults: the cache (373 GB) does not fit in the page cache, and
    faulting it in over NFS runs at ~10 MB/s."""

    def __init__(self):
        J = pd.read_csv(P.FEAT_ENF / "jobs.tsv", sep="\t")
        self.sn = C.ENF_SHARDS
        self.loc = np.empty(len(J), np.int64)
        for s in range(self.sn):
            m = J.job.to_numpy() % self.sn == s
            self.loc[m] = np.arange(m.sum())
        self.fd, self.off, self.shape = [], [], None
        for s in range(self.sn):
            f = C.ENF_CACHE9 / f"cache_s{s}.f16.npy"
            m = np.load(f, mmap_mode="r")
            self.shape = m.shape[1:]                             # (2, tokens, dim)
            self.fd.append(os.open(f, os.O_RDONLY))
            self.off.append(m.offset)
        self.strand_bytes = int(np.prod(self.shape[1:])) * 2

    def _read(self, j, strand):
        si = j % self.sn
        base = self.off[si] + self.loc[j] * 2 * self.strand_bytes
        if strand is None:
            buf = os.pread(self.fd[si], 2 * self.strand_bytes, base)
            return np.frombuffer(buf, np.float16).reshape(self.shape)
        buf = os.pread(self.fd[si], self.strand_bytes, base + strand * self.strand_bytes)
        return np.frombuffer(buf, np.float16).reshape(self.shape[1:])

    def get(self, jobs, strands=None):
        """(len(jobs), 1536, 1536) for the given strand per job, or (len(jobs), 2, 1536, 1536) for both."""
        if strands is None:
            x = np.stack([self._read(j, None) for j in jobs])
        else:
            x = np.stack([self._read(j, s) for j, s in zip(jobs, strands)])
        return torch.from_numpy(x)


# ------------------------------------------------------------------------------------------- model
class Adapter(nn.Module):
    """y = W x + b + s B A x  (B starts at 0)."""

    def __init__(self, lin, rank, alpha):
        super().__init__()
        self.lin = lin
        for p in self.lin.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(rank, lin.in_features) / math.sqrt(lin.in_features))
        self.B = nn.Parameter(torch.zeros(lin.out_features, rank))
        self.s = alpha / rank

    def forward(self, x):
        return self.lin(x) + self.s * ((x @ self.A.T) @ self.B.T)


class Readout(nn.Module):
    def __init__(self, d, hidden, p):
        super().__init__()
        h1, h2 = hidden
        self.lin = nn.Linear(d, NT)
        self.mlp = nn.Sequential(nn.Dropout(p), nn.Linear(d, h1), nn.GELU(), nn.Dropout(p), nn.Linear(h1, h2), nn.GELU(),
                                 nn.Linear(h2, NT))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, z):
        return self.lin(z) + self.mlp(z)


class Core(nn.Module):
    """Enformer's transformer blocks 9 and 10 with LoRA adapters, and the final pointwise layer (frozen)."""

    def __init__(self, enf):
        super().__init__()
        self.blocks = copy.deepcopy(enf.transformer[C.ENF_CUT:])
        self.point = copy.deepcopy(enf.final_pointwise)
        for p in list(self.blocks.parameters()) + list(self.point.parameters()):
            p.requires_grad_(False)
        nb = len(self.blocks)
        for i in range(nb - CFG["blocks"], nb):
            att, ff = self.blocks[i][0].fn, self.blocks[i][1].fn       # Residual(Sequential(LN, Attention, Dropout)), ...
            att[1].to_out = Adapter(att[1].to_out, CFG["rank"], CFG["alpha"])
            ff[4] = Adapter(ff[4], CFG["rank"], CFG["alpha"])
        # The run built a second readout here that was never used. It is drawn and dropped, so that the random
        # numbers that initialise the readout of LoraNet are the ones of the stored run.
        Readout(C.NPC, CFG["hidden"], CFG["dropout"])


class LoraNet(nn.Module):
    def __init__(self, enf):
        super().__init__()
        self.core = Core(enf)
        pz = np.load(P.FEAT_ENF / "pca.npz")
        self.register_buffer("mu", torch.from_numpy(pz["mu"]))
        self.register_buffer("sd", torch.from_numpy(pz["sd"]))
        self.register_buffer("W", torch.from_numpy(pz["W"]))
        self.read = Readout(C.NPC, CFG["hidden"], CFG["dropout"])

    def train(self, mode=True):
        """Backbone layers always in eval mode (no Enformer dropout); only the readout's dropout follows mode."""
        super().train(mode)
        self.core.blocks.eval()
        self.core.point.eval()
        return self

    def mid(self, h):
        """Block 9 (adapted) on a batch of streams."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.core.blocks[0](h)

    def z(self, x, gbr, wr, strand):
        """The readout input of one window's copy rows (x: stream after block 9, (tokens, d); gbr, wr: (n, 3) grid
        bins and overlap weights)."""
        t = CROP + gbr
        if strand == 1:
            t = NTOK - 1 - t
        u, inv = torch.unique(t, return_inverse=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            E = self.core.point(block_rows(self.core.blocks[-1], x, u)[None])[0].float()
        e = (E[inv] * wr[..., None]).sum(1)
        return ((e - self.mu) / self.sd) @ self.W


# ------------------------------------------------------------------------------------------- training
def fold_rows(Fd, tg, wmap):
    """Training copy rows with targets and weights (pairs: both copies, family weight w_t; normal bins: wn_t), and
    their positions per window."""
    job = wmap[0]
    nA = Fd.nA
    rows = np.r_[Fd.fit_p, nA + Fd.fit_p, 2 * nA + Fd.fit_n]
    y = np.r_[tg.to_z(Fd.YA[Fd.fit_p]), tg.to_z(Fd.YB[Fd.fit_p]), tg.to_z(Fd.YN[Fd.fit_n])]
    # the standard readout's effective weight per copy: units drawn by 2 w_s (pairs) / wn_s (normal bins), loss
    # weights w_t / w_s, wn_t / wn_s -> pair copies 2 w_t each, normal bins wn_t
    wp = 2 * Fd.w_t * Fd.has[Fd.fit_p]
    wn = Fd.wn_t * Fd.nhas[Fd.fit_n]
    w = np.r_[wp, wp, wn].astype(np.float32)
    keep = w.sum(1) > 0
    rows, y, w = rows[keep], y[keep], w[keep]
    return rows, y, w, pd.Series(np.arange(len(rows))).groupby(job[rows]).indices


def wloss(e, w):
    return ((w * e ** 2).sum(0) / w.sum(0).clamp_min(1e-9)).sum()


def run_fold(k, b, nb, NP, enf, S, wmap, log):
    Fd = F.Fold(b, nb, NP, k)
    tg = F.Target(Fd)
    torch.manual_seed(C.SEED + 1000 * k + CFG["seed"])
    rng = np.random.default_rng(C.SEED + 1000 * k + CFG["seed"])
    net = LoraNet(enf).to(DEV)
    ad = [p for n, p in net.named_parameters() if p.requires_grad and (n.endswith(".A") or n.endswith(".B"))]
    opt = torch.optim.AdamW([{"params": list(net.read.parameters()), "lr": CFG["lr"], "weight_decay": CFG["wd"]},
                             {"params": ad, "lr": CFG["lr_adapter"], "weight_decay": 0.0}])
    job, gb, w = wmap
    rows, y, wt, by = fold_rows(Fd, tg, wmap)
    keys = np.array(list(by.keys()))
    y_t, w_t = torch.from_numpy(y).to(DEV), torch.from_numpy(wt).to(DEV)
    log(f"fold {k}: {len(keys):,} training windows, {len(rows):,} training copy rows; adapter parameters "
        f"{sum(p.numel() for p in ad):,}")
    for ep in range(CFG["epochs"]):
        t0 = time.time()
        net.train()
        tot, nb_ = 0.0, 0
        order = rng.permutation(keys)
        for a in range(0, len(order), CFG["windows"]):
            js = order[a:a + CFG["windows"]]
            st = rng.integers(0, 2, len(js))                     # one random strand per window
            h = S.get(js, st).to(DEV).float()
            gbt, wwt, ixs = [], [], []
            for j in js:
                ix = by[j]
                r = rows[ix]
                gbt.append(torch.from_numpy(gb[r].astype(np.int64)).to(DEV))
                wwt.append(torch.from_numpy(w[r]).to(DEV))
                ixs.append(ix)
            ix_t = torch.from_numpy(np.concatenate(ixs)).to(DEV)
            x = net.mid(h)
            out_ = net.read(torch.cat([net.z(x[i], gbt[i], wwt[i], s) for i, s in enumerate(st)]))
            wl = w_t[ix_t]
            if float(wl.sum()) > 0:
                loss = wloss(out_ - y_t[ix_t], wl)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += float(loss)
            nb_ += 1
            if nb_ % CFG["log_every"] == 0:
                log(f"  step {nb_}: level loss {tot / nb_:.3f}; {(time.time() - t0) / nb_:.2f} s/step")
        log(f"fold {k} epoch {ep}: train level loss {tot / nb_:.4f} ({(time.time() - t0) / 60:.1f} min)")
        torch.cuda.empty_cache()
    export_z(net, S, wmap, k, log)
    log(f"fold {k} done")


def export_z(net, S, wmap, k, log, n_win=4):
    """The LoRA-adapted readout input z (512 PCs, strand mean) of EVERY copy row, from this fold's trained backbone,
    and the adapter weights."""
    job, gb, w = wmap
    OUT.mkdir(parents=True, exist_ok=True)
    net.eval()
    Z = np.zeros((len(job), C.NPC), np.float16)
    by = pd.Series(np.arange(len(job))).groupby(job).indices
    keys = list(by.keys())
    t0 = time.time()
    with torch.no_grad():
        for a in range(0, len(keys), n_win):
            js = keys[a:a + n_win]
            h = S.get(js).to(DEV).float()                        # (b, 2, 1536, 1536)
            x = net.mid(h.reshape(-1, *h.shape[2:])).reshape(h.shape)
            for i, j in enumerate(js):
                r = by[j]
                g, ww = torch.from_numpy(gb[r].astype(np.int64)).to(DEV), torch.from_numpy(w[r]).to(DEV)
                Z[r] = ((net.z(x[i, 0], g, ww, 0) + net.z(x[i, 1], g, ww, 1)) / 2).cpu().numpy()
    np.save(OUT / f"z_f{k}.f16.npy", Z)
    torch.save({n_: p_ for n_, p_ in net.state_dict().items() if n_.endswith(".A") or n_.endswith(".B")},
               OUT / f"adapters_f{k}.pt")
    log(f"fold {k}: exported z of {len(job):,} copy rows in {(time.time() - t0) / 60:.1f} min")


def main():
    folds = [int(x) for x in sys.argv[1:]] or range(5)
    log = lambda s: print(f"[enformer-lora] {s}", flush=True)  # noqa: E731
    log(f"subset {dev.VERSION}; config {CFG}")
    b, nb, NP = dev.load_bins_all(), dev.load_normal_all(), dev.normal_pairs()
    enf = EE.load_model()
    S = Streams()
    wmap = window_map()
    for k in folds:
        run_fold(k, b, nb, NP, enf, S, wmap, log)


if __name__ == "__main__":
    main()
