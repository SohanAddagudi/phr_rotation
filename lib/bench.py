"""Data, evaluation categories and training loop of every readout on the benchmark (env mp_torch).

Subset (environment variable PHR_SUBSET, see lib/subset.py):
  iter6_v6_lcl   the final benchmark: copy pairs whose labels are pooled over >= 5 people where the pair is found in
                 that many (tier "pooled"), one-person labels elsewhere (tier "single"); normal bins and matched
                 normal pairs pooled over the same people
  iter4_v6_lcl   the same rows with one-person labels everywhere

Feature rows: every model reads frozen embeddings with one row per copy,
    X = [copy A of every pair row (nA rows), copy B (nA rows), normal bins].
Units of training: pair rows (both copies) and normal bins, drawn so that every family counts equally.
"""
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402
from lib import folds as F  # noqa: E402
from lib import stats as R  # noqa: E402
from lib import subset as dev  # noqa: E402

SUBSET = dev.VERSION
RUNS = P.RUNS / SUBSET                                    # <run>/f<k>_{val,test,normal_pairs}.parquet, f<k>_model.pt
SUB = dev.path(SUBSET)
T, NT = F.T, F.NT
FEATS = {"ag": P.FEAT_AG / "agpc.f16.npy",                # AlphaGenome 128 bp embedding, 512 whitened PCs
         "agraw": P.FEAT_AG / "agraw.f16.npy",            # ... all 3,072 dimensions, standardised
         "enformer": P.FEAT_ENF / "views.f16.npy",        # Enformer final embedding, 512 PCs (2 strands, averaged here)
         "enformer_lora": P.FEAT_LORA / "z_f{fold}.f16.npy"}   # LoRA-adapted Enformer, one matrix per outer fold
POOL_CACHE = P.FEATS / "cache"                            # population-pooled feature matrices (rebuilt when missing)
PARALOG = ["SD", "PHR", "PHR_SD"]
# evaluation categories of the copy difference, per assay: name -> boolean column of the pair rows (tables())
if SUBSET == "iter6_v6_lcl":
    CATS = {"fire": {"paralog_pooled_active": "pool_act", "paralog_pooled": "pool", "paralog_single": "single",
                     "paralog": "par", "paralog_PHR_pooled_active": "phr_pool_act", "allelic": "allelic",
                     "all_pairs": None, "SD": "sd", "paralog_PHR": "phr",
                     "SD_pooled_active": "sd_pool_act", "SD_pooled": "sd_pool", "paralog_PHR_pooled": "phr_pool"},
            "rna": {"paralog": "par", "paralog_pooled": "pool_rna", "paralog_single": "single_rna",
                    "paralog_active": "par_act_rna", "paralog_PHR": "phr", "allelic": "allelic",
                    # outside the immunoglobulin loci: a B-cell line's IG expression follows its clone's somatic
                    # rearrangement, not the germline sequence a model reads
                    "paralog_noIG": "par_noig", "paralog_pooled_noIG": "pool_rna_noig", "paralog_IG": "par_ig",
                    "all_pairs": None, "SD": "sd", "SD_pooled": "sd_pool_rna", "paralog_PHR_pooled": "phr_pool_rna"}}
    MAIN = {"fire": "paralog_pooled_active", "rna": "paralog"}
else:                                                     # iter4: one-person labels
    CATS = {t: {"paralog": "par", "paralog_PHR": "phr", "SD": "sd", "allelic": "allelic", "all_pairs": None}
            for t in ("fire", "rna")}
    MAIN = {"fire": "paralog", "rna": "paralog"}
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
JF, JR = T.index("fire"), T.index("rna")


def tables():
    """Pair rows (with the RNA columns and the category flags), normal bins, matched normal pairs."""
    b = dev.load_bins_all()
    b["phr"] = b.kind.isin(["PHR", "PHR_SD"])
    b["par"], b["sd"], b["allelic"] = b.kind.isin(PARALOG), b.kind == "SD", b.kind.isin(["AL_dup", "AL_unique"])
    if "unit" not in b:                                     # iter4: every row is its own unit
        b["unit"] = np.arange(len(b))
    if SUBSET == "iter6_v6_lcl":
        pooled, prna = (b.tier == "pooled").to_numpy(), (b.tier_rna == "pooled").to_numpy()
        b["pool"], b["single"] = b.par & pooled, b.par & ~pooled
        b["pool_act"], b["phr_pool_act"] = b.pool & b.active, b.pool & b.active & b.phr
        b["pool_rna"], b["single_rna"] = b.par & prna, b.par & ~prna
        b["par_act_rna"] = b.par & b.active_rna
        b["sd_pool_act"], b["sd_pool"], b["phr_pool"] = b.sd & pooled & b.active, b.sd & pooled, b.phr & pooled
        b["sd_pool_rna"], b["phr_pool_rna"] = b.sd & prna, b.phr & prna
        f = P.LOCUS / "locus_pairs.parquet"                 # CHM13 place and IG flag of every pair row (c_pooled/06_locus.py)
        ig = (pd.read_parquet(f, columns=["ig"]).ig != "").to_numpy() if f.exists() else np.zeros(len(b), bool)
        b["par_noig"], b["pool_rna_noig"], b["par_ig"] = b.par & ~ig, b.par & prna & ~ig, b.par & ig
    return b, dev.load_normal_all(), dev.normal_pairs()


def load_x(name, fold):
    """Feature matrix on the device (float16), rows as in the module docstring."""
    if "+" in name:                                               # several feature sets, concatenated
        return torch.cat([load_x(n, fold) for n in name.split("+")], 1)
    v = np.asarray(np.load(str(FEATS[name]).format(fold=fold), mmap_mode="r"))
    return torch.from_numpy(v.astype(np.float32).mean(1).astype(np.float16) if v.ndim == 3 else v).to(DEV)


class FoldData:
    """Everything one outer fold needs (tensors on the device). Rows of X: see module docstring."""

    def __init__(self, b, nb, NP, k, trainfit_pairs=50_000):
        self.k, self.b, self.nb = k, b, nb
        Fd = self.Fd = F.Fold(b, nb, NP, k)
        tg = self.tg = F.Target(Fd)
        nA = self.nA = Fd.nA
        P_, Q = len(Fd.fit_p), len(Fd.fit_n)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(DEV)  # noqa: E731
        rowsA, rowsB = [Fd.fit_p, 2 * nA + Fd.fit_n], [nA + Fd.fit_p, 2 * nA + Fd.fit_n]
        raw_a, raw_b = [Fd.YA[Fd.fit_p], Fd.YN[Fd.fit_n]], [Fd.YB[Fd.fit_p], np.zeros((Q, NT))]
        wa = [Fd.w_t / Fd.w_s[:, None] * Fd.has[Fd.fit_p], Fd.wn_t / Fd.wn_s[:, None] * Fd.nhas[Fd.fit_n]]
        wb = [wa[0], np.zeros((Q, NT))]
        fib_a = [b.depthA.to_numpy()[Fd.fit_p], (nb.n / (nb.end - nb.start)).to_numpy()[Fd.fit_n]]
        fib_b = [b.depthB.to_numpy()[Fd.fit_p], np.ones(Q)]
        samp = [2 * Fd.w_s, Fd.wn_s]
        self.groups = {"pairs": (0, P_), "normal": (P_, P_ + Q)}
        self.P, self.Q = P_, Q
        self.U = P_ + Q
        self.uA, self.uB = t(np.concatenate(rowsA)), t(np.concatenate(rowsB))
        ra, rb = np.nan_to_num(np.concatenate(raw_a)), np.nan_to_num(np.concatenate(raw_b))
        self.rawA, self.rawB = t(ra.astype(np.float32)), t(rb.astype(np.float32))          # benchmark-scale labels
        self.yA, self.yB = t(tg.to_z(ra)), t(tg.to_z(rb))                                  # standardised training scale
        self.wA, self.wB = t(np.concatenate(wa).astype(np.float32)), t(np.concatenate(wb).astype(np.float32))
        self.fibA = t(np.nan_to_num(np.concatenate(fib_a), nan=1.0).astype(np.float32))
        self.fibB = t(np.nan_to_num(np.concatenate(fib_b), nan=1.0).astype(np.float32))
        self.is_pair = t(np.r_[np.ones(P_, bool), np.zeros(Q, bool)])
        self._samp = [s / s.sum() for s in samp]
        self.sampling()
        # ---- validation: pairs A, B then normal bins
        vrows, vy, vw = F.val_set(Fd, tg)
        nvp = self.nvp = len(Fd.val_p)
        self.vrows, self.vy, self.vw = t(vrows), t(vy), t(vw)
        self.vdy, self.vwd = self.vy[:nvp] - self.vy[nvp:2 * nvp], self.vw[nvp:2 * nvp]
        self.vraw = t(np.nan_to_num(np.r_[Fd.YA[Fd.val_p], Fd.YB[Fd.val_p], Fd.YN[Fd.val_n]]).astype(np.float32))
        self.vfib = t(np.nan_to_num(np.r_[b.depthA.to_numpy()[Fd.val_p], b.depthB.to_numpy()[Fd.val_p],
                                          (nb.n / (nb.end - nb.start)).to_numpy()[Fd.val_n]], nan=1.0).astype(np.float32))
        self.fsub = np.sort(np.random.default_rng(k).choice(P_, min(trainfit_pairs, P_), replace=False))
        # ---- fibres of every X row (for depth-aware predictions)
        self.fib_rows = t(np.nan_to_num(np.r_[b.depthA.to_numpy(), b.depthB.to_numpy(), (nb.n / (nb.end - nb.start)).to_numpy()],
                                        nan=1.0).astype(np.float32))
        self.val_eval = self.eval_sets(Fd.val_p)
        self.test_eval = self.eval_sets(Fd.ite)

    def sampling(self, alpha=1.0):
        """Sampling probability of every unit: family-equal over pairs and normal bins; inside a group, probability
        proportional to (family-equal probability) ** alpha (1: every family equally often; 0: every row)."""
        tp = 2 * self.Fd.w_s.sum()
        tn = self.Fd.wn_s.sum()
        shares = {"pairs": tp / (tp + tn), "normal": tn / (tp + tn)}
        parts = []
        for g, s in zip(("pairs", "normal"), self._samp):
            p = s ** alpha
            parts.append(p / p.sum() * shares[g])
        s = np.concatenate(parts)
        self.s_unit = s / s.sum()
        self.shares = shares

    def eval_sets(self, rows):
        """Per assay and category: (mask over `rows`, measured copy difference, family weights) on the benchmark scale."""
        b, Fd = self.b, self.Fd
        out = {}
        for j, tname in enumerate(T):
            for c, col in CATS[tname].items():
                m = Fd.has[rows, j] & (np.ones(len(rows), bool) if col is None else b[col].to_numpy(bool)[rows])
                if m.sum() < 3:
                    continue
                out[(tname, c)] = (m, Fd.D[rows[m], j], dev.du.weights(b.iloc[rows[m]].reset_index(drop=True)))
        return out

    def bench_r(self, da, sets):
        """{assay_category: r} of a predicted copy difference da (rows, T; benchmark scale, numpy)."""
        return {f"{tn}_{c}": R.wcorr(da[m, T.index(tn)].astype(float), y, w) for (tn, c), (m, y, w) in sets.items()}


# ------------------------------------------------------------------------------------------- shared loss pieces
def level_t(e, w):
    """Per assay weighted mean squared error: e, w (n, T) -> (T,)."""
    return (w * e ** 2).sum(0) / w.sum(0).clamp_min(1e-9)


def corr_t(df, dy, w):
    """Per assay weighted Pearson r of df vs dy: (n, T) -> (T,) (nan where an assay has no weight)."""
    ww = w / w.sum(0, keepdim=True).clamp_min(1e-12)
    a, y = df - (ww * df).sum(0), dy - (ww * dy).sum(0)
    r = (ww * a * y).sum(0) / torch.sqrt((ww * a ** 2).sum(0) * (ww * y ** 2).sum(0) + 1e-12)
    return torch.where(w.sum(0) > 0, r, torch.full_like(r, float("nan")))


class Readout(torch.nn.Module):
    """f(x) = linear(x) + MLP(x) (GELU, dropout before each hidden layer; the MLP's last layer starts at zero)."""

    def __init__(self, d, hidden=(512, 256), p=0.1, nout=NT):
        super().__init__()
        self.skip = torch.nn.Linear(d, nout)
        dims = [d, *hidden]
        self.mlp = torch.nn.ModuleList([torch.nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])]
                                       + [torch.nn.Linear(dims[-1], nout)])
        torch.nn.init.zeros_(self.mlp[-1].weight)
        torch.nn.init.zeros_(self.mlp[-1].bias)
        self.p = p

    def forward(self, x):
        h = x
        for lin in self.mlp[:-1]:
            h = torch.nn.functional.gelu(lin(torch.nn.functional.dropout(h, self.p, self.training)))
        return self.skip(x) + self.mlp[-1](h)


def batched(fn, rows, n=131072):
    return torch.cat([fn(rows[a:a + n]) for a in range(0, len(rows), n)])


# ------------------------------------------------------------------------------------------- training loop
def train(model, X, D, epochs=30, epoch_units=300_000, batch=1024, lr=3e-4, wd=0.01, seed=4271, log=print, wb=None):
    """Sampling, optimiser and per-epoch selection. The model object supplies loss(X, D, u) -> (total, parts) for a
    batch of units u, and evaluate(X, D) -> dict with `val_loss` (the selection criterion) and the validation
    copy-difference r per category (benchmark scale).
    Returns history (list of dict), the selected state dict and its epoch."""
    seed = int(seed) + 1000 * D.k
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    best, best_ep, state, hist = np.inf, -1, None, []
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        acc, n = {}, 0
        draws = torch.from_numpy(rng.choice(D.U, epoch_units, p=D.s_unit)).to(DEV)
        for i in range(0, len(draws), batch):
            tot, parts = model.loss(X, D, draws[i:i + batch])
            opt.zero_grad(set_to_none=True)
            tot.backward()
            opt.step()
            n += 1
            acc["loss"] = acc.get("loss", 0.0) + float(tot)
            for kk, v in parts.items():
                acc[kk] = acc.get(kk, 0.0) + float(v)
        model.eval()
        with torch.no_grad():
            row = model.evaluate(X, D)
        row.update({f"train_{kk}": v / n for kk, v in acc.items()})
        row["epoch"] = ep
        if row["val_loss"] < best:
            best, best_ep = row["val_loss"], ep
            state = copy.deepcopy(model.state_dict())
        row.update(best_epoch=best_ep, best_val=best, epoch_s=time.time() - t0)
        hist.append(row)
        if wb is not None:
            wb.log(row, step=ep)
        log(f"ep {ep:2d} train {row['train_loss']:.4f} val {row['val_loss']:.4f} | val r fire main "
            f"{row.get('val_r_fire_' + MAIN['fire'], float('nan')):.3f} all {row.get('val_r_fire_paralog', float('nan')):.3f} "
            f"rna {row.get('val_r_rna_paralog', float('nan')):.3f} {'*' if best_ep == ep else ' '} {row['epoch_s']:.0f}s")
    model.load_state_dict(state)
    return hist, state, best_ep
