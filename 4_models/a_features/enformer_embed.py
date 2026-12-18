"""Frozen Enformer embedding of every benchmark copy, per 128 bp bin (env mt_enformer; `jobs` also runs in dx2).

Every copy region (windows.regions(): merged copy regions in chunks of at most 64 kb, + normal regions) is centred in
its own Enformer input (196,608 bp; 114,688 bp of output). Model: the PyTorch port of Enformer
(feat_config.ENF_HF through enformer_pytorch, read offline from the Hugging Face cache paths.HF_HOME).
Embedding: the trunk output (final pointwise layer, 3,072 per 128 bp bin; the input of Enformer's heads), for the
forward strand and the reverse complement, stored separately (the two "views" of a copy).

  python enformer_embed.py jobs                                        one job per region (CPU, seconds)
  CUDA_VISIBLE_DEVICES=g python enformer_embed.py embed <shard> 2      one GPU per shard; 0.32 s per job on an A30,
                                                                       ~1.7 h per shard (19,156 jobs each); resumable
  CUDA_VISIBLE_DEVICES=g python enformer_embed.py features             PCA + per copy row and strand: 512 PCs
                                                                       (GPU only for the projection; ~50 GB RAM)

One pass per window writes both
  work/emb_s<shard>.f16.npy            the trunk embedding at the region's bins (stored bins x 2 strands x 3,072)
  work/cache9/cache_s<shard>.f16.npy   the residual stream at the input of transformer block 9 (jobs x 2 strands x
                                       1,536 tokens x 1,536; 373 GB), which the LoRA (../b_enformer_lora) trains on
`features`: a whitened PCA (top 512 components of the strand-mean embedding of 40,000 random copies per side A, B, N;
seed 0), then every copy row's overlap-weighted bins projected on it, per strand.

Reads:  the subset's intervals.tsv, normal_regions.tsv, bins.parquet, normal.parquet; genomes/<hap>/genome.2bit
Writes: <features>/enformer/jobs.tsv, pca.npz (mu, sd, W, sv), views.f16.npy (copy rows A, B, N x 2 strands x 512);
        work/ as above (regenerable; safe to delete once views.f16.npy and the LoRA features exist)
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import paths as P  # noqa: E402
import feat_config as C  # noqa: E402
import windows as W  # noqa: E402

OUT, WORK, C9 = P.FEAT_ENF, C.ENF_WORK, C.ENF_CACHE9
BIN, KEEP, FLANK = C.BIN, C.ENF_KEEP, C.ENF_FLANK


# ------------------------------------------------------------------------------------------- jobs
def make_jobs():
    """One job per region: out_start = region centre - KEEP / 2 (column 'shift' = 0: no sub-bin phase)."""
    R = W.regions()
    rows = []
    for rid, x in enumerate(R.itertuples()):
        c = (x.start + x.end) // 2
        o = c + C.ENF_PHASE - KEEP // 2
        g0 = max(0, (x.start - BIN - o) // BIN)
        g1 = min(C.ENF_OUT_BINS, -(-(x.end + BIN - o) // BIN))
        assert g0 > 0 and g1 < C.ENF_OUT_BINS, "region does not fit in the output window"
        rows.append((rid, x.part, x.hap, x.contig, x.start, x.end, C.ENF_PHASE, o, g0, g1))
    J = pd.DataFrame(rows, columns=["region", "part", "hap", "contig", "start", "end", "shift", "out_start", "g0", "g1"])
    J.insert(0, "job", np.arange(len(J)))
    return J


def jobs():
    J = make_jobs()
    OUT.mkdir(parents=True, exist_ok=True)
    J.to_csv(OUT / "jobs.tsv", sep="\t", index=False)
    print(f"{J.region.nunique()} regions, {len(J)} jobs, {int((J.g1 - J.g0).sum()):,} stored bins", flush=True)


# ------------------------------------------------------------------------------------------- model
def load_model():
    os.environ.setdefault("HF_HOME", str(P.HF_HOME))
    os.environ["HF_HUB_OFFLINE"] = "1"
    from enformer_pytorch import from_pretrained
    return from_pretrained(C.ENF_HF, target_length=C.ENF_OUT_BINS, use_tf_gamma=False).cuda().eval()


def one_hot_job(j):
    return W.one_hot(j.hap, j.contig, int(j.out_start) - FLANK, int(j.out_start) + KEEP + FLANK)


def lower(model, x):
    """Frozen layers below block ENF_CUT: one-hot (b, 196,608, 4) -> residual stream (b, 1,536, 1,536)."""
    t = model._trunk
    h = t[0](x)                  # b n d -> b d n
    h = t[2](t[1](h))            # stem, conv tower
    h = t[3](h)                  # b d n -> b n d
    return model.transformer[:C.ENF_CUT](h)


# ------------------------------------------------------------------------------------------- embed
def embed(si, sn):
    import torch
    assert sn == C.ENF_SHARDS, f"the block-9 cache is read as {C.ENF_SHARDS} shards (feat_config.ENF_SHARDS)"
    J = pd.read_csv(OUT / "jobs.tsv", sep="\t")
    assert (J["shift"] == 0).all() and (J.job.to_numpy() == np.arange(len(J))).all()
    J = J[J.job % sn == si].reset_index(drop=True)
    nk = (J.g1 - J.g0).to_numpy()
    local0 = np.r_[0, np.cumsum(nk)[:-1]]
    C9.mkdir(parents=True, exist_ok=True)
    fe, fc = WORK / f"emb_s{si}.f16.npy", C9 / f"cache_s{si}.f16.npy"
    emb = np.lib.format.open_memmap(fe, mode="r+") if fe.exists() else \
        np.lib.format.open_memmap(fe, mode="w+", dtype=np.float16, shape=(int(nk.sum()), 2, C.ENF_DIM))
    cache = np.lib.format.open_memmap(fc, mode="r+") if fc.exists() else \
        np.lib.format.open_memmap(fc, mode="w+", dtype=np.float16, shape=(len(J), 2, C.ENF_NTOK, C.ENF_STREAM))
    dfile = WORK / f"done_s{si}.npy"
    done = np.load(dfile) if dfile.exists() else np.zeros(len(J), bool)
    m = load_model()
    todo = np.flatnonzero(~done)
    print(f"shard {si}/{sn}: {len(todo)} of {len(J)} jobs", flush=True)
    t0 = time.time()
    for n, i in enumerate(todo):
        j = J.iloc[i]
        x = one_hot_job(j)
        hs, es = [], []
        for k, xx in enumerate((x, x[::-1, ::-1].copy())):      # forward, reverse complement
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                h = lower(m, torch.from_numpy(xx[None]).cuda())
                e = m.final_pointwise(m.crop_final(m.transformer[C.ENF_CUT:](h)))[0].float().cpu().numpy()
            hs.append(h[0].half().cpu().numpy())
            es.append(e if k == 0 else e[::-1])                 # reverse-complement output back to forward bin order
        g0, g1 = int(j.g0), int(j.g1)
        cache[i] = np.stack(hs)
        emb[local0[i]:local0[i] + g1 - g0] = np.stack([es[0][g0:g1], es[1][g0:g1]], 1).astype(np.float16)
        done[i] = True
        if n % 50 == 0:
            cache.flush()
            emb.flush()
            np.save(dfile, done)
            print(f"  {done.sum()}/{len(J)} jobs, {(time.time() - t0) / (n + 1):.2f} s/job", flush=True)
    cache.flush()
    emb.flush()
    np.save(dfile, done)
    print(f"shard {si} done: {done.sum()}/{len(J)}", flush=True)


# ------------------------------------------------------------------------------------------- per-copy features
def load_emb():
    """Jobs, the row of every job's first stored bin in the concatenated shards, and the shards (bins x 2 x 3,072)."""
    J = pd.read_csv(OUT / "jobs.tsv", sep="\t")
    sn = len(sorted(WORK.glob("emb_s*.f16.npy")))
    rows = np.empty(len(J), np.int64)
    base, arrs = 0, []
    for si in range(sn):
        Js = J[J.job % sn == si]
        assert np.load(WORK / f"done_s{si}.npy").all(), f"shard {si} unfinished"
        rows[Js.index] = base + np.r_[0, np.cumsum((Js.g1 - Js.g0).to_numpy())[:-1]]
        a = np.load(WORK / f"emb_s{si}.f16.npy", mmap_mode="r" if os.environ.get("ENF_MMAP") else None)  # in RAM: random reads
        arrs.append(a)
        base += len(a)
    return J, rows, arrs


def gather(arrs, rows):
    """rows of the concatenated shards -> (n, 2, 3072) float32."""
    lens = np.cumsum([0] + [len(a) for a in arrs])
    out = np.empty((len(rows), 2, C.ENF_DIM), np.float32)
    for si, a in enumerate(arrs):
        m = (rows >= lens[si]) & (rows < lens[si + 1])
        if m.any():
            r = rows[m] - lens[si]
            o = np.argsort(r)
            out[np.flatnonzero(m)[o]] = np.asarray(a[r[o]], np.float32)
    return out


def copy_views(J, jrow, arrs, side_tab, idx):
    """Copy rows idx of one side -> (n, 2 strands, 3,072) overlap-weighted embeddings."""
    side, part, hap, contig, s, e = side_tab
    out = np.zeros((len(idx), 2, C.ENF_DIM), np.float32)
    R, Wt = W.copy_map(J, jrow, part, hap[idx], contig[idx], s[idx], e[idx], C.ENF_PHASE)
    assert (R >= 0).any(1).all(), f"{side}: copy bins outside their region's window"
    for q in range(3):
        m = R[:, q] >= 0
        if m.any():
            out[m] += Wt[m, q, None, None] * gather(arrs, R[m, q])
    return out


def fit_pca(J, jrow, arrs, tabs):
    """Whitened PCA of the strand-mean embedding: 40,000 random copies per side (seed 0)."""
    rng = np.random.default_rng(0)
    smp = np.vstack([copy_views(J, jrow, arrs, t, np.sort(rng.choice(len(t[4]), 40_000, replace=False))).mean(1)
                     for t in tabs])
    mu, sd = smp.mean(0), smp.std(0) + 1e-3
    _, sv, Vt = np.linalg.svd((smp - mu) / sd, full_matrices=False)
    Wm = (Vt[:C.NPC].T / (sv[:C.NPC] / np.sqrt(len(smp)))).astype(np.float32)
    return mu, sd, Wm, sv


def features():
    import torch
    dv = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    J, jrow, arrs = load_emb()
    tabs = W.copy_tables()
    mu, sd, Wm, sv = fit_pca(J, jrow, arrs, tabs)
    np.savez(OUT / "pca.npz", mu=mu, sd=sd, W=Wm, sv=sv)
    n = sum(len(t[4]) for t in tabs)
    V = np.lib.format.open_memmap(OUT / "views.f16.npy", mode="w+", dtype=np.float16, shape=(n, 2, C.NPC))
    mu_t, sd_t, W_t = (torch.from_numpy(a).to(dv) for a in (mu, sd, Wm))
    off = 0
    for t in tabs:
        for a in range(0, len(t[4]), 50_000):
            idx = np.arange(a, min(a + 50_000, len(t[4])))
            x = torch.from_numpy(copy_views(J, jrow, arrs, t, idx)).to(dv)
            V[off + a:off + a + len(idx)] = (((x - mu_t) / sd_t) @ W_t).half().cpu().numpy()
        off += len(t[4])
        print(f"{t[0]}: {len(t[4]):,} copy rows", flush=True)
    V.flush()


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "jobs":
        jobs()
    elif cmd == "embed":
        embed(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "features":
        features()
    else:
        raise SystemExit(f"unknown command {cmd}")
