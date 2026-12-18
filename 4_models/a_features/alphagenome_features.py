"""The two AlphaGenome feature matrices every readout reads (env mp_torch, CPU).

Input: the per-copy-row embedding of alphagenome_embed.py features (work/feat_{A,B,N}.f16.npy: AlphaGenome's 128 bp
output embedding, 3,072 dimensions; mean over 2 window shifts and both strands, overlap-weighted copy bins).
Row order of every output: copy A of every pair row, copy B of every pair row, normal bins (6,538,052 rows).

  python alphagenome_features.py pcs    whitened PCA: mean, sd and the top 512 components of a 200,000-row sample
                                        (seed 0) -> agpca.npz (mu, sd, W, sv), agpc.f16.npy (rows x 512)
                                        (~30 min, ~10 GB RAM)
  python alphagenome_features.py raw    all 3,072 dimensions, standardised with the PCA's mean and sd
                                        -> agraw.f16.npy (rows x 3,072; 40 GB)                 (~1 h)

Reads:  <features>/alphagenome/work/feat_{A,B,N}.f16.npy
Writes: <features>/alphagenome/agpca.npz, agpc.f16.npy, agraw.f16.npy
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import paths as P  # noqa: E402
import feat_config as C  # noqa: E402

SRC = C.AG_WORK
OUT = P.FEAT_AG


def load_parts():
    return [np.load(SRC / f"feat_{s}.f16.npy", mmap_mode="r") for s in "ABN"]


def rows_of(parts):
    """Function idx -> float32 rows of the three parts taken as one matrix (idx sorted)."""
    off = np.cumsum([0] + [len(p) for p in parts])

    def rows(idx):
        X = np.empty((len(idx), parts[0].shape[1]), np.float32)
        for p, a, b in zip(parts, off[:-1], off[1:]):
            m = (idx >= a) & (idx < b)
            X[m] = np.asarray(p[idx[m] - a], np.float32)
        return X
    return rows


def fit_pca(parts, k=C.NPC):
    n = sum(len(p) for p in parts)
    smp = rows_of(parts)(np.sort(np.random.default_rng(0).choice(n, 200_000, replace=False)))
    mu, sd = smp.mean(0), smp.std(0) + 1e-3
    _, sv, Vt = np.linalg.svd((smp - mu) / sd, full_matrices=False)
    W = (Vt[:k].T / (sv[:k] / np.sqrt(len(smp)))).astype(np.float32)
    return mu, sd, W, sv


def pcs(k=C.NPC):
    parts = load_parts()
    n = sum(len(p) for p in parts)
    rows = rows_of(parts)
    mu, sd, W, sv = fit_pca(parts, k)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "agpca.npz", mu=mu, sd=sd, W=W, sv=sv)
    Z = np.lib.format.open_memmap(OUT / "agpc.f16.npy", mode="w+", dtype=np.float16, shape=(n, k))
    for a in range(0, n, 300_000):
        idx = np.arange(a, min(a + 300_000, n))
        Z[idx] = (((rows(idx) - mu) / sd) @ W).astype(np.float16)
    Z.flush()
    print(f"agpc done: {n:,} rows; variance share of {k} PCs {float((sv[:k] ** 2).sum() / (sv ** 2).sum()):.3f}",
          flush=True)


def raw():
    pz = np.load(OUT / "agpca.npz")
    mu, sd = pz["mu"], pz["sd"]
    parts = load_parts()
    n = sum(len(p) for p in parts)
    V = np.lib.format.open_memmap(OUT / "agraw.f16.npy", mode="w+", dtype=np.float16, shape=(n, parts[0].shape[1]))
    o = 0
    for p in parts:
        for a in range(0, len(p), 300_000):
            x = np.asarray(p[a:a + 300_000], np.float32)
            V[o + a:o + a + len(x)] = ((x - mu) / sd).astype(np.float16)
        o += len(p)
    V.flush()
    print(f"agraw done: {n:,} rows", flush=True)


if __name__ == "__main__":
    {"pcs": pcs, "raw": raw}[sys.argv[1]]()
