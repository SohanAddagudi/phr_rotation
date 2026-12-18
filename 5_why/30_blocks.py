"""Step 30 (env hw_core, CPU, ~15 min): blocks that occur at two places, for the "what versus where" (latent space
swap) experiment of steps 31 - 33.

Nothing is computed with a model here: the embeddings are the stored frozen AlphaGenome features of every copy (one
128 bp bin of one haplotype, read in its natural 1 Mb surroundings).

A block is a 2,048 bp tile (16 bins) of a collinear homologous stretch of one pair of regions in one person: the same
piece of sequence, present at place A and at place B. Its embedding at a place is the mean over the block's own bins
(at least 8 of the 16 must be dataset rows). Places are two regions of one haplotype (SD and PHR pairs) or one region
on a person's two haplotypes (allelic). Collinear stretches (chains) follow the rule of step 20.
Controls without homology: tiles of the 1,500 single-copy "normal" regions (56 tiles of 2 kb each).

Outputs ($DATA/whatwhere/):
    tiles.parquet        one row per block: pair instance, chain, tile, place of both copies (assembly and CHM13),
                         exact interval of both copies, strand, family, identity, measured openness / methylation / RNA of both copies
    tiles_emb.f16.npy    (blocks, 2 copies, 3072) pooled embedding, scaled as the readouts see it
    ntiles.parquet, ntiles_emb.f16.npy     the same for the tiles of the normal regions (one copy)
Usage: python 30_blocks.py
"""
import importlib.util

import numpy as np
import pandas as pd
from scipy import sparse

import why_config as C
import ilib as I

OUT = C.DATA / "whatwhere"
TILE, MIN_BINS = 2048, 8
CLS = {"SD": "SD", "PHR": "PHR", "PHR_SD": "PHR", "AL_dup": "allelic", "AL_unique": "allelic"}

spec = importlib.util.spec_from_file_location("swap_select", C.HOME / "20_swap_select.py")
S6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S6)


def pool(X, rows, tid, n_tiles, chunk=60_000):
    """Mean embedding of every tile: rows (indices into X) belong to tile tid. The stored features are already scaled
    (per dimension, as the readouts see them; raw = stored * sd + mu of agpca.npz)."""
    out = np.zeros((n_tiles, X.shape[1]), np.float32)
    cnt = np.bincount(tid, minlength=n_tiles).astype(np.float32)
    o = np.argsort(rows)
    rows, tid = rows[o], tid[o]
    for s in range(0, len(rows), chunk):
        r, t = rows[s:s + chunk], tid[s:s + chunk]
        lo, hi = r[0], r[-1] + 1
        if hi - lo > 4 * chunk:                                   # sparse stretch of the file: read row by row blocks
            x = np.asarray(X[r], np.float32)
        else:
            x = np.asarray(X[lo:hi], np.float32)[r - lo]
        M = sparse.csr_matrix((np.ones(len(r), np.float32), (t, np.arange(len(r)))), shape=(n_tiles, len(r)))
        out += M @ x
        if (s // chunk) % 10 == 0:
            I.log(f"  pooled {s + len(r):,} of {len(rows):,} rows")
    return out / np.maximum(cnt, 1)[:, None]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X = np.load(C.FEAT_AG / "agraw.f16.npy", mmap_mode="r")
    cols = ["kind", "tier", "a", "b", "hap_a", "hap_b", "a_contig", "a_start", "a_end", "b_contig", "b_start", "b_end", "individual", "family_a", "family_b",
            "rc_b", "confident", "pair_identity", "A_ind", "B_ind", "A_m", "B_m", "fold_a"]
    b = pd.read_parquet(C.SUB6 / "bins.parquet", columns=cols)
    for c in ("kind", "tier", "a", "b", "hap_a", "hap_b", "a_contig", "b_contig", "individual", "family_a", "family_b"):
        b[c] = b[c].astype(str)
    nA = len(b)
    assert X.shape[0] >= 2 * nA
    b["irow"] = np.arange(nA)
    md = pd.read_parquet(C.SUB6 / "modalities.parquet", columns=["A_rna_ind", "B_rna_ind", "confident_rna_ind"])
    okr = md.confident_rna_ind.fillna(False).to_numpy(bool)
    b["rna_a"], b["rna_b"] = np.where(okr, md.A_rna_ind.to_numpy(float), np.nan), np.where(okr, md.B_rna_ind.to_numpy(float), np.nan)
    lp = pd.read_parquet(C.LOCUS_PAIRS, columns=["chromA", "posA", "chromB", "posB"])
    b["chromA"], b["posA"], b["chromB"], b["posB"] = lp.chromA.astype(str).to_numpy(), lp.posA.to_numpy(), lp.chromB.astype(str).to_numpy(), lp.posB.to_numpy()
    b = b[b.confident].copy()
    # a pair row can be listed in two tiers (single-person and pooled labels); the sequence and embedding are the same
    b = b.sort_values("tier").drop_duplicates(["individual", "hap_a", "hap_b", "a", "b", "a_contig", "a_start", "b_contig", "b_start"])
    key = ["individual", "hap_a", "hap_b", "a", "b"]
    b = b.sort_values(key + ["a_contig", "a_start", "b_start"]).reset_index(drop=True)
    b["pid"] = b.groupby(key + ["a_contig", "b_contig"], sort=False).ngroup()
    ch = np.zeros(len(b), np.int64)
    st = np.r_[0, np.flatnonzero(np.diff(b.pid.to_numpy())) + 1, len(b)]
    for s, e in zip(st[:-1], st[1:]):
        ch[s:e] = S6.chains(b.iloc[s:e])
    b["chain"] = ch
    b["tile"] = b.a_start // TILE
    g = b.groupby(["pid", "chain", "tile"], sort=False)
    b["tid"] = g.ngroup()
    b["fire_a"], b["fire_b"] = 100 * I.frac(b.A_ind), 100 * I.frac(b.B_ind)
    b["meth_a"], b["meth_b"] = 100 * I.frac(b.A_m), 100 * I.frac(b.B_m)
    T = g.agg(kind=("kind", "first"), individual=("individual", "first"), hap_a=("hap_a", "first"), hap_b=("hap_b", "first"), a=("a", "first"), b=("b", "first"),
              a_contig=("a_contig", "first"), b_contig=("b_contig", "first"), n=("irow", "size"), a_pos=("a_start", "mean"), b_pos=("b_start", "mean"),
              a_lo=("a_start", "min"), a_hi=("a_end", "max"), b_lo=("b_start", "min"), b_hi=("b_end", "max"),
              rc_b=("rc_b", "first"), family=("family_a", lambda v: v.mode().iat[0]), identity=("pair_identity", "mean"), fold=("fold_a", "first"),
              chromA=("chromA", "first"), posA=("posA", "median"), chromB=("chromB", "first"), posB=("posB", "median"),
              fire_a=("fire_a", "mean"), fire_b=("fire_b", "mean"), meth_a=("meth_a", "mean"), meth_b=("meth_b", "mean"), n_meth=("meth_a", "count"),
              rna_a=("rna_a", "mean"), rna_b=("rna_b", "mean")).reset_index()
    assert (T.index.to_numpy() == np.arange(len(T))).all() and b.tid.max() == len(T) - 1          # ngroup follows first appearance, as agg does (sort=False)
    T["cls"] = T.kind.map(CLS)
    keep = (T.n >= MIN_BINS).to_numpy()
    new = np.full(len(T), -1)
    new[keep] = np.arange(keep.sum())
    T = T[keep].reset_index(drop=True)
    T["tid"] = np.arange(len(T))
    bt = new[b.tid.to_numpy()]
    ok = bt >= 0
    I.log(f"blocks: {len(T):,} in {T.pid.nunique():,} pair instances | by class {T.cls.value_counts().to_dict()}")
    rows, tid = b.irow.to_numpy()[ok], bt[ok]
    EA = pool(X, rows, tid, len(T))
    EB = pool(X, rows + nA, tid, len(T))
    T.to_parquet(OUT / "tiles.parquet")
    np.save(OUT / "tiles_emb.f16.npy", np.stack([EA, EB], 1).astype(np.float16))
    del EA, EB

    nb = pd.read_parquet(C.SUB6 / "normal.parquet", columns=["region", "individual", "hap", "contig", "chrom", "start", "confident", "A_ind", "A_m", "fold"])
    for c in ("region", "individual", "hap", "contig", "chrom"):
        nb[c] = nb[c].astype(str)
    nb["irow"] = 2 * nA + np.arange(len(nb))
    nm = pd.read_parquet(C.SUB6 / "normal_modalities.parquet", columns=["A_rna", "confident_rna"])
    nb["rna"] = np.where(nm.confident_rna.fillna(False).to_numpy(bool), nm.A_rna.to_numpy(float), np.nan)
    ln = pd.read_parquet(C.LOCUS_NORMAL, columns=["chrom", "pos"])
    nb["pos"] = ln.pos.to_numpy()
    nb["r0"] = nb.groupby("region").start.transform("min")
    nb = nb[nb.confident].copy()
    nb["tile"] = (nb.start - nb.r0) // TILE
    nb["fire"], nb["meth"] = 100 * I.frac(nb.A_ind), 100 * I.frac(nb.A_m)
    g = nb.groupby(["region", "tile"], sort=False)
    nb["tid"] = g.ngroup()
    N = g.agg(individual=("individual", "first"), hap=("hap", "first"), contig=("contig", "first"), chrom=("chrom", "first"), n=("irow", "size"), lo=("start", "min"),
              start=("start", "mean"), pos=("pos", "median"), fold=("fold", "first"), fire=("fire", "mean"), meth=("meth", "mean"), rna=("rna", "mean")).reset_index()
    keep = (N.n >= MIN_BINS).to_numpy()
    new = np.full(len(N), -1)
    new[keep] = np.arange(keep.sum())
    N = N[keep].reset_index(drop=True)
    nt = new[nb.tid.to_numpy()]
    ok = nt >= 0
    I.log(f"normal tiles: {len(N):,} in {N.region.nunique():,} regions")
    EN = pool(X, nb.irow.to_numpy()[ok], nt[ok], len(N))
    N.to_parquet(OUT / "ntiles.parquet")
    np.save(OUT / "ntiles_emb.f16.npy", EN.astype(np.float16))
    I.log("done")


if __name__ == "__main__":
    main()
