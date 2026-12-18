"""Step 44: the genome-wide training table (phase D): 2 kb tiles of every haplotype assembly with counts and leakage bits.

One row per TILE (2 kb, from position 0 of each contig assigned to chr1-22/X; the last tile of a contig is shorter) of
each haplotype, with the tile's Fiber-seq sums (step 40: k, n, n_q20 fiber-bases; mc, mn CpG calls; cov_bp bases with
>= 1 fiber) and:
  n_bp                 assembly gaps (N) in the tile
  dup_bp, al_bp        bases in this haplotype's duplicated regions (step 11) / unique allelic loci (step 16)
  acro_p               tile in the first ACRO_P_MASK of an acrocentric chromosome contig (short arm, as step 11)
  exclude_train_folds  bit k set if the tile overlaps fold-k exclusion intervals (step 42) by >= LEAK_MIN_ALN: drop
                       the tile from fold k's training (it holds or nearly copies fold-k held-out test sequence)
Sequence comes from the assembly (genomes/<hap>/genome.2bit; CHM13 hs1.2bit) and per-base targets from the tracks.
Outputs ($DATA/v2/genomewide/tiles/): <hap>.parquet; results/44_genomewide_summary.tsv
Usage: python 44_gw_table.py [workers]
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import py2bit

import dx2
from v2io import regions_all

dx2.use_hw()
import genomes as G  # noqa: E402

OUT = dx2.GWT / "tiles"


def covered_upto(x, s, e):
    """Bases of the sorted, disjoint intervals [s, e) lying below each position x."""
    if not len(s):
        return np.zeros(len(x), np.int64)
    cl = np.r_[0, np.cumsum(e - s)]
    j = np.searchsorted(s, x, side="right")
    jm = np.maximum(j - 1, 0)
    part = np.clip(np.minimum(x, e[jm]) - s[jm], 0, None)
    return np.where(j > 0, cl[jm] + part, 0)


def overlap(ts, te, iv):
    """Bases of each tile [ts, te) covered by intervals iv (start, end; any order, may overlap)."""
    if iv is None or not len(iv):
        return np.zeros(len(ts), np.int64)
    iv = iv.sort_values("start")
    s, e = iv.start.to_numpy(np.int64), iv.end.to_numpy(np.int64)
    ms, me = [], []
    for a, b in zip(s, e):                                  # merge
        if ms and a <= me[-1]:
            me[-1] = max(me[-1], b)
        else:
            ms.append(a)
            me.append(b)
    ms, me = np.array(ms, np.int64), np.array(me, np.int64)
    return covered_upto(te, ms, me) - covered_upto(ts, ms, me)


def run_hap(hid):
    ind = hid.split(".")[0] if hid != "CHM13" else "CHM13"
    T = pd.read_parquet(dx2.TRACKS / hid / "tiles.parquet")
    h = G.Hap(hid)
    tb = py2bit.open(str(h.twobit))
    sizes = h.sizes()
    cc = h.contig_chrom()
    reg = regions_all(ind)
    reg = reg[reg.hap == hid]
    dup, al = reg[reg.cls != "AL"], reg[reg.cls == "AL"]
    ex = pd.read_parquet(dx2.GWT / "exclusions" / f"{hid}.parquet")
    parts = []
    for c, g in T.groupby("contig", sort=False):
        ts, te = g.start.to_numpy(np.int64), g.end.to_numpy(np.int64)
        gaps = pd.DataFrame(tb.hardMaskedBlocks(c) or [], columns=["start", "end"])
        out = g.assign(individual=ind, n_bp=overlap(ts, te, gaps).astype(np.int32),
                       dup_bp=overlap(ts, te, dup[dup.contig == c]).astype(np.int32),
                       al_bp=overlap(ts, te, al[al.contig == c]).astype(np.int32),
                       acro_p=(cc.get(c) in G.ACRO) & (ts < min(dx2.ACRO_P_MASK, sizes[c])))
        bits = np.zeros(len(g), np.int64)
        exc = ex[ex.contig == c]
        for k in range(dx2.N_FOLDS):
            bits |= (overlap(ts, te, exc[exc.fold == k]) >= dx2.LEAK_MIN_ALN).astype(np.int64) << k
        out["exclude_train_folds"] = bits.astype(np.int8)
        parts.append(out)
    D = pd.concat(parts, ignore_index=True)
    cols = ["individual", "hap", "contig", "chrom", "start", "end", "n_bp", "k", "n", "n_q20", "mc", "mn", "cov_bp",
            "dup_bp", "al_bp", "acro_p", "exclude_train_folds"]
    D = D[cols]
    D.to_parquet(OUT / f"{hid}.parquet", index=False, compression="zstd")
    L = (D.end - D.start).to_numpy(np.int64)
    row = dict(hap=hid, tiles=len(D), mb=float(L.sum() / 1e6), gap_mb=float(D.n_bp.sum() / 1e6),
               mean_depth=float(D.n.sum() / L.sum()), frac_bp_covered=float(D.cov_bp.sum() / L.sum()),
               fire_pct=float(100 * D.k.sum() / max(D.n.sum(), 1)), dup_mb=float(D.dup_bp.sum() / 1e6),
               al_mb=float(D.al_bp.sum() / 1e6))
    for k in range(dx2.N_FOLDS):
        row[f"excluded_frac_fold{k}"] = float(((D.exclude_train_folds.to_numpy(np.int64) >> k) & 1).mean())
    return row


def main(workers=8):
    OUT.mkdir(parents=True, exist_ok=True)
    haps = [h for i in dx2.PEOPLE for h in dx2.haps(i)]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(run_hap, haps))
    S = pd.DataFrame(rows)
    S.to_csv(dx2.RES / "44_genomewide_summary.tsv", sep="\t", index=False)
    print(S.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
