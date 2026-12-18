"""Step 43: per-bin counts of every pair bin from the per-base tracks (phase D), checked against the existing targets.

For each bin of bins.parquet (dataset, step 30) of one person, sums over the bin's bases in each copy:
  copy A  [a_start, a_start + 128) clipped at its region's end (the bin step 17 / 19 used)
  copy B  [b_start, b_end) (the exact bases aligned to the A bin, as step 17 b)
of k, n, n_q20 (fiber-bases), mc, mn (CpG calls), and the number of bases. Binomial targets: k out of n per base, or
per bin k_sum out of n_sum fiber-bases (FIRE % = 100 k / n).
Check (every bin): depthA = nA / 128, A = log1p(100 kA / nA), depthB = nB / len(B), B = log1p(100 kB / nB) must match
the existing targets (float32 tolerance); CpG targets are compared too (they may differ slightly: per base, every call
of a kept fiber counts, while step 17 dropped calls outside a fiber's annotated span when the fiber did not reach the
region).
Outputs ($DATA/v2/counts/): <ind>.parquet (i = row index in bins.parquet, pair_uid, row, counts, a_contig, a_end,
b_contig), <ind>.check.tsv
Usage: python 43_pair_counts.py <individual>
"""
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyBigWig

import dx2
from v2io import regions_all

OUT = dx2.DATA / "counts"
TRACKS = ["k", "n", "n_q20", "mc", "mn"]
DENSE = ["k", "n", "n_q20"]
SHORT = {"k": "k", "n": "n", "n_q20": "nq", "mc": "mc", "mn": "mn"}
MIN_CPG_CALLS = 5          # homologous_worse common/truth.py: meth bins with fewer calls are missing


def interval_sums(iv):
    """iv: hap, contig, start, end -> sums of every track over [start, end) (int64), one contig at a time
    (k, n, n_q20 from the bigWigs; mc, mn from the CpG table)."""
    out = {t: np.zeros(len(iv), np.int64) for t in TRACKS}
    for hid, gh in iv.groupby("hap"):
        bws = {t: pyBigWig.open(str(dx2.TRACKS / hid / f"{t}.bw")) for t in DENSE}
        sizes = bws["n"].chroms()
        cpg = pd.read_parquet(dx2.TRACKS / hid / "cpg.parquet")
        cpg = {c: g for c, g in cpg.groupby("contig", observed=True)}
        for c, g in gh.groupby("contig"):
            s, e, ix = g.start.to_numpy(np.int64), g.end.to_numpy(np.int64), g.index.to_numpy()
            for t in DENSE:
                x = np.nan_to_num(bws[t].values(c, 0, sizes[c], numpy=True))
                cs = np.r_[0, np.cumsum(x.astype(np.int64))]
                out[t][ix] = cs[e] - cs[s]
                del x, cs
            p = cpg.get(c)
            if p is not None:
                pos = p.pos.to_numpy(np.int64)                     # sorted within a contig
                lo, hi = np.searchsorted(pos, s), np.searchsorted(pos, e)
                for t in ("mc", "mn"):
                    cs = np.r_[0, np.cumsum(p[t].to_numpy(np.int64))]
                    out[t][ix] = cs[hi] - cs[lo]
        for b in bws.values():
            b.close()
    return out


def targets(cnt, b_start, b_end):
    """The step 17 / 19 targets from counts: depthA, depthB, A, B, A_m, B_m (float64; NaN where step 19 has NaN)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(depthA=cnt.nA / 128, depthB=cnt.nB / np.maximum(b_end - b_start, 1),
                    A=np.log1p(np.where(cnt.nA > 0, 100 * cnt.kA / cnt.nA, np.nan)),
                    B=np.log1p(np.where(cnt.nB > 0, 100 * cnt.kB / cnt.nB, np.nan)),
                    A_m=np.log1p(np.where(cnt.mnA >= MIN_CPG_CALLS, 100 * cnt.mcA / np.maximum(cnt.mnA, 1), np.nan)),
                    B_m=np.log1p(np.where(cnt.mnB >= MIN_CPG_CALLS, 100 * cnt.mcB / np.maximum(cnt.mnB, 1), np.nan)))


def matches(old, new):
    """Per bin: does the existing target equal the one from counts (|diff| <= 1e-3, NaN where the target is NaN)."""
    old, new = np.asarray(old, np.float64), np.asarray(new, np.float64)
    both = np.isfinite(old) & np.isfinite(new)
    same_nan = np.isnan(old) == np.isnan(new)
    with np.errstate(invalid="ignore"):
        d = np.abs(old - new)
    return same_nan & (~both | (d <= 1e-3 * np.maximum(1, np.abs(old)))), same_nan, np.where(both, d, np.nan)


def check(b, cnt):
    """Max deviation and share of bins matching per target."""
    rows = []
    for k, v in targets(cnt, b.b_start, b.b_end).items():
        ok, same_nan, d = matches(b[k], v)
        rows.append(dict(target=k, bins=len(ok), match_frac=float(ok.mean()), nan_mismatch=int((~same_nan).sum()),
                         max_abs_diff=float(np.nanmax(d)) if np.isfinite(d).any() else 0.0))
    return pd.DataFrame(rows)


def run(ind):
    OUT.mkdir(parents=True, exist_ok=True)
    f = pq.ParquetFile(dx2.OUT / "bins.parquet")
    who = f.read(columns=["individual"]).column("individual").to_numpy()
    i = np.flatnonzero(who == ind)
    del who
    b = pd.read_parquet(dx2.OUT / "bins.parquet", filters=[("individual", "=", ind)],
                        columns=["pair_uid", "row", "hap_a", "hap_b", "a", "b", "a_start", "b_start", "b_end",
                                 "depthA", "depthB", "A", "B", "A_m", "B_m"])
    assert len(b) == len(i), (len(b), len(i))
    reg = regions_all(ind).drop_duplicates(["hap", "region_id"]).set_index(["hap", "region_id"])
    ka = pd.MultiIndex.from_arrays([b.hap_a, b.a])
    kb = pd.MultiIndex.from_arrays([b.hap_b, b.b])
    a_contig, a_reg_end = reg.contig.reindex(ka).to_numpy(), reg.end.reindex(ka).to_numpy()
    b_contig = reg.contig.reindex(kb).to_numpy()
    assert not pd.isna(a_contig).any() and not pd.isna(b_contig).any(), "bin without a region"
    a_end = np.minimum(b.a_start.to_numpy(np.int64) + dx2.BIN, a_reg_end.astype(np.int64))
    n = len(b)
    iv = pd.DataFrame({"hap": np.r_[b.hap_a.to_numpy(), b.hap_b.to_numpy()], "contig": np.r_[a_contig, b_contig],
                       "start": np.r_[b.a_start.to_numpy(np.int64), b.b_start.to_numpy(np.int64)],
                       "end": np.r_[a_end, b.b_end.to_numpy(np.int64)]})
    s = interval_sums(iv)
    cnt = pd.DataFrame({"i": i.astype(np.int64), "pair_uid": b.pair_uid.to_numpy(), "row": b.row.to_numpy()})
    for t in TRACKS:
        cnt[f"{SHORT[t]}A"] = s[t][:n].astype(np.int32)
    cnt["lenA"] = (a_end - b.a_start.to_numpy(np.int64)).astype(np.int32)
    for t in TRACKS:
        cnt[f"{SHORT[t]}B"] = s[t][n:].astype(np.int32)
    cnt["lenB"] = (b.b_end - b.b_start).to_numpy(np.int32)
    cnt["a_contig"], cnt["a_end"], cnt["b_contig"] = a_contig, a_end, b_contig
    C = check(b, cnt).assign(individual=ind)
    cnt.to_parquet(OUT / f"{ind}.parquet", index=False)
    C.to_csv(OUT / f"{ind}.check.tsv", sep="\t", index=False)
    print(C.to_string(index=False), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
