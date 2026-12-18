"""Step 11: duplicated regions of each haplotype (P2: overlapping, short and older SDs included).

Per haplotype, from its own assembly's SD calls (fracMatch >= SD_MIN_ID, alignment >= SD_MIN_ALN, both copies
on chr1-22/X contigs >= 5 Mb):
  SD blocks  the union of every SD call's two copies (overlapping calls merged, so each base is in one block),
             minus the PHRs, minus acrocentric short arms; pieces < MIN_BLOCK dropped; blocks with > 30%
             satellite or > 1% N dropped.
  PH         the haplotype's PHRs (homologous_worse definition), each its own region.
Segments, partners and pairs come later (step 12) from alignments, not from block boundaries.
Outputs ($DATA/v2/regions/<ind>/): regions.tsv (individual, hap, region_id, cls, contig, chrom, start, end, ...),
sd_calls.parquet (the haplotype's filtered SD calls with identity tier; used as pair support in step 12).
Usage: python 11_blocks.py <individual> [...]
"""
import importlib
import sys

import numpy as np
import pandas as pd

import dx2

dx2.use_hw("02_regions")
import genomes as G  # noqa: E402
from covariates import load_cov, window_covariates  # noqa: E402

R = importlib.import_module("03_regions")


def merge(iv):
    """Union of (contig, start, end) intervals -> merged DataFrame."""
    out = []
    for c, g in iv.sort_values(["contig", "start"]).groupby("contig", sort=False):
        s, e = g.start.values, g.end.values
        cs, ce = s[0], e[0]
        for a, b in zip(s[1:], e[1:]):
            if a > ce:
                out.append((c, cs, ce))
                cs, ce = a, b
            else:
                ce = max(ce, b)
        out.append((c, cs, ce))
    return pd.DataFrame(out, columns=["contig", "start", "end"])


def subtract(blocks, cut):
    """blocks minus cut intervals (both merged, per contig)."""
    out = []
    cutd = {c: g.sort_values("start")[["start", "end"]].values for c, g in cut.groupby("contig")}
    for r in blocks.itertuples():
        pieces = [(r.start, r.end)]
        for cs, ce in cutd.get(r.contig, []):
            nxt = []
            for s, e in pieces:
                if ce <= s or cs >= e:
                    nxt.append((s, e))
                    continue
                if s < cs:
                    nxt.append((s, cs))
                if ce < e:
                    nxt.append((ce, e))
            pieces = nxt
        out += [(r.contig, s, e) for s, e in pieces]
    return pd.DataFrame(out, columns=["contig", "start", "end"])


def run_hap(ind, hid, t):
    h = G.Hap(hid)
    sizes = h.sizes()
    cc = h.contig_chrom()
    usable = set(h.usable_contigs(dx2.MIN_CONTIG))
    sd = h.segdups()
    sd = sd[(sd.frac_match >= dx2.SD_MIN_ID) & (sd.aln_len >= dx2.SD_MIN_ALN)
            & sd.chr1.isin(usable) & sd.chr2.isin(usable)].copy()
    k1 = sd.chr1 + ":" + sd.s1.astype(str) + "-" + sd.e1.astype(str)
    k2 = sd.chr2 + ":" + sd.s2.astype(str) + "-" + sd.e2.astype(str)
    sd["key"] = np.where(k1 < k2, k1 + "|" + k2, k2 + "|" + k1)       # one row per unordered copy pair
    sd = sd.drop_duplicates("key").drop(columns="key")
    sd["tier"] = np.where(sd.frac_match >= dx2.CORE_ID, "core", "older")
    sd.insert(0, "hap", hid)
    ph, _ = R.phrs_of(h, t, sizes)
    ph = ph[ph.contig.isin(usable)].reset_index(drop=True)
    iv = pd.concat([sd[["chr1", "s1", "e1"]].set_axis(["contig", "start", "end"], axis=1),
                    sd[["chr2", "s2", "e2"]].set_axis(["contig", "start", "end"], axis=1)], ignore_index=True)
    blocks = merge(iv)
    acro = pd.DataFrame([(c, 0, min(dx2.ACRO_P_MASK, sizes[c])) for c in usable if cc.get(c) in G.ACRO],
                        columns=["contig", "start", "end"])
    blocks = subtract(blocks, merge(pd.concat([ph[["contig", "start", "end"]], acro], ignore_index=True)))
    blocks = blocks[blocks.end - blocks.start >= dx2.MIN_BLOCK].reset_index(drop=True)
    cov, cs = load_cov(hid)
    qc = pd.concat([window_covariates(cs[r.contig], sizes[r.contig], np.array([r.start]), r.end - r.start)
                    for r in blocks.itertuples()], ignore_index=True)[["sat", "n_frac", "gc", "repeat"]]
    blocks = pd.concat([blocks, qc], axis=1)
    n0, bp0 = len(blocks), (blocks.end - blocks.start).sum()
    blocks = blocks[(blocks.sat <= dx2.MAX_SAT) & (blocks.n_frac <= dx2.MAX_N)].reset_index(drop=True)
    hn = 0 if h.is_chm13 else h.hap
    blocks.insert(0, "region_id", [f"SD{hn}_{i:05d}" for i in range(1, len(blocks) + 1)])
    blocks["cls"] = "SD"
    phq = pd.concat([window_covariates(cs[r.contig], sizes[r.contig], np.array([r.start]), r.end - r.start)
                     for r in ph.itertuples()], ignore_index=True)[["sat", "n_frac", "gc", "repeat"]]
    ph = pd.concat([ph[["region_id", "contig", "start", "end", "cls", "arm"]], phq], axis=1)
    reg = pd.concat([ph, blocks], ignore_index=True)
    reg["chrom"] = reg.contig.map(cc)
    reg.insert(0, "hap", hid)
    reg.insert(0, "individual", ind)
    L = reg.end - reg.start
    print(f"{hid}: {len(sd)} SD calls ({(sd.tier == 'core').sum()} core); {len(ph)} PHRs; "
          f"{len(blocks)} SD blocks ({n0 - len(blocks)} failed satellite/N, "
          f"{(bp0 - (blocks.end - blocks.start).sum()) / 1e6:.1f} Mb); total {L.sum() / 1e6:.1f} Mb; "
          f"block length median {int(L[reg.cls == 'SD'].median())}, max {int(L.max())}", flush=True)
    return reg, sd


def run(ind):
    out = dx2.DATA / "regions" / ind
    if (out / "regions.tsv").exists():
        print(ind, "exists")
        return
    t = R.phr_table()
    res = [run_hap(ind, hid, t) for hid in dx2.haps(ind)]
    out.mkdir(parents=True, exist_ok=True)
    pd.concat([r[1] for r in res], ignore_index=True).to_parquet(out / "sd_calls.parquet", index=False)
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(out / "regions.tsv", sep="\t", index=False)


if __name__ == "__main__":
    for i in sys.argv[1:]:
        run(i)
