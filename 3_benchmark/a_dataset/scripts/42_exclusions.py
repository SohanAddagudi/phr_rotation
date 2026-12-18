"""Step 42: per-fold leakage exclusion intervals on each haplotype assembly (phase D), for the chosen linking setting.

Fold-k exclusion intervals of a haplotype = sequence a fold-k model must not train on, by the step 23 rule applied to
the assembly itself (step 41 alignments): every 2 kb window with >= LEAK_MIN_ALN bases aligned at >= LEAK_MIN_ID to
  - fold-k held-out family sequence (library positions within WIN/2 of a fold-k segment of any genome, step 23), or
  - a fold-k unique allelic locus (CHM13 sequence +- WIN/2);
plus, directly, the haplotype's own fold-k sequence: its segments of fold-k families +- WIN/2 and its fold-k unique
allelic loci +- WIN/2 (these are held-out test sequence whatever the alignments find). Masked (bridge) segments are
excluded for every fold. A genome-wide training window overlapping fold-k intervals by >= LEAK_MIN_ALN is dropped
from fold k's training (step 44).
Outputs ($DATA/v2/genomewide/exclusions/): <hap>.parquet (hap, contig, start, end, fold; merged per fold),
<ind>.summary.tsv (Mb per fold and source)
Usage: python 42_exclusions.py <individual>
"""
import importlib
import sys

import numpy as np
import pandas as pd

import dx2

S23 = importlib.import_module("23_genomewide")
HALF = dx2.WIN // 2
OUT = dx2.GWT / "exclusions"


def own_intervals(ind, hid, setting):
    """The haplotype's own fold-k sequence (contig coordinates), as (contig, start, end, fold) rows."""
    reg = pd.read_csv(dx2.DATA / "regions" / ind / "regions.tsv", sep="\t", usecols=["hap", "region_id", "contig", "start"])
    reg = reg[reg.hap == hid].set_index("region_id")
    segs = pd.read_parquet(dx2.DATA / "regions" / ind / "segments.parquet", columns=["seg", "hap", "region_id", "start", "end"])
    segs = segs[segs.hap == hid]
    nodes = pd.read_parquet(dx2.DATA / "families" / setting / "nodes.parquet", columns=["seg", "family", "masked"])
    fam = pd.read_csv(dx2.DATA / "families" / setting / "families.tsv", sep="\t", usecols=["family", "fold"])
    segs = segs.merge(nodes, on="seg", how="left").merge(fam, on="family", how="left")
    segs["fold"] = segs.fold.fillna(-1).astype(int)
    segs["masked"] = segs.masked.fillna(False).astype(bool)
    off = segs.region_id.map(reg.start).astype(np.int64)
    segs["contig"] = segs.region_id.map(reg.contig)
    segs["cs"], segs["ce"] = off + segs.start - HALF, off + segs.end + HALF
    rows = [segs.loc[segs.fold >= 0, ["contig", "cs", "ce", "fold"]].assign(source="own_segment")]
    m = segs[segs.masked]
    rows += [m[["contig", "cs", "ce"]].assign(fold=k, source="masked_segment") for k in range(dx2.N_FOLDS)]
    alf = dx2.DATA / "allelic" / f"{ind}.regions.tsv"
    if alf.exists():
        al = pd.read_csv(alf, sep="\t")
        al = al[al.hap == hid]
        af = pd.read_csv(dx2.DATA / "families" / setting / "al_loci.tsv", sep="\t").set_index("al_locus").fold
        al = al.assign(fold=al.region_id.map(af).fillna(-1).astype(int), cs=al.start - HALF, ce=al.end + HALF)
        rows.append(al.loc[al.fold >= 0, ["contig", "cs", "ce", "fold"]].assign(source="own_allelic"))
    d = pd.concat(rows, ignore_index=True).rename(columns={"cs": "start", "ce": "end"})
    d["start"] = d.start.clip(lower=0)
    return d


def run(ind):
    OUT.mkdir(parents=True, exist_ok=True)
    setting = (dx2.DATA / "families" / "chosen.txt").read_text().strip()
    bits = S23.held_out_bits(setting)
    abits = S23.al_bits(setting)
    summ = []
    for hid in dx2.haps(ind):
        iv = S23.target_windows(S23.read_hits(dx2.GWT / "align" / f"{hid}.library.paf.gz"), bits)
        ia = S23.target_windows(S23.read_hits(dx2.GWT / "align" / f"{hid}.al.paf.gz"), abits)
        own = own_intervals(ind, hid, setting)
        parts = []
        for k in range(dx2.N_FOLDS):
            src = {"family_alignment": iv[k], "allelic_alignment": ia[k],
                   "own": [own[own.fold == k][["contig", "start", "end"]].rename(columns={"contig": "chrom"})]}
            allk = pd.concat([x for v in src.values() for x in v], ignore_index=True)
            mk = S23.merge_iv(allk) if len(allk) else pd.DataFrame(columns=["chrom", "start", "end"])
            parts.append(mk.assign(fold=k))
            row = dict(individual=ind, hap=hid, setting=setting, fold=k, intervals=len(mk),
                       excluded_mb=float((mk.end - mk.start).sum() / 1e6))
            for name, v in src.items():
                x = pd.concat(v, ignore_index=True) if v else pd.DataFrame(columns=["chrom", "start", "end"])
                x = S23.merge_iv(x) if len(x) else x
                row[f"{name}_mb"] = float((x.end - x.start).sum() / 1e6)
            summ.append(row)
        d = pd.concat(parts, ignore_index=True).rename(columns={"chrom": "contig"})
        d[["start", "end"]] = d[["start", "end"]].astype(np.int64)
        d.insert(0, "hap", hid)
        d.to_parquet(OUT / f"{hid}.parquet", index=False)
    S = pd.DataFrame(summ)
    S.to_csv(OUT / f"{ind}.summary.tsv", sep="\t", index=False)
    print(S.to_string(index=False), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
