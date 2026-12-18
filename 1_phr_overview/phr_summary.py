"""PHRs in 465 assemblies: the numbers of the talk's first part (env hw_core or any with pandas; < 1 min).

Input: the PHR repository's table (pangenome/phrs, data/all-vs-all.1Mb.p95.id95.len.tsv): one row per assembled
500 kb subtelomeric flank of 465 near-complete assemblies (both haplotypes of 232 HPRC people, plus CHM13), with the
PHR's position in the flank (region_start, region_end; "." = no PHR) and the chromosome arms that share its sequence.
A PHR is the stretch from the telomere inwards, in 5 kb windows, that aligns at >= 95% identity to the ends of at
least two chromosomes (its own included); it ends after four unshared windows in a row. The table is used as it is:
nothing about PHRs is called here.
Outputs (results/tables/phr/):
    phr_summary.tsv        assemblies, assembled ends, ends with a PHR, arms with a PHR, length quartiles and mean
    phr_arms.tsv           per chromosome arm: assemblies with a PHR on it, median / min / max length (kb)
    phr_chm13_examples.tsv the four CHM13 rows shown on the slide "what the PHR data look like"
Usage: python phr_summary.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402

OUT = P.RES / "phr"


def phr_table():
    T = pd.read_csv(P.PHR_TABLE, sep="\t", dtype=str)
    T["assembly"] = T.seq.str.split("#").str[0] + "#" + T.seq.str.split("#").str[1]
    T["chrom"] = T.seq.str.extract(r"_(chr[0-9XYM]+)_[pq]arm$")[0]
    T["armname"] = T.chrom.str.replace("chr", "") + T.arm.str[0]
    T["has"] = T.region_start != "."
    T["len_kb"] = np.where(T.has, (pd.to_numeric(T.region_end, errors="coerce") - pd.to_numeric(T.region_start, errors="coerce")) / 1000, np.nan)
    return T


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    T = phr_table()
    L = T.len_kb.dropna()
    per = T[T.has].groupby("assembly")
    S = pd.DataFrame([("assemblies", T.assembly.nunique()), ("assembled chromosome ends", len(T)), ("ends with a PHR", int(T.has.sum())),
                      ("share of ends with a PHR", round(T.has.mean(), 4)), ("chromosome arms with a PHR in any assembly", T[T.has].armname.nunique()),
                      ("chromosome arms in the table", T.armname.nunique()),
                      ("PHR length kb, min", L.min()), ("PHR length kb, median", L.median()), ("PHR length kb, mean", round(L.mean(), 1)),
                      ("PHR length kb, max", L.max()), ("arms with a PHR per assembly, median", per.armname.nunique().median()),
                      ("PHR sequence per assembly Mb, median", round(per.len_kb.sum().median() / 1000, 2))], columns=["quantity", "value"])
    S.to_csv(OUT / "phr_summary.tsv", sep="\t", index=False)
    print(S.to_string(index=False))
    A = T.groupby("armname").agg(ends=("has", "size"), with_phr=("has", "sum"), median_kb=("len_kb", "median"), min_kb=("len_kb", "min"),
                                 max_kb=("len_kb", "max")).reset_index()
    A.to_csv(OUT / "phr_arms.tsv", sep="\t", index=False)
    ex = T[T.seq.str.startswith("CHM13") & T.armname.isin(["10p", "10q", "11p", "11q"])].sort_values("armname")
    ex[[c for c in ("seq", "arm", "region_start", "region_end", "len_kb", "chrs_involved", "arms_involved") if c in ex]].to_csv(
        OUT / "phr_chm13_examples.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
