"""Step 14: loci across genomes from synteny, the check against the v1 (CHM13-hit) definition, and the
representative sequence library.

Loci: regions of every haplotype whose synteny intervals on CHM13 (step 13) overlap or lie within LOCUS_TOL bp
are one locus (union-find over a sweep per CHM13 chromosome); regions with no anchor and no sequence hit are
their own locus. A locus may hold several regions of one haplotype (e.g. a block split by a short gap in one
assembly) and any number of copies per person.

Check (P1): for regions of loci that contain a CHM13 region, the v1-style match (the region's own best CHM13
sequence hit, >= min(5 kb, half its length) at >= 95%) is compared with the synteny match (the CHM13 regions of
its locus). Categories: agree; paralog (the sequence hit lands on a CHM13 region of another locus: sequence
cannot tell copies apart); elsewhere (hit outside every CHM13 region); no_hit. Disagreements are tabulated by
identity tier, length and anchoring status in results/14_synteny_vs_chm13.tsv.

Library: per locus one representative haplotype (CHM13 when the locus has a CHM13 region, else the haplotype
with the most region sequence in the locus; ties by person order); its regions +- LIB_FLANK form the library
used for cross-haplotype segment correspondence and for leakage (step 15, 21).
Outputs: $DATA/v2/synteny/loci.tsv (one row per region), $DATA/v2/library/{library.fa, library.tsv, library.mmi},
results/14_loci_summary.txt, results/14_synteny_vs_chm13.tsv
Usage: python 14_loci.py [threads]
"""
import subprocess
import sys

import numpy as np
import pandas as pd
import py2bit

import dx2

dx2.use_hw()
import genomes as G  # noqa: E402

LOCUS_TOL = 2_000


class UF:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def main(threads):
    syn = pd.concat([pd.read_csv(dx2.DATA / "synteny" / f"{i}.tsv", sep="\t") for i in dx2.PEOPLE], ignore_index=True)
    reg = pd.concat([pd.read_csv(dx2.DATA / "regions" / i / "regions.tsv", sep="\t") for i in dx2.PEOPLE],
                    ignore_index=True)
    syn = syn.merge(reg[["hap", "region_id", "contig", "start", "end"]], on=["hap", "region_id"])
    n = len(syn)
    uf = UF(n)
    has = syn.status != "none"
    for chrom, g in syn[has].groupby("chrom"):
        g = g.sort_values("lo")
        idx, lo, hi = g.index.values, g.lo.values, g.hi.values
        cur_hi, cur = hi[0], idx[0]
        for i in range(1, len(g)):
            if lo[i] <= cur_hi + LOCUS_TOL:
                uf.union(cur, idx[i])
                cur_hi = max(cur_hi, hi[i])
            else:
                cur_hi, cur = hi[i], idx[i]
    roots = np.array([uf.find(i) for i in range(n)])
    names = {r: f"LC{k:06d}" for k, r in enumerate(pd.unique(roots))}
    syn["locus"] = [names[r] for r in roots]
    syn["locus_has_chm13"] = syn.groupby("locus").hap.transform(lambda h: (h == "CHM13").any())
    syn["locus_n_people"] = syn.groupby("locus").individual.transform("nunique")
    syn["locus_n_regions"] = syn.groupby("locus").region_id.transform("size")

    # ---- check against the v1 definition (own sequence hit)
    chm = syn[syn.hap == "CHM13"][["region_id", "contig", "start", "end", "locus"]]
    chm_by_chrom = {c: g for c, g in chm.groupby("contig")}
    rows = []
    for r in syn[(syn.hap != "CHM13") & syn.locus_has_chm13].itertuples():
        if r.seq_chrom == "" or pd.isna(r.seq_chrom) or r.seq_lo < 0:
            cat = "no_hit"
        else:
            g = chm_by_chrom.get(r.seq_chrom)
            hit = g[(g.start < r.seq_hi) & (g.end > r.seq_lo)] if g is not None else pd.DataFrame()
            if hit.empty:
                cat = "elsewhere"
            elif (hit.locus == r.locus).any():
                cat = "agree"
            else:
                cat = "paralog"
        rows.append(dict(hap=r.hap, region_id=r.region_id, cls=r.cls, status=r.status, length=r.length,
                         seq_identity=r.seq_identity, category=cat))
    cmp_ = pd.DataFrame(rows)
    cmp_["len_bin"] = pd.cut(cmp_.length, [0, 5e3, 2e4, 1e5, 1e9], labels=["<5kb", "5-20kb", "20-100kb", ">100kb"])
    tab = pd.concat([cmp_.groupby("category").size().rename("n").to_frame().T.assign(group="all"),
                     cmp_.groupby(["status", "category"]).size().unstack(fill_value=0).reset_index()
                     .rename(columns={"status": "group"}),
                     cmp_.groupby(["len_bin", "category"], observed=True).size().unstack(fill_value=0).reset_index()
                     .rename(columns={"len_bin": "group"})], ignore_index=True)
    dx2.RES.mkdir(exist_ok=True)
    tab.to_csv(dx2.RES / "14_synteny_vs_chm13.tsv", sep="\t", index=False)
    with_hit = cmp_[cmp_.category != "no_hit"]
    agree = (with_hit.category == "agree").mean()

    # ---- representatives and library
    tot = (syn.end - syn.start).groupby([syn.locus, syn.hap]).sum().rename("bp").reset_index()
    order = {h: k for k, h in enumerate(h for p in dx2.PEOPLE for h in dx2.haps(p))}
    tot["chm"] = tot.hap == "CHM13"
    tot["ord"] = tot.hap.map(order)
    rep = tot.sort_values(["locus", "chm", "bp", "ord"], ascending=[True, False, False, True]).drop_duplicates("locus")
    syn = syn.merge(rep[["locus", "hap"]].rename(columns={"hap": "rep_hap"}), on="locus")
    syn["is_rep"] = syn.hap == syn.rep_hap
    lib = syn[syn.is_rep].copy()
    libdir = dx2.DATA / "library"
    libdir.mkdir(exist_ok=True)
    rows, tbs = [], {}
    with open(libdir / "library.fa", "w") as f:
        for r in lib.itertuples():
            if r.hap not in tbs:
                tbs[r.hap] = (py2bit.open(str(G.Hap(r.hap).twobit)), G.Hap(r.hap).sizes())
            tb, sizes = tbs[r.hap]
            s0, e0 = max(0, r.start - dx2.LIB_FLANK), min(sizes[r.contig], r.end + dx2.LIB_FLANK)
            name = f"{r.hap}|{r.region_id}"
            f.write(f">{name}\n{tb.sequence(r.contig, int(s0), int(e0)).upper()}\n")
            rows.append(dict(lib_id=name, locus=r.locus, hap=r.hap, region_id=r.region_id, contig=r.contig,
                             seq_start=s0, seq_end=e0, flank_left=r.start - s0))
    pd.DataFrame(rows).to_csv(libdir / "library.tsv", sep="\t", index=False)
    subprocess.run(f"minimap2 {dx2.LIB_ALN[0]} {dx2.LIB_ALN[1]} -t {threads} -d {libdir / 'library.mmi'} "
                   f"{libdir / 'library.fa'} 2> {libdir / 'library.mmi.log'}", shell=True, check=True)
    syn.to_csv(dx2.DATA / "synteny" / "loci.tsv", sep="\t", index=False)

    lp = syn.groupby("locus").agg(chm13=("locus_has_chm13", "first"), people=("individual", "nunique"),
                                  regions=("region_id", "size"))
    lines = [f"regions: {n}; loci: {len(lp)} ({int(lp.chm13.sum())} with a CHM13 region, "
             f"{int((~lp.chm13).sum())} without = person-specific or CHM13-absent)",
             f"anchoring: {syn.status.value_counts().to_dict()}",
             f"people per locus: median {lp.people.median():.0f}; loci in all 22 people: {(lp.people == 22).sum()}; "
             f"in 1 person: {(lp.people == 1).sum()}",
             f"library: {len(lib)} regions, {(lib.end - lib.start).sum() / 1e6:.1f} Mb",
             f"synteny vs v1 sequence match (non-CHM13 regions in loci with a CHM13 region, with a sequence hit): "
             f"agree {agree:.1%} of {len(with_hit)}; categories {cmp_.category.value_counts().to_dict()}",
             "", tab.to_string(index=False)]
    (dx2.RES / "14_loci_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else dx2.THREADS)
