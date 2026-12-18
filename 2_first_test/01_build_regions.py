#!/usr/bin/env python3
"""Step 1: the four classes of CHM13 regions that are scored.

  PH           the 29 non-acrocentric CHM13 PHRs (5-500 kb), from the PHR repository's table
  subtelomere  windows whose telomere-side edge lies 1-500 kb from a chromosome end, outside every
               PHR (acrocentric chromosomes and chrX excluded)
  segdup       windows >= 1 Mb from chromosome ends, outside centromeres and acrocentric short arms,
               >= 50% covered by segmental duplications at >= 95% identity
  ordinary     the same location rules, <= 5% covered by any segmental duplication

Controls are picked per PHR: for each PHR and each control class, candidate windows of exactly the
PHR's length are ranked by distance on standardised covariates (config.MATCH_ON) and the 5 nearest
are kept. PHRs are handled longest first. Ordinary and segdup controls are never reused and never
overlap; subtelomere controls may be shared between PHRs because that pool is small. No control
overlaps any of the 37 CHM13 PHRs. All coordinates are CHM13v2.0 (hs1).

Env: phr_bench. Runtime: ~2 min (most of it building the covariate cache when it is missing).
Reads:  the CHM13 2bit and chromosome sizes, SEDEF duplications, curated RefSeq genes, k50 / k100
        unique mappability (P.PUBLIC); the PHR BEDs and cytobands (P.PHRS).
Writes: P.FIRST/regions/regions.tsv (29 PH, 144 subtelomere, 145 segdup, 145 ordinary; one row per
        region with its covariates), P.FIRST/regions/cache/ (100 bp covariate tracks).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ft_common as K  # noqa: E402
import ft_config as C  # noqa: E402


def overlaps(starts, ends, ivs):
    """Boolean: does [starts, ends) overlap any interval in ivs (list of (s, e))."""
    hit = np.zeros(len(starts), dtype=bool)
    for s, e in ivs:
        hit |= (starts < e) & (ends > s)
    return hit


def main():
    sizes = K.chrom_sizes()

    # PH regions (non-acrocentric CHM13 PHRs) plus all 37 PHRs for exclusion
    ph = pd.read_csv(C.PHR_BED, sep="\t", header=None, names=["chr", "start", "end", "partner_chrs"])
    ph["arm"] = [f"{c}_{'p' if s < sizes[c] / 2 else 'q'}" for c, s in zip(ph.chr, ph.start)]
    ph["length"] = ph.end - ph.start
    ph = ph.sort_values(["chr", "start"]).reset_index(drop=True)
    ph["region_id"] = [f"PH{i + 1:03d}_{a}" for i, a in enumerate(ph.arm)]

    # zones controls must avoid
    acen = K.centromeres()
    phr_by_chr = K.all_phrs_by_chrom()

    print("loading covariate tracks (cached after first run)")
    tracks = K.load_tracks(sizes)

    # covariates of the PH regions themselves
    ph_cov = pd.concat([K.window_covariates(tracks[r.chr], sizes[r.chr], np.array([r.start]), r.length)
                        for r in ph.itertuples()], ignore_index=True)
    ph = pd.concat([ph, ph_cov], axis=1)

    # ------------------------------------------------ candidate windows per PH length
    def candidates(L, cls):
        rows = []
        step = 1000 if cls == "subtelomere" else max(1000, (L // 4) // 1000 * 1000)
        for c in C.CHROMS:
            size = sizes[c]
            if cls == "subtelomere":
                if c in C.ACRO or c == "chrX":        # acrocentrics excluded; both chrX ends are PARs
                    continue
                s_p = np.arange(C.TEL_SKIP, C.SUBTEL + 1, step)      # near edge within terminal 500 kb
                s_q = size - L - np.arange(C.TEL_SKIP, C.SUBTEL + 1, step)
                starts = np.unique(np.concatenate([s_p, s_q]))
                starts = starts[(starts >= 0) & (starts + L <= size)]
            else:
                starts = np.arange(C.END_BUFFER, size - C.END_BUFFER - L, step)
                if c in acen.index:                   # drop centromere
                    a = acen.loc[c]
                    starts = starts[~((starts < a.end) & (starts + L > a.start))]
                    if c in C.ACRO:                   # drop acrocentric short arms entirely
                        starts = starts[starts >= a.end]
            ends = starts + L
            starts = starts[~overlaps(starts, ends, phr_by_chr.get(c, []))]
            if len(starts) == 0:
                continue
            cov = K.window_covariates(tracks[c], size, starts, L)
            cov.insert(0, "start", starts)
            cov.insert(0, "chr", c)
            rows.append(cov)
        df = pd.concat(rows, ignore_index=True)
        if cls == "segdup":
            df = df[df.sd95 >= C.SD_MIN_COV]
        elif cls == "ordinary":
            df = df[df.sd_any <= C.ORD_MAX_SD]
        df["end"] = df.start + L
        return df.reset_index(drop=True)

    # ------------------------------------------------ nearest-neighbour matching
    controls = {}
    for cls, feats in C.MATCH_ON.items():
        chosen = {c: [] for c in C.CHROMS}    # windows already used in this class
        # longest PHs first: they have the fewest candidate windows
        for r in ph.sort_values("length", ascending=False).itertuples():
            cand = candidates(r.length, cls)
            scale = cand[feats].std().replace(0, 1)
            d = np.sqrt((((cand[feats] - [getattr(r, f) for f in feats]) / scale) ** 2).sum(axis=1))
            order = np.argsort(d.values)
            picked = []
            for j in order:
                w = cand.iloc[j]
                # no overlap with this PH's other picks; ordinary/SD also unique across PHs
                clash = overlaps(np.array([w.start]), np.array([w.end]),
                                 [(p.start, p.end) for p in picked if p.chr == w.chr])[0]
                if cls != "subtelomere":
                    clash |= overlaps(np.array([w.start]), np.array([w.end]), chosen[w.chr])[0]
                if clash:
                    continue
                picked.append(w)
                if len(picked) == C.K:
                    break
            for w in picked:
                cid = f"{C.PREFIX[cls]}_{w.chr}_{int(w.start)}_{int(w.end)}"
                chosen[w.chr].append((w.start, w.end))
                controls[cid] = dict(region_id=cid, chr=w.chr, start=int(w.start), end=int(w.end),
                                     length=int(w.end - w.start), cls=cls,
                                     **{f: w[f] for f in C.COVARIATES})
            if len(picked) < C.K:
                print(f"  warning: only {len(picked)} {cls} controls for {r.region_id}")

    # ------------------------------------------------ write
    ph_out = ph.assign(cls="PH")[["region_id", "chr", "start", "end", "length", "cls", "arm",
                                  "partner_chrs"] + C.COVARIATES]
    ctl = pd.DataFrame(list(controls.values()))
    regions = pd.concat([ph_out, ctl], ignore_index=True).rename(columns={"cls": "class"})
    regions = regions.sort_values(["class", "chr", "start"], key=lambda s: s.map(
        {"PH": 0, "subtelomere": 1, "segdup": 2, "ordinary": 3}) if s.name == "class" else s)
    regions.round(5).to_csv(C.REGIONS_TSV, sep="\t", index=False)
    print(regions["class"].value_counts().to_string())


if __name__ == "__main__":
    main()
