"""Step 12 (env dx2, CPU, < 1 min): pick the example sets by rule: a well-predicted matched normal pair and the copy
pair it was matched to, so the two are compared at matched pair-mean activity, depth, GC and copy distance.

Rule (examples_config.py): per kind (SD, PHR), the N_EX sets with the highest normal-pair within-pair r, among sets
where both pairs have enough test bins, short segments and enough nonzero measured differences; the normal pair has a
reproducible difference and unrelated segments; and the two pairs are comparable in mean level, spread of the
measured difference and peak height. Sets whose copy pair shares a copy with an earlier pick are skipped.
Output: results/tables/why/examples.tsv (two rows per set: member normal / paralog)
Usage: python 12_examples_pick.py
"""
import numpy as np
import pandas as pd

import examples_config as C


def main():
    P = pd.read_parquet(C.DATA / "pairs.parquet")
    A = pd.read_parquet(C.DATA / "pair_alignment.parquet")
    P = P.merge(A[["cat", "unit", "aligned_frac", "mm2_identity"]], on=["cat", "unit"], how="left")
    B = pd.read_parquet(C.DATA / "bins.parquet", columns=["target", "cat", "unit", "mA", "mB"])
    B["peak"] = np.maximum(B.mA, B.mB)
    P["shown"] = P.n / (P.span_a / C.BIN)
    B["absy"] = (B.mA - B.mB).abs()
    P = P.merge(B.groupby(["target", "cat", "unit"]).absy.mean().rename("mean_absy").reset_index(), on=["target", "cat", "unit"], how="left")
    P = P.merge(B.groupby(["target", "cat", "unit"]).peak.quantile(0.95).rename("peak95").reset_index(), on=["target", "cat", "unit"], how="left")

    def usable(x):
        return x[(x.n >= C.MIN_BINS) & (x.span_a <= C.MAX_SPAN) & (x.span_b <= C.MAX_SPAN) & (x.n_nonzero >= C.MIN_NONZERO) & np.isfinite(x.r)]

    N = usable(P[P.cat == "normal"])
    N = N[(N.rep_r >= C.MIN_REP_R) & (N.aligned_frac.fillna(0) < C.MAX_NORMAL_ALN)]
    Q = usable(P[P.cat != "normal"])
    Q = Q[Q.rep_r >= C.MIN_REP_R_PARALOG]
    m = N.merge(Q[["unit", "mean_level", "sd_y", "peak95", "shown", "mean_absy"]], left_on="family", right_on="unit", suffixes=("", "_p"))
    m = m[((m.mean_level - m.mean_level_p).abs() <= C.MAX_DMEAN)
          & (np.abs(np.log(m.sd_y / m.sd_y_p)) <= np.log(C.MAX_SD_RATIO))
          & ((m.peak95 - m.peak95_p).abs() <= C.MAX_DPEAK)]
    m = m.drop(columns=["unit_p", "mean_level_p", "sd_y_p", "peak95_p"])
    ex = []
    for c in ("SD", "PHR"):
        cand = m[m.family.isin(Q[Q.cat == c].unit)].sort_values(["r", "unit"], ascending=[False, True])
        print(f"{c}: {len(cand)} matched sets", flush=True)
        used, k = set(), 0
        for row in cand.itertuples(index=False):
            if k == C.N_EX:
                break
            hap, *copies = row.family.split("|")
            copies = {f"{hap}|{x}" for x in copies}
            if copies & used:
                continue
            used |= copies
            k += 1
            for member, r in (("normal", row._asdict()), ("paralog", Q[Q.unit == row.family].iloc[0].to_dict())):
                ex.append(dict(example=f"{C.TARGET}_{c}_set{k}", group="matched", member=member, n_candidates=len(cand), **r))
    E = pd.DataFrame(ex)
    E.to_csv(C.RES / "examples.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(E[["example", "member", "cat", "unit", "n", "r", "rep_r", "span_a", "span_b", "pair_identity", "aligned_frac", "mean_level",
             "sd_y", "peak95"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
