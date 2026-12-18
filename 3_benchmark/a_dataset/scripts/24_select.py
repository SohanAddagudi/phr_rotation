"""Step 24: leakage summary per linking setting, the build gate, and the choice of setting (P1).

Per setting and fold: confident test bins (fold_a == fold_b == k, not masked), how many leak (either of the bin's two
2 kb windows matches training sequence at >= LEAK_MIN_ID over >= LEAK_MIN_ALN, step 22), and the distribution of
maximum test-to-train identity (quantiles over test windows with >= LEAK_MIN_ALN bases aligned to training sequence;
windows without such an alignment have no near relative in training at all). Unique allelic test loci that leak
(step 23) are counted too.
Leak sources (step 22): boundary (window within WIN/2 of a contiguous segment of another fold), other-locus paralogs,
same-locus relatives away from boundaries (allelic copies that landed in another family).
Gate: a setting passes if no fold has > LEAK_MAX_FRAC of its confident test bins leaking.
Choice: among passing LINK_SETTINGS, the one giving the most independent units with confident bins (families joined
by sequence shared at the leakage criterion count once, step 21: splitting near-identical sequence into more families
earns nothing); ties go to the stricter linking. CHOSEN_SETTING in dx2 overrides the choice (it must pass the gate).
'v1def' (the v1 definition on the v2 data) is evaluated for the before/after comparison only.
If no setting passes, the build stops here (exit 1).
Outputs: results/24_leakage_by_setting.tsv, results/24_settings.tsv, $DATA/v2/families/chosen.txt
Usage: python 24_select.py
"""
import json
import sys

import numpy as np
import pandas as pd

import dx2


def summarize(setting):
    d = dx2.DATA / "leakage" / setting
    W = pd.concat([pd.read_parquet(f) for f in sorted(d.glob("*.parquet"))], ignore_index=True)
    B = W.groupby(["pair_uid", "row"]).agg(fold=("fold", "first"), confident=("confident", "first"),
                                          leak=("leak", "any"), boundary=("boundary", "any"),
                                          other=("leak_other_locus", "any"), same=("leak_same_locus", "any"),
                                          max_identity=("max_identity", "max")).reset_index()
    rows = []
    for k, g in B.groupby("fold"):
        c = g[g.confident]
        mi = W[(W.fold == k) & W.max_identity.notna()].max_identity
        rows.append(dict(setting=setting, fold=int(k), test_bins=len(g), confident_test_bins=len(c),
                         leaked_confident=int(c.leak.sum()), leak_frac=float(c.leak.mean()) if len(c) else np.nan,
                         boundary_frac=float((c.leak & c.boundary).mean()) if len(c) else np.nan,
                         other_locus_frac=float(c.other.mean()) if len(c) else np.nan,
                         same_locus_off_boundary_frac=float((c.same & ~c.boundary).mean()) if len(c) else np.nan,
                         windows=int((W.fold == k).sum()), windows_with_train_relative=int(len(mi)),
                         maxid_median=float(mi.median()) if len(mi) else np.nan,
                         maxid_q95=float(mi.quantile(.95)) if len(mi) else np.nan,
                         maxid_q99=float(mi.quantile(.99)) if len(mi) else np.nan,
                         frac_windows_maxid_ge90=float((mi >= 0.90).sum() / max((W.fold == k).sum(), 1)),
                         frac_windows_maxid_ge95=float((mi >= 0.95).sum() / max((W.fold == k).sum(), 1))))
    T = pd.DataFrame(rows)
    gw = dx2.DATA / "leakage" / setting / "al_loci.tsv"
    if gw.exists():
        al = pd.read_csv(gw, sep="\t")
        for k in range(dx2.N_FOLDS):
            T.loc[T.fold == k, "al_test_loci"] = int((al.fold == k).sum())
            T.loc[T.fold == k, "al_test_leak"] = int(((al.fold == k) & al.al_test_leak).sum())
    return T


def main():
    settings = list(dx2.LINK_SETTINGS) + ["v1def"]
    T = pd.concat([summarize(s) for s in settings], ignore_index=True)
    T.to_csv(dx2.RES / "24_leakage_by_setting.tsv", sep="\t", index=False)
    rows = []
    for s in settings:
        F = pd.read_csv(dx2.DATA / "families" / s / "families.tsv", sep="\t")
        F = F[~F.family.str.startswith("AL:")]
        info = json.loads((dx2.DATA / "families" / s / "folds_info.json").read_text())
        ft = pd.read_csv(dx2.RES / f"21_folds_{s}.tsv", sep="\t")
        t = T[T.setting == s]
        rows.append(dict(setting=s, families_with_confident_bins=int((F.conf > 0).sum()),
                         families_with_hard=int(((F.hard > 0) & (F.conf > 0)).sum()),
                         independent_units=info["independent_units_with_confident_bins"],
                         independent_units_with_hard=info["independent_units_with_hard"],
                         min_fold_units_with_hard=int(ft.independent_units_with_hard.min()),
                         cross_family_conf_frac=info["cross_family_conf_frac"],
                         max_fold_leak_frac=float(t.leak_frac.max()),
                         passes=bool(t.leak_frac.max() <= dx2.LEAK_MAX_FRAC),
                         strictness=list(dx2.LINK_SETTINGS).index(s) if s in dx2.LINK_SETTINGS else -1))
    S = pd.DataFrame(rows)
    cand = S[S.passes & (S.setting != "v1def")].sort_values(["independent_units", "strictness"],
                                                              ascending=[False, False])
    if dx2.CHOSEN_SETTING is not None:
        cand = cand[cand.setting == dx2.CHOSEN_SETTING]
    S["chosen"] = S.setting == (cand.setting.iloc[0] if len(cand) else "")
    S.to_csv(dx2.RES / "24_settings.tsv", sep="\t", index=False)
    print(T.to_string(index=False), "\n\n", S.to_string(index=False), flush=True)
    if cand.empty:
        print(f"BUILD FAILED: no linking setting keeps leakage <= {dx2.LEAK_MAX_FRAC:.0%} in every fold"
              + (f" (CHOSEN_SETTING={dx2.CHOSEN_SETTING})" if dx2.CHOSEN_SETTING else ""), flush=True)
        sys.exit(1)
    (dx2.DATA / "families" / "chosen.txt").write_text(cand.setting.iloc[0] + "\n")
    print("chosen setting:", cand.setting.iloc[0], flush=True)


if __name__ == "__main__":
    main()
