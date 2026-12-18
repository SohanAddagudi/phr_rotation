"""Score runs on the benchmark (env mp_torch, CPU): Pearson r of the predicted with the measured copy difference,
beside the measurement's replicate r, with family-bootstrap intervals; and paired differences between runs.

Rows: the test pair rows of all outer folds, pooled (split=test), or the nested-validation rows (split=val).
Per assay and category (lib/bench.py CATS; main: accessibility paralog_pooled_active, expression paralog), family
weights (every family equal, every unit of a family equal).
Replicate r: the copy difference in one half of the measurement against the other half (pooled rows: two halves of
the people; one-person rows: two halves of the fibres / reads; 20 random splits, Fisher-z mean). It is not a ceiling:
each half holds half the data.
Bootstrap: families resampled 1,000 times; model r, replicate r and paired differences on the same resamples.
Matched normal pairs (test split): each pair bin is in the tier of its paralog counterpart and pooled over the same
people (categories normal_pairs_pooled_active / _pooled / _single / normal_pairs); bootstrap over normal pairs.
Outputs: results/tables/models/<subset>/scores_<split>[_f<folds>].tsv and sig_<split>[...].tsv (differences of every
run against the runs after `vs`). Rows of runs scored earlier are kept.
Usage: python score.py [split=test] [folds=0,..] <run> [<run> ...] [vs <baseline run> ...]
The talk's tables:
    python score.py enformer-probe enformer-lora-probe ag-probe ag-glm-nb vs ag-glm-nb ag-probe enformer-probe
    python score.py split=val folds=0 ft-xfit vs ag-glm-nb ag-probe          (AlphaGenome LoRA, one fold)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import paths as P  # noqa: E402
from lib import bench as L  # noqa: E402
from lib import stats as R  # noqa: E402

dev = L.dev
OUT = P.RES / "models" / L.SUBSET


def load_preds(run, split, folds=None):
    fs = sorted((L.RUNS / run).glob(f"f*_{split}.parquet"))
    if folds is not None:                                            # only these folds (runs made on one fold)
        fs = [f for f in fs if int(f.name[1:].split("_")[0]) in folds]
    assert fs, f"no {split} predictions for {run}"
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


def main():
    a = sys.argv[1:]
    split, folds = "test", None
    while a and "=" in a[0]:
        k, v = a.pop(0).split("=", 1)
        if k == "split":
            split = v
        elif k == "folds":
            folds = [int(x) for x in v.split(",")]
        else:
            raise SystemExit(f"unknown option {k}")
    vs = []
    if "vs" in a:
        vs = a[a.index("vs") + 1:]
        a = a[:a.index("vs")]
    runs = list(dict.fromkeys(a + vs))
    b, nb, NP = L.tables()
    Hh, Mh = dev.halves(), dev.modality_halves()
    sfx = dev.targets()
    Pr = {r: load_preds(r, split, folds) for r in runs}
    rows0 = Pr[runs[0]].row.to_numpy()
    for r in runs:
        assert (Pr[r].row.to_numpy() == rows0).all(), f"{r}: different rows / folds than {runs[0]}"
    bb = b.iloc[rows0].reset_index(drop=True)
    scores, sig = [], []

    def add(tn, cat, main, boot, m, pr, rep):
        for r in runs:
            scores.append(dict(run=r, split=split, assay=tn, category=cat, main=main, families=boot.units, rows=int(m.sum()),
                               r=pr[r][0], r_lo=np.percentile(pr[r][1:], 2.5), r_hi=np.percentile(pr[r][1:], 97.5),
                               r_rep=rep[0], rep_lo=np.percentile(rep[1:], 2.5), rep_hi=np.percentile(rep[1:], 97.5)))
            for v in vs:
                if v != r:
                    d = pr[r] - pr[v]
                    sig.append(dict(run=r, vs=v, split=split, assay=tn, category=cat, main=main, r=pr[r][0], r_vs=pr[v][0],
                                    diff=d[0], lo=np.percentile(d[1:], 2.5), hi=np.percentile(d[1:], 97.5), p_one_sided=float((d[1:] <= 0).mean())))

    for tn in L.T:
        y = bb["dT" + sfx[tn]].to_numpy(float)
        HA, HB = (Hh["pair_fire_A"], Hh["pair_fire_B"]) if tn == "fire" else (Mh["pair_rna_A"], Mh["pair_rna_B"])
        h1 = (HA[:, 0, rows0] - HB[:, 0, rows0]).T.astype(float)
        h2 = (HA[:, 1, rows0] - HB[:, 1, rows0]).T.astype(float)
        ok0 = np.isfinite(y) & dev.target_ok(bb, tn) & np.isfinite(h1).all(1) & np.isfinite(h2).all(1)
        for c, col in L.CATS[tn].items():
            m = ok0 & (np.ones(len(bb), bool) if col is None else bb[col].to_numpy(bool))
            if m.sum() < 10:
                continue
            q = bb[m].reset_index(drop=True)
            boot = R.Boot(q.family_a.to_numpy(), dev.du.weights(q), R.seed_of(L.SUBSET, tn, c))
            rep = R.zmean(boot.r(h1[m], h2[m]))
            pr = {r: boot.r((Pr[r][f"pA_{tn}"] - Pr[r][f"pB_{tn}"]).to_numpy(float)[m], y[m])[:, 0] for r in runs}
            add(tn, c, L.MAIN[tn] == c, boot, m, pr, rep)
    if split == "test":                                              # matched normal pairs
        Q = {r: pd.concat([pd.read_parquet(f) for f in sorted((L.RUNS / r).glob("f*_normal_pairs.parquet"))]).set_index("i_pair") for r in runs}
        idx = Q[runs[0]].index.to_numpy()
        npk = NP.loc[idx]
        hyb = L.SUBSET == "iter6_v6_lcl"
        if hyb:                                                      # FIRE labels / halves of the pair's own tier
            zh = np.load(L.SUB / "normal_pairs_halves.npz")
        for tn in L.T:
            col = "A" + sfx[tn]
            okn = dev.target_ok(nb, tn)
            i1, i2 = npk.i1.to_numpy(), npk.i2.to_numpy()
            if hyb and tn == "fire":
                y = npk.dT.to_numpy(float)
                h1 = (zh["h1"][:, 0, idx] - zh["h2"][:, 0, idx]).T.astype(float)
                h2 = (zh["h1"][:, 1, idx] - zh["h2"][:, 1, idx]).T.astype(float)
                pooled, act = (npk.tier == "pooled").to_numpy(), npk.active.to_numpy(bool)
                ncats = {"normal_pairs_pooled_active": pooled & act, "normal_pairs_pooled": pooled,
                         "normal_pairs_single": ~pooled, "normal_pairs": np.ones(len(npk), bool)}
            else:
                y = nb[col].to_numpy(float)[i1] - nb[col].to_numpy(float)[i2]
                hn = Hh["normal_fire"] if tn == "fire" else Mh["normal_rna"]
                h1 = (hn[:, 0, i1] - hn[:, 0, i2]).T.astype(float)
                h2 = (hn[:, 1, i1] - hn[:, 1, i2]).T.astype(float)
                ncats = {"normal_pairs": np.ones(len(npk), bool)}
            m0 = np.isfinite(y) & okn[i1] & okn[i2] & np.isfinite(h1).all(1) & np.isfinite(h2).all(1)
            for cname, cm in ncats.items():
                m = m0 & cm
                unit = npk.pair.to_numpy()[m]
                w = 1.0 / pd.Series(unit).groupby(unit).transform("size").to_numpy()
                boot = R.Boot(unit, w, R.seed_of("iter5", tn, cname))   # seed key kept from the first runs, so intervals reproduce
                rep = R.zmean(boot.r(h1[m], h2[m]))
                pr = {r: boot.r(Q[r].loc[idx, f"pd_{tn}"].to_numpy(float)[m], y[m])[:, 0] for r in runs}
                add(tn, cname, False, boot, m, pr, rep)
    S, G = pd.DataFrame(scores), pd.DataFrame(sig)
    OUT.mkdir(parents=True, exist_ok=True)
    for nm, new in (("scores", S), ("sig", G)):
        f = OUT / (f"{nm}_{split}" + ("" if folds is None else "_f" + "".join(map(str, folds))) + ".tsv")
        if f.exists() and len(new):
            old = pd.read_csv(f, sep="\t")
            key = ["run", "assay", "category"] + (["vs"] if nm == "sig" else [])
            old = old.merge(new[key].drop_duplicates(), on=key, how="left", indicator=True)
            new = pd.concat([old[old._merge == "left_only"].drop(columns="_merge"), new], ignore_index=True)
        if len(new):
            new.to_csv(f, sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(S.assign(ci=lambda d: "[" + d.r_lo.round(3).astype(str) + ", " + d.r_hi.round(3).astype(str) + "]")
          [["run", "assay", "category", "main", "families", "rows", "r", "ci", "r_rep"]].round(3).to_string(index=False))
    if len(G):
        print(G[G.main | G.category.str.startswith("normal_pairs")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
