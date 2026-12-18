"""Step 10 (env dx2, CPU, ~3 min): every test bin of the copy pairs and of the matched normal pairs with one person's
measured accessibility and the frozen Enformer prediction, and one summary row per pair.

  SD / PHR   copy pairs (kind SD; PHR or PHR_SD) on their test bins (fold_a = fold_b, not exclude_test, confident);
             y = A - B (label scale), prediction pdT = pA - pB
  normal     matched normal pairs: bin i1 of segment 1 against bin i2 of segment 2; per-copy predicted levels
Per pair: bins, within-pair Pearson r of predicted vs measured difference, within-pair replicate r (Fisher-z mean
over the 20 fibre splits of r of half-1 vs half-2 copy differences), spans of the two segments, pair identity.
Outputs: $DATA/examples/bins.parquet, pairs.parquet
Usage: python 10_examples_units.py
"""
import numpy as np
import pandas as pd

import examples_config as C

dev = C.dev


def pair_r(unit, x, y):
    """Within-unit Pearson r of x and y (vectorised over units): Series indexed by unit."""
    d = pd.DataFrame({"u": unit, "x": x, "y": y}).dropna()
    g = d.groupby("u")
    mx, my = g.x.transform("mean"), g.y.transform("mean")
    d["xx"], d["yy"], d["xy"] = (d.x - mx) ** 2, (d.y - my) ** 2, (d.x - mx) * (d.y - my)
    s = d.groupby("u")[["xx", "yy", "xy"]].sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        return s.xy / np.sqrt(s.xx * s.yy)


def rep_pair_r(unit, H1, H2):
    """Within-unit replicate r: Fisher-z mean over splits of r(half-1 difference, half-2 difference)."""
    z = [np.arctanh(np.clip(pair_r(unit, H1[s], H2[s]), -0.999999, 0.999999)) for s in range(H1.shape[0])]
    return np.tanh(pd.concat(z, axis=1).mean(axis=1))


def main():
    b, nb, NP = dev.load_bins_all(), dev.load_normal_all(), dev.normal_pairs()
    t = C.TARGET
    P = C.load("preds")
    Pn = C.load("preds_normal_pairs")
    Pl = C.load("preds_normal")
    rows, pairs = [], []
    HA, HB, HN = dev.target_halves(t)
    y = b.A.to_numpy(float) - b.B.to_numpy(float)
    ok = np.isfinite(y) & (b.fold_a == b.fold_b).to_numpy() & ~b.exclude_test.to_numpy() & b.confident.to_numpy()
    X = P[P.target == t].set_index("i_dev")
    for cat, m in (("SD", (b.kind == "SD").to_numpy()), ("PHR", b.kind.isin(["PHR", "PHR_SD"]).to_numpy())):
        i = np.flatnonzero(ok & m)
        x = b.iloc[i]
        pr = X.reindex(i)
        rows.append(pd.DataFrame({
            "target": t, "cat": cat, "unit": x.pair_uid.to_numpy(), "family": x.family_a.to_numpy(),
            "kind": x.kind.to_numpy(), "hap": x.hap_a.to_numpy(), "hap_b": x.hap_b.to_numpy(),
            "ca": x.a_contig.to_numpy(), "sa": x.a_start.to_numpy(), "ea": x.a_end.to_numpy(),
            "cb": x.b_contig.to_numpy(), "sb": x.b_start.to_numpy(), "eb": x.b_end.to_numpy(),
            "rc_b": x.rc_b.to_numpy(bool), "identity": x.identity.to_numpy(float),
            "pair_identity": x.pair_identity.to_numpy(float), "row": i,
            "mA": x.A.to_numpy(float), "mB": x.B.to_numpy(float), "y": y[i],
            "pA": pr.pA.to_numpy(float), "pB": pr.pB.to_numpy(float), "pdT": pr.pdT.to_numpy(float),
            "_h1": list((HA[:, 0, i] - HB[:, 0, i]).T), "_h2": list((HA[:, 1, i] - HB[:, 1, i]).T)}))
    # matched normal pairs
    yN = nb.A.to_numpy(float)
    i1a, i2a = NP.i1.to_numpy(), NP.i2.to_numpy()
    k = np.flatnonzero(np.isfinite(yN[i1a] - yN[i2a]))
    i1, i2 = i1a[k], i2a[k]
    pdn = Pn[Pn.target == t].set_index("i_pair").pdT.reindex(k).to_numpy(float)
    lvl = Pl[Pl.target == t].set_index("i_norm").pred
    n1, n2 = nb.iloc[i1], nb.iloc[i2]
    rows.append(pd.DataFrame({
        "target": t, "cat": "normal", "unit": NP.pair.to_numpy()[k], "family": NP.unit.to_numpy()[k],
        "kind": "normal", "hap": NP.hap.to_numpy()[k], "hap_b": NP.hap.to_numpy()[k],
        "ca": n1.contig.to_numpy(), "sa": n1.start.to_numpy(), "ea": n1.end.to_numpy(),
        "cb": n2.contig.to_numpy(), "sb": n2.start.to_numpy(), "eb": n2.end.to_numpy(),
        "rc_b": False, "identity": np.nan, "pair_identity": np.nan, "row": k,
        "mA": yN[i1], "mB": yN[i2], "y": yN[i1] - yN[i2],
        "pA": lvl.reindex(i1).to_numpy(float), "pB": lvl.reindex(i2).to_numpy(float), "pdT": pdn,
        "_h1": list((HN[:, 0, i1] - HN[:, 0, i2]).T), "_h2": list((HN[:, 1, i1] - HN[:, 1, i2]).T)}))
    B = pd.concat(rows, ignore_index=True)
    nm = B[B.cat == "normal"]
    print(f"normal pairs: max |pdT - (pA - pB)| = {np.nanmax(np.abs(nm.pdT - (nm.pA - nm.pB))):.2e}", flush=True)
    for c in C.CATS:
        x = B[B.cat == c]
        H1, H2 = np.stack(x._h1.to_numpy()).T, np.stack(x._h2.to_numpy()).T
        g = x.groupby("unit")
        s = pd.DataFrame({"n": g.size(), "family": g.family.first(), "kind": g.kind.first(), "hap": g.hap.first(),
                          "ca": g.ca.first(), "cb": g.cb.first(),
                          "span_a": g.ea.max() - g.sa.min(), "span_b": g.eb.max() - g.sb.min(),
                          "same_contig": g.ca.first() == g.cb.first(),
                          "pair_identity": g.pair_identity.first(), "sd_y": g.y.std(), "sd_p": g.pdT.std(),
                          "n_nonzero": g.y.apply(lambda v: int((v != 0).sum())),
                          "mean_level": g.apply(lambda d: np.nanmean((d.mA + d.mB) / 2), include_groups=False),
                          "r": pair_r(x.unit, x.pdT, x.y), "rep_r": rep_pair_r(x.unit.to_numpy(), H1, H2)})
        s["target"], s["cat"] = t, c
        pairs.append(s.reset_index().rename(columns={"index": "unit"}))
        print(f"{c}: {len(x):,} bins, {len(s):,} pairs", flush=True)
    B.drop(columns=["_h1", "_h2"]).to_parquet(C.DATA / "bins.parquet", index=False)
    pd.concat(pairs, ignore_index=True).to_parquet(C.DATA / "pairs.parquet", index=False)


if __name__ == "__main__":
    main()
