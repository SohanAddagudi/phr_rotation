"""Step 5 (env mp_torch, CPU, ~2 min): the stored held-out predictions per pooled unit, and whether the models put
a real difference on the right copy.

Nothing is trained: the stored test-fold predictions of the four runs (Enformer frozen, Enformer LoRA, AlphaGenome
standard readout, AlphaGenome depth-aware readout) are averaged over the rows of each pooled unit.

  unit_predictions.parquet     per unit and run: predicted level of copy A and copy B and their difference, both
                               assays (label scale), and the accessibility on the fraction scale
  model_differential.tsv       the differential calls of step 4 (peaks that differ in accessibility, gene pairs that
                               differ in expression): sign accuracy (does the model pick the more active copy), the
                               slope of predicted on measured (how much of the size it predicts) and the AUROC of
                               |predicted difference| for called against uncalled.
                               The slide "the model picks the more active copy": rows level "DA peaks" / group "all"
                               and level "gene pairs" / group "differentially expressed gene pairs" of run ag-glm-nb.
Usage: python 05_predictions.py
"""
import sys

import numpy as np
import pandas as pd

import why_config as C
import ilib as I

RUNS = list(C.MODELS)


def auc(score, pos):
    """AUROC of score for the boolean pos (rank formula)."""
    score, pos = np.asarray(score, float), np.asarray(pos, bool)
    ok = np.isfinite(score)
    score, pos = score[ok], pos[ok]
    if pos.sum() == 0 or (~pos).sum() == 0:
        return np.nan
    r = pd.Series(score).rank().to_numpy()
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def main():
    U = I.units()
    T = pd.read_parquet(C.DATA / "diff_units.parquet")
    A = pd.read_parquet(C.DATA / "annot_units.parquet", columns=["unit", "cat_pair"])
    assert (A.unit.to_numpy() == U.unit.to_numpy()).all()
    K = pd.read_parquet(C.DATA / "diff_peaks.parquet")
    rows = pd.read_parquet(C.DATA / "unit_rows.parquet")
    nU = len(U)
    ucode = pd.Series(np.arange(nU), index=U.unit.to_numpy())
    ruc = ucode.reindex(rows.unit).to_numpy()
    ir = rows.irow.to_numpy()

    # ---- stored test predictions -> unit level (mean of the unit's rows that are test rows)
    PD = {}
    for run in RUNS:
        pr = pd.concat([pd.read_parquet(f) for f in sorted((C.RUNS / run).glob("f*_test.parquet"))], ignore_index=True).set_index("row")
        q = pr.reindex(ir)
        has = q.pA_fire.notna().to_numpy()
        cnt = np.bincount(ruc[has], minlength=nU).astype(float)
        d = {}
        for t in ("fire", "rna"):
            for s in "AB":
                with np.errstate(invalid="ignore", divide="ignore"):
                    d[f"p{s}_{t}"] = np.bincount(ruc[has], q[f"p{s}_{t}"].to_numpy(float)[has], nU) / cnt
            d[f"pd_{t}"] = d[f"pA_{t}"] - d[f"pB_{t}"]
        for s in "AB":                                                    # FIRE on the fraction scale: the mean of the rows' fractions
            with np.errstate(invalid="ignore", divide="ignore"):
                d[f"f{s}_fire"] = np.bincount(ruc[has], I.frac(q[f"p{s}_fire"].to_numpy(float)[has]), nU) / cnt
        PD[run] = d
    has_pred = np.isfinite(PD[C.FINAL]["pd_fire"])
    I.readout_weights()                                           # also kept as plain arrays for the steps without torch
    I.log(f"units with a held-out prediction: {has_pred.sum():,} of {nU:,}")

    boot = I.Boot(U.family.to_numpy(), seed=I.seed_of("models"))

    # ---- differential calls
    R2 = []
    pk = T.fire_peak.to_numpy()
    nP = len(K)
    inpk = (pk >= 0) & has_pred
    kboot = I.Boot(K.family.to_numpy(), seed=I.seed_of("models", "peaks"))
    kw = np.ones(nP)
    kid = pd.cut(K.identity, C.ID_EDGES, labels=C.ID_NAMES, right=False).astype(str).to_numpy()
    kgroups = {"all": np.ones(nP, bool), "SD": (K.kind == "SD").to_numpy(), "PHR": K.kind.isin(["PHR", "PHR_SD"]).to_numpy(),
               **{f"identity {nm}": kid == nm for nm in C.ID_NAMES},
               **{f"context: {c}": (K.context == c).to_numpy() for c in ["promoter", "exon", "intron", "intergenic"]}}
    for run in RUNS:
        fa, fb = PD[run]["fA_fire"], PD[run]["fB_fire"]
        cnt = np.bincount(pk[inpk], minlength=nP).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            pdk = (np.bincount(pk[inpk], fa[inpk], nP) - np.bincount(pk[inpk], fb[inpk], nP)) / cnt
        meas = K["diff"].to_numpy()
        for gname, m in kgroups.items():
            da = K.DA.to_numpy() & m & np.isfinite(pdk)
            if da.sum() < 5:
                continue
            right = np.where(da, (np.sign(pdk) == np.sign(meas)).astype(float), np.nan)
            acc = kboot.mean(right, kw)                                  # every called peak counts once (families resampled)
            slope = kboot.mean(np.where(da, pdk * meas, np.nan), kw) / kboot.mean(np.where(da, meas * meas, np.nan), kw)
            tested = m & np.isfinite(K.p.to_numpy()) & np.isfinite(pdk)
            R2.append(dict(assay="fire", level="DA peaks", group=gname, run=run, n_called=int(da.sum()), families=kboot.n_fam(right, kw),
                           **dict(zip(["sign_acc", "sign_acc_lo", "sign_acc_hi"], I.ci(acc))),
                           **dict(zip(["slope", "slope_lo", "slope_hi"], I.ci(slope))),
                           auroc=auc(np.abs(pdk[tested]), K.DA.to_numpy()[tested]), n_tested=int(tested.sum()),
                           median_abs_measured=float(np.median(np.abs(meas[da]))), median_abs_predicted=float(np.median(np.abs(pdk[da])))))
    # RNA: DE units (outside the immunoglobulin loci), on the log2 scale of the test
    noig = (U.ig == "").to_numpy()
    ugroups = {"all": np.ones(nU, bool), "SD": (U.kind == "SD").to_numpy(), "PHR": U.kind.isin(["PHR", "PHR_SD"]).to_numpy(),
               **{f"identity {nm}": (U.id_class == nm).to_numpy() for nm in C.ID_NAMES},
               **{f"context: {c}": (A.cat_pair == c).to_numpy() for c in ["promoter", "exon", "intron", "intergenic"]}}
    for run in RUNS:
        ra, rb = np.expm1(PD[run]["pA_rna"]), np.expm1(PD[run]["pB_rna"])
        with np.errstate(invalid="ignore", divide="ignore"):
            plfc = np.log2((np.clip(ra, 0, None) + 0.1) / (np.clip(rb, 0, None) + 0.1))
        meas = T.rna_lfc.to_numpy()
        for gname, m in ugroups.items():
            de = T.rna_DE.to_numpy() & m & noig & np.isfinite(plfc)
            if de.sum() < 5:
                continue
            right = np.where(de, (np.sign(plfc) == np.sign(meas)).astype(float), np.nan)
            wde = boot.fw(de)
            acc = boot.mean(right, wde)
            slope = boot.mean(np.where(de, plfc * meas, np.nan), wde) / boot.mean(np.where(de, meas * meas, np.nan), wde)
            tested = m & noig & T.rna_tested.to_numpy() & np.isfinite(plfc)
            R2.append(dict(assay="rna", level="DE units", group=gname, run=run, n_called=int(de.sum()), families=boot.n_fam(right, wde),
                           **dict(zip(["sign_acc", "sign_acc_lo", "sign_acc_hi"], I.ci(acc))),
                           **dict(zip(["slope", "slope_lo", "slope_hi"], I.ci(slope))),
                           auroc=auc(np.abs(plfc[tested]), T.rna_DE.to_numpy()[tested]), n_tested=int(tested.sum()),
                           median_abs_measured=float(np.median(np.abs(meas[de]))), median_abs_predicted=float(np.median(np.abs(plfc[de])))))
    # gene pairs (step 4): predicted reads per million summed over the pair's bins, as the measurement was
    GPm = pd.read_parquet(C.DATA / "unit_gene_pairs.parquet")
    Gt = pd.read_csv(C.RES / "differential_genes.tsv", sep="\t", keep_default_na=False, na_values=[""])
    Gt["key"] = Gt.gene1.fillna("") + "|" + Gt.gene2.fillna("")
    Gt = Gt[Gt.expressed & Gt.ig.isna()].set_index("key")
    gk = GPm.gene_pair.to_numpy()
    gsw = GPm.swapped.to_numpy()
    gboot = I.Boot(Gt.family.to_numpy(), seed=I.seed_of("models", "genes"))
    for run in RUNS:
        ra, rb = np.clip(np.expm1(PD[run]["pA_rna"]), 0, None), np.clip(np.expm1(PD[run]["pB_rna"]), 0, None)
        okg = (gk != "") & np.isfinite(ra) & np.isfinite(rb)
        d = pd.DataFrame(dict(k=gk[okg], r1=np.where(gsw, rb, ra)[okg], r2=np.where(gsw, ra, rb)[okg])).groupby("k").sum().reindex(Gt.index)
        plfc = np.log2((d.r1 + 0.1) / (d.r2 + 0.1)).to_numpy()
        meas = Gt.lfc.to_numpy(float)
        for gname, m in (("all expressed gene pairs", np.isfinite(plfc)), ("differentially expressed gene pairs", np.isfinite(plfc) & Gt.DE.to_numpy(bool)),
                         ("DE, SD", np.isfinite(plfc) & Gt.DE.to_numpy(bool) & (Gt.kind == "SD").to_numpy()),
                         ("DE, PHR", np.isfinite(plfc) & Gt.DE.to_numpy(bool) & Gt.kind.isin(["PHR", "PHR_SD"]).to_numpy())):
            if m.sum() < 8:
                continue
            wg = m.astype(float)
            right = np.where(m, (np.sign(plfc) == np.sign(meas)).astype(float), np.nan)
            R2.append(dict(assay="rna", level="gene pairs", group=gname, run=run, n_called=int(m.sum()), families=gboot.n_fam(right, wg),
                           **dict(zip(["sign_acc", "sign_acc_lo", "sign_acc_hi"], I.ci(gboot.mean(right, wg)))),
                           **dict(zip(["slope", "slope_lo", "slope_hi"], I.ci(gboot.mean(np.where(m, plfc * meas, np.nan), wg) / gboot.mean(np.where(m, meas * meas, np.nan), wg)))),
                           **dict(zip(["r", "r_lo", "r_hi"], I.ci(gboot.corr(np.where(m, plfc, np.nan), meas, wg)))),
                           auroc=np.nan, n_tested=int(np.isfinite(plfc).sum()), median_abs_measured=float(np.median(np.abs(meas[m]))),
                           median_abs_predicted=float(np.median(np.abs(plfc[m])))))
    R2 = pd.DataFrame(R2)
    R2.to_csv(C.RES / "model_differential.tsv", sep="\t", index=False, float_format="%.4f")

    out = pd.DataFrame(dict(unit=U.unit, **{f"{run}|{k}": v for run in RUNS for k, v in PD[run].items()}))
    out.to_parquet(C.DATA / "unit_predictions.parquet", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 400, "display.max_columns", 40)
    print(R2[["assay", "level", "group", "run", "n_called", "families", "sign_acc", "sign_acc_lo", "sign_acc_hi", "slope", "auroc"]].to_string())


if __name__ == "__main__":
    sys.exit(main())
