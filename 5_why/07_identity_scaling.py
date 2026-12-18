"""Step 7 (env mp_torch, CPU, ~3 min): how the measured difference between two copies, and how well it is predicted,
scale with the copies' sequence identity (the talk's slide "more identical copies: smaller real differences, less
predicted").

Units: the pooled benchmark bins carried by >= 6 people that have a held-out prediction (immunoglobulin loci left
out), binned finely by local identity (+-1 kb of the bin).
Labels are free of selection: the carriers are split BY PERSON into three groups (10 repetitions); the copy
difference of group 1 and of group 2 are independent measurements of the same thing, so their covariance is the real
(noise-free) difference variance.
    accessibility  units counted where group 0 calls either copy open (>= 3% of fibres; the benchmark's rule, applied to
                   a group the scores do not use); label log1p(% of fibres)
    expression     every unit with long-read RNA in both groups; label log1p(mean reads per million of the group)
Per identity bin and assay:
    real_sd        sqrt(cov(d1, d2)): typical size of the real copy difference (label units)
    explained      cov(p, d)^2 / (var p * cov(d1, d2)): share of the real difference a model's predicted difference
                   explains (p from each model's held-out fold)
    r              plain Pearson r of the predicted difference with the measured difference of groups 1 and 2 pooled
                   (two thirds of the people), the talk's prediction accuracy
95% intervals from resampling families (1,000 resamples).
Output: results/tables/why/identity_scaling.tsv
Usage: python 07_identity_scaling.py
"""
import numpy as np
import pandas as pd

import why_config as C
import ilib as I

EDGES = [0, 0.95, 0.96, 0.97, 0.98, 0.985, 0.99, 0.9925, 0.995, 0.9975, 1.01]
NAMES = ["< 95", "95 - 96", "96 - 97", "97 - 98", "98 - 98.5", "98.5 - 99", "99 - 99.25", "99.25 - 99.5", "99.5 - 99.75", ">= 99.75"]
RUNS = ["enformer-probe", "enformer-lora-probe", "ag-probe", "ag-glm-nb"]
REPS = 10


def units():
    """Pooled units with a held-out prediction of the depth-aware readout, >= 6 people, outside the IG loci."""
    u = pd.read_parquet(C.DATA / "units.parquet").sort_values(["a", "b", "posA"], kind="stable").reset_index(drop=True)
    u = u[u.ig.fillna("") == ""].reset_index(drop=True)
    pr = pd.read_parquet(C.DATA / "unit_predictions.parquet")[["unit", f"{C.FINAL}|pd_fire"]]
    u = u.merge(pr, on="unit", how="left")
    u = u[np.isfinite(u[f"{C.FINAL}|pd_fire"]) & (u.people >= 6)].sort_values(["a", "b", "posA"], kind="stable").reset_index(drop=True)
    return u.drop(columns=[f"{C.FINAL}|pd_fire"])


def groups(u, assay, seed=0):
    """(reps, units) arrays: counts (bool), d1, d2, d12 (groups 1 and 2 pooled) on the label scale; carriers split by
    person"""
    P = pd.read_parquet(C.DATA / "people.parquet", columns=["unit", "person", "kA", "nA", "kB", "nB", "rA", "rB", "n_rna"])
    P = P[P.unit.isin(u.unit)].reset_index(drop=True)
    uc = pd.Categorical(P.unit, categories=u.unit.to_numpy()).codes
    nU = len(u)
    pc, pn = pd.factorize(P.person)
    rng = np.random.default_rng(seed)
    lab = lambda f: np.log1p(100 * f)  # noqa: E731
    cnt, d1, d2, d12 = [], [], [], []
    for _ in range(REPS):
        g = rng.permutation(np.arange(len(pn)) % 3)[pc]
        f = {}
        for k in range(4):
            m = (g == k) if k < 3 else (g > 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                if assay == "fire":
                    f[k] = (np.bincount(uc[m], P.kA.to_numpy(float)[m], nU) / np.bincount(uc[m], P.nA.to_numpy(float)[m], nU),
                            np.bincount(uc[m], P.kB.to_numpy(float)[m], nU) / np.bincount(uc[m], P.nB.to_numpy(float)[m], nU))
                else:
                    mr = m & (P.n_rna.to_numpy(float) > 0)
                    n = np.bincount(uc[mr], minlength=nU).astype(float)
                    f[k] = tuple(np.log1p(np.bincount(uc[mr], P[c].to_numpy(float)[mr], nU) / n) for c in ("rA", "rB"))
        if assay == "fire":
            cnt.append(np.maximum(f[0][0], f[0][1]) >= C.TAU_FIRE)
            d1.append(lab(f[1][0]) - lab(f[1][1]))
            d2.append(lab(f[2][0]) - lab(f[2][1]))
            d12.append(lab(f[3][0]) - lab(f[3][1]))
        else:
            cnt.append(np.ones(nU, bool))
            d1.append(f[1][0] - f[1][1])
            d2.append(f[2][0] - f[2][1])
            d12.append(f[3][0] - f[3][1])
    return np.array(cnt), np.array(d1), np.array(d2), np.array(d12)


def main():
    u = units()
    u = u.merge(pd.read_parquet(C.DATA / "unit_predictions.parquet"), on="unit", how="left")
    cls = pd.cut(u.identity.to_numpy(float), EDGES, labels=NAMES, right=False).astype(str)
    boot = I.Boot(u.family.astype(str).to_numpy(), seed=I.seed_of("identity_scaling"))
    rows = []
    for assay in ("fire", "rna"):
        cnt, d1, d2, d12 = groups(u, assay)
        ok = cnt & np.isfinite(d1) & np.isfinite(d2) & np.isfinite(d12)
        w = ok.mean(0)                                            # share of repetitions in which the unit counts
        with np.errstate(invalid="ignore"):
            avg = lambda x: np.where(ok, x, 0).sum(0) / np.maximum(ok.sum(0), 1)  # noqa: E731
            a, b, ab = avg(d1), avg(d2), avg(d1 * d2)
            dd, dd2 = avg(d12), avg(d12 * d12)
        for nm in NAMES + ["all"]:
            m = (w > 0) & ((cls == nm) if nm != "all" else True)
            ww = np.where(m, w, 0.0)
            M = lambda x: boot.mean(np.where(m, x, np.nan), ww)  # noqa: E731
            real = M(ab) - M(a) * M(b)
            row = dict(assay=assay, identity=nm, units=int(m.sum()), families=boot.n_fam(np.where(m, 1.0, np.nan), ww),
                       mean_identity=float(np.average(u.identity.to_numpy(float)[m], weights=ww[m])))
            row["real_sd"], row["real_sd_lo"], row["real_sd_hi"] = I.ci(np.sqrt(np.clip(real, 0, None)))
            for run in RUNS:
                p = u[f"{run}|pd_{assay}"].to_numpy(float)
                mp = m & np.isfinite(p)
                wp = np.where(mp, w, 0.0)
                Mp = lambda x: boot.mean(np.where(mp, x, np.nan), wp)  # noqa: E731
                with np.errstate(invalid="ignore"):
                    pa, pb = avg(p[None] * d1), avg(p[None] * d2)
                mpp, ma, mb = Mp(p), Mp(a), Mp(b)
                cov = (Mp(pa) - mpp * ma + Mp(pb) - mpp * mb) / 2
                vp = Mp(p * p) - mpp ** 2
                rl = Mp(ab) - ma * mb
                with np.errstate(invalid="ignore", divide="ignore"):
                    e = cov * cov / (vp * rl)
                row[f"{run}|explained"], row[f"{run}|explained_lo"], row[f"{run}|explained_hi"] = I.ci(e)
                with np.errstate(invalid="ignore"):
                    pdd, md = avg(p[None] * d12), Mp(dd)
                    rr = (Mp(pdd) - mpp * md) / np.sqrt(vp * (Mp(dd2) - md ** 2))
                row[f"{run}|r"], row[f"{run}|r_lo"], row[f"{run}|r_hi"] = I.ci(rr)
            rows.append(row)
            I.log({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "|" not in k or "ag-glm-nb|explained" == k})
    R = pd.DataFrame(rows)
    R.to_csv(C.RES / "identity_scaling.tsv", sep="\t", index=False, float_format="%.5f")
    I.log("\n" + R[["assay", "identity", "units", "families", "real_sd", "real_sd_lo", "real_sd_hi"] + [f"{r}|explained" for r in RUNS] + ["ag-glm-nb|r", "ag-glm-nb|r_lo", "ag-glm-nb|r_hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
