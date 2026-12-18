"""Step 24 (env mp_torch, CPU, ~2 min): does AlphaGenome predict the copy difference better with its full 1 Mb input
than with less sequence around the copy? Scores the embeddings of step 23 against the 1 Mb ones of step 21.

Inputs: the 1,100 loci of the copy-versus-context experiment (held-out test rows), two natural inputs each.
Contexts: 1 Mb (step 21), and inputs of 16,384 / 131,072 / 524,288 bp (step 23).
Readout of the target bin's embedding (as in step 22): the benchmark's depth-aware readout `ag-glm-nb`, accessibility
and expression (the weights of the locus's test fold; fitted on 1 Mb embeddings, so a shorter input is also a shift
away from what the readout was fitted on).
Scores per context, readout and group of loci (families resampled 1,000 times; the same resamples for every context):
    r              r of the predicted difference f(A) - f(B) with the measured difference
    diff           r minus the r of the 1 Mb input (paired), its 95% interval and the share of resamples <= 0
    r_pred_1mb     r of the predicted difference with the 1 Mb prediction of the same loci
    size_ratio     root mean square of the predicted difference over that of 1 Mb
    r_level        r of the predicted with the measured LEVEL (both copies of every locus)
Groups: SD, PHR, SD + PHR ("paralog"), allelic (a person's two haplotypes), normal (two unrelated single-copy
regions). Loci were drawn in strata; the stratum "predicted" was drawn among the largest predicted differences of the
1 Mb model, which favours 1 Mb, so every score is also given without it ("not selected on the prediction": the
reading to use). The RNA label is used only where the benchmark scores it (as in step 22).
Outputs: results/tables/why/context_scores.tsv, context_loci.tsv (per locus: predictions of every context)
Usage: python 24_context_score.py
"""
import numpy as np
import pandas as pd
import torch

import why_config as C
import ilib as I

CTX, SW = C.DATA / "context", C.DATA / "swap"
LENGTHS = [16_384, 131_072, 524_288]
FULL = 1_048_576
READOUTS = ["fire", "rna"]


def main():
    Lc = pd.read_parquet(SW / "loci.parquet")
    J = pd.read_parquet(CTX / "jobs.parquet")
    assert (J.cond.to_numpy().reshape(-1) != "").all()
    Uu = I.units().set_index("unit")
    lp_ig = pd.read_parquet(C.LOCUS_PAIRS, columns=["ig"]).ig.to_numpy()
    pooled_rna = Lc.unit.map(Uu.tier_rna).eq("pooled").to_numpy()
    ig = np.where(Lc.irow.to_numpy() >= 0, lp_ig[np.clip(Lc.irow.to_numpy(), 0, None)] != "", False)
    Lc["y_rna_ok"] = Lc.rna_ok.to_numpy(bool) & ~ig & (pooled_rna | (Lc.cls == "allelic").to_numpy())   # as in step 22
    Lc = Lc.set_index("locus")

    emb = {("1 Mb", "full", FULL): np.asarray(np.load(SW / "emb.f16.npy", mmap_mode="r")[J.swap_job.to_numpy(), 4], np.float32)}
    for L in LENGTHS:
        f, df = CTX / f"short_{L}.f16.npy", CTX / f"done_short_{L}.npy"
        if f.exists() and df.exists() and np.load(df).all():
            emb[(f"short {round(L / 1000)} kb", "short", L)] = np.asarray(np.load(f, mmap_mode="r")[:, 4], np.float32)
    I.log("contexts: " + ", ".join(k[0] for k in emb))

    pz = np.load(C.FEAT_AG / "agpca.npz")
    Wt = {k: torch.load(C.RUNS / C.FINAL / f"f{k}_model.pt", weights_only=False) for k in range(5)}
    fold = J.locus.map(Lc.fold).to_numpy()
    isA = (J.cond == "AA").to_numpy()
    jl = J.locus.to_numpy()

    P = {}                                                             # (context, readout) -> prediction per job
    for key, e in emb.items():
        x = (e - pz["mu"]) / pz["sd"]
        pf, pr = np.full(len(J), np.nan), np.full(len(J), np.nan)
        for k in range(5):
            mk = fold == k
            pf[mk] = np.log1p(100 / (1 + np.exp(-(x[mk] @ Wt[k]["W_fire"].numpy().astype(np.float32) + Wt[k]["c_fire"]))))
            pr[mk] = np.log1p(np.exp(np.clip(x[mk] @ Wt[k]["W_rna"].numpy().astype(np.float32) + Wt[k]["c_rna"], -12, 12)))
        P[(key, "fire")], P[(key, "rna")] = pf, pr

    loci = Lc.index.to_numpy()
    ia = pd.Series(np.flatnonzero(isA), index=jl[isA]).reindex(loci).to_numpy()
    ib = pd.Series(np.flatnonzero(~isA), index=jl[~isA]).reindex(loci).to_numpy()
    per = Lc[["cls", "stratum", "family", "fold", "identity", "dT", "dT_rna", "y_rna_ok", "A", "B", "A_rna", "B_rna"]].copy()
    for (key, r), p in P.items():
        tag = key[0].replace(" ", "_")
        per[f"A_{r}_{tag}"], per[f"B_{r}_{tag}"] = p[ia], p[ib]
    per.reset_index().to_csv(C.RES / "context_loci.tsv", sep="\t", index=False, float_format="%.5g")

    cls = Lc.cls.to_numpy()
    groups = {"SD": cls == "SD", "PHR": cls == "PHR", "paralog (SD + PHR)": np.isin(cls, ["SD", "PHR"]), "allelic": cls == "allelic",
              "normal": cls == "normal"}
    strata = {"all loci": np.ones(len(Lc), bool), "not selected on the prediction": (Lc.stratum != "predicted").to_numpy()}
    yd = {True: Lc.dT.to_numpy(float), False: np.where(Lc.y_rna_ok, Lc.dT_rna, np.nan).astype(float)}
    yl = {True: (Lc.A.to_numpy(float), Lc.B.to_numpy(float)),
          False: (np.where(Lc.y_rna_ok, Lc.A_rna, np.nan).astype(float), np.where(Lc.y_rna_ok, Lc.B_rna, np.nan).astype(float))}
    full_key = ("1 Mb", "full", FULL)
    rows = []
    for r in READOUTS:
        fl = r == "fire"
        y = yd[fl]
        for gname, gm_ in groups.items():
            for sname, sm in strata.items():
                m = gm_ & sm & np.isfinite(y)
                if gname == "normal" and sname != "all loci" or m.sum() < 25:
                    continue
                boot = I.Boot(Lc.family.to_numpy()[m], seed=I.seed_of("context", r, gname, sname))
                w = np.ones(int(m.sum()))
                d0 = (P[(full_key, r)][ia] - P[(full_key, r)][ib])[m]
                r0 = boot.corr(d0, y[m], w)
                fam2 = np.r_[Lc.family.to_numpy()[m], Lc.family.to_numpy()[m]]
                boot2 = I.Boot(fam2, seed=I.seed_of("context-level", r, gname, sname))
                for key in emb:
                    p = P[(key, r)]
                    d = (p[ia] - p[ib])[m]
                    rr = boot.corr(d, y[m], w)
                    dif = rr - r0
                    b = dif[1:][np.isfinite(dif[1:])]
                    row = dict(context=key[0], mode=key[1], length_bp=key[2], readout=r, group=gname, loci_set=sname, loci=int(m.sum()),
                               families=boot.G, **dict(zip(["r", "r_lo", "r_hi"], I.ci(rr))), r_1mb=float(r0[0]),
                               **dict(zip(["diff", "diff_lo", "diff_hi"], I.ci(dif))),
                               share_resamples_le_0=float((b <= 0).mean()) if len(b) else np.nan,
                               r_pred_1mb=float(np.corrcoef(d, d0)[0, 1]), size_ratio=float(np.sqrt(np.mean(d * d) / np.mean(d0 * d0))),
                               **dict(zip(["r_level", "r_level_lo", "r_level_hi"],
                                          I.ci(boot2.corr(np.r_[p[ia][m], p[ib][m]], np.r_[yl[fl][0][m], yl[fl][1][m]], np.ones(2 * int(m.sum())))))))
                    rows.append(row)
    S = pd.DataFrame(rows)
    S.to_csv(C.RES / "context_scores.tsv", sep="\t", index=False, float_format="%.4f")
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 40)
    show = S[(S.loci_set == "not selected on the prediction") | (S.group == "normal")]
    for r in READOUTS:
        print(f"\n{r}\n", show[show.readout == r][["group", "context", "loci", "families", "r", "r_lo", "r_hi", "diff", "diff_lo", "diff_hi",
                                                    "share_resamples_le_0", "r_pred_1mb", "size_ratio", "r_level"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
