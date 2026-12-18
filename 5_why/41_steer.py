"""Step 41 (env hw_core, CPU, ~5 min): the short-read blind spot. Does AlphaGenome USE its "this is duplicated DNA"
direction to under-call duplicated DNA?

The frozen embedding tells duplicated from unique DNA almost perfectly (a probe; AUROC below), and AlphaGenome's own
GM12878 heads, at equal long-read openness, predict several times less signal in duplicated DNA (ratio below). A probe
only shows that the information is there, not that it is read. The causal test: edit the embedding and put it
through the unchanged heads. Nothing is retrained.

Steering. Duplicated bins only (SD and PHR bins of step 40's random sample) are moved by one vector: the mean
embedding of CLOSED unique bins minus the mean of closed duplicated bins (measured accessibility in the person < 3%,
so the vector holds no real difference in openness). It is fitted on four chromosome folds and applied to the fifth,
so no bin is moved by a vector that saw it. Unique bins are never moved. Control: a random vector of the same length.

Scores, on the held-out bins, for the heads DNase-seq and ATAC-seq (GM12878) and the benchmark's long-read readout:
  ratio   the head's predicted signal in SD (also by identity) and PHR bins relative to unique bins that are equally
          open in the long-read data (open bins, each group weighted to the unique accessibility distribution;
          1 = no deficit). Intervals: 500 resamples of 1 Mb clusters.
  probe   AUROC of a fresh logistic probe for duplicated vs unique on the (edited) embeddings, held-out folds
Outputs: results/tables/why/steer_scores.tsv
Usage: python 41_steer.py
"""
import numpy as np
import pandas as pd

import why_config as C
import ilib as I

LAT = C.DATA / "latent"
HEADS = ["DNase-seq", "ATAC-seq"]
FIRE_EDGES = [0, .01, .03, .06, .1, .2, .4, 1.01]
ID_EDGES, ID_NAMES = [0, .96, .98, .99, 1.01], ["SD < 96%", "SD 96-98%", "SD 98-99%", "SD >= 99%"]
CLOSED, OPEN_MIN = 0.03, 0.03
N_BOOT = 500


def softplus(x):
    return np.logaddexp(0, x)


def folds_of(chrom):
    vc = pd.Series(chrom).value_counts()
    return pd.Series(chrom).map({c: i % 5 for i, c in enumerate(vc.index)}).to_numpy()


def heads_setup():
    """run(E): head outputs (log scale, mean over each head's GM12878 tracks) and the benchmark's accessibility
    readout (mean of the five folds' weights), of raw embeddings E."""
    hz = np.load(C.FEAT_AG / "ag_heads128.npz")
    T = pd.read_csv(C.FEAT_AG / "ag_heads128_tracks.tsv", sep="\t")
    named = ~T.name.astype(str).str.lower().str.contains("padding")
    gm = (T.biosample_name == "GM12878") & named
    lab = np.where(T["head"] == "chip_tf", T.transcription_factor.astype(str),
                   np.where(T["head"] == "chip_histone", T.histone_mark.astype(str), T["Assay title"].astype(str)))
    sel = [np.flatnonzero(gm.to_numpy() & (lab == h)) for h in HEADS]
    allsel = np.unique(np.concatenate(sel))
    pos = {t: i for i, t in enumerate(allsel)}
    Wh, bh, sh = hz["W"][:, allsel].astype(np.float32), hz["b"][allsel], softplus(hz["scale"][allsel])
    Wf, cf = I.readout_weights()["fire"]
    Wf = Wf.astype(np.float32)
    pz = np.load(C.FEAT_AG / "agpca.npz")

    def run(E):
        o = np.log1p(softplus(E @ Wh + bh) * sh)
        H = np.stack([o[:, [pos[t] for t in ix]].mean(1) for ix in sel], 1)
        Zs = (E - pz["mu"]) / pz["sd"]
        fm = np.mean([I.link(Zs @ Wf[k] + cf[k], "fire") for k in range(5)], axis=0)
        return np.c_[H, fm]
    return run


def sample():
    """Step 40's random sample: table, raw embeddings, duplicated flag, chromosome fold, closed flag."""
    S = pd.read_parquet(LAT / "region_copies.parquet")
    S["chrom"] = S.chrom.astype(str)
    keep = (S["sample"] == "random").to_numpy()
    S = S[keep].reset_index(drop=True)
    pz = np.load(C.FEAT_AG / "agpca.npz")
    E = np.asarray(np.load(LAT / "region_emb.f16.npy")[keep], np.float32) * pz["sd"] + pz["mu"]     # raw embedding
    return S, E


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    S, E = sample()
    pz = np.load(C.FEAT_AG / "agpca.npz")
    cls = S.cls.to_numpy()
    dup = (cls != "unique").astype(float)
    fold = folds_of(S.chrom.to_numpy())
    f_ind, f_pool = S.f_ind.to_numpy(float), S.f_pool.to_numpy(float)
    closed = np.isfinite(f_ind) & (f_ind < CLOSED)
    I.log(f"bins {len(S):,}: {pd.Series(cls).value_counts().to_dict()}; closed {closed.mean():.3f}")
    run = heads_setup()
    rng = np.random.default_rng(C.SEED + 45)
    Xs, Xsr = E.copy(), E.copy()
    length = []
    for k in range(5):
        tr, te = (fold != k) & closed, (fold == k) & (dup == 1)
        delta = E[tr & (dup == 0)].mean(0) - E[tr & (dup == 1)].mean(0)
        Xs[te] = E[te] + delta
        u = rng.standard_normal(E.shape[1])
        Xsr[te] = E[te] + u / np.linalg.norm(u) * np.linalg.norm(delta)
        length.append(float(np.linalg.norm(delta)))
    edits = {"none": E, "steer duplicated to unique": Xs, "steer by a random vector (control)": Xsr}
    I.log("length of the steering vector per fold " + ", ".join(f"{v:.3f}" for v in length)
          + f"; typical embedding norm {np.median(np.linalg.norm(E, axis=1)):.3f}")

    names = HEADS + ["benchmark readout (accessibility)"]
    pooled = np.isfinite(f_pool)
    cl = (S.chrom + ":" + (S.pos // 1_000_000).astype(str)).to_numpy()
    code, Gn = pd.factorize(cl)
    G = len(Gn)
    Kb = np.vstack([np.ones(G), rng.multinomial(G, np.full(G, 1 / G), size=N_BOOT)]).astype(np.float64)
    idm = S.ident_max.to_numpy(float)
    groups = {"PHR": cls == "PHR", "SD": cls == "SD",
              **{n: (cls == "SD") & (np.digitize(idm, ID_EDGES) == i + 1) for i, n in enumerate(ID_NAMES)}}
    fb = np.digitize(f_pool, FIRE_EDGES)
    opn = pooled & (f_pool >= OPEN_MIN)

    def cmean(M, w):
        sx, sw = np.zeros((G, M.shape[1])), np.zeros(G)
        np.add.at(sx, code, M * w[:, None])
        np.add.at(sw, code, w)
        return (Kb @ sx) / (Kb @ sw)[:, None]

    rows = []
    ref = np.bincount(fb[opn & (cls == "unique")], minlength=len(FIRE_EDGES) + 1).astype(float)
    for ename, X in edits.items():
        H = run(X)
        mu_u = cmean(np.expm1(H), (opn & (cls == "unique")).astype(float))
        for g, gm in groups.items():
            m = opn & gm
            cnt = np.bincount(fb[m], minlength=len(FIRE_EDGES) + 1).astype(float)
            w = np.where(m, ref[fb] / np.maximum(cnt[fb], 1), 0.0)
            mg = cmean(np.expm1(H), w)
            for j, nm in enumerate(names):
                rat = mg[:, j] / mu_u[:, j]
                rows.append(dict(edit=ename, head=nm, score="ratio to unique at equal FIRE", group=g, bins=int(m.sum()),
                                 value=rat[0], lo=np.percentile(rat[1:], 2.5), hi=np.percentile(rat[1:], 97.5)))
        # a fresh probe on the (edited) embedding: its 512 principal components, held-out chromosome folds
        Pc = (X - pz["mu"]) / pz["sd"] @ pz["W"]
        sc = np.full(len(S), np.nan)
        for k in range(5):
            tr, te = fold != k, fold == k
            mu_, sd_ = Pc[tr].mean(0), Pc[tr].std(0) + 1e-6
            sc[te] = LogisticRegression(C=0.1, max_iter=300).fit((Pc[tr] - mu_) / sd_, dup[tr]).decision_function((Pc[te] - mu_) / sd_)
        rows.append(dict(edit=ename, head="probe", score="AUROC duplicated vs unique (fresh probe, held-out)", group="all",
                         bins=len(S), value=float(roc_auc_score(dup, sc))))
        I.log(f"{ename}: done")
    R = pd.DataFrame(rows)
    R.to_csv(C.RES / "steer_scores.tsv", sep="\t", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    show = R[(R.score == "ratio to unique at equal FIRE") & R.group.isin(["SD", "PHR", "SD >= 99%"])].pivot_table(
        index=["head", "group"], columns="edit", values="value")
    I.log("\nratio to unique at equal FIRE:\n" + show.round(2).to_string())
    I.log("\n" + R[R["head"] == "probe"][["edit", "value"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
