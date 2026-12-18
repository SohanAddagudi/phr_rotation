"""Score the training-target variants of the Enformer readout on the one-person labels (env dx2 or mp_torch, CPU,
~15 min): the talk's panel "different loss terms / inputs did not help".

Four readouts of the frozen Enformer embedding, trained on iter4_v6_lcl (one person's labels), five outer folds,
five seeds averaged (stored test predictions in <data>/runs/iter4_v6_lcl/<run>/parts/):
    i4_enf            each copy's level (family-weighted squared error per copy)
    i4_enf_combo      level + a term rewarding correlation of the predicted copy difference with the real one
    i4_enf_rloss      difference only: loss = 1 - r of predicted vs measured copy difference, no level loss
    i4_enfdiff_rloss  the same loss, input = the difference of the two embeddings: f(zA - zB) - f(zB - zA)
Score: weighted Pearson r of predicted vs measured copy difference on the test rows of all folds (family weights),
beside the replicate r of the measurement (fibre / read halves, Fisher-z mean over 20 splits), with family-bootstrap
95% intervals and paired differences against the level readout.
Categories: paralog (SD + PHR + PHR_SD), SD, paralog_PHR, allelic, normal_pairs (matched normal pairs).
Outputs: results/tables/models/iter4_v6_lcl/loss_variants_scores.tsv, loss_variants_sig.tsv
Usage: python score.py
"""
import os
import sys
from pathlib import Path

os.environ["PHR_SUBSET"] = "iter4_v6_lcl"
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import paths as P  # noqa: E402
from lib import stats  # noqa: E402
from lib import subset as dev  # noqa: E402

du = dev.du
OUT = P.RES / "models" / "iter4_v6_lcl"
TARGETS = ("fire", "rna")
MODELS = {"each copy's level": "i4_enf", "level + difference term": "i4_enf_combo", "difference only": "i4_enf_rloss",
          "input: difference of the two embeddings": "i4_enfdiff_rloss"}
BASE = "each copy's level"
N_BOOT, N_BOOT_REP = 1000, 200            # replicate r: 20 splits each, so fewer resamples (its interval only)
PARALOG = ["SD", "PHR", "PHR_SD"]


def load(model, kind="preds"):
    """Test predictions of a model (level head) from its run's parts."""
    d = P.RUNS4 / MODELS[model] / "parts"
    X = pd.concat([pd.read_parquet(p) for p in sorted(d.glob(f"f*_{kind}.parquet"))], ignore_index=True)
    assert X.test_fold.nunique() == 5, f"{model}: {X.test_fold.nunique()} test folds"
    return X[(X["head"] == "level") & (X.replicate.astype(str) == "0")]


def boot(units, w, seed):
    """(n, N_BOOT + 1) weights: column 0 the point estimate, the rest unit-bootstrap multiplicities x w."""
    u, inv = np.unique(units, return_inverse=True)
    cnt = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=N_BOOT).T
    return np.hstack([w[:, None], w[:, None] * cnt[inv]]).astype(np.float32)


def wr(x, y, W, chunk=100):
    """Weighted r per weight column: x, y (n,), W (n, B) -> (B,), in column chunks (memory)."""
    out = []
    for a in range(0, W.shape[1], chunk):
        w = W[:, a:a + chunk].astype(np.float64)
        sw = w.sum(0)
        mx, my = (w * x[:, None]).sum(0) / sw, (w * y[:, None]).sum(0) / sw
        dx, dy = x[:, None] - mx, y[:, None] - my
        out.append((w * dx * dy).sum(0) / np.sqrt((w * dx * dx).sum(0) * (w * dy * dy).sum(0)))
    return np.concatenate(out)


def rep_r(H1, H2, W):
    """Fisher-z mean over splits of the weighted r of half-1 vs half-2 differences: H1, H2 (k, n)."""
    z = []
    for s in range(H1.shape[0]):
        ok = np.isfinite(H1[s]) & np.isfinite(H2[s])
        if ok.sum() < 3:
            continue
        z.append(np.arctanh(np.clip(wr(H1[s][ok], H2[s][ok], W[ok]), -0.999999, 0.999999)))
    return np.tanh(np.mean(z, 0)) if z else np.full(W.shape[1], np.nan)


def est(name, v):
    lo, hi = np.nanpercentile(v[1:], [2.5, 97.5])
    return {name: float(v[0]), f"{name}_lo": float(lo), f"{name}_hi": float(hi)}


def rows_for(target, b, nb, NP):
    """Per category: (index into b or NP, y, units, weights, half-difference arrays) of the test rows."""
    sfx = dev.targets()[target]
    HA, HB, HN = dev.target_halves(target)
    y = b["A" + sfx].to_numpy(float) - b["B" + sfx].to_numpy(float)
    ok = np.isfinite(y) & np.asarray(dev.target_ok(b, target)) & (b.fold_a == b.fold_b).to_numpy() \
        & ~b.exclude_test.to_numpy() & b.confident.to_numpy()
    subs = {"paralog": b.kind.isin(PARALOG).to_numpy(), "SD": (b.kind == "SD").to_numpy(),
            "paralog_PHR": b.kind.isin(["PHR", "PHR_SD"]).to_numpy(), "allelic": b.kind.isin(["AL_dup", "AL_unique"]).to_numpy()}
    out = {}
    for c, m in subs.items():
        i = np.flatnonzero(ok & m)
        if len(i) < 100:
            continue
        w = du.weights(b.iloc[i].reset_index(drop=True))
        out[c] = dict(i=i, y=y[i], units=b.family_a.to_numpy()[i], w=np.asarray(w, float),
                      h1=HA[:, 0, i] - HB[:, 0, i], h2=HA[:, 1, i] - HB[:, 1, i], key="i_dev")
    yN = nb["A" + sfx].to_numpy(float)
    okn = np.asarray(dev.target_ok(nb, target))
    i = np.flatnonzero(okn[NP.i1.to_numpy()] & okn[NP.i2.to_numpy()] & np.isfinite(yN[NP.i1.to_numpy()] - yN[NP.i2.to_numpy()]))
    i1, i2, pr = NP.i1.to_numpy()[i], NP.i2.to_numpy()[i], NP.pair.to_numpy()[i]
    out["normal_pairs"] = dict(i=i, y=yN[i1] - yN[i2], units=pr, w=1.0 / pd.Series(pr).groupby(pr).transform("size").to_numpy(float),
                               h1=HN[:, 0, i1] - HN[:, 0, i2], h2=HN[:, 1, i1] - HN[:, 1, i2], key="i_pair")
    return out


def main():
    b, nb, NP = dev.load_bins_all(), dev.load_normal_all(), dev.normal_pairs()
    Pr = {m: (load(m, "preds"), load(m, "preds_normal_pairs")) for m in MODELS}
    S, G = [], []
    for target in TARGETS:
        for c, d in rows_for(target, b, nb, NP).items():
            W = boot(d["units"], d["w"], stats.seed_of("loss_variants", target, c))
            pred = {}
            for m, (Pp, Pn) in Pr.items():
                X = (Pn if d["key"] == "i_pair" else Pp)
                pred[m] = X[X.target == target].set_index(d["key"]).pdT.reindex(d["i"]).to_numpy(float)
            have = np.all([np.isfinite(v) for v in pred.values()], 0) & np.isfinite(d["y"])
            if have.sum() < 100:
                continue
            Wh = W[have]
            rr = rep_r(d["h1"][:, have], d["h2"][:, have], Wh[:, :N_BOOT_REP + 1])
            base = dict(target=target, cat=c, units=len(np.unique(d["units"][have])), bins=int(have.sum()))
            r = {}
            for m, x in pred.items():
                r[m] = wr(x[have], d["y"][have], Wh)
                S.append(dict(model=m, run=MODELS[m], **base, **est("r", r[m]), **est("r_rep", rr)))
            for m in MODELS:
                if m == BASE:
                    continue
                dd = r[m] - r[BASE]
                lo, hi = np.nanpercentile(dd[1:], [2.5, 97.5])
                G.append(dict(model=m, baseline=BASE, **base, r_model=r[m][0], r_base=r[BASE][0], diff=dd[0], lo=lo, hi=hi,
                              p_one_sided=float(np.mean(dd[1:] <= 0))))
            print(f"{target} {c}: " + " | ".join(f"{m} {r[m][0]:.3f}" for m in r) + f" | replicate r {rr[0]:.3f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(S).to_csv(OUT / "loss_variants_scores.tsv", sep="\t", index=False)
    pd.DataFrame(G).to_csv(OUT / "loss_variants_sig.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
