#!/usr/bin/env python3
"""Step 5: fit the Fiber-seq probe of one model.

  python 05_fit_probe.py --model enformer
  python 05_fit_probe.py --model borzoi

Neither model has a Fiber-seq output, so the measured signal is predicted from the model's own
DNase and ATAC output tracks by a linear probe: ridge regression of log1p(measured % accessible)
on the standardised log1p(tracks). It is fitted only on the 200 probe windows (ordinary DNA),
never on a PHR or a control, using the bins that have a measurement. The penalty is the one with
the highest pooled held-out Pearson r in 5-fold cross-validation, with all bins of a window in the
same fold.

Env: phr_enformer for Enformer, phr_borzoi for Borzoi (as in the original run). Runtime: ~30 s (uses every CPU core).
Reads:  P.FIRST/regions/regions_all.tsv, P.FIRST/<model>/pred/, P.FIRST/truth/.
Writes: P.FIRST/<model>/probe/fiberseq.npz (coef, intercept, mean, scale, alpha) and
        probe_cv.tsv (held-out r of every penalty).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402,F401

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

import ft_common as K  # noqa: E402
import ft_config as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=list(C.MODELS))
model = ap.parse_args().model

cols = K.feature_cols(model)
regions = pd.read_csv(C.REGIONS_ALL, sep="\t")
probe_ids = regions.loc[regions.role == "probe", "region_id"].tolist()

# every measured bin of the probe windows; g = the window a bin belongs to
X, y, g = [], [], []
for gi, rid in enumerate(probe_ids):
    pred, truth = K.load(model, rid)
    ok = ~np.isnan(truth)
    X.append(np.log1p(np.clip(pred[ok][:, cols], 0, None)))
    y.append(np.log1p(truth[ok]))
    g.append(np.full(ok.sum(), gi))
X, y, g = np.vstack(X), np.concatenate(y), np.concatenate(g)


def window_r(y, p, g):
    return np.array([np.corrcoef(y[g == i], p[g == i])[0, 1] for i in np.unique(g)
                     if y[g == i].std() > 0 and p[g == i].std() > 0])


mu, sd = X.mean(0), X.std(0)
sd[sd == 0] = 1
Z = (X - mu) / sd
cv_rows, best = [], None
for alpha in C.RIDGE_ALPHAS:
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(C.RIDGE_FOLDS).split(Z, y, g):
        pred[te] = Ridge(alpha=alpha).fit(Z[tr], y[tr]).predict(Z[te])
    r_pooled = np.corrcoef(y, pred)[0, 1]
    r_win = np.nanmedian(window_r(y, pred, g))
    cv_rows.append(dict(alpha=alpha, cv_pearson_pooled=r_pooled, cv_pearson_median_window=r_win))
    if best is None or r_pooled > best[1]:
        best = (alpha, r_pooled, r_win)
m = Ridge(alpha=best[0]).fit(Z, y)

C.probe_dir(model).mkdir(parents=True, exist_ok=True)
np.savez(C.probe_dir(model) / "fiberseq.npz", coef=m.coef_, intercept=m.intercept_, mean=mu, scale=sd,
         alpha=best[0])
pd.DataFrame(cv_rows).round(4).to_csv(C.probe_dir(model) / "probe_cv.tsv", sep="\t", index=False)
print(f"{model}: {X.shape[1]} tracks, {len(y)} bins, alpha={best[0]}, CV r={best[1]:.3f} "
      f"(median per-window r={best[2]:.3f})")
