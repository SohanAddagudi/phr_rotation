#!/usr/bin/env python3
"""Step 6: score every region of one model.

  python 06_score_regions.py --model enformer
  python 06_score_regions.py --model borzoi

For each of the 463 scored regions: the probe's prediction per 128 bp bin, and the Pearson r
between it and the measured Fiber-seq signal (both on the log1p scale) over the region's measured
bins. A region gets no score (NaN) with fewer than 20 measured bins or no variation.

Env: phr_enformer for Enformer, phr_borzoi for Borzoi (as in the original run). Runtime: ~20 s.
Reads:  P.FIRST/regions/regions_all.tsv, P.FIRST/<model>/pred/, P.FIRST/<model>/probe/fiberseq.npz,
        P.FIRST/truth/, chromosome sizes.
Writes: results/tables/first_test/region_scores_<model>.tsv (one row per region; values written
        with 5 significant digits, and step 7 reads this file).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402,F401

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import ft_common as K  # noqa: E402
import ft_config as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=list(C.MODELS))
model = ap.parse_args().model

cols = K.feature_cols(model)
regions = K.region_table()
ev = regions[regions.role == "eval"].reset_index(drop=True)
probe = dict(np.load(C.probe_dir(model) / "fiberseq.npz"))

rows = []
for r in ev.itertuples():
    pred, truth = K.load(model, r.region_id)
    t = np.log1p(truth)
    X = np.log1p(np.clip(pred[:, cols], 0, None))
    p = ((X - probe["mean"]) / probe["scale"]) @ probe["coef"] + probe["intercept"]
    keep = ~np.isnan(t)                       # bins with a measurement
    ok = keep & ~np.isnan(p)
    tk, pk = t[ok], p[ok]
    scored = len(tk) >= C.MIN_BINS and tk.std() != 0 and pk.std() != 0
    rows.append(dict(region_id=r.region_id, n_bins_region=len(t), frac_bins_used=keep.mean(),
                     frac_truth_zero=float((truth[keep] == 0).mean()) if keep.any() else np.nan,
                     n=len(tk), pearson=stats.pearsonr(tk, pk)[0] if scored else np.nan))

scores = pd.DataFrame(rows).merge(ev[["region_id", "class", "cluster"]], on="region_id")
C.OUT.mkdir(parents=True, exist_ok=True)
scores.to_csv(C.OUT / f"region_scores_{model}.tsv", sep="\t", index=False, float_format="%.5g")
print(scores.groupby("class").pearson.median().round(3).to_string())
