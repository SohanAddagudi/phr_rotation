#!/usr/bin/env python3
"""Step 7: the slide's numbers - median per-region Pearson r of each class, for both models.

Per model and class (ordinary DNA, other subtelomeric DNA, segmental duplications, PHRs): the
number of regions, the number scored, the median Pearson r, and a 95% bootstrap interval of the
median (2,000 resamples, seed 0). Subtelomere controls are resampled by chromosome arm, because
controls of one arm may overlap each other; every other region is resampled on its own.

Env: phr_bench. Runtime: seconds.
Reads:  results/tables/first_test/region_scores_<model>.tsv (step 6).
Writes: results/tables/first_test/class_summary.tsv (model, class, n_regions, n_scored, median,
        ci_lo, ci_hi). The slide shows `median`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ft_config as C  # noqa: E402


def cluster_boot(values, clusters, fn=np.median, n=C.N_BOOT, seed=C.SEED):
    """fn(values) and its 95% bootstrap interval, resampling whole clusters."""
    values, clusters = np.asarray(values, float), np.asarray(clusters)
    ok = ~np.isnan(values)
    values, clusters = values[ok], clusters[ok]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    ids = np.unique(clusters)
    groups = [values[clusters == c] for c in ids]
    rng = np.random.default_rng(seed)
    boots = [fn(np.concatenate([groups[j] for j in rng.integers(0, len(ids), len(ids))]))
             for _ in range(n)]
    return fn(values), *np.percentile(boots, [2.5, 97.5])


rows = []
for model in C.MODELS:
    sc = pd.read_csv(C.OUT / f"region_scores_{model}.tsv", sep="\t")
    for cls in C.CLASSES:
        g = sc[sc["class"] == cls]
        med, lo, hi = cluster_boot(g.pearson, g.cluster)
        rows.append({"model": model, "class": cls, "n_regions": len(g),
                     "n_scored": int(g.pearson.notna().sum()), "median": med, "ci_lo": lo, "ci_hi": hi})
out = pd.DataFrame(rows).round(5)
out.to_csv(C.OUT / "class_summary.tsv", sep="\t", index=False)
print(out.to_string(index=False))
