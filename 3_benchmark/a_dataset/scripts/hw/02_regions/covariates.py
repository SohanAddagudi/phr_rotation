"""Window covariates from the 100 bp tracks of step 2 (prefix sums: two lookups per window)."""
import numpy as np
import pandas as pd

import config as C

TRACKS = {"base": ["gc_bp", "acgt_bp", "repeat", "sat", "gene", "tss"],
          "sd": ["sd95", "sd_any", "sd_maxid", "sd_count"],
          "map": ["map_k100", "map_k36"]}


def load_cov(hid):
    """(raw tracks {contig: {track: array}}, prefix sums {contig: {track: cumsum}})."""
    raw = {}
    for group in TRACKS:
        f = C.COV / hid / f"{group}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        for key in z.files:
            c, k = key.split("|")
            raw.setdefault(c, {})[k] = z[key]
    cs = {c: {k: np.concatenate([[0.0], np.cumsum(v, dtype=np.float64)]) for k, v in d.items()}
          for c, d in raw.items()}
    return raw, cs


def window_covariates(cs, size, starts, L):
    """Covariates of windows [start, start + L) on one contig (bin-rounded to 100 bp)."""
    B = C.COV_BIN
    starts = np.asarray(starts, dtype=np.int64)
    b0 = starts // B
    b1 = np.maximum(b0 + 1, -(-(starts + L) // B))
    nb = b1 - b0

    def tot(k):
        return cs[k][b1] - cs[k][b0] if k in cs else np.full(len(starts), np.nan)

    dist_tel = np.minimum(starts, size - (starts + L))
    return pd.DataFrame({
        "gc": tot("gc_bp") / np.maximum(tot("acgt_bp"), 1),
        "n_frac": 1 - tot("acgt_bp") / (nb * B),
        "repeat": tot("repeat") / (nb * B),
        "sat": tot("sat") / (nb * B),
        "gene_frac": tot("gene") / (nb * B),
        "tss_per_100kb": tot("tss") / L * 1e5,
        "sd95": tot("sd95") / (nb * B),
        "sd_any": tot("sd_any") / (nb * B),
        "sd_maxid_mean": tot("sd_maxid") / nb,
        "sd_count_mean": tot("sd_count") / nb,
        "map_k100": tot("map_k100") / (nb * B),
        "map_k36": tot("map_k36") / (nb * B),
        "log10_dist_tel": np.log10(np.maximum(dist_tel, 1)),
    })
