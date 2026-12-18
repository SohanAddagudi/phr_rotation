"""Truth access shared by stages 4-10. Every modality: 128 bp bins, log1p, missing = NaN.

Modalities (long-read, matched; stage 3):
  fire  FIRE % accessible (Fiber-seq), log1p(percent)
  meth  CpG 5mC on the Fiber-seq reads, log1p(percent); bins with < MIN_CPG_CALLS calls are missing
Fiber splits: stage 3 stores, for each of 20 random splits, raw sums per quarter of the fibers
(covered bp, FIRE bp, methylated calls, CpG calls). Halves are quarters {0,1} vs {2,3}.
"""
import numpy as np

import hw_paths as C

MIN_CPG_CALLS = 5
MODALITIES = ["fire", "meth"]
SUM = {"cov": 0, "fire": 1, "mc": 2, "mn": 3}


def _value(sums, mod, min_calls):
    """sums: (..., 4, n_bins) -> log1p-scale truth (..., n_bins) from raw sums."""
    with np.errstate(invalid="ignore", divide="ignore"):
        if mod == "fire":
            cov = sums[..., 0, :]
            return np.log1p(np.where(cov > 0, 100 * sums[..., 1, :] / cov, np.nan))
        if mod == "meth":
            n = sums[..., 3, :]
            return np.log1p(np.where(n >= min_calls, 100 * sums[..., 2, :] / np.maximum(n, 1), np.nan))
    raise KeyError(mod)


class Truth:
    def __init__(self, hap):
        self.hap = hap
        self.z = np.load(C.DATA / "truth" / hap / "fiberseq.npz")

    def get(self, rid, mod):
        if mod == "fire":
            return np.log1p(self.z[f"{rid}|acc"].astype(np.float64))
        if mod == "meth":
            m = self.z[f"{rid}|meth"].astype(np.float64) * 100
            m[self.z[f"{rid}|meth_n"] < MIN_CPG_CALLS] = np.nan
            return np.log1p(m)
        raise KeyError(mod)

    def quarters_sums(self, rid):
        return self.z[f"{rid}|q"].astype(np.float64)              # (splits, 4, 4 sums, n_bins)

    def halves(self, rid, mod):
        """(n_splits, 2, n_bins): halves = quarters {0,1} and {2,3}; CpG floor halved."""
        q = self.quarters_sums(rid)
        h = np.stack([q[:, 0] + q[:, 1], q[:, 2] + q[:, 3]], axis=1)
        return _value(h, mod, MIN_CPG_CALLS / 2)

    def quarters(self, rid, mod):
        """(n_splits, 4, n_bins): each quarter alone (fake-copy null: copies {0,1} and {2,3})."""
        return _value(self.quarters_sums(rid), mod, MIN_CPG_CALLS / 4)

    def depth(self, rid, mod="fire"):
        return self.z[f"{rid}|depth"] if mod == "fire" else self.z[f"{rid}|meth_n"]


class PairTruth:
    """Copy B's truth on copy A's bins at base-pair precision (stage 3 step 4), per pair_uid.

    Arrays follow the pair's bin-map row order (stage 2 binmaps.parquet)."""

    def __init__(self, individual):
        self.z = np.load(C.DATA / "truth" / "pairs" / f"{individual}.npz")

    def get(self, uid, mod):
        return _value(self.z[f"{uid}|full"].astype(np.float64), mod, MIN_CPG_CALLS)

    def halves(self, uid, mod):
        q = self.z[f"{uid}|q"].astype(np.float64)
        return _value(np.stack([q[:, 0] + q[:, 1], q[:, 2] + q[:, 3]], axis=1), mod, MIN_CPG_CALLS / 2)

    def quarters(self, uid, mod):
        return _value(self.z[f"{uid}|q"].astype(np.float64), mod, MIN_CPG_CALLS / 4)


def resample_bins(values, lo, hi, bin_size=128):
    """Mean of a per-bin (piecewise-constant) track over exact base intervals [lo, hi)."""
    v = np.asarray(values, dtype=np.float64)
    cum = np.concatenate([[0.0], np.cumsum(v * bin_size)])

    def at(x):
        j = np.clip(x // bin_size, 0, len(v) - 1)
        return cum[j] + (x - j * bin_size) * v[j]

    lo, hi = np.asarray(lo), np.asarray(hi)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (at(hi) - at(lo)) / np.maximum(hi - lo, 1)
