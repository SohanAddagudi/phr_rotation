"""Shared helpers of 5_why (env mp_torch or hw_core; numpy / pandas only)."""
import time
import zlib

import numpy as np
import pandas as pd

import why_config as C

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def seed_of(*keys):
    return zlib.crc32("|".join(map(str, keys)).encode())


def frac(label):
    """FIRE label log1p(100 f) -> fraction of fibres f."""
    return np.expm1(np.asarray(label, np.float64)) / 100


def lab(f):
    return np.log1p(100 * np.asarray(f, np.float64))


def bh(p):
    """Benjamini-Hochberg q-values (NaN kept)."""
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    v = p[ok]
    o = np.argsort(v)
    r = v[o] * len(v) / np.arange(1, len(v) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty(len(v))
    out[o] = np.clip(r, 0, 1)
    q[ok] = out
    return q


class Boot:
    """Family bootstrap of weighted means: every resample draws the families with replacement (multinomial counts).
    mean(x, w): (1 + B,) weighted mean of x over the rows with finite x and w > 0; row 0 is the point estimate.
    Statistics that are functions of several means (differences, ratios, correlations) are formed per resample."""

    def __init__(self, fam, n_boot=C.N_BOOT, seed=C.SEED):
        self.code, names = pd.factorize(np.asarray(fam))
        self.G = len(names)
        rng = np.random.default_rng(seed)
        self.K = np.vstack([np.ones(self.G), rng.multinomial(self.G, np.full(self.G, 1 / self.G), size=n_boot)]).astype(float)

    def fw(self, mask):
        """The benchmark's weights inside a subset: every family present counts equally, its units equally."""
        mask = np.asarray(mask, bool)
        n = np.bincount(self.code[mask], minlength=self.G)
        return np.where(mask, 1.0 / np.maximum(n[self.code], 1), 0.0)

    def sums(self, x, w):
        x, w = np.asarray(x, float), np.asarray(w, float)
        ok = np.isfinite(x) & (w > 0)
        sx = np.bincount(self.code[ok], (w * x)[ok], self.G)
        sw = np.bincount(self.code[ok], w[ok], self.G)
        return self.K @ sx, self.K @ sw

    def mean(self, x, w):
        sx, sw = self.sums(x, w)
        with np.errstate(invalid="ignore", divide="ignore"):
            return sx / sw

    def corr(self, x, y, w):
        """Weighted Pearson r of x and y per resample."""
        x, y, w = np.asarray(x, float), np.asarray(y, float), np.asarray(w, float)
        ok = np.isfinite(x) & np.isfinite(y) & (w > 0)
        w = np.where(ok, w, 0.0)
        x, y = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
        m = lambda v: self.mean(np.where(ok, v, np.nan), w)  # noqa: E731
        mx, my = m(x), m(y)
        cov, vx, vy = m(x * y) - mx * my, m(x * x) - mx ** 2, m(y * y) - my ** 2
        with np.errstate(invalid="ignore", divide="ignore"):
            return cov / np.sqrt(vx * vy)

    def n_fam(self, x, w):
        ok = np.isfinite(np.asarray(x, float)) & (np.asarray(w, float) > 0)
        return int(len(np.unique(self.code[ok])))


def ci(v):
    """(point, lo, hi) of a (1 + B,) bootstrap vector."""
    v = np.asarray(v, float)
    b = v[1:][np.isfinite(v[1:])]
    lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) > 10 else (np.nan, np.nan)
    return float(v[0]), float(lo), float(hi)


def ceiling(rep):
    """r that a noise-free predictor reaches against the full label, from the replicate r of two halves."""
    rep = np.asarray(rep, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(rep > 0, np.sqrt(2 * rep / (1 + rep)), np.nan)


def zmean(r, axis=-1):
    """Fisher-z mean of correlations."""
    return np.tanh(np.nanmean(np.arctanh(np.clip(r, -0.999999, 0.999999)), axis=axis))


def units():
    return pd.read_parquet(C.DATA / "units.parquet")


def people():
    return pd.read_parquet(C.DATA / "people.parquet")


def readout_weights():
    """The depth-aware readout (run FINAL) as plain arrays, one row per outer fold:
    {"fire": (W (5, 3072), c (5,)), "rna": (W, c)}. Level of a copy on the link scale: eta = c + W . x, x = the
    standardised embedding; label scale: link(eta, assay).
    Read from the run's f<k>_model.pt (needs torch) and kept as $DATA/readout_weights.npz, so that steps running in
    an environment without torch can use it (step 5 writes it)."""
    f = C.DATA / "readout_weights.npz"
    if not f.exists():
        import torch
        Wt = [torch.load(C.RUNS / C.FINAL / f"f{k}_model.pt", weights_only=False) for k in range(5)]
        np.savez(f, **{f"W_{a}": np.stack([w[f"W_{a}"].numpy().astype(np.float32) for w in Wt]) for a in ("fire", "rna")},
                 **{f"c_{a}": np.array([float(w[f"c_{a}"]) for w in Wt]) for a in ("fire", "rna")})
    z = np.load(f)
    return {a: (z[f"W_{a}"].astype(np.float64), z[f"c_{a}"]) for a in ("fire", "rna")}


def link(eta, assay):
    """Label scale of the readout's linear predictor: accessibility log1p(100 sigmoid(eta)), expression log1p(exp(eta))."""
    if assay == "fire":
        return np.log1p(100 / (1 + np.exp(-eta)))
    return np.log1p(np.exp(np.clip(eta, -12, 12)))
