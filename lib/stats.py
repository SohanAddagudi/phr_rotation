"""Scoring statistics of the benchmark: family-bootstrap weighted Pearson r, Fisher-z mean, deterministic seeds.

Bootstrap (Boot): units (families; normal pairs) drawn with replacement, as multinomial counts that multiply the
weights, so model r, replicate r and paired differences are all recomputed on the same resamples. Row 0 of every
result is the point estimate (all counts 1). Replicate r over the 20 splits is averaged via Fisher z (zmean).
"""
import zlib

import numpy as np
import pandas as pd

N_BOOT, CHUNK = 1000, 100


def zmean(r, axis=-1):
    """Average of correlations over repeated splits via Fisher z (tanh of the mean arctanh), NaN-safe."""
    r = np.clip(np.asarray(r, float), -0.999999, 0.999999)
    with np.errstate(invalid="ignore"):
        return np.tanh(np.nanmean(np.arctanh(r), axis=axis))


def seed_of(*keys):
    return zlib.crc32("|".join(map(str, keys)).encode())


def wcorr(x, y, w):
    """Weighted Pearson r."""
    w = w / w.sum()
    mx, my = (w * x).sum(), (w * y).sum()
    return float((w * (x - mx) * (y - my)).sum() / np.sqrt((w * (x - mx) ** 2).sum() * (w * (y - my) ** 2).sum()))


class Boot:
    """Family-bootstrap weighted Pearson r of many (x, y) column pairs at once."""

    def __init__(self, units, w, seed, n_boot=N_BOOT):
        self.u = pd.factorize(units)[0]
        self.w = np.asarray(w, float)
        g = self.u.max() + 1
        rng = np.random.default_rng(seed)
        self.K = np.vstack([np.ones(g), rng.multinomial(g, np.full(g, 1 / g), size=n_boot)])   # (1 + B, units)
        self.units = g

    def r(self, X, Y):
        """X, Y: (n, P) -> (1 + B, P) weighted r; row 0 the point estimate."""
        X, Y = np.atleast_2d(X.T).T.astype(float), np.atleast_2d(Y.T).T.astype(float)
        w0 = self.w / self.w.sum()
        X, Y = X - w0 @ X, Y - w0 @ Y                      # centre for numerical stability
        cols = np.hstack([X, Y, X * X, Y * Y, X * Y])
        P = X.shape[1]
        out = np.empty((len(self.K), P))
        for a in range(0, len(self.K), CHUNK):
            W = self.K[a:a + CHUNK][:, self.u] * self.w
            s = W.sum(1, keepdims=True)
            M = (W @ cols) / s
            mx, my, xx, yy, xy = (M[:, k * P:(k + 1) * P] for k in range(5))
            with np.errstate(invalid="ignore", divide="ignore"):
                out[a:a + CHUNK] = (xy - mx * my) / np.sqrt((xx - mx ** 2) * (yy - my ** 2))
        return out
