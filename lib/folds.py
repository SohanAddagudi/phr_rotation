"""Folds, training weights and the training scale of every readout.

Five outer folds of whole families (the dataset's fold_a / fold_b and leakage flags; normal regions by whole
autosome). For outer fold k the test rows are fold k, the nested validation rows are fold k + 1 inside the training
side, and the readout is fitted on the remaining three folds, so every family is tested once by a model that never
saw it.
"""
import numpy as np
import pandas as pd

from lib import subset as dev

du = dev.du
TASKS = {"fire": "", "rna": "_rna"}      # assay -> column suffix (Fiber-seq accessibility, long-read RNA)
T = list(TASKS)
NT = len(T)
PARALOG = ["SD", "PHR", "PHR_SD"]
# benchmark scale -> rate: the dataset stores y = log1p(scale x rate) (FIRE: percent of fibres; RNA: reads per million)
SCALE = np.array([100.0, 1.0])


class Fold:
    """One outer fold k: test bins, and the nested split (fit / validation on fold v = k + 1) with per-task weights.
    b: pair rows, nb: normal bins, NP: matched normal pairs (lib.subset tables)."""

    def __init__(self, b, nb, NP, k):
        self.k, self.nA, self.b = k, len(b), b
        v = (k + 1) % 5
        tr, te = dev.split(b, k)
        trv, tev = dev.split(b, v)
        ntr, nte = dev.normal_split(nb, k)
        ntrv, ntev = dev.normal_split(nb, v)
        self.has = np.stack([np.isfinite(b[["A" + s, "B" + s, "dT" + s]].to_numpy(float)).all(1) & dev.target_ok(b, t)
                             for t, s in TASKS.items()], 1)
        self.nhas = np.stack([np.isfinite(nb["A" + s].to_numpy(float)) & dev.target_ok(nb, t)
                              for t, s in TASKS.items()], 1)
        col = lambda tab, p: np.stack([tab[p + s].to_numpy(float) for s in TASKS.values()], 1)  # noqa: E731
        self.YA, self.YB, self.D, self.YN = col(b, "A"), col(b, "B"), col(b, "dT"), col(nb, "A")
        self.fit_p, self.val_p = np.flatnonzero(tr & trv), np.flatnonzero(tr & tev)
        self.fit_n, self.val_n = np.flatnonzero(ntr & ntrv), np.flatnonzero(ntr & ntev)
        self.ite, self.inte = np.flatnonzero(te), np.flatnonzero(nte)
        self.ntrain = int(tr.sum())
        assert self.has[self.fit_p, 0].all() and len(self.val_p)
        self.par_val = b.kind.isin(PARALOG).to_numpy()[self.val_p]
        npk = NP[NP.fold == k]
        self.npk, self.i1, self.i2 = npk, npk.i1.to_numpy(), npk.i2.to_numpy()
        # weights: sampling (FIRE, all fit bins) and per task (own bins); every family counts equally
        bt = b.iloc[self.fit_p].reset_index(drop=True)
        self.w_s = du.weights(bt)
        self.w_t = np.zeros((len(self.fit_p), NT))
        for j in range(NT):
            m = self.has[self.fit_p, j]
            self.w_t[m, j] = du.weights(bt[m].reset_index(drop=True))
        reg = nb.region.to_numpy()[self.fit_n]
        self.wn_s = 2.0 / pd.Series(reg).groupby(reg).transform("size").to_numpy(float)
        self.wn_t = np.zeros((len(self.fit_n), NT))
        for j in range(NT):
            m = self.nhas[self.fit_n, j]
            r = pd.Series(reg[m])
            self.wn_t[m, j] = 2.0 / r.groupby(r).transform("size").to_numpy(float)
        self.vw = [du.weights(b.iloc[self.val_p[self.has[self.val_p, j]]].reset_index(drop=True)) for j in range(NT)]
        vreg = nb.region.to_numpy()[self.val_n]
        self.vwn = [None] * NT
        for j in range(NT):
            r = pd.Series(vreg[self.nhas[self.val_n, j]])
            self.vwn[j] = 2.0 / r.groupby(r).transform("size").to_numpy(float) if len(r) else np.zeros(0)


class Target:
    """Benchmark scale <-> standardised log rate, per task, fitted on the fold's training rows:
    z = (log(rate + s) - mean) / sd, s = the task's median positive training rate."""

    def __init__(self, Fd):
        y = np.r_[Fd.YA[Fd.fit_p], Fd.YB[Fd.fit_p], Fd.YN[Fd.fit_n]]
        w = np.r_[Fd.w_t, Fd.w_t, Fd.wn_t]
        r = self.rate(y)
        self.s = np.array([np.median(r[(r[:, j] > 0) & (w[:, j] > 0), j]) for j in range(NT)])
        g = self.g(r)
        self.mu = np.array([np.average(g[w[:, j] > 0, j], weights=w[w[:, j] > 0, j]) for j in range(NT)])
        self.sd = np.array([np.sqrt(np.average((g[w[:, j] > 0, j] - self.mu[j]) ** 2, weights=w[w[:, j] > 0, j]))
                            for j in range(NT)])

    @staticmethod
    def rate(y):
        return np.expm1(np.nan_to_num(y)) / SCALE

    def g(self, r):
        return np.log(r + self.s)

    def to_z(self, y):
        return ((self.g(self.rate(y)) - self.mu) / self.sd).astype(np.float32)

    def to_bench(self, z):
        g = z * self.sd + self.mu
        r = np.exp(g) - self.s
        r = np.clip(r, 0, np.where(np.isin(T, ["fire"]), 1.0, np.inf))   # FIRE is a fraction of fibres
        return np.log1p(SCALE * r).astype(np.float32)


def val_set(Fd, tg):
    """Validation copies (both copies of validation pairs, validation normal bins): feature rows, standardised
    targets and weights (the benchmark's family weights per task, zero where the task is missing), as numpy."""
    nA, vp, vn = Fd.nA, Fd.val_p, Fd.val_n
    w = np.zeros((2 * len(vp) + len(vn), NT), np.float32)
    for j in range(NT):
        mp, mn = Fd.has[vp, j], Fd.nhas[vn, j]
        w[:len(vp)][mp, j] = w[len(vp):2 * len(vp)][mp, j] = Fd.vw[j]
        w[2 * len(vp):][mn, j] = Fd.vwn[j]
    rows = np.r_[vp, nA + vp, 2 * nA + vn]
    y = tg.to_z(np.r_[Fd.YA[vp], Fd.YB[vp], Fd.YN[vn]])
    return rows, y, w
