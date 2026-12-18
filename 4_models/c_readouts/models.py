"""The standard readout of the talk ("main model"; env mp_torch).

Probe   per-copy readout f(z) = linear + MLP (512 and 256 hidden units) on the frozen embedding (512 principal
        components), on the standardised log scale. Loss = family-weighted squared error of every copy's level
        + sum over assays of lam_t (1 - r_t), r_t = weighted Pearson r of predicted vs measured copy difference over
        the batch's pairs (validation: all pairs). The same function selects the epoch.
Also here: expected_label, the exact expectation of the accessibility label at a given fibre depth (used by the
depth-aware readout, glm_readout.py).

A model object has
    loss(X, D, u)        training loss of a batch of units u -> (total, parts dict)
    evaluate(X, D)       validation: dict with val_loss (epoch selection) and val_r_<assay>_<category>
    predict(X, D, rows)  benchmark-scale predicted levels (n, T) of X rows (pair rows of both copies / normal bins)
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lib import bench as L  # noqa: E402

nn = torch.nn
# weights of the copy-difference r term: 1.81 x replicate r of the paralog copy difference, per assay
# (iter6: all confident paralog test rows, each tier's own halves, 0.033 and 0.900; iter4: fibre / read halves)
LAM = {"iter6_v6_lcl": {"fire": 0.0597, "rna": 1.629}}.get(L.SUBSET, {"fire": 0.0697, "rna": 1.6246})


def lam_vec(scale=1.0):
    return torch.tensor([LAM[t] * scale for t in L.T], device=L.DEV)


class Probe(nn.Module):
    def __init__(self, d, D, hidden=(512, 256), dropout=0.1, lam=1.0):
        super().__init__()
        self.f = L.Readout(d, hidden, dropout)
        self.lam = lam                                             # scale of the r term (0: level loss only)
        self.tg = D.tg

    def z_pairs(self, X, ra, rb, n=131072):
        oa, ob = [], []
        for a in range(0, len(ra), n):
            oa.append(self.f(X[ra[a:a + n]].float()))
            ob.append(self.f(X[rb[a:a + n]].float()))
        return torch.cat(oa), torch.cat(ob)

    def predict_pairs(self, X, D, ra, rb):
        pa, pb = self.z_pairs(X, ra, rb)
        return (torch.from_numpy(self.tg.to_bench(pa.cpu().numpy())), torch.from_numpy(self.tg.to_bench(pb.cpu().numpy())))

    def objective(self, oc, yc, wc, df, dy, wd):
        lv = L.level_t(oc - yc, wc)
        r = L.corr_t(df, dy, wd)
        dt = torch.nan_to_num(1 - r, nan=0.0)
        return lv.sum() + (lam_vec(self.lam) * dt).sum(), lv, r

    def loss(self, X, D, u):
        pm = D.is_pair[u]
        oa, ob = self.f(X[D.uA[u]].float()), self.f(X[D.uB[u]].float())
        tot, lv, r = self.objective(torch.cat([oa, ob]), torch.cat([D.yA[u], D.yB[u]]), torch.cat([D.wA[u], D.wB[u]]),
                                    (oa - ob)[pm], (D.yA[u] - D.yB[u])[pm], D.wB[u][pm])
        return tot, {"level": lv.sum()}

    def z(self, X, rows):
        return L.batched(lambda r: self.f(X[r].float()), rows)

    def predict(self, X, D, rows):
        return torch.from_numpy(self.tg.to_bench(self.z(X, rows).cpu().numpy()))

    def evaluate(self, X, D):
        nvp = D.nvp
        pa, pb = self.z_pairs(X, D.vrows[:nvp], D.vrows[nvp:2 * nvp])
        pv = torch.cat([pa, pb, self.z(X, D.vrows[2 * nvp:])])
        tot, lv, r = self.objective(pv, D.vy, D.vw, pv[:nvp] - pv[nvp:2 * nvp], D.vdy, D.vwd)
        row = dict(val_loss=float(tot), val_level=float(lv.sum()))
        row.update({f"val_level_{t}": float(lv[j]) for j, t in enumerate(L.T)})
        pb = self.tg.to_bench(pv[:2 * nvp].cpu().numpy())
        row.update({f"val_r_{k}": v for k, v in D.bench_r(pb[:nvp] - pb[nvp:], D.val_eval).items()})
        return row


def binom_expect(p, n, g, nmax):
    """E[g(K / n)], K ~ Binomial(n, p), exact sum; p (B,), n (B,) integers in [1, nmax]."""
    k = torch.arange(nmax + 1, device=p.device, dtype=p.dtype)[None, :]
    n_ = n[:, None]
    p_ = p.clamp(1e-8, 1 - 1e-6)[:, None]
    lp = (torch.lgamma(n_ + 1) - torch.lgamma(k + 1) - torch.lgamma((n_ - k).clamp_min(0) + 1)
          + k * torch.log(p_) + (n_ - k) * torch.log1p(-p_))
    return (torch.exp(lp.masked_fill(k > n_, float("-inf"))) * g(k / n_)).sum(1)


def expected_label(p, n, nmax=128, kmax=96, switch=40.0):
    """E[log1p(100 K / n)] for K ~ Binomial(n, p): exact sum for n <= nmax; above, the Poisson sum (K <= kmax) where
    n p <= switch and the second-order expansion g(p) + g''(p) p (1 - p) / (2 n) otherwise."""
    g = lambda x: torch.log1p(100 * x)  # noqa: E731
    n = n.round().clamp_min(1)
    small = n <= nmax
    out = torch.empty_like(p)
    if small.any():
        out[small] = binom_expect(p[small], n[small], g, nmax)
    if (~small).any():
        pp, nn_ = p[~small].clamp(1e-8, 1 - 1e-6), n[~small]
        lam = pp * nn_
        k = torch.arange(kmax + 1, device=p.device, dtype=p.dtype)[None, :]
        ls = lam.clamp_max(switch)[:, None]
        exact = (torch.exp(k * torch.log(ls) - ls - torch.lgamma(k + 1)) * g(k / nn_[:, None])).sum(1)
        delta = g(pp) - 100.0 ** 2 / (1 + 100 * pp) ** 2 * pp * (1 - pp) / (2 * nn_)
        out[~small] = torch.where(lam <= switch, exact, delta)
    return out
