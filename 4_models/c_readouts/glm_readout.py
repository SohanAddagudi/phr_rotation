"""Depth-aware exact readout of the full AlphaGenome embedding: the run `ag-glm-nb` (env mp_torch, 1 GPU; the feature
matrix stays in RAM, ~45 GB).

This is "the benchmark's readout" of the talk's last part (what drives the predictions): the best model of the
project, a linear readout fitted to the counts themselves instead of to a log label.

The benchmark mixes rows whose labels come from ~16 fibres (one person), ~320 (pooled copy pairs) and ~1,000 (pooled
normal bins), so the readout has to know how much each row can say.

Accessibility: the latent rate of a copy is p(x) = sigmoid(c + w . x), x = all 3,072 dimensions of the frozen
embedding (standardised; pair rows: mean over the haplotype instances of the unit). The fraction of open fibres
q = K / n has
    E[q] = p,     Var[q] = p (1 - p) / m,     m = n / (1 + (n - 1) rho)      (beta-binomial variance)
so a row counts by its effective depth m: rho is the correlation between fibres of one row (0 = binomial), and it
caps what deep rows contribute (rho = 0.02: 16 fibres -> m = 12, 320 -> 43, 1,000 -> 48). w solves the ridge-penalised
quasi-likelihood equations  sum_i v_i m_i (q_i - p_i) x_i = alpha w  (v: family weights) by iteratively reweighted
least squares, each step a closed-form weighted ridge on the full embedding. alpha and rho together maximise the
beta-binomial likelihood of the nested-validation rows. No seed, no gradient descent, no early stopping.
Predicted label: log1p(100 p).
Expression (long-read RNA, reads per million y), same inputs: E[y] = mu = exp(c + w . x),
Var[y] = mu / 15 + theta mu^2 (negative-binomial quasi-likelihood, log link; the same IRLS; theta and alpha on the
validation likelihood); predicted label = log1p(mu).

Options: name=<run> features=agraw iters=8 folds=0,1,2,3,4 own=0|1
         own=1 also writes the run <name>-own: the accessibility label expected at each row's own fibre depth
         (models.expected_label) instead of log1p(100 p).
Outputs (<runs>/<subset>/<name>/): f<k>_val.parquet, f<k>_test.parquet, f<k>_normal_pairs.parquet (as train.py),
f<k>_history.tsv (IRLS steps and the ridge path), f<k>_model.pt (W_fire, c_fire, rho, W_rna, c_rna, disp_rna).
Usage: python glm_readout.py name=ag-glm-nb
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lib import bench as L  # noqa: E402
import models as M_  # noqa: E402

ALPHAS = np.logspace(-6, 0, 25)                               # ridge penalties, relative to the largest eigenvalue
RHOS = np.r_[0.0, np.logspace(-4, -0.5, 29)]                  # fibre correlation of the accessibility model
THETAS = np.logspace(-1.5, 1.5, 13)                           # negative-binomial dispersion of the RNA count model
LIB = 15.0                                                    # Kinnex library, million reads (reads = RPM x LIB)
CH = 32768
EPS = 1e-5


def load_features(name, b, log=print):
    """(rows, d) float16 CPU tensor (copy A rows, copy B rows, normal bins) with population-pooled inputs: every pair
    row's features are replaced by the mean over the haplotype instances of its unit (for a linear readout this
    equals averaging the instances' predictions). Cached in POOL_CACHE (~40 GB; rebuilt when missing)."""
    cache = L.POOL_CACHE / f"{L.SUBSET}_{name}_pool.f16.npy"
    if cache.exists():
        log(f"pooled features from {cache}")
        return torch.from_numpy(np.load(cache))
    x = np.load(L.FEATS[name], mmap_mode="r")
    X = torch.empty(x.shape, dtype=torch.float16)
    for a in range(0, len(x), 200_000):
        X[a:a + 200_000] = torch.from_numpy(np.asarray(x[a:a + 200_000]))
    nA = len(b)
    u = torch.from_numpy(b.unit.to_numpy())
    _, inv = torch.unique(u, return_inverse=True)
    cnt = torch.bincount(inv).float()
    for side in (0, 1):
        acc = torch.zeros((len(cnt), X.shape[1]), dtype=torch.float32)
        for a in range(0, nA, 100_000):
            e = min(a + 100_000, nA)
            acc.index_add_(0, inv[a:e], X[side * nA + a:side * nA + e].float())
        acc /= cnt[:, None]
        for a in range(0, nA, 100_000):
            e = min(a + 100_000, nA)
            X[side * nA + a:side * nA + e] = acc[inv[a:e]].half()
    log(f"population pooling of the inputs: {len(cnt):,} units, {nA / len(cnt):.2f} instances per unit")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(cache) + ".part.npy", X.numpy())
    (cache.parent / (cache.name + ".part.npy")).rename(cache)
    return X


def gx(X, idx):
    return X[idx.cpu()].to(L.DEV).double()


def units(D, mode="fire"):
    """Chunks of training rows: (X rows, q, n, weight) for copy A of every unit and copy B of the pair units.
    fire: q = fraction of open fibres, n = fibres. rna: q = reads per million (n unused)."""
    sU = torch.from_numpy(D.s_unit).to(L.DEV).double()
    j = L.JF if mode == "fire" else L.JR
    for a in range(0, D.U, CH):
        u = torch.arange(a, min(a + CH, D.U), device=L.DEV)
        pm = D.is_pair[u]
        up = u[pm]
        rows = torch.cat([D.uA[u], D.uB[up]])
        raw = torch.cat([D.rawA[u, j], D.rawB[up, j]]).double()
        if mode == "fire":
            q = (torch.expm1(raw) / 100).clamp(0, 1)
            n = torch.cat([D.fibA[u], D.fibB[up]]).double().clamp_min(1)
        else:
            q, n = torch.expm1(raw), torch.ones_like(raw)
        v = torch.cat([sU[u] * D.wA[u, j].double(), sU[up] * D.wB[up, j].double()])
        yield rows, q, n, v


def val_qnv(D, mode):
    """q, n, weight of the nested-validation rows (validation copies and normal bins)."""
    if mode == "fire":
        return (torch.expm1(D.vraw[:, L.JF].double()) / 100).clamp(0, 1), D.vfib.double().clamp_min(1), D.vw[:, L.JF].double()
    one = torch.ones(len(D.vraw), dtype=torch.float64, device=L.DEV)
    return torch.expm1(D.vraw[:, L.JR].double()), one, D.vw[:, L.JR].double()


def bdev(q, p):
    """Binomial deviance per unit depth: 2 [q log(q / p) + (1 - q) log((1 - q) / (1 - p))]."""
    return 2 * (torch.xlogy(q, q / p) + torch.xlogy(1 - q, (1 - q) / (1 - p)))


def meff(n, rho):
    return n / (1 + (n - 1) * rho)


def irls_pass(X, D, w, c0, rho, start=False, mode="fire"):
    """One pass over the training rows at the current (w, c0, rho): the centred weighted Gram and right-hand side of
    the next weighted ridge step and the training quasi-deviance (at a fixed dispersion, so steps can be compared).
    start: the first step, linearised at each row's own smoothed value (the usual GLM start)."""
    d = X.shape[1]
    G = torch.zeros(d, d, dtype=torch.float64, device=L.DEV)
    cv, sx = torch.zeros(d, dtype=torch.float64, device=L.DEV), torch.zeros(d, dtype=torch.float64, device=L.DEV)
    sz = sw = dv = sv = 0.0
    for rows, q, n, v in units(D, mode):
        x = gx(X, rows)
        if mode == "rna":
            # negative-binomial quasi-likelihood, log link: E[y] = mu, Var[y] = mu / LIB + theta mu^2 (theta = rho)
            mu = (q + 0.1) if start else torch.exp((x @ w + c0).clamp(-12, 12))
            eta = torch.log(mu)
            W = v * mu / (1 / LIB + rho * mu)
            z = eta + (q - mu) / mu
            r_ = 1.0                                            # deviance at theta = 1, so steps can be compared
            kk, mm = q * LIB, mu * LIB
            dv += float((v * 2 * (torch.xlogy(kk, kk / mm) - (kk + r_) * torch.log((kk + r_) / (mm + r_)))).sum())
        else:
            if start:
                p = ((q * n + 0.5) / (n + 1)).clamp(EPS, 1 - EPS)
                eta = torch.logit(p)
            else:
                eta = x @ w + c0
                p = torch.sigmoid(eta).clamp(EPS, 1 - EPS)
            W = v * meff(n, rho) * p * (1 - p)
            z = eta + (q - p) / (p * (1 - p))
            dv += float((v * meff(n, 0.02) * bdev(q, p)).sum())     # at a fixed rho, so steps can be compared
        xw = x * W[:, None]
        G += xw.T @ x
        cv += xw.T @ z
        sx += xw.sum(0)
        sz += float((W * z).sum())
        sw += float(W.sum())
        sv += float(v.sum())
    xm, zm = sx / sw, sz / sw
    return (G - sw * torch.outer(xm, xm)) / sw, (cv - sw * xm * zm) / sw, xm, zm, dv / sv


def val_loglik(X, D, Wall, call, mode="fire"):
    """Nested-validation log-likelihood (validation copies and normal bins, the benchmark's family weights; label-only
    constants dropped) for every column of Wall (d, A) and every dispersion of the grid: (A, R)."""
    q, n, v = val_qnv(D, mode)
    if mode == "rna":                                           # negative-binomial log-likelihood on the theta grid
        tg_ = torch.from_numpy(THETAS).to(L.DEV)
        ll = torch.zeros(Wall.shape[1], len(THETAS), dtype=torch.float64, device=L.DEV)
        for i in range(0, len(D.vrows), CH):
            mm = torch.exp((gx(X, D.vrows[i:i + CH]) @ Wall + call).clamp(-12, 12)) * LIB
            s_ = slice(i, i + CH)
            kk, vv = (q[s_] * LIB)[:, None], v[s_][:, None]
            for g in range(len(THETAS)):
                r_ = 1 / tg_[g]
                ll[:, g] += (vv * (torch.lgamma(kk + r_) - torch.lgamma(r_) + r_ * torch.log(r_ / (r_ + mm))
                                   + torch.xlogy(kk, mm / (r_ + mm)))).sum(0)
        return (ll / v.sum()).cpu().numpy()
    rg = torch.from_numpy(RHOS).to(L.DEV)                       # beta-binomial log-likelihood on the rho grid
    ll = torch.zeros(Wall.shape[1], len(RHOS), dtype=torch.float64, device=L.DEV)
    for i in range(0, len(D.vrows), CH):
        p = torch.sigmoid(gx(X, D.vrows[i:i + CH]) @ Wall + call).clamp(EPS, 1 - EPS)
        s_ = slice(i, i + CH)
        k, nn_, vv = (q[s_] * n[s_])[:, None], n[s_][:, None], v[s_][:, None]
        ll[:, 0] += (vv * (torch.xlogy(k, p) + torch.xlogy(nn_ - k, 1 - p))).sum(0)
        for g in range(1, len(RHOS)):
            phi = (1 - rg[g]) / rg[g]
            a_, b_ = p * phi, (1 - p) * phi
            ll[:, g] += (vv * (torch.lgamma(k + a_) + torch.lgamma(nn_ - k + b_) - torch.lgamma(nn_ + phi)
                               - torch.lgamma(a_) - torch.lgamma(b_) + torch.lgamma(phi))).sum(0)
    return (ll / v.sum()).cpu().numpy()


def fit(X, D, iters, log, hist, k, mode="fire"):
    """Ridge-penalised quasi-likelihood fit by IRLS: accessibility (mode fire) or expression (mode rna).
    Returns the weights, the intercept, the dispersion and the ridge penalty."""
    d = X.shape[1]
    q0 = torch.cat([q for _, q, _, _ in units(D, mode)])
    n0 = torch.cat([n for _, _, n, _ in units(D, mode)])
    v0 = torch.cat([v for _, _, _, v in units(D, mode)])
    pbar = float((v0 * n0 * q0).sum() / (v0 * n0).sum())
    w = torch.zeros(d, dtype=torch.float64, device=L.DEV)
    c0 = math.log(pbar) if mode == "rna" else math.log(pbar / (1 - pbar))
    GRID = THETAS if mode == "rna" else RHOS
    rho = 1.0 if mode == "rna" else 0.02
    al = torch.from_numpy(ALPHAS).to(L.DEV)
    alpha, sel = 1e-3, None
    prev, halvings = None, 0                                    # (w, c0, deviance) of the last accepted iterate
    fresh = False                                               # alpha just changed: deviances are not comparable
    seen = set()                                                # (alpha, rho) already used: stops a two-value cycle
    it = -1
    while it < iters + 4:
        G, c, xm, zm, dev_ = irls_pass(X, D, w, c0, rho, start=(it < 0), mode=mode)
        if prev is not None and it >= 1 and not fresh and dev_ > prev[2] * 1.01 and halvings < 6:
            # the step overshot (quasi-deviance went up): go half-way back and look again
            w, c0 = (w + prev[0]) / 2, (c0 + prev[1]) / 2
            halvings += 1
            log(f"f{k} {mode} step {it}: quasi-deviance {dev_:.5f} > {prev[2]:.5f}, step halved")
            del G
            continue
        if it >= 0:
            prev, halvings = (w.clone(), c0, dev_), 0
        it += 1
        ev, U = torch.linalg.eigh(G)
        Wall = U @ ((U.T @ c)[:, None] / (ev.clamp_min(0)[:, None] + al[None, :] * ev[-1]))
        call = zm - xm @ Wall
        row = dict(fold=k, assay=mode, step=it, train_quasi_deviance=dev_, rho=rho, alpha=alpha)
        if it >= iters - 1:                                     # alpha and rho at the (nearly) converged weights
            vl = val_loglik(X, D, Wall, call, mode)
            j, jr = np.unravel_index(int(np.argmax(vl)), vl.shape)
            rho_new = float(GRID[jr])
            row.update(val_loglik=float(vl[j, jr]), alpha_next=float(ALPHAS[j]), rho_next=rho_new)
            for a_, v_ in zip(ALPHAS, vl[:, jr]):
                hist.append(dict(fold=k, assay=mode, step=it, alpha=a_, val_loglik=float(v_)))
            done = (sel is not None and ALPHAS[j] == alpha and rho_new == rho) or (ALPHAS[j], rho_new) in seen
            seen.add((alpha, rho))
            fresh = ALPHAS[j] != alpha or rho_new != rho
            alpha, sel, rho = float(ALPHAS[j]), j, rho_new
        else:
            j, done, fresh = int(np.argmin(np.abs(ALPHAS - alpha))), False, False
        w, c0 = Wall[:, j].clone(), float(call[j])
        hist.append(row)
        log(f"f{k} {mode} step {it}: train quasi-deviance {dev_:.5f} rho {rho:.4f} alpha {alpha:.1e}"
            + (f" val log-lik {row['val_loglik']:.5f}" if "val_loglik" in row else ""))
        del G, U, Wall
        if done:
            break
    return w, c0, rho, alpha


def main():
    a = dict(s.split("=", 1) for s in sys.argv[1:])
    name, feat = a["name"], a.get("features", "agraw")
    iters = int(a.get("iters", 8))
    folds = [int(k) for k in a.get("folds", "0,1,2,3,4").split(",")]
    modes = {"latent": name, **({"own": f"{name}-own"} if int(a.get("own", 0)) else {})}
    cfg = dict(name=name, model=dict(type="glm_readout", pool=True, rho="learn", iters=iters, rna="nb"),
               data=dict(features=feat), folds=folds)
    for md, nm in modes.items():
        (L.RUNS / nm).mkdir(parents=True, exist_ok=True)
        (L.RUNS / nm / "config.yaml").write_text(yaml.safe_dump({**cfg, "name": nm, "predict_mode": md}, sort_keys=False))
    log = lambda s: print(f"[{name}] {s}", flush=True)  # noqa: E731
    b, nb, NP = L.tables()
    t0 = time.time()
    X = load_features(feat, b, log)
    log(f"features {tuple(X.shape)} in {(time.time() - t0) / 60:.1f} min")
    t = lambda v: torch.as_tensor(np.asarray(v), device=L.DEV)  # noqa: E731
    for k in folds:
        t0 = time.time()
        D = L.FoldData(b, nb, NP, k)
        nA, Fd = D.nA, D.Fd
        hist = []
        wf, cf, rho, af = fit(X, D, iters, log, hist, k, "fire")
        wr, cr, theta, ar = fit(X, D, iters, log, hist, k, "rna")

        def pred(rows, fib, mode):
            """Benchmark-scale levels (n, T) of X rows."""
            out = np.zeros((len(rows), L.NT), np.float32)
            for i in range(0, len(rows), CH):
                x = gx(X, rows[i:i + CH])
                p = torch.sigmoid(x @ wf + cf).float()
                out[i:i + CH, L.JR] = torch.log1p(torch.exp((x @ wr + cr).clamp(-12, 12))).float().cpu().numpy()
                out[i:i + CH, L.JF] = (M_.expected_label(p, fib[i:i + CH].float()) if mode == "own" else torch.log1p(100 * p)).cpu().numpy()
            return out

        npk = Fd.npk
        if "depth1" in npk:                                     # iter6: the fibres behind the pair's own label
            f1, f2 = t(npk.depth1.to_numpy(np.float32)), t(npk.depth2.to_numpy(np.float32))
        else:
            f1, f2 = D.fib_rows[t(2 * nA + npk.i1.to_numpy())], D.fib_rows[t(2 * nA + npk.i2.to_numpy())]
        for md, nm in modes.items():
            out = L.RUNS / nm
            for sp, rows in (("val", Fd.val_p), ("test", Fd.ite)):
                ra, rb = t(rows), t(nA + rows)
                pa, pb = pred(ra, D.fib_rows[ra], md), pred(rb, D.fib_rows[rb], md)
                d = pd.DataFrame({"row": rows, "fold": k})
                for j, tn in enumerate(L.T):
                    d[f"pA_{tn}"], d[f"pB_{tn}"] = pa[:, j], pb[:, j]
                d.to_parquet(out / f"f{k}_{sp}.parquet", index=False)
                if sp == "val":
                    res = D.bench_r(pa - pb, D.val_eval)
            p1, p2 = pred(t(2 * nA + npk.i1.to_numpy()), f1, md), pred(t(2 * nA + npk.i2.to_numpy()), f2, md)
            d = pd.DataFrame({"i_pair": npk.index.to_numpy(), "fold": k})
            for j, tn in enumerate(L.T):
                d[f"pd_{tn}"] = p1[:, j] - p2[:, j]
            d.to_parquet(out / f"f{k}_normal_pairs.parquet", index=False)
            pd.DataFrame(hist).to_csv(out / f"f{k}_history.tsv", sep="\t", index=False)
            torch.save({"W_fire": wf.cpu(), "c_fire": cf, "rho": rho, "alpha_fire": af, "W_rna": wr.cpu(), "c_rna": cr,
                        "alpha_rna": ar, "disp_rna": theta}, out / f"f{k}_model.pt")
            log(f"RESULT fold {k} [{md}]: val r FIRE main {res.get('fire_' + L.MAIN['fire'], np.nan):.3f} all "
                f"{res.get('fire_paralog', np.nan):.3f} | RNA {res.get('rna_paralog', np.nan):.3f} | rho {rho:.4f} | "
                f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
