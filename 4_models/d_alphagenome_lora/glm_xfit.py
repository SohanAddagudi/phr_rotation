"""Cross-fitted heads of the depth-aware exact readout `ag-glm-nb` (env mp_torch, 1 GPU; the feature matrix stays in
RAM, ~45 GB; ~8 min per fold once the features are loaded).

Why: a model that corrects the exact readout has to be trained on the readout's OUT-OF-SAMPLE errors. The readout has
3,072 weights per assay and ~1,300 training families, so on its own training families it fits far better than on new
ones; a trunk trained against those in-sample predictions sees almost nothing left to learn, and what it does see is
not what it will meet at validation / test (where the readout is out of sample).

For outer fold k, with the readout of run `base` (its weights, ridge penalties and dispersions as selected there):
  eta_in   (X rows, 2)  FIRE logit p and RNA log mu of every X row from the stored fit (all training families)
  eta      the same, but every TRAINING row holds the prediction of a refit that left its paralog family (pair rows)
           or its normal region (normal bins) out: the training families / regions are split at random into J parts,
           and part j is predicted by the readout refitted on the other parts (same alpha, rho / theta; IRLS warm-started
           at the stored weights). Validation, test and every other row: the stored fit, as at prediction time.
Reads:  <runs>/<subset>/<base>/config.yaml, f<k>_model.pt, f<k>_history.tsv; the readout's features (agraw)
Writes, in <runs>/<subset>/<base>/: f<k>_eta.npy, f<k>_eta_in.npy (float32), f<k>_xfit.json (rho, theta, alphas, parts,
and the training quasi-deviance in sample vs cross-fitted: how optimistic the in-sample predictions are), and
f<k>_xfit_heads.npz: the J refitted readouts themselves (W (J, 2, d), c (J, 2); assay order FIRE, RNA) and the part of
every training unit (FoldData order) -- the heads of the cross-fitted trunk fine-tuning (02_train.py).
Usage: python glm_xfit.py base=ag-glm-nb [J=4] [folds=0,1,2,3,4] [steps=6]          (PHR_SUBSET=iter6_v6_lcl, the default)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "c_readouts"))
from lib import bench as L  # noqa: E402
import glm_readout as G  # noqa: E402

CH = G.CH
# name of the assay in the files of the stored run -> mode of glm_readout (the stored run calls the RNA count model rna_nb)
MODES = {"fire": "fire", "rna_nb": "rna"}


def stored_theta(hist):
    """RNA dispersion of the stored fit: the one of its last IRLS step (f<k>_history.tsv)."""
    return float(hist[hist.assay.isin(["rna_nb", "rna"]) & hist.train_quasi_deviance.notna()].rho.iloc[-1])


def fit_fixed(X, D, w, c0, alpha, rho, mode, steps, log):
    """IRLS at a fixed ridge penalty and dispersion, warm-started at (w, c0); stops when the training quasi-deviance
    moves by < 1e-4 of itself (a step that raises it by > 1% is halved)."""
    I = torch.eye(X.shape[1], dtype=torch.float64, device=L.DEV)
    prev, halv = None, 0
    for it in range(steps + 6):
        Gm, c, xm, zm, dev_ = G.irls_pass(X, D, w, c0, rho, start=False, mode=mode)
        if prev is not None and dev_ > prev[2] * 1.01 and halv < 6:
            w, c0, halv = (w + prev[0]) / 2, (c0 + prev[1]) / 2, halv + 1
            continue
        if prev is not None and abs(prev[2] - dev_) < 1e-4 * abs(dev_):
            break
        if it >= steps:
            break
        prev, halv = (w.clone(), c0, dev_), 0
        top = float(torch.linalg.eigvalsh(Gm)[-1])
        w = torch.linalg.solve(Gm + alpha * top * I, c)
        c0 = float(zm - xm @ w)
        del Gm
    log(f"    {mode}: {it} steps, training quasi-deviance {dev_:.5f}")
    return w, c0


def eta_rows(X, rows, w, c0):
    return torch.cat([(G.gx(X, rows[i:i + CH]) @ w + c0).float() for i in range(0, len(rows), CH)])


def qdev(D, eta, mode, rho):
    """Training quasi-deviance of link-scale predictions eta (X rows,) at the units' rows (as irls_pass reports it)."""
    dv = sv = 0.0
    for rows, q, n, v in G.units(D, mode):
        e = eta[rows].double()
        if mode == "rna":
            kk, mm = q * G.LIB, torch.exp(e.clamp(-12, 12)) * G.LIB
            dv += float((v * 2 * (torch.xlogy(kk, kk / mm) - (kk + 1.0) * torch.log((kk + 1.0) / (mm + 1.0)))).sum())
        else:
            dv += float((v * G.meff(n, 0.02) * G.bdev(q, torch.sigmoid(e).clamp(G.EPS, 1 - G.EPS))).sum())
        sv += float(v.sum())
    return dv / sv


def main():
    a = dict(s.split("=", 1) for s in sys.argv[1:])
    base, J, steps = a.get("base", "ag-glm-nb"), int(a.get("J", 4)), int(a.get("steps", 6))
    folds = [int(k) for k in a.get("folds", "0,1,2,3,4").split(",")]
    log = lambda s: print(f"[xfit {base}] {s}", flush=True)  # noqa: E731
    cfg = __import__("yaml").safe_load((L.RUNS / base / "config.yaml").read_text())
    assert cfg["model"]["type"] == "glm_readout" and cfg["model"]["rna"] == "nb", "base must be a depth-aware exact readout"
    assert cfg["model"]["pool"] and "+" not in cfg["data"]["features"], "base must read one population-pooled feature block"
    b, nb, NP = L.tables()
    X = G.load_features(cfg["data"]["features"], b, log)
    fam, reg = pd.factorize(b.family_a)[0], pd.factorize(nb.region)[0]
    for k in folds:
        t0 = time.time()
        D = L.FoldData(b, nb, NP, k)
        nA = D.nA
        M = torch.load(L.RUNS / base / f"f{k}_model.pt")
        theta = stored_theta(pd.read_csv(L.RUNS / base / f"f{k}_history.tsv", sep="\t"))
        par = {"fire": (M["W_fire"].double().to(L.DEV), float(M["c_fire"]), float(M["alpha_fire"]), float(M["rho"])),
               "rna_nb": (M["W_rna"].double().to(L.DEV), float(M["c_rna"]), float(M["alpha_rna"]), theta)}
        allr = torch.arange(len(X), device=L.DEV)
        eta_in = torch.stack([eta_rows(X, allr, *par[m][:2]) for m in MODES], 1)
        eta = eta_in.clone()
        # parts: paralog families and normal regions of the training units, at random (fixed by the fold)
        ua = D.uA.cpu().numpy()
        isn = ua >= 2 * nA
        rng = np.random.default_rng(1000 + k)
        pf, pr = rng.integers(0, J, fam.max() + 1), rng.integers(0, J, reg.max() + 1)
        part = np.where(isn, pr[reg[(ua - 2 * nA).clip(0)]], pf[fam[ua.clip(max=nA - 1)]])
        wA0, wB0 = D.wA.clone(), D.wB.clone()
        Wj, cj = np.zeros((J, 2, X.shape[1]), np.float32), np.zeros((J, 2), np.float32)
        for j in range(J):
            out = torch.from_numpy(part == j).to(L.DEV)
            D.wA, D.wB = wA0 * (~out)[:, None], wB0 * (~out)[:, None]
            log(f"f{k} part {j}: {int(out.sum()):,} of {D.U:,} training units left out")
            rows = torch.cat([D.uA[out], D.uB[out & D.is_pair]])
            for c, (m, mode) in enumerate(MODES.items()):
                w, c0 = fit_fixed(X, D, par[m][0], par[m][1], par[m][2], par[m][3], mode, steps, log)
                eta[rows, c] = eta_rows(X, rows, w, c0)
                Wj[j, c], cj[j, c] = w.float().cpu().numpy(), c0
        D.wA, D.wB = wA0, wB0
        info = dict(base=base, fold=k, J=J, rho=par["fire"][3], theta=theta, alpha_fire=par["fire"][2], alpha_rna=par["rna_nb"][2])
        for c, (m, mode) in enumerate(MODES.items()):
            info[f"train_qdev_in_{m}"] = qdev(D, eta_in[:, c], mode, par[m][3])
            info[f"train_qdev_xfit_{m}"] = qdev(D, eta[:, c], mode, par[m][3])
        np.save(L.RUNS / base / f"f{k}_eta.npy", eta.cpu().numpy())
        np.save(L.RUNS / base / f"f{k}_eta_in.npy", eta_in.cpu().numpy())
        np.savez(L.RUNS / base / f"f{k}_xfit_heads.npz", W=Wj, c=cj, part=part)
        (L.RUNS / base / f"f{k}_xfit.json").write_text(json.dumps(info, indent=1))
        log(f"RESULT fold {k}: training quasi-deviance in sample -> cross-fitted: FIRE {info['train_qdev_in_fire']:.5f} -> "
            f"{info['train_qdev_xfit_fire']:.5f}; RNA {info['train_qdev_in_rna_nb']:.5f} -> {info['train_qdev_xfit_rna_nb']:.5f} | "
            f"rho {info['rho']:.4f} theta {theta:.3f} | {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
