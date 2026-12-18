"""Train the standard readout (env mp_torch, one GPU): one model per outer fold, one seed, the epoch with the lowest
nested-validation loss is kept.

Writes to <runs>/<subset>/<name>/ (benchmark scale): f<k>_val.parquet and f<k>_test.parquet (predicted level of copy A
and copy B of the validation / test pair rows), f<k>_normal_pairs.parquet (predicted difference of the test fold's
matched normal pairs), f<k>_history.tsv (every epoch), f<k>_model.pt, config.yaml.
Usage: python train.py configs/probe.yaml [dotted.key=value ...]
       PHR_SUBSET=iter6_v6_lcl (default) or iter4_v6_lcl selects the labels.
The three runs of the talk:
       python train.py configs/probe.yaml name=enformer-probe data.features=enformer
       python train.py configs/probe.yaml name=enformer-lora-probe data.features=enformer_lora
       python train.py configs/probe.yaml name=ag-probe
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lib import bench as L  # noqa: E402
import models as M  # noqa: E402


def load_config(path, overrides):
    cfg = yaml.safe_load(Path(path).read_text())
    for o in overrides:
        k, v = o.split("=", 1)
        d = cfg
        *head, last = k.split(".")
        for h in head:
            if d.get(h) is None:
                d[h] = {}
            d = d[h]
        v = yaml.safe_load(v)
        if isinstance(v, str):
            try:
                v = float(v)
            except ValueError:
                pass
        d[last] = v
    return cfg


def run_fold(cfg, k, b, nb, NP, out, log):
    t0 = time.time()
    D = L.FoldData(b, nb, NP, k)
    X = L.load_x(cfg["data"]["features"], k)
    torch.manual_seed(int(cfg["seed"]) + 1000 * k)
    m = cfg["model"]
    model = M.Probe(X.shape[1], D, [int(h) for h in m.get("hidden", [512, 256])], m.get("dropout", 0.1), m.get("lam", 1.0)).to(L.DEV)
    tc = cfg["train"]
    log(f"fold {k}: {D.P:,} pair rows, {D.Q:,} normal bins; {D.nvp:,} validation pair rows; sampling shares {D.shares}")
    hist, state, be = L.train(model, X, D, int(tc["epochs"]), int(tc["epoch_units"]), int(tc["batch"]), float(tc["lr"]),
                              float(tc["weight_decay"]), cfg["seed"], log=lambda s: log(f"f{k} {s}"))
    model.eval()
    Fd, nA = D.Fd, D.nA
    t = lambda a: torch.as_tensor(np.asarray(a), device=L.DEV)  # noqa: E731
    with torch.no_grad():
        for nm, rows in (("val", Fd.val_p), ("test", Fd.ite)):
            pa, pb = (v.numpy() for v in model.predict_pairs(X, D, t(rows), t(nA + rows)))
            d = pd.DataFrame({"row": rows, "fold": k})
            for j, tn in enumerate(L.T):
                d[f"pA_{tn}"], d[f"pB_{tn}"] = pa[:, j], pb[:, j]
            d.to_parquet(out / f"f{k}_{nm}.parquet", index=False)
        npk = Fd.npk
        p1, p2 = model.predict(X, D, t(2 * nA + npk.i1.to_numpy())).numpy(), model.predict(X, D, t(2 * nA + npk.i2.to_numpy())).numpy()
        d = pd.DataFrame({"i_pair": npk.index.to_numpy(), "fold": k})
        for j, tn in enumerate(L.T):
            d[f"pd_{tn}"] = p1[:, j] - p2[:, j]
        d.to_parquet(out / f"f{k}_normal_pairs.parquet", index=False)
    pd.DataFrame(hist).to_csv(out / f"f{k}_history.tsv", sep="\t", index=False)
    torch.save(state, out / f"f{k}_model.pt")
    h = hist[be]
    log(f"RESULT fold {k}: epoch {be} val loss {h['val_loss']:.4f} | val r FIRE main {h.get('val_r_fire_' + L.MAIN['fire'], np.nan):.3f} "
        f"all {h.get('val_r_fire_paralog', np.nan):.3f} | RNA {h.get('val_r_rna_paralog', np.nan):.3f} | {(time.time() - t0) / 60:.1f} min")
    del X
    torch.cuda.empty_cache()


def main():
    cfg = load_config(sys.argv[1], sys.argv[2:])
    out = L.RUNS / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    log = lambda s: print(f"[{cfg['name']}] {s}", flush=True)  # noqa: E731
    b, nb, NP = L.tables()
    for k in cfg["folds"]:
        run_fold(cfg, k, b, nb, NP, out, log)


if __name__ == "__main__":
    main()
