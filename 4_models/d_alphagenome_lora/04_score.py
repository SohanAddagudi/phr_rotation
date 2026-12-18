"""Predictions of a trained tower -> a run that ../c_readouts/score.py reads (env mp_torch, CPU, seconds).

Merges the workers of 03_predict.py: eta of every validation pair row = mean over the window shifts (each already a
strand mean); population pooling as the readout (mean of eta over the haplotype instances of the row's unit, per
copy: for a linear readout the same as pooling the features); predicted labels as `ag-glm-nb` (FIRE log1p(100 p),
RNA log1p(mu)).

Reads:  <runs>/iter6_v6_lcl/unfreeze/f<fold>_tables.npz, <name>/pred/<ckpt>_s<shift>_p*of*.npz, <name>/config.json;
        <runs>/iter6_v6_lcl/ag-glm-nb/f<fold>_val.parquet (same rows; its copy differences are compared)
Writes: <runs>/iter6_v6_lcl/<run>/f<fold>_val.parquet, config.yaml; then score with
            python ../c_readouts/score.py split=val folds=<fold> <run> vs ag-glm-nb ag-probe
Usage:  python 04_score.py name=<unfreeze run> fold=0 [ckpt=best] [shifts=0,1] [run=<name of the scored run>]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import paths as P  # noqa: E402

RUNS = P.RUNS6
OUT = RUNS / "unfreeze"


def main():
    a = dict(s.split("=", 1) for s in sys.argv[1:])
    name, k, ck = a["name"], int(a.get("fold", 0)), a.get("ckpt", "best")
    shifts = [int(v) for v in a.get("shifts", "0,1").split(",")]
    run = a.get("run", name if ck == "best" else f"{name}-{ck}")
    T = np.load(OUT / f"f{k}_tables.npz")
    nvp = len(T["va_pair"])
    eta = np.zeros((2 * nvp, 2))
    for v in shifts:
        fs = sorted((OUT / name / "pred").glob(f"{ck}_s{v}_p*of*.npz"))
        assert fs, f"no predictions of shift {v}"
        e = np.zeros((2 * nvp, 2))
        for f in fs:
            z = np.load(f)
            assert z["done"].all(), f"{f.name}: unfinished"
            e += z["eta"]
        assert (np.abs(e).sum(1) > 0).all(), "rows without a prediction"
        eta += e / len(shifts)
    us = np.r_[T["va_unit"] * 2, T["va_unit"] * 2 + 1]               # pool the instances of a unit, per copy
    _, inv = np.unique(us, return_inverse=True)
    cnt = np.bincount(inv)
    pooled = np.stack([np.bincount(inv, eta[:, c]) / cnt for c in range(2)], 1)[inv]
    fire = np.log1p(100 / (1 + np.exp(-pooled[:, 0])))
    rna = np.log1p(np.exp(np.clip(pooled[:, 1], -12, 12)))
    d = pd.DataFrame({"row": T["va_pair"], "fold": k, "pA_fire": fire[:nvp], "pB_fire": fire[nvp:], "pA_rna": rna[:nvp], "pB_rna": rna[nvp:]})
    out = RUNS / run
    out.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out / f"f{k}_val.parquet", index=False)
    cfg = dict(name=run, model=dict(type="unfreeze", source=f"unfreeze/{name}", ckpt=ck, shifts=shifts, readout="ag-glm-nb"))
    if (OUT / name / "config.json").exists():
        cfg["train"] = yaml.safe_load((OUT / name / "config.json").read_text())
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    ref = pd.read_parquet(RUNS / "ag-glm-nb" / f"f{k}_val.parquet")
    assert (ref.row.to_numpy() == d.row.to_numpy()).all()
    print(f"wrote {out / f'f{k}_val.parquet'}: {len(d):,} validation pair rows; r with ag-glm-nb's own predicted copy difference: "
          + ", ".join(f"{t} {np.corrcoef(d[f'pA_{t}'] - d[f'pB_{t}'], ref[f'pA_{t}'] - ref[f'pB_{t}'])[0, 1]:.4f}" for t in ("fire", "rna")), flush=True)


if __name__ == "__main__":
    main()
