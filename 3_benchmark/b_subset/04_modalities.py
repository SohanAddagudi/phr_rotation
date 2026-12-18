"""Step 4 (env dx2): the dataset modalities of every dev row, with pseudo-replicates / replicates.

Modalities (dataset_utils.MODALITIES): nuc (Fiber-seq nucleosome occupancy, all people), rna (Kinnex long-read RNA,
not CHM13 / HG002), atac and srna (matched short-read ATAC / RNA, HG03516 and HG002).
  pairs   the dataset's bins_modalities rows of the dev rows (dev bins column i = row in the full table)
  normal  per normal bin, from the dataset's normal-region sums (dataset_utils.normal_modality): the target A_<m>, and
          for rna / atac / srna q20_<m> (share from MAPQ >= 20 reads) and confident_<m> (target defined; no MAPQ rule,
          as FIRE's normal bins: identical haplotype stretches get MAPQ 0)
  halves  nuc / rna: per-split halves (20 x 2) of copy A, copy B and normal bins, as for FIRE (03_halves.py);
          atac / srna: per-replicate values (replicates x rows), the replicate ceiling's input
Checks: pair rows match the full table by pair_uid and row; nuc covered bp of normal bins equal FIRE's (same fibers).
Outputs ($DATA/dev/<DEV_VERSION>/): modalities.parquet (rows of bins.parquet), normal_modalities.parquet (rows of
normal.parquet), modality_halves.npz (pair_<m>_A, pair_<m>_B, normal_<m>: (20, 2, rows) or (replicates, rows)); a
"modalities" section in manifest.json.
Usage: python dev/04_modalities.py
"""
import hashlib
import json

import numpy as np
import pandas as pd

import subset_config as C  # noqa: E402
from lib import subset as dev  # noqa: E402

du = dev.du
MODS = list(du.MODALITIES)
N_SPLITS = 20


def info(mod, ind):
    f = C.DX / "modalities" / mod / f"{ind}.info.tsv"
    return pd.read_csv(f, sep="\t") if f.exists() else None


def main():
    b = dev.load_bins()
    M = du.load_modalities()
    m = M.iloc[b.i.to_numpy()].reset_index(drop=True)
    if not (np.array_equal(m.pair_uid.to_numpy(), b.pair_uid.to_numpy()) and np.array_equal(m.row.to_numpy(), b.row.to_numpy())):
        raise RuntimeError("modality rows do not match the dev bins")
    m.drop(columns=["pair_uid", "row"]).to_parquet(dev.path() / "modalities.parquet", index=False)
    n = dev.load_normal()
    reg = dev.normal_regions().set_index("region")
    off = ((n.start - n.region.map(reg.start)) // C.BIN).astype(int).to_numpy()
    cols, halves = {}, {}
    for mod in MODS:
        kind = du.MODALITIES[mod]["kind"]
        A = np.full(len(n), np.nan)
        q20 = np.full(len(n), np.nan)
        H = np.full((N_SPLITS, 2, len(n)), np.nan) if kind == "halves" else None
        R = None
        for hap, g in n.groupby("hap"):
            ind = g.individual.iloc[0]
            f = C.DX / "modalities" / mod / f"normal_{hap.replace('#', '_')}.npz"
            if not f.exists():
                continue
            z = du.normal_modality(hap, mod)
            inf = info(mod, ind)
            for region, r in g.groupby("region"):
                ix, j = r.index.to_numpy(), off[r.index.to_numpy()]
                d = z[region]
                if mod == "nuc":
                    A[ix] = du.mod_value(mod, d["full"])[j]
                    q = d["q"].astype(float)
                    H[:, :, ix] = du.mod_value(mod, np.stack([q[:, 0] + q[:, 1], q[:, 2] + q[:, 3]], 1))[..., j]
                    if not np.array_equal(d["full"][0][j], r.n.to_numpy()):
                        raise RuntimeError(f"{region}: nucleosome covered bp differ from FIRE's")
                elif mod == "rna":
                    lib = float(inf.reads.iloc[0])
                    A[ix] = du.mod_value(mod, d["full"], lib)[j]
                    q = d["q"].astype(float)
                    H[:, :, ix] = du.mod_value(mod, np.stack([q[:, 0] + q[:, 1], q[:, 2] + q[:, 3]], 1), lib / 2)[..., j]
                    with np.errstate(invalid="ignore", divide="ignore"):
                        q20[ix] = (d["full"][1] / d["full"][0])[j]
                else:
                    lib = inf.library.to_numpy(float)
                    reps = d["reps"].astype(float)
                    if R is None:
                        R = np.full((3, len(n)), np.nan)
                    A[ix] = du.mod_value(mod, reps.sum(0), lib.sum())[j]
                    for k in range(len(lib)):
                        R[k, ix] = du.mod_value(mod, reps[k], lib[k])[j]
                    with np.errstate(invalid="ignore", divide="ignore"):
                        q20[ix] = (reps[:, 1].sum(0) / reps[:, 0].sum(0))[j]
        cols[f"A_{mod}"] = A
        if mod != "nuc":
            cols[f"q20_{mod}"] = q20
            cols[f"confident_{mod}"] = np.isfinite(A)   # normal regions: no MAPQ rule (as FIRE; identical haplotype stretches get MAPQ 0)
        if H is not None:
            halves[f"normal_{mod}"] = H.astype(np.float32)
            pa = np.full((N_SPLITS, 2, len(b)), np.nan, np.float32)
            halves[f"pair_{mod}_A"], halves[f"pair_{mod}_B"] = pa, pa.copy()
        elif R is not None:
            halves[f"normal_{mod}"] = R.astype(np.float32)
    pd.DataFrame(cols).to_parquet(dev.path() / "normal_modalities.parquet", index=False)
    # pair halves (nuc, rna) from the dataset's per-region / per-pair sums; replicates (atac, srna) from bins_modalities
    for mod in ("nuc", "rna"):
        for ind, g in b.groupby("individual"):
            if not (C.DX / "modalities" / mod / f"pairs_{ind}.npz").exists():
                continue
            zb = np.load(C.DX / "modalities" / mod / f"pairs_{ind}.npz")
            inf = info(mod, ind)
            lib = float(inf.reads.iloc[0]) if mod == "rna" else None
            for (hap, a, uid), p in g.groupby(["hap_a", "a", "pair_uid"]):
                za = np.load(C.DX / "modalities" / mod / f"{hap.replace('#', '_')}.npz")
                ix = p.index.to_numpy()
                qa = za[f"{a}|q"][..., p.a_bin.to_numpy()].astype(float)
                qb = zb[f"{uid}|q"][..., p.row.to_numpy()].astype(float)
                la = lb = None if mod == "nuc" else lib / 2
                hv = lambda q: np.stack([q[:, 0] + q[:, 1], q[:, 2] + q[:, 3]], 1)  # noqa: E731
                halves[f"pair_{mod}_A"][:, :, ix] = du.mod_value(mod, hv(qa), la)
                halves[f"pair_{mod}_B"][:, :, ix] = du.mod_value(mod, hv(qb), lb)
    for mod in ("atac", "srna"):
        ks = [c for c in m.columns if c.startswith(f"A_{mod}_r")]
        if ks:
            halves[f"pair_{mod}_A"] = m[[f"A_{mod}_r{k + 1}" for k in range(len(ks))]].to_numpy(np.float32).T
            halves[f"pair_{mod}_B"] = m[[f"B_{mod}_r{k + 1}" for k in range(len(ks))]].to_numpy(np.float32).T
    np.savez(dev.path() / "modality_halves.npz", **halves)
    man = dev.manifest()
    md5 = {f: hashlib.md5((dev.path() / f).read_bytes()).hexdigest()
           for f in ("modalities.parquet", "normal_modalities.parquet", "modality_halves.npz")}
    man["modalities"] = dict(source=f"dataset {C.DX_RELEASE} bins_modalities and modalities/",
                             rows_with={mod: int(m[f"A_{mod}"].notna().sum()) for mod in MODS if f"A_{mod}" in m},
                             normal_bins_with={mod: int(np.isfinite(cols[f"A_{mod}"]).sum()) for mod in MODS}, md5=md5)
    (dev.path() / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    print(json.dumps(man["modalities"], indent=1), flush=True)


if __name__ == "__main__":
    main()
