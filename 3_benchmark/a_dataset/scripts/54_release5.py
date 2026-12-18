"""Step 54 (release 5.0.0): compile the new modalities into bins row order, check them, write the release files.

Inputs: steps 50 (nuc: Fiber-seq nucleosome occupancy, all people), 51 (rna: Kinnex long-read RNA, people with Kinnex),
53 (atac, srna: matched short-read ATAC-seq and RNA-seq, HG03516 and HG002). Per bins row (bins.v2.1.0 order): copy
A from its region's per-bin sums at a_bin, copy B from its pair's copy-B sums at row (as step 19).
Columns per modality <m> (suffix _<m>; dataset_utils.MODALITIES has the definitions):
  split-half modalities (nuc, rna; 20 fiber or read splits, halves = quarters {0,1} vs {2,3}):
    A, B, dT = A - B; dd, aa, bb = mean over splits of half1 x half2 of dT, A, B; dh1, dh2, ah1, ah2, bh1, bh2
    (split-averaged halves) -- the same columns as FIRE, so noise_corrected_r(..., sfx="_<m>") works unchanged
  replicate modalities (atac, srna; 2-3 real replicates): A, B, dT from the pooled replicates; A_r<k>, B_r<k> per
    replicate (the replicate ceiling is replicate 1 vs replicate 2)
  rna, atac, srna also: q20A, q20B (share of the signal from MAPQ >= 20 reads; NaN without signal), confident (in
    each copy, no signal -- a real zero -- or q20 >= MAPQ_MIN); nuc uses the FIRE confident flag (same fibers)
Rows without the modality (person without the data) are NaN.
Checks: rows in bins order (pair_uid and row equal); for nuc, the A and B covered bp equal the FIRE truth's
(same fibers; for step 50's exceptions, full depth in all but MAX_DIFF_BINS of the bins); every person with data has
every region and pair.
Outputs: dataset bins_modalities.v5.0.0.parquet (row-aligned to bins.v2.1.0.parquet), modalities -> ../modalities
(per-region / normal sums, info tables), metadata.v5.0.0.json, README.md, dataset_utils.py;
results/54_release5_summary.tsv.
Usage: python 54_release5.py
"""
import json
import shutil

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import dx2
import importlib

T40 = importlib.import_module("40_tracks")
N50 = importlib.import_module("50_nucleosomes")          # RESLICE_EXCEPTIONS, MAX_DIFF_BINS
_spec = importlib.util.spec_from_file_location("du5", dx2.PROJ / "scripts" / "dataset_utils.py")
du = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(du)
MOD = dx2.DATA / "modalities"
COLS = ["pair_uid", "individual", "hap_a", "a", "a_bin", "row", "kind", "confident", "depthA"]


def prod(X):
    with np.errstate(invalid="ignore"):
        return np.nanmean(X[:, 0] * X[:, 1], axis=0)


def halves_cols(A, B, Ah, Bh, sfx):
    Dh = Ah - Bh
    with np.errstate(invalid="ignore"):
        return {f"A{sfx}": A, f"B{sfx}": B, f"dT{sfx}": A - B, f"dd{sfx}": prod(Dh), f"aa{sfx}": prod(Ah),
                f"bb{sfx}": prod(Bh), f"dh1{sfx}": np.nanmean(Dh[:, 0], 0), f"dh2{sfx}": np.nanmean(Dh[:, 1], 0),
                f"ah1{sfx}": np.nanmean(Ah[:, 0], 0), f"ah2{sfx}": np.nanmean(Ah[:, 1], 0),
                f"bh1{sfx}": np.nanmean(Bh[:, 0], 0), f"bh2{sfx}": np.nanmean(Bh[:, 1], 0)}


def person(ind, b):
    """Modality columns of one person's bins rows (b: their COLS, in bins order)."""
    out = {}
    rows = b.index                     # rows in the full table; positions 0..n-1 index this person's arrays
    b = b.reset_index(drop=True)
    n = len(b)
    # nucleosomes (split halves), every person
    exact = ind not in N50.RESLICE_EXCEPTIONS
    diff = [0, 0]
    za = {h: np.load(MOD / "nuc" / f"{T40.safe(h)}.npz") for h in b.hap_a.unique()}
    zb = np.load(MOD / "nuc" / f"pairs_{ind}.npz")
    tr = {h: np.load(dx2.DATA / "truth" / h / "fiberseq.npz") for h in b.hap_a.unique()}
    trb = np.load(dx2.DATA / "truth" / "pairs" / f"{ind}.npz")
    sA, sB = np.full((2, n), np.nan), np.full((2, n), np.nan)
    qA, qB = np.full((dx2.N_SPLITS, 4, 2, n), np.nan), np.full((dx2.N_SPLITS, 4, 2, n), np.nan)
    for (h, a, uid), g in b.groupby(["hap_a", "a", "pair_uid"], sort=False):
        ix = g.index.to_numpy()
        ab, rw = g.a_bin.to_numpy(), g.row.to_numpy()
        sA[:, ix] = za[h][f"{a}|full"][:, ab]
        qA[..., ix] = za[h][f"{a}|q"][..., ab]
        sB[:, ix] = zb[f"{uid}|full"][:, rw]
        qB[..., ix] = zb[f"{uid}|q"][..., rw]
        if exact:
            if not (np.array_equal(tr[h][f"{a}|q"][:, :, 0][..., ab], za[h][f"{a}|q"][:, :, 0][..., ab])
                    and np.allclose(trb[f"{uid}|full"][0][rw], sB[0, ix], atol=0.5)):
                raise RuntimeError(f"{ind} {uid}: nucleosome covered bp differ from the FIRE truth")
        else:                           # step 50 exception: own split, so compare full-depth covered bp only
            full_tr = tr[h][f"{a}|q"][0].astype(np.int64).sum(0)[0][ab]
            diff[0] += int((full_tr != za[h][f"{a}|full"][0][ab]).sum()
                           + (~np.isclose(trb[f"{uid}|full"][0][rw], sB[0, ix], atol=0.5)).sum())
            diff[1] += 2 * len(ix)
    if not exact:
        if diff[0] > N50.MAX_DIFF_BINS * diff[1]:
            raise RuntimeError(f"{ind}: {diff[0]} of {diff[1]} copy bins differ from the FIRE truth in covered bp")
        print(f"{ind}: step 50 exception, {diff[0]} of {diff[1]} copy bins differ in covered bp (allowed)", flush=True)
    out.update(halves_cols(du.mod_value("nuc", sA), du.mod_value("nuc", sB),
                           du.mod_value("nuc", np.stack([qA[:, 0] + qA[:, 1], qA[:, 2] + qA[:, 3]], 1)),
                           du.mod_value("nuc", np.stack([qB[:, 0] + qB[:, 1], qB[:, 2] + qB[:, 3]], 1)), "_nuc"))
    # Kinnex RNA (split halves; diploid alignment, so paralog and allelic pairs)
    if (MOD / "rna" / f"{ind}.info.tsv").exists():
        lib = float(pd.read_csv(MOD / "rna" / f"{ind}.info.tsv", sep="\t").reads.iloc[0])
        za = {h: np.load(MOD / "rna" / f"{T40.safe(h)}.npz") for h in b.hap_a.unique()}
        zb = np.load(MOD / "rna" / f"pairs_{ind}.npz")
        sA, sB = np.full((2, n), np.nan), np.full((2, n), np.nan)
        qA, qB = np.full((dx2.N_SPLITS, 4, 2, n), np.nan), np.full((dx2.N_SPLITS, 4, 2, n), np.nan)
        libA = libB = np.full(n, lib)
        for (h, a, uid), g in b.groupby(["hap_a", "a", "pair_uid"], sort=False):
            ix, ab, rw = g.index.to_numpy(), g.a_bin.to_numpy(), g.row.to_numpy()
            sA[:, ix], qA[..., ix] = za[h][f"{a}|full"][:, ab], za[h][f"{a}|q"][..., ab]
            sB[:, ix], qB[..., ix] = zb[f"{uid}|full"][:, rw], zb[f"{uid}|q"][..., rw]
        hv = lambda q: np.stack([q[:, 0] + q[:, 1], q[:, 2] + q[:, 3]], 1)  # noqa: E731
        out.update(halves_cols(du.mod_value("rna", sA, libA), du.mod_value("rna", sB, libB),
                               du.mod_value("rna", hv(qA), libA / 2), du.mod_value("rna", hv(qB), libB / 2), "_rna"))
        with np.errstate(invalid="ignore", divide="ignore"):
            out["q20A_rna"], out["q20B_rna"] = sA[1] / sA[0], sB[1] / sB[0]
    # short reads (replicates)
    for m in ("atac", "srna"):
        if not (MOD / m / f"{ind}.info.tsv").exists():
            continue
        info = pd.read_csv(MOD / m / f"{ind}.info.tsv", sep="\t")
        lib = info.library.to_numpy(float)
        R = len(lib)
        za = {h: np.load(MOD / m / f"{T40.safe(h)}.npz") for h in b.hap_a.unique()}
        zb = np.load(MOD / m / f"pairs_{ind}.npz")
        rA, rB = np.full((R, 2, n), np.nan), np.full((R, 2, n), np.nan)
        for (h, a, uid), g in b.groupby(["hap_a", "a", "pair_uid"], sort=False):
            ix, ab, rw = g.index.to_numpy(), g.a_bin.to_numpy(), g.row.to_numpy()
            rA[..., ix], rB[..., ix] = za[h][f"{a}|reps"][..., ab], zb[f"{uid}|reps"][..., rw]
        sfx = f"_{m}"
        out[f"A{sfx}"] = du.mod_value(m, rA.sum(0), lib.sum())
        out[f"B{sfx}"] = du.mod_value(m, rB.sum(0), lib.sum())
        out[f"dT{sfx}"] = out[f"A{sfx}"] - out[f"B{sfx}"]
        for k in range(R):
            out[f"A{sfx}_r{k + 1}"] = du.mod_value(m, rA[k], lib[k])
            out[f"B{sfx}_r{k + 1}"] = du.mod_value(m, rB[k], lib[k])
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"q20A{sfx}"] = rA[:, 1].sum(0) / rA[:, 0].sum(0)
            out[f"q20B{sfx}"] = rB[:, 1].sum(0) / rB[:, 0].sum(0)
    return pd.DataFrame(out, index=rows)


def main():
    pf = pq.ParquetFile(dx2.OUT / dx2.BINS_FILE)
    b = pf.read(columns=COLS).to_pandas()
    parts = []
    for ind, g in b.groupby("individual", sort=False):
        parts.append(person(ind, g))
        print(ind, len(g), "rows", flush=True)
    M = pd.concat(parts).reindex(b.index)
    for m in ("rna", "atac", "srna"):
        if f"q20A_{m}" in M:      # zero signal is a real zero (not expressed / no insertions), so only signal that is
            sig = M[f"A_{m}"].notna() & M[f"B_{m}"].notna()      # there must come mostly from copy-specific reads
            M[f"confident_{m}"] = sig & (M[f"q20A_{m}"].fillna(1) >= dx2.MAPQ_MIN) & (M[f"q20B_{m}"].fillna(1) >= dx2.MAPQ_MIN)
    M.insert(0, "row", b.row.to_numpy())
    M.insert(0, "pair_uid", b.pair_uid.to_numpy())
    M = M.astype({c: np.float32 for c in M.columns if M[c].dtype == np.float64})
    out = dx2.OUT / f"bins_modalities.v{dx2.MODALITY_RELEASE}.parquet"
    M.to_parquet(f"{out}.part", index=False, row_group_size=1_000_000)
    shutil.move(f"{out}.part", out)
    link = dx2.OUT / "modalities"
    if not link.exists():
        link.symlink_to("../modalities")
    S = []
    for m in ("nuc", "rna", "atac", "srna"):
        if f"A_{m}" not in M:
            continue
        have = M[f"A_{m}"].notna() & M[f"B_{m}"].notna()
        conf = have & (M[f"confident_{m}"] if f"confident_{m}" in M else b.confident.to_numpy())
        S.append(dict(modality=m, people=int(b.individual[have].nunique()), rows=int(have.sum()),
                      confident_rows=int(conf.sum()), median_A=float(np.nanmedian(M.loc[have, f"A_{m}"]))))
    S = pd.DataFrame(S)
    S.to_csv(dx2.RES / "54_release5_summary.tsv", sep="\t", index=False)
    meta = json.loads((dx2.OUT / f"metadata.v{dx2.HALVES_RELEASE}.json").read_text())
    meta.update(dataset_version=dx2.MODALITY_RELEASE, previous_release=dx2.HALVES_RELEASE)
    meta["modalities"] = dict(definitions={k: v["definition"] for k, v in du.MODALITIES.items()},
                              summary=S.to_dict("records"))
    (dx2.OUT / f"metadata.v{dx2.MODALITY_RELEASE}.json").write_text(json.dumps(meta, indent=1, default=str))
    shutil.copy(dx2.PROJ / "scripts" / "dataset_utils.py", dx2.OUT / "dataset_utils.py")
    shutil.copy(dx2.PROJ / "DATASET.md", dx2.OUT / "README.md")
    print(S.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
