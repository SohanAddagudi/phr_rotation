"""Step 3 (env dx2): per-split fiber pseudo-replicates of every dev row and the dev normal test pairs.

The bins tables keep only split-averaged halves (ah1, ah2, ...) and products averaged over splits (aa, dd), which give
the noise-corrected r but not the replicate-to-replicate r reported in the literature (Pearson r of pseudo-replicate 1
with pseudo-replicate 2), which needs each split's halves. Here, for every dev row:
  pairs   copy A's halves from its region's per-split truth (homologous_worse Truth over the subset build's data, as dupli_expand
          step 19) and copy B's from the pair's (PairTruth), at the row's a_bin / row
  normal  the normal test regions' halves (dataset release 4.0.0, dataset_utils.normal_halves), at the bin's position
Normal test pairs: the dataset's (dataset_utils.normal_test_pairs; two different test regions of one haplotype and
fold) of the dev haplotypes, bin j of region1 with bin j of region2 where both are confident.
With DEV_NORMAL_PAIRS = matched (iter4) these random pairs are written to normal_pairs_random.parquet instead, and
dev/06_matched_normal_pairs.py writes normal_pairs.parquet (pairs matched to the paralog test pairs).
Halves: (N_SPLITS = 20, 2, rows), half 1 = fiber quarters {0, 1}, half 2 = {2, 3}, fire and meth (log1p scale, as the
targets). Checks (the step fails otherwise): split-averaged pair halves equal the bins' ah1, ah2, bh1, bh2; every
normal bin is found.
Outputs ($DATA/dev/<DEV_VERSION>/): halves.npz: pair_<mod>_A, pair_<mod>_B (rows of bins.parquet), normal_<mod> (rows
of normal.parquet), float32; normal_pairs.parquet (pair, region1, region2, hap, fold, i1, i2: rows of normal.parquet,
j: bin offset); a "halves" section in manifest.json.
Usage: python dev/03_halves.py
"""
import hashlib
import json
import sys

import numpy as np
import pandas as pd

import subset_config as C  # noqa: E402
from lib import subset as dev  # noqa: E402

sys.path.insert(0, str(C.DX_SCRIPTS))
import dx2  # noqa: E402

dx2.use_hw()
from truth import PairTruth, Truth  # noqa: E402

du = dev.du
MODS = {"fire": "", "meth": "_m"}


def main():
    b = dev.load_bins()
    out = {}
    for mod in MODS:
        out[f"pair_{mod}_A"] = np.full((dx2.N_SPLITS, 2, len(b)), np.nan, np.float32)
        out[f"pair_{mod}_B"] = np.full((dx2.N_SPLITS, 2, len(b)), np.nan, np.float32)
    for ind, g in b.groupby("individual"):
        pt = PairTruth(ind)
        tr = {}
        for uid, p in g.groupby("pair_uid"):
            hap, rid = p.hap_a.iloc[0], p.a.iloc[0]
            if hap not in tr:
                tr[hap] = Truth(hap)
            ix = p.index.to_numpy()
            for mod in MODS:
                out[f"pair_{mod}_A"][:, :, ix] = tr[hap].halves(rid, mod)[:, :, p.a_bin.to_numpy()]
                out[f"pair_{mod}_B"][:, :, ix] = pt.halves(uid, mod)[:, :, p.row.to_numpy()]
        print(ind, g.pair_uid.nunique(), "pairs", flush=True)
    for mod, sfx in MODS.items():
        for side, cols in (("A", ("ah1", "ah2")), ("B", ("bh1", "bh2"))):
            with np.errstate(invalid="ignore"):
                avg = np.nanmean(out[f"pair_{mod}_{side}"], axis=0)
            for k, c in enumerate(cols):
                ref = b[c + sfx].to_numpy(float)
                ok = np.isfinite(ref) | np.isfinite(avg[k])
                err = np.nanmax(np.abs(avg[k][ok] - ref[ok])) if ok.any() else 0.0
                if not (np.array_equal(np.isfinite(ref), np.isfinite(avg[k])) and err < 1e-4):
                    raise RuntimeError(f"pair halves {mod} {side} {c}: differ from the bins (max {err})")
    n = dev.load_normal()
    reg = dev.normal_regions().set_index("region")
    for mod in MODS:
        out[f"normal_{mod}"] = np.full((dx2.N_SPLITS, 2, len(n)), np.nan, np.float32)
    for hap, g in n.groupby("hap"):
        H = {mod: du.normal_halves(hap, mod) for mod in MODS}
        for region, r in g.groupby("region"):
            j = ((r.start.to_numpy() - int(reg.loc[region, "start"])) // dx2.BIN).astype(int)
            for mod in MODS:
                h = H[mod][region]
                if j.max() >= h.shape[2]:
                    raise RuntimeError(f"{region}: bin outside the region's halves")
                out[f"normal_{mod}"][:, :, r.index.to_numpy()] = h[:, :, j]
    miss = np.isnan(out["normal_fire"]).all(axis=(0, 1)) & n.confident.to_numpy()
    print(f"normal bins {len(n)}, confident without fire halves in every split: {int(miss.sum())}", flush=True)
    np.savez(dev.path() / "halves.npz", **out)
    tp = du.normal_test_pairs()
    tp = tp[tp.hap.isin(set(n.hap))]
    off = ((n.start - n.region.map(reg.start)) // dx2.BIN).astype(int).to_numpy()
    conf = n.confident.to_numpy(bool)
    at = {(r, j): i for i, (r, j) in enumerate(zip(n.region, off)) if conf[i]}
    rows = [(f"{p.region1}|{p.region2}", p.region1, p.region2, p.hap, int(p.fold), at[(p.region1, j)], at[(p.region2, j)], j)
            for p in tp.itertuples() for j in range(C.NORMAL_BINS) if (p.region1, j) in at and (p.region2, j) in at]
    NP = pd.DataFrame(rows, columns=["pair", "region1", "region2", "hap", "fold", "i1", "i2", "j"])
    if set(NP.region1) | set(NP.region2) != set(n.region):
        raise RuntimeError("a dev normal region is in no test pair")
    npf = "normal_pairs_random.parquet" if C.DEV_NORMAL_PAIRS == "matched" else "normal_pairs.parquet"
    NP.to_parquet(dev.path() / npf, index=False)
    m = dev.manifest()
    md5 = {f: hashlib.md5((dev.path() / f).read_bytes()).hexdigest() for f in ("halves.npz", npf)}
    m["halves"] = dict(source=f"dataset {C.DX_RELEASE}: bins' per-split truth (pairs), normal_halves (normal), "
                              "normal_test_pairs of the dev haplotypes", n_splits=dx2.N_SPLITS,
                       normal_pairs=int(NP.pair.nunique()), normal_pair_bins=len(NP), md5=md5)
    (dev.path() / "manifest.json").write_text(json.dumps(m, indent=1, default=str))
    print(f"wrote halves.npz; {NP.pair.nunique()} normal pairs, {len(NP)} bin pairs", flush=True)


if __name__ == "__main__":
    main()
