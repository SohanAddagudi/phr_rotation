"""Step 2: the dev subset's normal regions, ordinary single-copy DNA for the level of one copy.

The dataset's fixed normal test sample (release 3.0.0, dataset_utils.normal_test_sample: regions of 114,688 bp, 6 per
haplotype and fold, folds = whole autosomes; rules in the dataset README) for the haplotypes of DEV_PEOPLE. Each region
is test for its fold and training for the other folds (dev.normal_split). Per 128 bp bin: dataset_utils.normal_bins
(k, n, n_q20, mc, mn; A, A_m as the bins' targets; confident = depth and MAPQ rules). No fiber halves: normal bins
are scored with plain r (their halves: 03_halves.py).
Outputs ($DATA/dev/<DEV_VERSION>/): normal.parquet (one row per bin), normal_regions.tsv; adds a "normal" section to
manifest.json. Usage: python 02_make_normal.py
"""
import hashlib
import json

import numpy as np
import pandas as pd

import subset_config as C  # noqa: E402
from lib import subset as dev  # noqa: E402

du = dev.du


def main():
    out = C.DEV
    R = du.normal_test_sample()
    R = R[R.hap.str.split(".").str[0].isin(C.DEV_PEOPLE)].reset_index(drop=True)
    haps = sorted(dev.load_bins(["hap_a"]).hap_a.unique())
    assert sorted(R.hap.unique()) == haps, (sorted(R.hap.unique()), haps)
    R.to_csv(out / "normal_regions.tsv", sep="\t", index=False)
    tr = du.Tracks()
    N = pd.concat([du.normal_bins(tr, r.hap, r.contig, r.start, r.end)
                   .assign(region=r.region, individual=r.individual, chrom=r.chrom, fold=r.fold)
                   for r in R.itertuples()], ignore_index=True)
    N = N[["region", "individual", "hap", "contig", "chrom", "start", "end", "fold", "k", "n", "n_q20", "mc", "mn",
           "A", "A_m", "confident"]]
    N.to_parquet(out / "normal.parquet", index=False)
    m = json.loads((out / "manifest.json").read_text())
    m["normal"] = dict(source=f"dataset {C.DX_RELEASE} normal_test_sample, haplotypes of DEV_PEOPLE",
                       chrom_folds=du.normal_folds(), regions=len(R), bins=len(N), confident=int(N.confident.sum()),
                       confident_meth=int((N.confident & np.isfinite(N.A_m)).sum()),
                       md5={f: hashlib.md5((out / f).read_bytes()).hexdigest()
                            for f in ("normal.parquet", "normal_regions.tsv")})
    (out / "manifest.json").write_text(json.dumps(m, indent=1))
    print(f"{len(R)} regions, {len(N)} bins ({N.confident.sum()} confident; with methylation "
          f"{(N.confident & np.isfinite(N.A_m)).sum()})", flush=True)
    print(N.groupby("hap").confident.mean().round(3).to_string(), flush=True)
    print(N[N.confident].groupby("fold").agg(regions=("region", "nunique"), bins=("A", "size"), A_mean=("A", "mean"),
                                              A_sd=("A", "std"), A_m_mean=("A_m", "mean")).round(3).to_string(),
          flush=True)


if __name__ == "__main__":
    main()
