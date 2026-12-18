#!/usr/bin/env python3
"""Step 4: the measured CHM13 Fiber-seq signal of every region at 128 bp bins.

The track is the percentage of fibers that are accessible (FIRE) at each base. Per bin: the mean
over the bin's 128 bases. Bases with no entry in the bigWig have no data and are left out of the
mean; a bin is missing (NaN) only if all 128 bases are missing, and such bins are not scored.
The track holds no read depth, so a 0 can mean "not accessible" or "few fibers".

Env: phr_bench. Runtime: < 1 min.
Reads:  P.FIRST/regions/regions_all.tsv, P.PUBLIC/fiberseq_chm13/all.percent.accessible.bw.
Writes: P.FIRST/truth/<region_id>.npy (one float32 per bin), for the scored regions and the probe
        windows; the same files serve both models.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyBigWig  # noqa: E402

import ft_config as C  # noqa: E402

C.TRUTH_DIR.mkdir(parents=True, exist_ok=True)
regions = pd.read_csv(C.REGIONS_ALL, sep="\t")
bw = pyBigWig.open(str(C.FIBERSEQ_BW))

for r in regions.itertuples():
    n = int(r.n_bins)
    v = bw.values(r.chr, r.start, r.start + n * C.BIN, numpy=True).reshape(n, C.BIN)
    with np.errstate(all="ignore"):
        truth = np.nanmean(v, 1)
    np.save(C.TRUTH_DIR / f"{r.region_id}.npy", truth.astype(np.float32))
print(f"wrote the measured signal of {len(regions)} regions")
