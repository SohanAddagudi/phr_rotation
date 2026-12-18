#!/usr/bin/env python3
"""Step 2: the probe windows, and the model windows ("tiles") that cover every region.

Probe windows: 200 windows of 114,688 bp of ordinary DNA, drawn at random (seed 0) with the
location rules of the ordinary class (>= 1 Mb from chromosome ends, outside centromeres,
acrocentric short arms and PHRs), <= 5% segmental duplication, >= 95% uniquely mappable at k50 and
k100, and not overlapping any scored region or each other. The probe is fitted on them only; they
are never scored. They are the same for both models.

Tiles: output windows of the model (Enformer 114,688 bp, Borzoi 196,608 bp) laid on each region's
own 128 bp grid. A region shorter than one window gets one centred tile; a longer one gets
contiguous tiles, the last ending at the region's last full bin (bins covered twice are averaged
in step 3). The model's input is the tile plus context on both sides (Enformer 40,960 bp, Borzoi
163,840 bp); input past a chromosome end is N, and `frac_input_padded` records how much.

Env: phr_bench. Runtime: seconds with the covariate cache of step 1 (~2 min to rebuild it).
Reads:  P.FIRST/regions/regions.tsv and cache/; chromosome sizes; PHR BED and cytobands (P.PHRS).
Writes: P.FIRST/regions/regions_all.tsv (463 scored regions + 200 probe windows, with n_bins),
        P.FIRST/enformer/tiles.tsv, P.FIRST/borzoi/tiles.tsv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ft_common as K  # noqa: E402
import ft_config as C  # noqa: E402

rng = np.random.default_rng(C.SEED)
sizes = K.chrom_sizes()
acen = K.centromeres()
phr_by = K.all_phrs_by_chrom()


def interior_ok(c, s, e):
    """Ordinary/segdup location rules: >= 1 Mb from ends, not centromere, not acro short arm, no PHR."""
    if c not in C.CHROMS or s < C.END_BUFFER or e > sizes[c] - C.END_BUFFER:
        return False
    if c in acen.index:
        a = acen.loc[c]
        if s < a.end and e > a.start:
            return False
        if c in C.ACRO and s < a.end:
            return False
    return not any(s < pe and e > ps for ps, pe in phr_by.get(c, []))


ev = pd.read_csv(C.REGIONS_TSV, sep="\t")
ev = ev[["region_id", "chr", "start", "end", "class"]].assign(role="eval")
taken = {c: list(zip(g.start, g.end)) for c, g in ev.groupby("chr")}

# ---------------------------------------------------------------- probe windows
print("sampling probe windows")
tracks = K.load_tracks(sizes)
chroms = [c for c in C.CHROMS]
w = np.array([sizes[c] for c in chroms], dtype=float)
probe = []
while len(probe) < C.N_PROBE:
    c = chroms[rng.choice(len(chroms), p=w / w.sum())]
    s = int(rng.integers(C.END_BUFFER, sizes[c] - C.END_BUFFER - C.PROBE_LEN)) // C.BIN * C.BIN
    e = s + C.PROBE_LEN
    if not interior_ok(c, s, e) or any(s < te and e > ts for ts, te in taken.get(c, [])):
        continue
    cov = K.window_covariates(tracks[c], sizes[c], np.array([s]), C.PROBE_LEN).iloc[0]
    if cov.sd_any > C.ORD_MAX_SD or cov.map_k50 < C.PROBE_MIN_MAP or cov.map_k100 < C.PROBE_MIN_MAP:
        continue
    taken.setdefault(c, []).append((s, e))
    probe.append(dict(region_id=f"PROBE{len(probe) + 1:03d}", chr=c, start=s, end=e,
                      **{"class": "probe"}, role="probe"))
probe = pd.DataFrame(probe)

regions = pd.concat([ev, probe], ignore_index=True)
regions["n_bins"] = (regions.end - regions.start) // C.BIN
regions.to_csv(C.REGIONS_ALL, sep="\t", index=False)
print(regions.groupby("role").size().to_string())

# ---------------------------------------------------------------- tiles, per model
for model, geo in C.MODELS.items():
    out_len, in_len = geo["out_len"], geo["in_len"]
    flank = (in_len - out_len) // 2
    tiles = []
    for r in regions.itertuples():
        span = r.n_bins * C.BIN
        if span <= out_len:          # one tile centred on the region, on the region's grid
            starts = [r.start - ((out_len - span) // (2 * C.BIN)) * C.BIN]
        else:                        # contiguous tiles; last one ends exactly at the last full bin
            starts = sorted(set(list(range(r.start, r.start + span - out_len, out_len))
                                + [r.start + span - out_len]))
        for s in starts:
            i0, i1 = s - flank, s + out_len + flank
            pad = max(0, -i0) + max(0, i1 - sizes[r.chr])
            tiles.append(dict(tile_id=len(tiles), region_id=r.region_id, chr=r.chr, out_start=s,
                              out_end=s + out_len, in_start=i0, in_end=i1, frac_input_padded=pad / in_len))
    tiles = pd.DataFrame(tiles)
    assert ((tiles.out_start - regions.set_index("region_id").loc[tiles.region_id].start.values) % C.BIN == 0).all()
    C.model_dir(model).mkdir(parents=True, exist_ok=True)
    tiles.to_csv(C.model_dir(model) / "tiles.tsv", sep="\t", index=False)
    print(f"{model}: {len(tiles)} tiles")
