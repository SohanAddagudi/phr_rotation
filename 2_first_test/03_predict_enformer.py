#!/usr/bin/env python3
"""Step 3 (Enformer, GPU): predicted DNase and ATAC tracks of every region at 128 bp bins.

  python 03_predict_enformer.py            # predict the missing tiles, then write the per-region arrays
  python 03_predict_enformer.py --check    # print the inputs and what exists, then exit (no GPU)

- Official Enformer SavedModel (TF-Hub deepmind/enformer/1).
- Input: 196,608 bp of uppercase CHM13 sequence centred on each tile's output window, one-hot
  A/C/G/T (N = all zeros), placed in the middle of the SavedModel's 393,216 bp input (the outer
  98,304 bp on each side do not affect the output).
- Forward and reverse complement are averaged (the reverse-complement output flipped back).
- Kept: the 684 DNase and ATAC tracks of the human head, the features of the Fiber-seq probe.
- Bins covered by two tiles are averaged.
- Nothing is done when every per-region array exists. Otherwise resumable: finished tiles are
  recorded in pred/tiles_done.npy (the tile cache pred/tiles.f16.npy, 1.3 GB, can be deleted once
  the per-region arrays are written).

Env: phr_enformer (TensorFlow 2.17, GPU). Runtime: ~20 min on one A30 GPU (1,030 tiles, ~1.2 s each).
Reads:  P.FIRST/regions/regions_all.tsv, P.FIRST/enformer/tiles.tsv, the CHM13 2bit, the
        Enformer SavedModel and its track list (P.PUBLIC).
Writes: P.FIRST/enformer/pred/<region_id>.npy (bins x 684 tracks, float16), pred/tracks.tsv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402,F401

import argparse  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ft_common as K  # noqa: E402
import ft_config as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--check", action="store_true", help="print inputs and existing outputs, then exit")
args = ap.parse_args()

MODEL = "enformer"
OUT_LEN, IN_LEN = C.MODELS[MODEL]["out_len"], C.MODELS[MODEL]["in_len"]
OUT_BINS = OUT_LEN // C.BIN
PRED = C.pred_dir(MODEL)
tiles = pd.read_csv(C.model_dir(MODEL) / "tiles.tsv", sep="\t")
regions = pd.read_csv(C.REGIONS_ALL, sep="\t")
sizes = K.chrom_sizes()

# ---------------------------------------------------------------- tracks to keep
tg = pd.read_csv(C.ENFORMER_TARGETS, sep="\t")
tg["assay"] = tg.description.str.split(":").str[0]
keep = tg[tg.assay.isin(C.FEATURES)].copy()
keep_idx = keep["index"].to_numpy()
missing = [rid for rid in regions.region_id if not (PRED / f"{rid}.npy").exists()]

if args.check:
    for name, f in [("tiles", C.model_dir(MODEL) / "tiles.tsv"), ("regions", C.REGIONS_ALL),
                    ("genome", C.GENOME_2BIT), ("model", C.ENFORMER_MODEL / "saved_model.pb"),
                    ("track list", C.ENFORMER_TARGETS), ("predictions", PRED)]:
        print(f"{name:12s} {f}  {'ok' if f.exists() else 'MISSING'}")
    print(f"{len(tiles)} tiles, {len(regions)} regions, {len(keep_idx)} of {len(tg)} tracks kept")
    if (PRED / "tracks.tsv").exists():
        same = pd.read_csv(PRED / "tracks.tsv", sep="\t")["index"].tolist() == keep_idx.tolist()
        print("pred/tracks.tsv lists the same tracks:", same)
    print(f"per-region predictions present: {len(regions) - len(missing)} of {len(regions)}")
    sys.exit(0)
if not missing:
    print(f"all {len(regions)} per-region predictions exist - nothing to do")
    sys.exit(0)

import py2bit  # noqa: E402
import tensorflow as tf  # noqa: E402

PRED.mkdir(parents=True, exist_ok=True)
keep.to_csv(PRED / "tracks.tsv", sep="\t", index=False)
print(f"keeping {len(keep_idx)} of {len(tg)} tracks")

# ---------------------------------------------------------------- tile predictions
tile_file = PRED / "tiles.f16.npy"
done_file = PRED / "tiles_done.npy"
shape = (len(tiles), OUT_BINS, len(keep_idx))
arr = (np.lib.format.open_memmap(tile_file, mode="r+") if tile_file.exists()
       else np.lib.format.open_memmap(tile_file, mode="w+", dtype=np.float16, shape=shape))
assert arr.shape == shape
done = np.load(done_file) if done_file.exists() else np.zeros(len(tiles), dtype=bool)

LUT = np.full(256, 4, dtype=np.int64)
for i, b in enumerate(b"ACGT"):
    LUT[b] = i
EYE = np.vstack([np.eye(4, dtype=np.float32), np.zeros((1, 4), dtype=np.float32)])   # row 4 = N
tb = py2bit.open(str(C.GENOME_2BIT))
off = (C.ENFORMER_MODEL_IN - IN_LEN) // 2


def one_hot(t):
    c, i0, i1 = str(t.chr), int(t.in_start), int(t.in_end)     # py2bit needs plain Python types
    s = np.full(IN_LEN, ord("N"), dtype=np.uint8)
    a, b = max(i0, 0), min(i1, sizes[c])
    s[a - i0:b - i0] = np.frombuffer(tb.sequence(c, a, b).upper().encode(), np.uint8)
    x = np.zeros((C.ENFORMER_MODEL_IN, 4), dtype=np.float32)
    x[off:off + IN_LEN] = EYE[LUT[s]]
    return x


todo = np.flatnonzero(~done)
print(f"{len(todo)} of {len(tiles)} tiles to predict on {tf.config.list_physical_devices('GPU')}")
if len(todo):
    model = tf.saved_model.load(str(C.ENFORMER_MODEL)).model
    t0 = time.time()
    for n, i in enumerate(range(0, len(todo), C.ENFORMER_BATCH_TILES)):
        idx = todo[i:i + C.ENFORMER_BATCH_TILES]
        x = np.stack([one_hot(tiles.iloc[j]) for j in idx])
        xx = np.concatenate([x, x[:, ::-1, ::-1]])              # forward + reverse complement
        y = model.predict_on_batch(tf.constant(xx))["human"].numpy()[:, :, keep_idx]
        fw, rc = y[:len(idx)], y[len(idx):, ::-1]
        arr[idx] = ((fw + rc) / 2).astype(np.float16)
        done[idx] = True
        if n % 25 == 0:
            arr.flush()
            np.save(done_file, done)
            el = time.time() - t0
            print(f"  {done.sum()}/{len(tiles)} tiles, {el / (i + len(idx)):.2f} s/tile", flush=True)
    arr.flush()
    np.save(done_file, done)

# ---------------------------------------------------------------- per-region arrays
assert done.all(), "not all tiles predicted"
reg = regions.set_index("region_id")
for rid, g in tiles.groupby("region_id"):
    n = int(reg.loc[rid, "n_bins"])
    acc = np.zeros((n, len(keep_idx)), dtype=np.float64)
    cnt = np.zeros(n)
    for t in g.itertuples():
        b0 = (t.out_start - int(reg.loc[rid, "start"])) // C.BIN
        lo, hi = max(0, b0), min(n, b0 + OUT_BINS)
        acc[lo:hi] += arr[t.tile_id, lo - b0:hi - b0].astype(np.float64)
        cnt[lo:hi] += 1
    assert (cnt > 0).all(), rid
    np.save(PRED / f"{rid}.npy", (acc / cnt[:, None]).astype(np.float16))
print(f"wrote {tiles.region_id.nunique()} per-region prediction arrays")
