#!/usr/bin/env python3
"""Step 3 (Borzoi, GPU): predicted DNase and ATAC tracks of every region at 128 bp bins.

  python 03_predict_borzoi.py --part 0     # one worker per GPU (run.sh starts one per GPU)
  python 03_predict_borzoi.py --assemble   # after all workers: per-region arrays (no GPU)
  python 03_predict_borzoi.py --check      # print the inputs and what exists, then exit (no GPU)

Workers share the tiles through a work queue: each claims the next unfinished tile by atomically
creating pred/claims/<tile_id> (run.sh clears stale claims before starting), so faster GPUs take
more tiles. Finished tiles are recorded per worker in pred/tiles_done_part<i>.npy.

- Official Borzoi human models, all 4 replicates (calico/borzoi; baskerville SeqNN, params_pred.json).
- Input: 524,288 bp of uppercase CHM13 sequence centred on each tile's output window, one-hot
  A/C/G/T (N = all zeros).
- Reverse complement via baskerville's build_ensemble(rc=True); forward and reverse complement are
  averaged in the model's transformed space (as build_ensemble does), then untransformed.
- Output: the central 6,144 x 32 bp bins (Borzoi's training window) of the 16,352 predicted.
- Each replicate's output is untransformed to coverage exactly as the official Borzoi notebooks
  do for the published models (`untransform_old`, = baskerville dataset.untransform_preds1):
  divide by `scale`; above `clip_soft` c, y -> (y - c)^2 + c; `*_sqrt` tracks -> y^(4/3).
  Replicates are then averaged and 32 bp bins averaged to 128 bp.
- Kept: the 674 DNase and 232 ATAC tracks (all unstranded), the features of the Fiber-seq probe.
- Bins covered by two tiles are averaged.
- Nothing is done when every per-region array exists. Otherwise resumable: tiles finished by any
  worker are skipped (the tile cache pred/tiles.f32.npy, 4.5 GB, can be deleted once the per-region
  arrays are written).

Env: phr_borzoi (TensorFlow 2.15, GPU, baskerville at a pinned commit; see the README).
Runtime: ~1 h on two A30 GPUs (807 tiles, ~7 s per tile per GPU).
Reads:  P.FIRST/regions/regions_all.tsv, P.FIRST/borzoi/tiles.tsv, the CHM13 2bit, the Borzoi
        weights, params_pred.json and track list (P.PUBLIC).
Writes: P.FIRST/borzoi/pred/<region_id>.npy (bins x 906 tracks, float32), pred/tracks.tsv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402,F401

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ft_common as K  # noqa: E402
import ft_config as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--part", type=int, default=0)
ap.add_argument("--assemble", action="store_true")
ap.add_argument("--check", action="store_true", help="print inputs and existing outputs, then exit")
args = ap.parse_args()

MODEL = "borzoi"
OUT_LEN, IN_LEN = C.MODELS[MODEL]["out_len"], C.MODELS[MODEL]["in_len"]
OUT_BINS = OUT_LEN // C.BIN
PRED = C.pred_dir(MODEL)
tiles = pd.read_csv(C.model_dir(MODEL) / "tiles.tsv", sep="\t")
regions = pd.read_csv(C.REGIONS_ALL, sep="\t")
sizes = K.chrom_sizes()

# ---------------------------------------------------------------- tracks to keep
tg = pd.read_csv(C.BORZOI_TARGETS, sep="\t", index_col=0)
tg["assay"] = tg.description.str.split(":").str[0]
keep = tg[tg.assay.isin(C.FEATURES)]
keep_idx = keep.index.to_numpy()
assert (tg.strand_pair[keep_idx].to_numpy() == keep_idx).all(), "the kept tracks must be unstranded"
slice_pair = np.arange(len(keep_idx), dtype="int32")     # every kept track is its own strand partner
kt = tg.loc[keep_idx]
scale = kt.scale.to_numpy(np.float32)
clip_soft = kt.clip_soft.to_numpy(np.float32)
sqrt_mask = kt.sum_stat.str.contains("_sqrt").to_numpy()
feats = kt[["identifier", "description", "assay"]].rename_axis("index").reset_index()
NF = len(feats)
missing = [rid for rid in regions.region_id if not (PRED / f"{rid}.npy").exists()]

if args.check:
    for name, f in [("tiles", C.model_dir(MODEL) / "tiles.tsv"), ("regions", C.REGIONS_ALL),
                    ("genome", C.GENOME_2BIT), ("params", C.BORZOI_PARAMS), *[("weights", w) for w in C.BORZOI_WEIGHTS],
                    ("track list", C.BORZOI_TARGETS), ("predictions", PRED)]:
        print(f"{name:12s} {f}  {'ok' if f.exists() else 'MISSING'}")
    print(f"{len(tiles)} tiles, {len(regions)} regions, {NF} of {len(tg)} tracks kept")
    if (PRED / "tracks.tsv").exists():
        same = pd.read_csv(PRED / "tracks.tsv", sep="\t")["index"].tolist() == keep_idx.tolist()
        print("pred/tracks.tsv lists the same tracks:", same)
    print(f"per-region predictions present: {len(regions) - len(missing)} of {len(regions)}")
    sys.exit(0)
if not missing:
    print(f"all {len(regions)} per-region predictions exist - nothing to do")
    sys.exit(0)


def to_features(y):
    """(6144 x tracks) coverage at 32 bp -> (1536 x tracks) at 128 bp."""
    return y.reshape(OUT_BINS, C.BIN // C.BORZOI_BIN, -1).mean(1)


PRED.mkdir(parents=True, exist_ok=True)
tile_file = PRED / "tiles.f32.npy"
shape = (len(tiles), OUT_BINS, NF)
if not tile_file.exists():
    if args.part == 0 or args.assemble:
        feats.to_csv(PRED / "tracks.tsv", sep="\t", index=False)
        np.lib.format.open_memmap(tile_file, mode="w+", dtype=np.float32, shape=shape).flush()
    else:                                              # let part 0 create the shared file
        while not tile_file.exists():
            time.sleep(5)
        time.sleep(5)
arr = np.lib.format.open_memmap(tile_file, mode="r+")
assert arr.shape == shape

if not args.assemble:
    import py2bit
    import tensorflow as tf
    from baskerville import seqnn

    done_file = PRED / f"tiles_done_part{args.part}.npy"
    done = np.load(done_file) if done_file.exists() else np.zeros(len(tiles), dtype=bool)
    done_any = np.any([np.load(PRED / f) for f in os.listdir(PRED)
                       if f.startswith("tiles_done_part")] + [done], axis=0)
    todo = np.flatnonzero(~done_any)
    claims = PRED / "claims"
    claims.mkdir(exist_ok=True)

    def claim(i):
        try:
            os.close(os.open(claims / str(i), os.O_CREAT | os.O_EXCL))
            return True
        except FileExistsError:
            return False

    print(f"worker {args.part}: {len(todo)} of {len(tiles)} tiles left, shared with other workers, on "
          f"{tf.config.list_physical_devices('GPU')}; {NF} tracks", flush=True)

    params = json.load(open(C.BORZOI_PARAMS))["model"]
    models = []
    for w in C.BORZOI_WEIGHTS:
        m = seqnn.SeqNN(params)
        m.restore(str(w), 0)
        m.build_slice(keep_idx)
        m.strand_pair.append(slice_pair)
        m.build_ensemble(True, [0])                    # forward + reverse complement
        models.append(m)
    c0 = C.BORZOI_CENTER_OFFSET
    c1 = c0 + OUT_LEN // C.BORZOI_BIN

    LUT = np.full(256, 4, dtype=np.int64)
    for i, b in enumerate(b"ACGT"):
        LUT[b] = i
    EYE = np.vstack([np.eye(4, dtype=np.float32), np.zeros((1, 4), dtype=np.float32)])
    tb = py2bit.open(str(C.GENOME_2BIT))

    def one_hot(t):
        c, i0, i1 = str(t.chr), int(t.in_start), int(t.in_end)
        s = np.full(IN_LEN, ord("N"), dtype=np.uint8)
        a, b = max(i0, 0), min(i1, sizes[c])
        s[a - i0:b - i0] = np.frombuffer(tb.sequence(c, a, b).upper().encode(), np.uint8)
        return EYE[LUT[s]][None]

    def untransform(y):
        y = y / scale
        y = np.where(y > clip_soft, (y - clip_soft) ** 2 + clip_soft, y)
        y[:, sqrt_mask] = y[:, sqrt_mask] ** (4.0 / 3.0)
        return y

    def checkpoint():
        """Persist predictions and done flags (safe to interrupt after this)."""
        arr.flush()
        np.save(done_file, done)

    t0 = time.time()
    n = 0
    for i in todo:
        if not claim(i):
            continue
        n += 1
        x = tf.constant(one_hot(tiles.iloc[i]))
        reps = [untransform(m.ensemble(x, training=False).numpy()[0, c0:c1].astype(np.float32)) for m in models]
        arr[i] = to_features(np.mean(reps, axis=0))
        done[i] = True
        if n % 20 == 0:
            checkpoint()
            print(f"  worker {args.part}: {n} tiles, {(time.time() - t0) / n:.2f} s/tile", flush=True)
    checkpoint()
    print(f"  worker {args.part}: finished, {n} tiles this run", flush=True)
else:
    # ------------------------------------------------------------ per-region arrays
    parts = sorted(f for f in os.listdir(PRED) if f.startswith("tiles_done_part"))
    done = np.any([np.load(PRED / f) for f in parts], axis=0)
    assert done.all(), f"{(~done).sum()} tiles not predicted"
    reg = regions.set_index("region_id")
    for rid, g in tiles.groupby("region_id"):
        nb = int(reg.loc[rid, "n_bins"])
        acc = np.zeros((nb, NF), dtype=np.float64)
        cnt = np.zeros(nb)
        for t in g.itertuples():
            b0 = (t.out_start - int(reg.loc[rid, "start"])) // C.BIN
            lo, hi = max(0, b0), min(nb, b0 + OUT_BINS)
            acc[lo:hi] += arr[t.tile_id, lo - b0:hi - b0]
            cnt[lo:hi] += 1
        assert (cnt > 0).all(), rid
        np.save(PRED / f"{rid}.npy", (acc / cnt[:, None]).astype(np.float32))
    print(f"wrote {tiles.region_id.nunique()} per-region prediction arrays")
