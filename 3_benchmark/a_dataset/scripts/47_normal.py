"""Step 47 (release 3.0.0): normal regions, ordinary single-copy DNA, with whole-chromosome folds and a fixed test sample.

The bins tables hold duplicated and allelic pairs only; release 3.0.0 adds the level of one copy in ordinary DNA.
From the genome-wide 2 kb tiles of every haplotype (step 44):
  clean tile   no duplicated (dup_bp) or unique-allelic (al_bp) bases, no gap bases, not an acrocentric short arm
               (acro_p), no fold's exclusion bit (exclude_train_folds == 0), fibers present, on chr1-22
  region       NORMAL_TILES consecutive clean full tiles (114,688 bp = 896 bins of 128 bp) on a grid of that size from
               the contig start, whose +-NORMAL_BUFFER bp hold no tile with duplicated, allelic or excluded bases (the
               dataset's 100 kb rule for allelic loci; model input context also stays clear of held-out families)
  folds        whole autosomes, largest first (CHM13 lengths) into the fold with the fewest bases: one locus is in one
               fold in every person, and a region is never a copy of another fold's region (they are single-copy)
  test sample  NORMAL_SAMPLE regions per haplotype and fold, drawn at random (NORMAL_SEED): the fixed evaluation set
               (all eligible regions of fold k are test for fold k; the sample keeps model cost bounded)
Per-bin targets come from the tracks (dataset_utils.normal_bins, the bins' definitions of A and A_m); a bin is
confident with mean fiber depth >= NORMAL_MIN_DEPTH (no MAPQ rule: on a diploid assembly identical haplotype stretches
get MAPQ 0). There are no fiber halves, so normal bins have no noise-corrected metric.
Outputs ($DATA/v2/genomewide/normal/, seen as dataset/genomewide/normal): folds.tsv, regions/<hap>.parquet,
test_sample.tsv; dataset metadata.v3.0.0.json (metadata.json + release 3.0.0; metadata.json is left as is), README.md
and dataset_utils.py; results/47_normal_summary.tsv
Usage: python 47_normal.py [workers]
"""
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import dx2
import dataset_utils as du

du.HERE, du.NORMAL_DIR = dx2.OUT, dx2.OUT / "genomewide" / "normal"     # this module, read against the dataset
OUT = dx2.NORMAL
REGION = dx2.NORMAL_TILES * dx2.TILE
BUF = -(-dx2.NORMAL_BUFFER // dx2.TILE)          # buffer in whole tiles (rounded up)
COLS = ["individual", "hap", "contig", "chrom", "start", "end", "n_bp", "n", "dup_bp", "al_bp", "acro_p",
        "exclude_train_folds"]


def chrom_folds():
    sizes = pd.read_csv(dx2.CHM13_SIZES, sep="\t", header=None,
                        index_col=0)[1]
    load, out = np.zeros(dx2.N_FOLDS), {}
    for c in sorted(dx2.NORMAL_CHROMS, key=lambda c: -sizes[c]):
        k = int(np.argmin(load))
        out[c] = k
        load[k] += sizes[c]
    return out


def starts(t):
    """Grid starts (tile index) of the eligible regions of one contig's tiles (sorted, on the 2 kb grid)."""
    clean = ((t.dup_bp == 0) & (t.al_bp == 0) & (t.n_bp == 0) & ~t.acro_p & (t.exclude_train_folds == 0)
             & (t.n > 0) & (t.end - t.start == dx2.TILE)).to_numpy()
    bad = ((t.dup_bp > 0) | (t.al_bp > 0) | (t.exclude_train_folds != 0)).to_numpy()
    cc, cb = np.r_[0, np.cumsum(clean)], np.r_[0, np.cumsum(bad)]
    i = np.arange(0, len(t) - dx2.NORMAL_TILES + 1, dx2.NORMAL_TILES)
    i = i[(i >= BUF) & (i + dx2.NORMAL_TILES + BUF <= len(t))]
    j = i + dx2.NORMAL_TILES
    return i[(cc[j] - cc[i] == dx2.NORMAL_TILES) & (cb[j + BUF] - cb[i - BUF] == 0)]


def one(args):
    hap, folds = args
    t = du.load_tiles([hap], COLS)
    t = t[t.chrom.isin(folds)]
    rows = []
    for c, g in t.groupby("contig", sort=True):
        g = g.sort_values("start").reset_index(drop=True)
        assert (g.start.to_numpy() == dx2.TILE * np.arange(len(g))).all(), f"{hap} {c}: tiles off the 2 kb grid"
        for i in starts(g):
            rows.append((g.individual.iloc[0], hap, c, g.chrom.iloc[0], int(i) * dx2.TILE))
    R = pd.DataFrame(rows, columns=["individual", "hap", "contig", "chrom", "start"])
    R["end"] = R.start + REGION
    R["fold"] = R.chrom.map(folds).astype(np.int8)
    R.insert(0, "region", R.hap + "|" + R.contig + "|" + R.start.astype(str))
    R.to_parquet(OUT / "regions" / f"{hap}.parquet", index=False)
    clean_mb = len(t) * dx2.TILE / 1e6
    return dict(hap=hap, autosome_mb=round(clean_mb, 1), regions=len(R), region_mb=round(len(R) * REGION / 1e6, 1),
                **{f"regions_fold{k}": int((R.fold == k).sum()) for k in range(dx2.N_FOLDS)})


def main():
    assert (du.NORMAL_MIN_DEPTH, du.BIN) == (dx2.NORMAL_MIN_DEPTH, 128)
    assert REGION == 896 * 128
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    (OUT / "regions").mkdir(parents=True, exist_ok=True)
    folds = chrom_folds()
    pd.DataFrame({"chrom": list(folds), "fold": list(folds.values())}).to_csv(OUT / "folds.tsv", sep="\t", index=False)
    haps = [h for p in dx2.PEOPLE for h in dx2.haps(p)]
    with ProcessPoolExecutor(workers) as ex:
        S = pd.DataFrame(list(ex.map(one, [(h, folds) for h in haps])))
    rng = np.random.default_rng(dx2.NORMAL_SEED)
    sample = []
    for h in haps:
        R = pd.read_parquet(OUT / "regions" / f"{h}.parquet")
        for k in range(dx2.N_FOLDS):
            rk = R[R.fold == k]
            assert len(rk) >= dx2.NORMAL_SAMPLE, f"{h} fold {k}: {len(rk)} regions"
            sample.append(rk.iloc[np.sort(rng.choice(len(rk), dx2.NORMAL_SAMPLE, replace=False))])
    T = pd.concat(sample, ignore_index=True)
    tr = du.Tracks()
    conf = [du.normal_bins(tr, r.hap, r.contig, r.start, r.end).confident.mean() for r in T.itertuples()]
    T["confident_frac"] = np.round(conf, 4)
    T.to_csv(OUT / "test_sample.tsv", sep="\t", index=False)
    S = S.merge(T.groupby("hap").confident_frac.mean().rename("sample_confident_frac").reset_index(), on="hap")
    S.to_csv(dx2.RES / "47_normal_summary.tsv", sep="\t", index=False)
    meta = json.loads((dx2.OUT / "metadata.json").read_text())
    meta.update(dataset_version=dx2.NORMAL_RELEASE, previous_release=meta["dataset_version"])
    meta["normal"] = dict(
        definition="114,688 bp regions of chr1-22 single-copy DNA (2 kb tiles without duplicated, unique-allelic, gap "
                   "or fold-excluded bases; acrocentric short arms out), +-buffer clear of duplicated / allelic / "
                   "excluded tiles; folds = whole autosomes; targets per 128 bp bin from the tracks (normal_bins)",
        parameters=dict(region_tiles=dx2.NORMAL_TILES, region_bp=REGION, buffer_bp=dx2.NORMAL_BUFFER,
                        chroms=dx2.NORMAL_CHROMS, sample_per_hap_fold=dx2.NORMAL_SAMPLE, seed=dx2.NORMAL_SEED,
                        min_depth=dx2.NORMAL_MIN_DEPTH, min_cpg_calls=du.MIN_CPG_CALLS),
        chrom_folds=folds, regions=int(S.regions.sum()), region_mb=float(S.region_mb.sum()),
        regions_by_fold={k: int(S[f"regions_fold{k}"].sum()) for k in range(dx2.N_FOLDS)},
        test_sample=dict(regions=len(T), confident_frac=float(T.confident_frac.mean())))
    (dx2.OUT / f"metadata.v{dx2.NORMAL_RELEASE}.json").write_text(json.dumps(meta, indent=1, default=str))
    shutil.copy(dx2.PROJ / "scripts" / "dataset_utils.py", dx2.OUT / "dataset_utils.py")
    shutil.copy(dx2.PROJ / "DATASET.md", dx2.OUT / "README.md")
    pd.set_option("display.width", 200)
    print(S.to_string(index=False), flush=True)
    print(f"folds: {folds}\n{int(S.regions.sum())} regions ({S.region_mb.sum():.0f} Mb); test sample {len(T)} regions, "
          f"{T.confident_frac.mean():.3f} of bins confident", flush=True)


if __name__ == "__main__":
    main()
