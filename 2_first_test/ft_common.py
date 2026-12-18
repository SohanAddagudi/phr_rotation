"""Helpers shared by the scripts of the first test.

Part 1 (steps 01-02): covariates of CHM13 in 100 bp bins (GC, repeats, genes, duplications,
mappability), cached per chromosome, and the covariates of any window from them.
Part 2 (steps 05-06): a region's model prediction and measured Fiber-seq, the probe's feature
columns, and the region table.
"""
import numpy as np
import pandas as pd

import ft_config as C


def chrom_sizes():
    return pd.read_csv(C.CHROM_SIZES, sep="\t", header=None, index_col=0)[1].to_dict()


# ---------------------------------------------------------------- covariate tracks (100 bp bins)
def cover(size, intervals):
    """Fraction of each 100 bp bin covered by the union of intervals."""
    m = np.zeros(size, dtype=bool)
    for s, e in intervals:
        m[s:e] = True
    nb = -(-size // C.COV_BIN)
    m = np.pad(m, (0, nb * C.COV_BIN - size))
    return m.reshape(nb, C.COV_BIN).mean(1).astype(np.float32)


def bb_intervals(bb, chrom, size, keep=None):
    ents = bb.entries(chrom, 0, size) or []
    return [(s, e) for s, e, rest in ents if keep is None or keep(rest)]


def build_tracks(chrom, size, tb, bbs):
    raw = np.frombuffer(tb.sequence(chrom).encode(), dtype=np.uint8)
    nb = -(-size // C.COV_BIN)
    pad = np.pad(raw, (0, nb * C.COV_BIN - size), constant_values=ord("N")).reshape(nb, C.COV_BIN)
    soft = pad >= ord("a")                     # lowercase = RepeatMasker/TRF soft-mask
    up = np.where(soft, pad - 32, pad)
    gc = ((up == ord("G")) | (up == ord("C"))).sum(1)
    acgt = (up != ord("N")).sum(1)
    tr = {"gc_bp": gc.astype(np.float32), "acgt_bp": acgt.astype(np.float32),
          "repeat": soft.mean(1).astype(np.float32)}
    frac = lambda rest: float(rest.split("\t")[20]) >= C.SD_MIN_ID   # fracMatch column
    tr["sd95"] = cover(size, bb_intervals(bbs["sd"], chrom, size, frac))
    tr["sd_any"] = cover(size, bb_intervals(bbs["sd"], chrom, size))
    tr["map_k100"] = cover(size, bb_intervals(bbs["k100"], chrom, size))
    tr["map_k50"] = cover(size, bb_intervals(bbs["k50"], chrom, size))
    genes = bbs["genes"].entries(chrom, 0, size) or []
    tr["gene_frac"] = cover(size, [(s, e) for s, e, _ in genes])
    tss = np.zeros(nb, dtype=np.float32)
    for s, e, rest in genes:
        pos = s if rest.split("\t")[2] == "+" else e - 1
        tss[pos // C.COV_BIN] = 1      # count unique TSS bins, not transcripts
    tr["tss"] = tss
    return tr


def load_tracks(sizes):
    """Prefix sums of every covariate track per chromosome (built once, then read from C.CACHE)."""
    import py2bit
    import pyBigWig
    C.CACHE.mkdir(parents=True, exist_ok=True)
    tb = py2bit.open(str(C.GENOME_2BIT), True)     # True: keep soft-masking
    bbs = {"sd": pyBigWig.open(str(C.SEDEF_BB)),
           "k100": pyBigWig.open(str(C.MAP_BB[100])),
           "k50": pyBigWig.open(str(C.MAP_BB[50])),
           "genes": pyBigWig.open(str(C.GENES_BB))}
    tracks = {}
    for c in C.CHROMS:
        f = C.CACHE / f"{c}.bin{C.COV_BIN}.npz"
        if not f.exists():
            print(f"  building covariate tracks for {c}", flush=True)
            np.savez(f, **build_tracks(c, sizes[c], tb, bbs))
        tr = dict(np.load(f))
        # prefix sums so any window's covariates are two lookups
        tracks[c] = {k: np.concatenate([[0.0], np.cumsum(v, dtype=np.float64)]) for k, v in tr.items()}
    return tracks


def window_covariates(cs, size, starts, L):
    """Covariates for windows [start, start+L) on one chromosome (bin-rounded)."""
    b0 = starts // C.COV_BIN
    b1 = np.maximum(b0 + 1, -(-(starts + L) // C.COV_BIN))
    tot = lambda k: cs[k][b1] - cs[k][b0]
    nbins = b1 - b0
    ends = starts + L
    dist_tel = np.minimum(starts, size - ends)
    return pd.DataFrame({
        "gc": tot("gc_bp") / np.maximum(tot("acgt_bp"), 1),
        "repeat": tot("repeat") / nbins,
        "gene_frac": tot("gene_frac") / nbins,
        "tss_per_100kb": tot("tss") / L * 1e5,
        "sd95": tot("sd95") / nbins,
        "sd_any": tot("sd_any") / nbins,
        "map_k100": tot("map_k100") / nbins,
        "map_k50": tot("map_k50") / nbins,
        "log10_dist_tel": np.log10(np.maximum(dist_tel, 1)),
    })


def centromeres():
    cyto = pd.read_csv(C.CYTOBANDS, sep="\t", header=None, names=["chr", "start", "end", "band", "stain"])
    return cyto[cyto.stain == "acen"].groupby("chr").agg(start=("start", "min"), end=("end", "max"))


def all_phrs_by_chrom():
    phr = pd.read_csv(C.PHR_BED_ALL, sep="\t", header=None, usecols=[0, 1, 2], names=["chr", "start", "end"])
    return {c: list(zip(g.start, g.end)) for c, g in phr.groupby("chr")}


# ---------------------------------------------------------------- predictions and truth
def feature_cols(model):
    """Columns of the stored predictions that the probe reads: the DNase and ATAC tracks, which is
    every stored column. The scripts still index with them, as the original run did: the indexing
    fixes the memory layout of the feature matrix, and with it the float32 rounding of the fit."""
    t = pd.read_csv(C.pred_dir(model) / "tracks.tsv", sep="\t").reset_index(drop=True)
    cols = np.flatnonzero(t.description.str.split(":").str[0].isin(C.FEATURES).to_numpy())
    assert len(cols) == len(t), "the stored predictions must hold only the probe's feature tracks"
    return cols


def load(model, region_id):
    """(prediction, truth) of one region: the model's DNase and ATAC tracks (bins x tracks) and the
    measured Fiber-seq per bin (% accessible; NaN where nothing was measured)."""
    pred = np.load(C.pred_dir(model) / f"{region_id}.npy").astype(np.float32)
    truth = np.load(C.TRUTH_DIR / f"{region_id}.npy")
    assert len(pred) == len(truth), region_id
    return pred, truth


def region_table():
    """Regions with the cluster used to bootstrap the class medians: subtelomere controls are
    resampled by chromosome arm (they may overlap each other), every other region on its own."""
    r = pd.read_csv(C.REGIONS_ALL, sep="\t")
    sizes = chrom_sizes()
    arm = [f"{c}_{'p' if s < sizes[c] / 2 else 'q'}" for c, s in zip(r.chr, r.start)]
    r["cluster"] = np.where(r["class"] == "subtelomere", arm, r.region_id)
    return r
