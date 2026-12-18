"""Helpers for the paralog / allelic copy-difference dataset (v2). Copied into the dataset folder by 30_compile.py.

    import dataset_utils as du
    bins = du.load_bins(cols=[...])                      # pandas DataFrame (current release: bins.v2.1.0.parquet;
                                                         # version="2.0.0" reads bins.parquet as built)
    train, test = du.split(bins, fold=2)                 # family folds
    train, test = du.split(bins, fold=2, person="HG01358")   # held-out person AND held-out families
    w = du.weights(test)                                 # family weights: every family counts equally
    r = du.noise_corrected_r(pred_diff, test, weights=w) # copy-difference r against the noise-free truth
    fr = du.family_averaged(pred_diff, test)             # the same, averaged with equal weight per family

Split rules (encode them once here so every run uses the same ones):
  test of fold k   fold_a == fold_b == k, not exclude_test (masked bridge segments, leaking windows), and by default
                   confident (fibers confidently placed in both copies, split halves present)
  train of fold k  fold_a != k and fold_b != k, not masked, not exclude_train_folds bit k (unique allelic loci near or
                   near-identical to fold-k families), and by default confident
  person p         additionally test only bins of person p and train only bins of other people, so neither the
                   person's genome nor the held-out families were seen in training
A bin whose two copies are in different folds (an older-tier pair between two families) is used in neither side of
those folds. Genome-wide training data (e.g. Enformer / Borzoi windows) must drop leakage/model_windows.tsv rows whose
drop_folds has bit k set, or any window overlapping leakage/genome_<genome>_fold<k>.bed by >= 1 kb.

Counts (binomial targets) and base resolution (phase D; needs pyBigWig):
    c = du.load_counts()                                 # bins_counts.parquet, row for row with the bins:
                                                         # kA/nA (FIRE fiber-bases), nqA, mcA/mnA, lenA, same for B
    T = du.Tracks()
    k, n = T.window(hap, contig, start, end, ["k", "n"])  # per-base counts (int arrays), any window
    a, b = T.pair_windows(bins_row, counts_row)           # per-base k/n of both copies, centred on the bin (B rc'd)
    tiles = du.load_tiles(haps=["HG002.1"])              # genome-wide 2 kb tiles of the assemblies with counts
    train = du.genomewide_train(tiles, fold=2)           # tiles usable to train fold 2 (no fold-2 held-out sequence)
Genome-wide windows other than the tiles: drop a window from fold k's training if it overlaps
genomewide/exclusions/<hap>.parquet rows of fold k by >= 1 kb (du.exclusion_overlap).
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


BINS = {"2.0.0": "bins.parquet", "2.1.0": "bins.v2.1.0.parquet",       # release -> bins table (README: Changelog)
        "3.0.0": "bins.v2.1.0.parquet",                                 # 3.0.0 adds normal regions; bins unchanged
        "4.0.0": "bins.v2.1.0.parquet",                                 # 4.0.0 adds normal split halves and pairs
        "5.0.0": "bins.v2.1.0.parquet"}                                 # 5.0.0 adds modalities (bins_modalities)
PAIRS = {"2.0.0": "pairs.tsv", "2.1.0": "pairs.v2.1.0.tsv", "3.0.0": "pairs.v2.1.0.tsv", "4.0.0": "pairs.v2.1.0.tsv",
         "5.0.0": "pairs.v2.1.0.tsv"}
BINS["6.0.0"], PAIRS["6.0.0"] = "bins.v6.0.0.parquet", "pairs.v6.0.0.tsv"   # 6.0.0: 26 people, rebuilt in its own folder
# A dataset folder holds one build: v2's (releases 2.0.0-5.0.0) or v6's (6.0.0, every step rebuilt with 4 more people).
CURRENT = "6.0.0" if (HERE / BINS["6.0.0"]).exists() else "5.0.0"


def load_bins(cols=None, filters=None, version=CURRENT):
    return pd.read_parquet(HERE / BINS[version], columns=cols, filters=filters)


def load_pairs(version=CURRENT):
    return pd.read_csv(HERE / PAIRS[version], sep="\t", low_memory=False)


def load_seq():
    return np.load(HERE / "seq.npy", mmap_mode="r")


def window(seq, centre, rc=False, width=2048):
    """One-hot-ready uint8 window (A,C,G,T,N = 0..4) centred on centre; rc: reverse complement."""
    w = np.asarray(seq[centre - width // 2: centre + width // 2])
    return (np.where(w < 4, 3 - w, 4)[::-1]).astype(np.uint8) if rc else w


def split(bins, fold, person=None, confident_only=True, kinds=None):
    """Boolean masks (train, test) for fold k (and held-out person)."""
    b = bins
    ok = ~b["masked"].astype(bool)
    if confident_only:
        ok &= b["confident"].astype(bool)
    if kinds is not None:
        ok &= b["kind"].isin(kinds)
    test = ok & (b["fold_a"] == fold) & (b["fold_b"] == fold) & ~b["exclude_test"].astype(bool)
    excluded = ((b["exclude_train_folds"].to_numpy(np.int64) >> fold) & 1) == 1
    train = ok & (b["fold_a"] != fold) & (b["fold_b"] != fold) & ~excluded
    if person is not None:
        test &= b["individual"] == person
        train &= b["individual"] != person
    return train.values, test.values


def weights(bins):
    """Per-bin family weights (bin_weight: every family's confident bins sum to 1 over the whole dataset).
    Within a subset, renormalize so every family present counts equally."""
    w = bins["bin_weight"].to_numpy(float)
    fam = bins["family_a"].to_numpy()
    tot = pd.Series(w).groupby(fam).transform("sum").to_numpy()
    return np.where(tot > 0, w / np.where(tot > 0, tot, 1), 0.0)


def noise_corrected_r(pred_diff, bins, weights=None, sfx=""):
    """Weighted correlation of a predicted copy difference with the TRUE copy difference (dupli_pred's estimator).

    truth t = (dh1 + dh2) / 2 (split-averaged half differences); reliable (true) variance
    V = mean(dd) - mean(dh1) mean(dh2), where dd is the per-split product of independent half differences, so
    noise cancels; r = cov(pred, t) / sqrt(var(pred) V). r = 1 means all reliable variance is explained.
    sfx='_m' scores CpG methylation instead of FIRE."""
    w = np.ones(len(bins)) if weights is None else np.asarray(weights, float)
    p = np.asarray(pred_diff, float)
    h1, h2, dd = (bins[c + sfx].to_numpy(float) for c in ("dh1", "dh2", "dd"))
    ok = np.isfinite(p) & np.isfinite(h1) & np.isfinite(h2) & np.isfinite(dd) & (w > 0)
    if not ok.any():
        return np.nan
    w, p, h1, h2, dd = w[ok] / w[ok].sum(), p[ok], h1[ok], h2[ok], dd[ok]
    t = (h1 + h2) / 2
    mp, mt = (w * p).sum(), (w * t).sum()
    cov = (w * p * t).sum() - mp * mt
    vp = (w * p * p).sum() - mp * mp
    V = (w * dd).sum() - (w * h1).sum() * (w * h2).sum()
    return cov / np.sqrt(vp * V) if vp > 0 and V > 0 else np.nan


def family_averaged(pred, bins, metric=noise_corrected_r, min_bins=20):
    """metric(pred_family, bins_family) per family (family_a), averaged with equal weight per family."""
    pred = np.asarray(pred)
    vals = [metric(pred[ix], bins.iloc[ix]) for _, ix in bins.groupby("family_a").indices.items() if len(ix) >= min_bins]
    vals = np.array(vals, float)
    return float(np.nanmean(vals)) if len(vals) else np.nan


# ---------------------------------------------------------------- phase D: counts, per-base tracks, genome-wide tiles
DENSE = ("k", "n", "n_q20")


def load_counts(cols=None):
    """bins_counts.parquet: per-bin sums of the per-base counts, in bins.parquet row order."""
    return pd.read_parquet(HERE / "bins_counts.parquet", columns=cols)


class Tracks:
    """Per-base Fiber-seq counts of every haplotype (tracks/<hap>/: k.bw, n.bw, n_q20.bw, cpg.parquet).
    k of n fibers have a FIRE element over the base; n_q20 fibers come from MAPQ >= 20 reads; mc of mn CpG calls are
    methylated (0 where the base has no call). Coordinates: the haplotype assembly (0-based, half-open)."""

    def __init__(self):
        self._bw, self._cpg = {}, {}

    def _open(self, hap, t):
        import pyBigWig
        if (hap, t) not in self._bw:
            self._bw[(hap, t)] = pyBigWig.open(str(HERE / "tracks" / hap / f"{t}.bw"))
        return self._bw[(hap, t)]

    def _cpg_contig(self, hap, contig):
        if (hap, contig) not in self._cpg:
            d = pd.read_parquet(HERE / "tracks" / hap / "cpg.parquet", filters=[("contig", "=", contig)])
            self._cpg[(hap, contig)] = (d.pos.to_numpy(np.int64), d.mc.to_numpy(np.int64), d.mn.to_numpy(np.int64))
        return self._cpg[(hap, contig)]

    def window(self, hap, contig, start, end, tracks=("k", "n")):
        """Per-base int64 arrays for [start, end); positions outside the contig are 0."""
        out = []
        for t in tracks:
            x = np.zeros(end - start, np.int64)
            if t in DENSE:
                bw = self._open(hap, t)
                L = bw.chroms(contig)
                s, e = max(start, 0), min(end, L)
                if e > s:
                    x[s - start:e - start] = np.nan_to_num(bw.values(contig, s, e, numpy=True)).astype(np.int64)
            else:
                pos, mc, mn = self._cpg_contig(hap, contig)
                lo, hi = np.searchsorted(pos, start), np.searchsorted(pos, end)
                x[pos[lo:hi] - start] = (mc if t == "mc" else mn)[lo:hi]
            out.append(x)
        return out

    def pair_windows(self, b, c, width=2048, tracks=("k", "n")):
        """Per-base arrays of both copies of one bin, width bp centred on it: b = a bins.parquet row (hap_a, hap_b,
        a_start, b_start, b_end, rc_b), c = the same row of bins_counts.parquet (a_contig, b_contig).
        Copy B is reverse-complemented (arrays flipped) when rc_b, so both read in copy A's orientation."""
        ca = int(b["a_start"]) + 64
        cb = (int(b["b_start"]) + int(b["b_end"])) // 2
        A = self.window(b["hap_a"], c["a_contig"], ca - width // 2, ca + width // 2, tracks)
        B = self.window(b["hap_b"], c["b_contig"], cb - width // 2, cb + width // 2, tracks)
        if bool(b["rc_b"]):
            B = [x[::-1] for x in B]
        return A, B


def load_tiles(haps=None, cols=None):
    """Genome-wide 2 kb tiles (genomewide/tiles/<hap>.parquet) of the given haplotypes (default: all)."""
    d = HERE / "genomewide" / "tiles"
    files = sorted(d.glob("*.parquet")) if haps is None else [d / f"{h}.parquet" for h in haps]
    return pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)


def genomewide_train(tiles, fold, max_gap_frac=0.01):
    """Boolean mask: tiles usable to train fold k (no fold-k held-out sequence, few assembly gaps, fibers present)."""
    t = tiles
    L = (t["end"] - t["start"]).to_numpy(float)
    ok = ((t["exclude_train_folds"].to_numpy(np.int64) >> fold) & 1) == 0
    return ok & (t["n_bp"].to_numpy() <= max_gap_frac * L) & (t["n"].to_numpy() > 0)


def exclusion_overlap(hap, contig, starts, ends, fold):
    """Bases of each window [starts, ends) on one contig overlapping fold-k exclusion intervals of the haplotype
    (drop windows with >= 1 kb from fold k's training)."""
    ex = pd.read_parquet(HERE / "genomewide" / "exclusions" / f"{hap}.parquet",
                         filters=[("contig", "=", contig), ("fold", "=", fold)]).sort_values("start")
    s, e = ex["start"].to_numpy(np.int64), ex["end"].to_numpy(np.int64)
    starts, ends = np.asarray(starts, np.int64), np.asarray(ends, np.int64)
    out = np.zeros(len(starts), np.int64)
    for i, (a, b) in enumerate(zip(starts, ends)):
        j0, j1 = np.searchsorted(e, a, side="right"), np.searchsorted(s, b, side="left")
        out[i] = (np.minimum(e[j0:j1], b) - np.maximum(s[j0:j1], a)).clip(min=0).sum()
    return out


# ---------------------------------------------------------------- release 3.0.0: normal (single-copy) regions
NORMAL_DIR = HERE / "genomewide" / "normal"
BIN = 128
MIN_CPG_CALLS = 5                 # as the bins' A_m / B_m
NORMAL_MIN_DEPTH = 5              # a normal bin is confident with mean fiber depth >= 5 (no MAPQ rule: README)


def normal_folds():
    """chrom -> fold of the normal regions (whole autosomes)."""
    f = pd.read_csv(NORMAL_DIR / "folds.tsv", sep="\t")
    return dict(zip(f.chrom, f.fold))


def load_normal_regions(haps=None):
    """Every eligible normal region (114,688 bp; genomewide/normal/regions/<hap>.parquet) of the given haplotypes."""
    d = NORMAL_DIR / "regions"
    files = sorted(d.glob("*.parquet")) if haps is None else [d / f"{h}.parquet" for h in haps]
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def normal_test_sample():
    """The fixed normal test sample (genomewide/normal/test_sample.tsv): NORMAL_SAMPLE regions per haplotype and fold."""
    return pd.read_csv(NORMAL_DIR / "test_sample.tsv", sep="\t")


def normal_split(regions, fold):
    """Boolean masks (train, test) of normal regions (or their bins: any table with a fold column) for fold k."""
    f = regions["fold"].to_numpy()
    return f != fold, f == fold


def normal_bins(tracks, hap, contig, start, end):
    """Per-128 bp bin counts and targets of [start, end) on a haplotype (start on the 128 bp grid): k, n, n_q20, mc,
    mn, A = log1p(100 k / n), A_m = log1p(100 mc / mn) with >= MIN_CPG_CALLS calls, q20 (share of fiber bases from
    MAPQ >= 20 reads, for reference), confident (mean fiber depth >= NORMAL_MIN_DEPTH)."""
    k, n, nq, mc, mn = (x.reshape(-1, BIN).sum(1) for x in
                        tracks.window(hap, contig, start, end, tracks=("k", "n", "n_q20", "mc", "mn")))
    with np.errstate(invalid="ignore", divide="ignore"):
        A = np.log1p(np.where(n > 0, 100 * k / n, np.nan))
        A_m = np.log1p(np.where(mn >= MIN_CPG_CALLS, 100 * mc / np.maximum(mn, 1), np.nan))
        q = np.where(n > 0, nq / np.maximum(n, 1), 0.0)
    st = start + BIN * np.arange(len(k))
    return pd.DataFrame(dict(hap=hap, contig=contig, start=st, end=st + BIN, k=k, n=n, n_q20=nq, mc=mc, mn=mn,
                             A=A, A_m=A_m, q20=q, confident=n / BIN >= NORMAL_MIN_DEPTH))


# ---------------------------------------------------------------- release 4.0.0: normal split halves and normal test pairs
N_SPLITS = 20


def normal_halves(hap, mod="fire"):
    """Fiber pseudo-replicates of the normal test regions of one haplotype (step 48): {region: (N_SPLITS, 2, n_bins)}
    on the targets' scale, half 1 = fiber quarters {0, 1}, half 2 = {2, 3} of each split, as the bins' split halves
    (fire: log1p(100 FIRE bp / covered bp), NaN without fibers; meth: log1p(100 methylated / calls) with
    >= MIN_CPG_CALLS / 2 calls). Bins are in region order, as normal_bins over the region."""
    z = np.load(NORMAL_DIR / "halves" / f"{hap.replace('#', '_').replace('/', '_')}.npz")
    out = {}
    for key in z.files:
        if not key.endswith("|q"):
            continue
        q = z[key].astype(np.float64)                                   # (splits, 4 quarters, 4 sums, bins)
        h = np.stack([q[:, 0] + q[:, 1], q[:, 2] + q[:, 3]], axis=1)    # (splits, 2, 4 sums, bins)
        with np.errstate(invalid="ignore", divide="ignore"):
            if mod == "fire":
                v = np.log1p(np.where(h[:, :, 0] > 0, 100 * h[:, :, 1] / h[:, :, 0], np.nan))
            else:
                v = np.log1p(np.where(h[:, :, 3] >= MIN_CPG_CALLS / 2, 100 * h[:, :, 2] / np.maximum(h[:, :, 3], 1),
                                      np.nan))
        out[key[:-2]] = v
    return out


def normal_test_pairs():
    """The fixed normal test pairs (step 49): two different test regions of one haplotype and fold, the single-copy
    analog of a copy pair (region1, region2, individual, hap, fold). Compare them bin by bin: bin j of region1 with bin
    j of region2 (same offset from the region start); score where both bins are confident."""
    return pd.read_csv(NORMAL_DIR / "test_pairs.tsv", sep="\t")


def replicate_r(h1, h2, weights=None):
    """Pseudo-replicate concordance, the standard ceiling reported beside a model's plain r: weighted Pearson r of
    split half 1 with split half 2 across bins, per fiber split, averaged over splits. h1, h2: (N_SPLITS, n_bins)."""
    w = np.ones(h1.shape[1]) if weights is None else np.asarray(weights, float)
    rs = []
    for a, b in zip(h1, h2):
        ok = np.isfinite(a) & np.isfinite(b) & (w > 0)
        if ok.sum() < 3:
            continue
        ww, x, y = w[ok] / w[ok].sum(), a[ok], b[ok]
        mx, my = (ww * x).sum(), (ww * y).sum()
        vx, vy = (ww * (x - mx) ** 2).sum(), (ww * (y - my) ** 2).sum()
        if vx > 0 and vy > 0:
            rs.append((ww * (x - mx) * (y - my)).sum() / np.sqrt(vx * vy))
    return float(np.mean(rs)) if rs else np.nan


# ---------------------------------------------------------------- release 5.0.0: more modalities
MODALITIES = {
    "nuc": dict(kind="halves", people="all 22 (6.0.0: all 26)",
                definition="Fiber-seq nucleosome occupancy: log1p(100 x nucleosome bp / fiber-covered bp), the FIRE "
                           "fibers and fiber splits (step 50)"),
    "rna": dict(kind="halves", people="20 (not CHM13, HG002; 6.0.0: 24)",
                definition="Kinnex long-read RNA aligned to the diploid assembly (alleles resolved as for Fiber-seq): "
                           "log1p(1e6 x aligned bp / (128 x reads)), mean read depth per million reads; read splits "
                           "(step 51)"),
    "atac": dict(kind="replicates", people="HG03516 (2), HG002 (3); 6.0.0 also HG00621, HG00741, HG01952, HG01978 (2 each)",
                 definition="matched short-read ATAC-seq on the diploid assembly: log1p(1e6 x Tn5 insertions / "
                            "library), deduplicated proper pairs (step 53)"),
    "srna": dict(kind="replicates", people="HG03516 (2), HG002 (3); 6.0.0 also HG00621, HG00741, HG01952, HG01978 (2 each)",
                 definition="matched short-read RNA-seq on the diploid assembly: log1p(1e6 x aligned bp / (128 x "
                            "library)) (step 53)"),
}


def mod_value(mod, sums, library=None):
    """Target scale of a modality from its raw per-bin sums (..., 2 sums, bins): nuc (covered bp, nucleosome bp);
    rna / srna (aligned bp all reads, MAPQ >= 20); atac (insertions all reads, MAPQ >= 20). library: reads (rna:
    the person's file; atac / srna: the replicate's or pooled), broadcast over bins."""
    x = np.asarray(sums, np.float64)
    a, b = x[..., 0, :], x[..., 1, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        if mod == "nuc":
            return np.log1p(np.where(a > 0, 100 * b / np.where(a > 0, a, 1), np.nan))
        lib = np.asarray(library, np.float64)
        if mod == "atac":
            return np.log1p(1e6 * a / lib)
        return np.log1p(1e6 * a / (BIN * lib))


def load_modalities(cols=None, version=CURRENT):
    """bins_modalities.v<version>.parquet (5.0.0 or 6.0.0): the modality columns, row-aligned to load_bins() (pair_uid and
    row repeat the bins' for checking). Columns per modality m: A_m, B_m, dT_m; split-half modalities (nuc, rna) also
    dd_m, aa_m, bb_m, dh1_m, dh2_m, ah1_m, ah2_m, bh1_m, bh2_m (noise_corrected_r(..., sfx="_m") works); replicate
    modalities (atac, srna) A_m_r<k>, B_m_r<k>; rna / atac / srna q20A_m, q20B_m, confident_m (nuc: FIRE's
    confident). NaN where a person has no data (MODALITIES[m]["people"])."""
    return pd.read_parquet(HERE / f"bins_modalities.v{version}.parquet", columns=cols)


def normal_modality(hap, mod):
    """Normal test regions of one haplotype for a release 5.0.0 modality: {region: dict(full=(2 sums, bins), and
    q=(20 splits, 4 quarters, 2 sums, bins) for nuc / rna or reps=(replicates, 2 sums, bins) for atac / srna)}. Raw
    sums; mod_value gives the target (library sizes: modalities/<mod>/<individual>.info.tsv)."""
    z = np.load(HERE / "modalities" / mod / f"normal_{hap.replace('#', '_').replace('/', '_')}.npz")
    out = {}
    for key in z.files:
        region, part = key.rsplit("|", 1)
        out.setdefault(region, {})[part] = z[key]
    return out
