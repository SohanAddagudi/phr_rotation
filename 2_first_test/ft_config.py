"""Paths and parameters of the first test. Every script of this folder imports it.

Every path is derived from the repository's paths.py: public inputs from P.PUBLIC and P.PHRS,
intermediates under P.FIRST, result tables under P.RES / "first_test".

Layout of P.FIRST:
    regions/regions.tsv        the 463 scored regions: 29 PHRs and their controls (01_build_regions.py)
    regions/regions_all.tsv    the scored regions plus the 200 probe windows (02_make_windows.py)
    regions/cache/             per-chromosome 100 bp covariate tracks (rebuilt in ~2 min when missing)
    truth/<region>.npy         measured Fiber-seq per 128 bp bin (04_extract_truth.py)
    <model>/tiles.tsv          the model windows that cover each region (02_make_windows.py)
    <model>/pred/              <region>.npy (bins x tracks) and tracks.tsv (03_predict_<model>.py)
    <model>/probe/             fiberseq.npz (the fitted probe) and probe_cv.tsv (05_fit_probe.py)
    logs/                      one log per step (run.sh)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402

# ---------------------------------------------------------------- public inputs
GENOME_2BIT = P.CHM13_2BIT
CHROM_SIZES = P.CHM13_SIZES
SEDEF_BB = P.PUBLIC / "annotation" / "sedefSegDups.bb"            # segmental duplications (SEDEF)
GENES_BB = P.PUBLIC / "annotation" / "ncbiRefSeqCurated.bb"       # curated RefSeq genes
MAP_BB = {k: P.PUBLIC / "mappability" / f"k{k}.Unique.Mappability.bb" for k in (50, 100)}
FIBERSEQ_BW = P.PUBLIC / "fiberseq_chm13" / "all.percent.accessible.bw"   # CHM13 Fiber-seq, % of fibers accessible
PHR_BED = P.PHRS / "chm13.phrs.no_acro.bed"                       # the 29 CHM13 PHRs that are scored
PHR_BED_ALL = P.PHRS / "chm13.phrs.bed"                           # all 37 CHM13 PHRs (controls avoid them)
CYTOBANDS = P.PHRS / "chm13v2.0_cytobands_allchrs.bed"            # centromeres
ENFORMER_MODEL = P.ENFORMER_TF
ENFORMER_TARGETS = P.PUBLIC / "model_targets" / "basenji_targets_human.txt"
BORZOI_PARAMS = P.BORZOI_DIR / "params_pred.json"
BORZOI_WEIGHTS = [P.BORZOI_DIR / f"f3c{r}" / "model0_best.h5" for r in range(4)]   # 4 replicates
BORZOI_TARGETS = P.PUBLIC / "model_targets" / "borzoi_targets_human.txt"

# ---------------------------------------------------------------- intermediates and results
REG_DIR = P.FIRST / "regions"
REGIONS_TSV = REG_DIR / "regions.tsv"
REGIONS_ALL = REG_DIR / "regions_all.tsv"
CACHE = REG_DIR / "cache"
TRUTH_DIR = P.FIRST / "truth"
OUT = P.RES / "first_test"                  # class_summary.tsv, region_scores_<model>.tsv


def model_dir(model):
    return P.FIRST / model


def pred_dir(model):
    return P.FIRST / model / "pred"


def probe_dir(model):
    return P.FIRST / model / "probe"


# ---------------------------------------------------------------- regions (01_build_regions.py)
COV_BIN = 100             # bp per covariate bin
SUBTEL = 500_000          # subtelomere = terminal 500 kb
END_BUFFER = 1_000_000    # ordinary / segdup controls stay >= 1 Mb from chromosome ends
TEL_SKIP = 1_000          # subtelomere controls start >= 1 kb in (skip the TTAGGG array)
SD_MIN_ID = 0.95          # duplications at >= 95% identity, the threshold that defines PHRs
SD_MIN_COV = 0.5          # segdup windows are >= 50% covered by such duplications
ORD_MAX_SD = 0.05         # ordinary windows are <= 5% covered by any duplication
K = 5                     # matched controls per PHR per class
ACRO = {"chr13", "chr14", "chr15", "chr21", "chr22"}
CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
MATCH_ON = {              # covariates each control class is matched on
    "ordinary":    ["gc", "repeat", "gene_frac", "tss_per_100kb"],
    "segdup":      ["gc", "repeat", "gene_frac", "tss_per_100kb", "sd95", "map_k100"],
    "subtelomere": ["gc", "repeat", "gene_frac", "log10_dist_tel"],
}
PREFIX = {"ordinary": "ORD", "segdup": "SD", "subtelomere": "SUB"}
COVARIATES = ["gc", "repeat", "gene_frac", "tss_per_100kb", "sd95", "sd_any",
              "map_k100", "map_k50", "log10_dist_tel"]

# ---------------------------------------------------------------- windows (02_make_windows.py)
SEED = 0
BIN = 128                 # bp per scored bin (Enformer's output bin; Borzoi's 32 bp bins are averaged x4)
N_PROBE = 200             # probe windows: ordinary DNA, used only to fit the probe, never scored
PROBE_LEN = 114_688       # probe window length (= one Enformer output window), the same for both models
PROBE_MIN_MAP = 0.95      # probe windows are >= 95% uniquely mappable at k50 and k100

# output window and input length of each model
MODELS = {
    "enformer": dict(out_len=114_688, in_len=196_608),    # 896 x 128 bp predicted from 196,608 bp
    "borzoi":   dict(out_len=196_608, in_len=524_288),    # central 6,144 x 32 bp predicted from 524,288 bp
}
ENFORMER_MODEL_IN = 393_216   # the SavedModel's input length; the outer 98,304 bp each side do not affect the output
ENFORMER_BATCH_TILES = 2      # tiles per GPU batch (x2 with the reverse complement)
BORZOI_BIN = 32
BORZOI_PRED_BINS = 16_352     # bins params_pred.json predicts; the training window is the central 6,144
BORZOI_CENTER_OFFSET = (BORZOI_PRED_BINS - MODELS["borzoi"]["out_len"] // BORZOI_BIN) // 2    # 5,104

# ---------------------------------------------------------------- probe and scoring (05-07)
FEATURES = ("DNASE", "ATAC")  # the model output tracks kept; the probe reads all of them
RIDGE_ALPHAS = [10 ** x for x in range(-2, 6)]
RIDGE_FOLDS = 5
MIN_BINS = 20             # a region is scored only with >= 20 measured bins (2.56 kb)
N_BOOT = 2000             # bootstrap resamples for the interval of each class median
CLASSES = ["ordinary", "subtelomere", "segdup", "PH"]     # the order of the slide's bars
