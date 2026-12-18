"""Paths and every parameter of the dataset 6.0.0 build (segment-level families, leakage-checked folds, allelic pairs).

All thresholds live here; 30_compile.py writes this module's parameters into the dataset metadata with
DATASET_VERSION, so every training run can record which definition it used.
Every path comes from the repository's paths.py (data root P.DATA; this build's root is P.DX). The code was first
written as "dupli_expand v2" (releases 2.0.0-5.0.0, 22 people) and run again for 26 people as release 6.0.0; this
repository keeps only the 6.0.0 build, so "v2" in docstrings and "$DATA/v2" in output lists mean this build and DATA.
The homologous_worse modules it reuses are in hw/ (use_hw() puts them on the import path; their data root is DATA).
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent                                        # 3_benchmark/a_dataset: scripts/, DATASET.md, corrections/, logs/
sys.path.insert(0, str(PROJ.parents[1]))                  # repository root (paths.py)
import paths as _P  # noqa: E402  (underscore: params() below lists every upper-case global of this module)

BUILD = "v6"                                              # release 6.0.0: the only build of this repository
DATASET_VERSION = "6.0.0"                                # build of steps 10-31 (bins.parquet)
RELEASE = "6.0.0"                                        # + phase D and the listed bin corrections (step 45)
NORMAL_RELEASE = "6.0.0"                                 # + normal (single-copy) regions and their split (step 47)
HALVES_RELEASE = "6.0.0"                                 # + split halves of the normal test regions and normal test pairs (steps 48-49)
MODALITY_RELEASE = "6.0.0"                               # + nucleosomes, Kinnex RNA, matched short-read ATAC / RNA (steps 50-54)
BINS_FILE = f"bins.v{RELEASE}.parquet"                     # corrected bins table; bins.parquet stays as built
DATA = _P.DX                                             # all data of this build
TMP = _P.TMP
GENOMES = _P.GENOMES                                     # <hap>/genome.2bit, chrom.sizes, to_chm13.chain.gz, segdups.bed, ... (DATA/genomes links here)
PUBLIC = _P.PUBLIC                                       # CHM13 reference and annotation, model training windows, CHM13 Fiber-seq tracks
HW = HERE / "hw"                                         # homologous_worse modules used by this build (copied, imports adjusted)
HW_DATA = DATA / "hw"                                    # what homologous_worse kept in its own data root and this build reads:
                                                         # stage 1 downloads (CRAM indexes, CHM13 CRAM), CHM13 genmap mask
DP = HERE / "dp"                                         # dupli_pred: the two sequence-difference functions step 19 uses
os.environ["TMPDIR"] = str(TMP)
RES = _P.RES / "dataset"                                 # small result tables of the build (in git)
INVENTORY = RES / "inventory"                            # homologous_worse stage 1 tables: genome_selection.tsv, kinnex_files.tsv, ...
OUT = DATA / "dataset"                                   # the release (= paths.DS)
CHM13_2BIT = _P.CHM13_2BIT
CHM13_SIZES = _P.CHM13_SIZES
HG38_FA = _P.HG38_FA                                     # UCSC hg38 (455 sequences): the FASTA step 23 --map wrote from hg38.2bit
MODEL_SPLITS = PUBLIC / "model_splits"
CHM13_FIRE_PEAKS = PUBLIC / "fiberseq_chm13" / "FDR-FIRE-peaks.bb"

OLD_PEOPLE = ["CHM13", "HG002", "HG01123", "HG01258", "HG01358", "HG03516"]
NEW_PEOPLE = ["HG01361", "HG01891", "HG02071", "HG02074", "HG02132", "HG02135", "HG02257", "HG02486",
              "HG02559", "HG02572", "HG02717", "HG02886", "HG03804", "HG03942", "HG04160", "HG04187"]
ONT_PEOPLE = ["HG00621", "HG00741", "HG01952", "HG01978"]   # v6: ONT Fiber-seq LCLs with matched short-read ATAC
                                                             # and RNA (PRJNA1130678, 2 replicates each)
PEOPLE = OLD_PEOPLE + NEW_PEOPLE + ONT_PEOPLE
LCL =[p for p in PEOPLE if p != "CHM13"]          # CHM13 is a hydatidiform-mole line, the rest are LCLs


def haps(ind):
    return ["CHM13"] if ind == "CHM13" else [f"{ind}.1", f"{ind}.2"]

SEED = 0
BIN = 128
N_SPLITS = 20
WIN = 2048                       # model input window per copy (bp)
THREADS = 16

# ---------------------------------------------------------------- duplicated sequence (P2: overlapping, short, older SDs)
SD_MIN_ID = 0.90                 # SD calls used: fracMatch >= 0.90 ...
SD_MIN_ALN = 1_000               # ... and alignment >= 1 kb
CORE_ID = 0.95                   # identity tier: core >= 0.95 (headline evaluation), older 0.90-0.95
SHORT_MAX = 10_000               # length tier: SD-supported aligned length < 10 kb = short
MIN_CONTIG = 5_000_000           # chr1-22/X contigs >= 5 Mb (as homologous_worse)
ACRO_P_MASK = 20_000_000         # acrocentric short arms excluded (first 20 Mb)
MAX_SAT = 0.30                   # blocks with > 30% satellite excluded
MAX_N = 0.01                     # blocks with > 1% N excluded
MIN_BLOCK = 1_000                # block pieces shorter than this are dropped

# ---------------------------------------------------------------- within-haplotype self alignment and pairs
SELF_ALN = ["-x", "asm20", "-c", "--eqx", "-X", "-N", "50", "-p", "0.1"]
REC_MIN_LEN = 1_000              # alignment records used: >= 1 kb aligned ...
REC_MIN_ID = 0.90                # ... at >= 90% identity (= / (= + X + I + D))
SD_SUPPORT_MIN = 500             # a record is SD-supported if both its ends overlap the two copies of one SD call by >= 500 bp
PAIR_MIN_BINS = 8                # a paralogous pair needs >= 8 homologous bins (1 kb) with truth (P2: short SDs)

# ---------------------------------------------------------------- segmentation (P1)
SNAP = 128                       # breakpoints closer than this are merged (one bin)
MIN_SEG = 128                    # segments shorter than this are absorbed by their neighbour

# ---------------------------------------------------------------- family linking settings (P1): direct alignment identity / length
LINK_SETTINGS = {                # name: (min identity over a chunk, chunk length = min aligned length)
    "id90_2kb": (0.90, 2_000),   # looser identity
    "id95_2kb": (0.95, 2_000),   # default start
    "id95_5kb": (0.95, 5_000),   # stricter length
    "id98_5kb": (0.98, 5_000),   # stricter identity and length
}
LINK_MIN_OVERLAP = 128           # a qualifying chunk links two segments it projects onto each other by >= 128 bp
ALLELIC_MIN_ID = 0.95           # cross-haplotype segment correspondence: same-locus library alignment identity
ALLELIC_MIN_FRAC = 0.5           # cross-haplotype segment correspondence: projected overlap >= 50% of the shorter segment

# ---------------------------------------------------------------- synteny (P1)
FLANK = 10_000                   # unique flank taken on each side of a region
FLANK_MIN_ALN = 3_000            # flank hit used: >= 3 kb aligned ...
FLANK_MIN_MAPQ = 30              # ... MAPQ >= 30 (unique) ...
FLANK_MIN_ID = 0.95              # ... >= 95% identity
ANCHOR_TOL = 20_000              # anchors of one locus may differ by up to 20 kb
SPAN_MAX_FACTOR = 3.0            # flank-to-flank CHM13 span <= 3 x region length + 200 kb, else flanks disagree
SPAN_MAX_ADD = 200_000
LIB_FLANK = 2_000                # library sequence = representative region +- 2 kb

# ---------------------------------------------------------------- bridges (P1)
BRIDGE_COMPONENT_FRAC = 0.05     # components holding > 5% of all segment bases are searched for cut nodes
BRIDGE_MIN_PART_FRAC = 0.01      # a cut node is masked if its removal splits off a part with >= 1% of all bases
BRIDGE_MAX_MASK_FRAC = 0.05      # stop if masked bases would exceed 5% of all duplicated bases

# ---------------------------------------------------------------- folds and weights (P1)
N_FOLDS = 5
FOLD_BALANCE_TOL = 0.10          # affinity-aware folds: a family may follow its neighbours into a fold only while every
                                 # measure of that fold stays <= (1 + tol) x the mean fold load of what is placed so far
FOLD_REFINE_PASSES = 10          # then local moves toward the fold holding most affinity, keeping folds within (1 +- tol) / K
MAPQ_MIN = 0.5                   # confident bin: half_ok and q20 >= 0.5 in both copies

# ---------------------------------------------------------------- leakage (P1)
LEAK_MIN_ID = 0.95               # a test window leaks if it matches training sequence at >= 95% identity ...
LEAK_MIN_ALN = 1_000             # ... over >= 1 kb within the 2 kb window
CHOSEN_SETTING = "id95_2kb"      # pinned (2026-10-13): same real-signal units as stricter settings, ~4x fewer split pairs,
                                 # identity matches the leakage rule. None: step 24 picks the most independent units
LEAK_MAX_FRAC = 0.10             # build fails for a setting if > 10% of any fold's confident test bins leak (leaking
                                 # windows are always removed from the test set; 2% is unreachable for segment-level
                                 # families at a 2 kb window: see results/24_leakage_by_setting.tsv, DATASET.md)
LIB_ALN = ["-x", "asm10", "-c", "--eqx", "-N", "50", "-p", "0.5"]
LIB_MIN_ID = 0.85                # library hits below this record identity are ignored for leakage

# ---------------------------------------------------------------- allelic pairs (P1 unique DNA, P2 duplicated)
AL_N_LOCI = 10_000               # unique-DNA loci sampled in CHM13 coordinates
AL_LEN = 5_000                   # locus length (bp)

# ---------------------------------------------------------------- per-base counts and genome-wide table (phase D)
FT_BIN = Path.home() / "miniforge3" / "envs" / "hw_fiber" / "bin" / "ft"   # fibertools-rs 0.8.2, as step 17a
TRACK_WORKERS = 16               # contigs read and counted at a time (each: samtools, ft extract, python)
TRACKS = DATA / "tracks"         # per haplotype: per-base bigWigs k, n, n_q20, mc, mn and 2 kb tile sums
GWT = DATA / "genomewide"        # genome-wide tile table and per-haplotype exclusion intervals
                                 # (both outside OUT, which step 30 rebuilds; step 45 links them into the dataset)
TILE = 2048                      # genome-wide table tile = model input window (WIN)

# release 3.0.0, step 47: normal regions = ordinary single-copy DNA, scored on one copy's level
NORMAL = GWT / "normal"
NORMAL_TILES = 56                # region = 56 consecutive tiles = 114,688 bp (one Enformer output window = 896 bins)
NORMAL_BUFFER = 100_000          # +- this many bp hold no duplicated, allelic or fold-excluded tile (allelic 100 kb rule)
NORMAL_CHROMS = [f"chr{i}" for i in range(1, 23)]   # autosomes (X differs between sexes)
NORMAL_SAMPLE = 6                # fixed test sample: regions per haplotype and fold
NORMAL_SEED = 20261015
NORMAL_MIN_DEPTH = 5             # a normal 128 bp bin is confident with mean fiber depth >= this. No MAPQ rule: reads
                                 # on a diploid assembly get MAPQ 0 where the two haplotypes are identical (~45% of
                                 # LCL single-copy tiles have < 50% MAPQ >= 20 fiber bases; CHM13, haploid, ~3%)
AL_PEAK_FRAC = 0.5               # half centred on CHM13 FIRE peaks, half uniform
AL_DUP_BUFFER = 50_000           # loci >= 50 kb from any CHM13 SD call (>= 90%, >= 1 kb)
AL_FLANK_EXCLUDE = 100_000       # a unique locus within 100 kb of a family's region is kept out of that family's held-out folds' training
AL_ALN = ["-x", "asm5", "-c", "--eqx"]

# ---------------------------------------------------------------- noise model v2 (P2: labels valid for short pairs)
NOISE_BLOCK_MAX = 20             # bootstrap block = clip(n_bins // NOISE_MIN_BLOCKS, 1, 20) bins
NOISE_MIN_BLOCKS = 10
NOISE_N_BOOT = 200
NOISE_MIN_BINS = 8


def use_hw(stage=None):
    """Import path for the homologous_worse modules in hw/ (their data root is DATA: hw/common/hw_paths.py).

    Must run before any homologous_worse stage config is imported.
    stage: e.g. '03_truth' (its folder goes on sys.path; one per process)."""
    sys.path.insert(0, str(HW / "common"))
    if stage:
        sys.path.insert(0, str(HW / stage))
    import hw_paths as hwp
    hwp.DATA = DATA
    hwp.TMP = TMP
    return hwp


def chrom_contigs(h):
    """Contigs of a haplotype assigned to chr1-22/X, any length (phase D tracks, alignments, genome-wide table).
    Duplicated regions lie on contigs >= MIN_CONTIG, but unique allelic loci (step 16) can lie on shorter ones.
    h: genomes.Hap (call use_hw() first)."""
    import genomes as G
    cc = h.contig_chrom()
    return [c for c in h.sizes() if cc.get(c) in G.CHROMS]


def params():
    """Every parameter of this module (for dataset metadata)."""
    return {k: (v if not isinstance(v, Path) else str(v)) for k, v in globals().items()
            if k.isupper() and not k.startswith("_")}
