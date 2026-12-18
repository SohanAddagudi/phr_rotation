"""Stage 2 parameters (regions, pairs, homology groups). Paths come from common/hw_paths.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from hw_paths import *  # noqa: E402,F401,F403
import hw_paths as _C  # noqa: E402

OUT = _C.DATA / "regions"                # per-haplotype region tables, pair bin maps, alignments
COV = _C.DATA / "covariates"             # per-haplotype 100 bp covariate tracks
MAP = _C.DATA / "mappability"            # per-haplotype genmap unique-mappability masks
PHR_TABLE = _C.PHR_REPO / "all-vs-all.1Mb.p95.id95.len.tsv"
PHR_ALT_BED = _C.PHR_REPO / "chm13.phrs.no_acro.bed"
COMMUNITIES = _C.PHR_REPO / "hprcv2.1Mb.subtelo.arm-leiden-k15.assignments.tsv"

THREADS = 32
MAP_K = [100, 36]               # k100: matching/covariate (and RNA, PRO-seq); k36: ATAC/DNase short reads
COV_BIN = 100                   # covariate bin (bp), as in the prior benchmark

# ---------------------------------------------------------------- placement rules
MIN_CONTIG = 5_000_000          # regions only on chr1-22/X contigs >= 5 Mb
END_BUFFER = 1_000_000          # SD, ordinary, probe windows >= 1 Mb from contig ends (padding-free)
SUBTEL = 500_000                # subtelomere = terminal 500 kb of telomere-anchored contig ends
TEL_SKIP = 1_000
ACRO_P_MASK = 20_000_000        # acrocentric short arms (rDNA/satellite) excluded: first 20 Mb
MAX_SAT = 0.30                  # windows with > 30% satellite (RepeatMasker class Satellite) excluded
MAX_N = 0.01                    # windows with > 1% N (scaffold gaps) excluded

# ---------------------------------------------------------------- SD test regions and pairs
SD_MIN_ID = 0.95                # SD calls at >= 95% identity (PHR definition threshold)
SD_MIN_ALN = 10_000             # >= 10 kb SD alignment (>= 78 bins of 128 bp)
SD_MAX_LEN = 150_000            # copies longer than this are trimmed to their central 150 kb
SD_ID_BANDS = [0.95, 0.98, 0.99, 0.995, 1.0001]
SD_PAIRS_PER_STRATUM = 20       # per identity band x {intra, inter}: up to 160 pairs per individual
ORD_MAX_SD = 0.05               # ordinary windows <= 5% covered by any SD
SDCTRL_MIN_SD95 = 0.5           # SD-matched control windows >= 50% covered by >= 95% SDs

# ---------------------------------------------------------------- matched controls
K_ORD_PHR = 5                   # ordinary controls per PHR
K_ORD_SD = 3                    # ordinary controls per SD test region
K_SDCTRL_PHR = 5                # SD-matched controls per PHR
K_SUB_PHR = 5                   # subtelomere controls per PHR (shared pool: reuse allowed)
MATCH_ON = {
    "ordinary": ["gc", "repeat", "gene_frac", "tss_per_100kb"],
    "sdctrl": ["gc", "repeat", "gene_frac", "tss_per_100kb", "sd95", "map_k100"],
    "subtelomere": ["gc", "repeat", "gene_frac", "tss_per_100kb", "log10_dist_tel"],
}
BALANCE_MAX_SMD = 0.2           # target; reported, not enforced
N_PROBE_WINDOWS = 100           # ordinary probe-training windows per individual (Enformer output size)
PROBE_LEN = 114_688

# ---------------------------------------------------------------- pairing rule (PROTOCOL.md section 4)
PAIR_PRESET = "asm20"
PAIR_MIN_BLOCK = 5_000
PAIR_MIN_BINS = 50
BIN = 128

# ---------------------------------------------------------------- allelic placement (hap1 -> hap2)
ALLELIC_PRESET = "asm5"
ALLELIC_MIN_MAPQ = 30
ALLELIC_MAX_LEN_DIFF = 0.05     # placed window span within 5% of the hap1 length
