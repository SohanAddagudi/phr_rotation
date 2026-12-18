"""Paths and parameters of the pooled benchmark build (iter6_v6_lcl): labels pooled over people where a copy pair is
found in enough of them, one-person labels elsewhere, pooled normal regions. See README.md."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import paths as P  # noqa: E402

DATA = P.POOL                             # intermediates: register/, units/, normal/
DX, DS = P.DX, P.DS                       # dataset 6.0.0
BINS, COUNTS, MODS = P.BINS, P.COUNTS, P.MODS
SUBSET_IN = "iter4_v6_lcl"                # the rows that have embeddings (3_benchmark/b_subset); every one is kept
SUBSET_OUT = os.environ.get("PHR_SUBSET_OUT", "iter6_v6_lcl")   # the new subset (same file layout and row order)
BENCH = P.BENCH
RES = P.RES / "benchmark"
RES.mkdir(parents=True, exist_ok=True)
DX_SCRIPTS = P.REPO / "3_benchmark" / "a_dataset" / "scripts"   # fastaln.py (alignment records)

PARALOG = ["SD", "PHR", "PHR_SD"]
EXCLUDE_PEOPLE = ["CHM13"]                # one cell type: the 25 lymphoblastoid lines
BIN = 128
LIB_FLANK = 2_000                         # library / query sequence = region +- 2 kb (dataset step 15)
# ---- registration of paralog copies (step 1): identity is asked for where the bin is, matches / alignment columns
# within +- LOCAL_W bp of the bin centre (a whole-record rule fails wherever a long record holds one large indel)
LOCAL_W = 1_000                           # half-width of the local identity window
LOCAL_MIN_ID = 0.95
LOCAL_MIN_COLS = 256                      # a window clipped by the record's ends must still have this many columns
B_TOL = 256                               # rows of one (locus A, cell A, locus B) are split into units wherever their
                                          # copy-B representative positions are more than B_TOL bp apart
N_SPLITS = 20                             # random splits of the people into two halves (population replicates)
MIN_PEOPLE = 5                            # pooled tier: a unit with >= this many people ...
MIN_PEOPLE_HALF = 2                       # ... and >= this many people in each half of every split
MIN_PEOPLE_RNA = 5
TAU_FIRE = 0.03                           # active: open-fibre fraction of either copy >= 3%
TAU_RNA = 0.1                             # RNA-active: long-read reads per million of either copy >= 0.1
# ---- normal regions (steps 3-4): unique DNA is registered through each assembly's chain to CHM13
CHAIN_MIN_BLOCK = 1                       # ungapped chain blocks used (bp)
NORMAL_MAX_SHIFT = 16                     # a bin is pooled from another haplotype only if both bin ends map there and
                                          # the mapped length is within this many bp of 128
NORMAL_MIN_DEPTH = 5                      # mean fibre depth of a haplotype's bin
SEED = 20261112
WORKERS = 24
