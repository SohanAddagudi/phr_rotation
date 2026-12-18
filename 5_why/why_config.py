"""Paths, thresholds and seeds of the analyses of 5_why (what the predictions look like and what drives them).

Result tables go to results/tables/why/, intermediates to <data>/analysis/. Nothing is trained here: the stored
held-out predictions and readout weights of 4_models are analysed, and the frozen AlphaGenome is run on edited inputs.
"""
import sys
from pathlib import Path

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME.parents[0]))
import paths as P  # noqa: E402

DATA = P.ANA                                                      # intermediates
RES = P.RES / "why"
RES.mkdir(parents=True, exist_ok=True)
TMP = P.TMP

SUBSET = "iter6_v6_lcl"
SUB6, SUB4 = P.SUB6, P.SUB4                                       # pooled labels / the same rows with one-person labels and fibre halves
DX, DS = P.DX, P.DS                                               # dataset 6.0.0
BINS, COUNTS, MODS = P.BINS, P.COUNTS, P.MODS
PHR_TABLE = P.PHR_TABLE                                           # the PHR repository's table: the source of every PHR coordinate
POOL = P.POOL                                                     # units/, register/, normal/ of the pooled build
RUNS = P.RUNS6                                                    # stored predictions and readout weights
FEAT_AG = P.FEAT_AG                                               # frozen AlphaGenome features per copy row; its own head weights
LOCUS_PAIRS = P.LOCUS / "locus_pairs.parquet"                     # CHM13 place of every pair row
LOCUS_NORMAL = P.LOCUS / "locus_normal.parquet"
EXONS = P.LOCUS / "chm13_refseq_exons.tsv.gz"                     # CHM13 RefSeq exons (gene, transcript span)

# ---- stored runs that are analysed: run -> label
MODELS = {
    "enformer-probe": "Enformer, frozen",
    "enformer-lora-probe": "Enformer, LoRA fine-tuned",
    "ag-probe": "AlphaGenome, frozen (standard readout)",
    "ag-glm-nb": "AlphaGenome, depth-aware readout (the benchmark's readout in these analyses)",
}
FINAL = "ag-glm-nb"

PARALOG = ["SD", "PHR", "PHR_SD"]
ALLELIC = ["AL_dup", "AL_unique"]
BIN = 128
TAU_FIRE = 0.03                       # active: either copy open in >= 3% of fibres (the dataset's rule)
MIN_PEOPLE = 5                        # the pooled tier's rule
ID_EDGES = [0, .96, .98, .99, .995, 1.01]
ID_NAMES = ["< 96%", "96 - 98%", "98 - 99%", "99 - 99.5%", ">= 99.5%"]
N_BOOT = 1000
SEED = 20261117
FDR = 0.05
MIN_EFFECT_FIRE = 0.05                # differential accessibility: |difference| >= 5 percentage points of fibres
MIN_EFFECT_RNA = 1.0                  # differential expression: |log2 fold change| >= 1
PROMOTER = 1_000                      # promoter = within 1 kb of a RefSeq transcription start
WORKERS = 24
