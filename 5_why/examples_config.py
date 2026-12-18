"""Shared names and rules of the example figure "what the predictions look like" (steps 10 - 13).

The examples use the one-person labels (subset iter4_v6_lcl) and the frozen Enformer readout trained on each copy's
level (run i4_enf, 4_models/e_loss_variants): one person's measured accessibility along a pair of copies, beside the
matched normal pair it is compared with.
"""
import os

os.environ["PHR_SUBSET"] = "iter4_v6_lcl"
import pandas as pd  # noqa: E402

import why_config as W  # noqa: E402

P = W.P
from lib import subset as dev  # noqa: E402,F401

DATA = W.DATA / "examples"
TMP = P.TMP
RES = W.RES
FIG = P.FIG / "examples"
for p in (DATA, FIG):
    p.mkdir(parents=True, exist_ok=True)
RUN = P.RUNS4 / "i4_enf"                 # test predictions of the frozen Enformer level readout
TARGET = "fire"
BIN = 128
CATS = ("SD", "PHR", "normal")
CAT_LABEL = {"SD": "SD pairs", "PHR": "PHR pairs", "normal": "Matched normal pairs"}

# 11_examples_alignment: per-pair minimap2 of the two segments
MM2_PRESET = "asm20"
MM2_THREADS = 2
N_PROC = 32

# 12_examples_pick: matched sets = a well-predicted matched normal pair beside the copy pair it was matched to
# (3_benchmark/b_subset/06; normal family = the copy pair's pair_uid). Per kind (SD, PHR) the N_EX sets with the
# highest normal-pair within-pair r (predicted vs measured copy difference), among sets where
#   normal pair:  >= MIN_BINS test bins, both segments <= MAX_SPAN bp, within-pair replicate r >= MIN_REP_R,
#                 >= MIN_NONZERO bins with a nonzero measured difference, and unrelated segments (minimap2 aligned
#                 fraction < MAX_NORMAL_ALN; excludes the ~4% of normal pairs that are old duplications)
#   copy pair:    the same bin / span / nonzero conditions and replicate r >= MIN_REP_R_PARALOG (relaxed because the
#                 within-pair replicate r of one person's copy difference is low)
#   comparable:   the two pairs look alike in what the figure shows (picking the best-predicted normal pairs alone
#                 selects normals with one large peak): |mean level difference| <= MAX_DMEAN, sd(measured A - B)
#                 within a factor MAX_SD_RATIO, 95th percentile of max(A, B) within MAX_DPEAK (log1p scale)
MIN_BINS = 50
MAX_SPAN = 110_000
MIN_REP_R = 0.3
MIN_REP_R_PARALOG = 0.1
MIN_NONZERO = 10
MAX_NORMAL_ALN = 0.5
N_EX = 3
MAX_DMEAN = 0.15
MAX_SD_RATIO = 1.25
MAX_DPEAK = 0.5


def load(kind="preds"):
    """Test predictions of the run (level head), all five folds."""
    Pd = pd.concat([pd.read_parquet(p) for p in sorted((RUN / "parts").glob(f"f*_{kind}.parquet"))], ignore_index=True)
    assert Pd.test_fold.nunique() == 5
    return Pd[(Pd["head"] == "level") & (Pd.replicate.astype(str) == "0")]
