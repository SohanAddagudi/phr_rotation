"""Rules of the benchmark subset iter4_v6_lcl: which families, people and copies of dataset 6.0.0 the models see.

Dataset 6.0.0 holds every duplicated copy pair of 26 genomes (59.7 million pair bins). The subset keeps every SD and
PHR family with enough data and caps each family's redundant rows instead of dropping families: copies of one family
in other people are near-identical sequence, so they add label replicates, not new examples.

The subset was grown in three draws (iter2 -> iter3 -> iter4), each keeping the families of the one before, so the
family lists of the two earlier draws (<data>/benchmark/iter{2,3}_v6_lcl/families.tsv) are inputs of the build.
    PHR_SUBSET_BUILD   which rules to build (default iter4_v6_lcl)
    PHR_SUBSET_OUT     folder name under <data>/benchmark to write to (default: the same name; another name leaves
                       the stored subset untouched)
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import paths as P  # noqa: E402

# the 26 genomes of dataset 6.0.0; the benchmark uses the 25 lymphoblastoid lines (CHM13 is another cell type)
V6_PEOPLE = ["CHM13", "HG002", "HG01123", "HG01258", "HG01358", "HG03516", "HG01361", "HG01891", "HG02071", "HG02074",
             "HG02132", "HG02135", "HG02257", "HG02486", "HG02559", "HG02572", "HG02717", "HG02886", "HG03804",
             "HG03942", "HG04160", "HG04187", "HG00621", "HG00741", "HG01952", "HG01978"]
LCL = [p for p in V6_PEOPLE if p != "CHM13"]
SUBSETS = {
    # first draw: 200 SD and 12 + 12 allelic families per fold (<= 100 windows each); PHR: every family with <= 100
    # windows, and those with >= 20 within-family PHR test bins and <= 800 windows
    "iter2_v6_lcl": dict(people=LCL, families={"SD": 200, "PHR": 10**6, "AL_dup": 12, "AL_unique": 12},
                         max_family_windows=100, phr_test=dict(min_test_bins=20, max_family_windows=800)),
    # second draw: 1,000 SD families per fold, every iter2 family kept
    "iter3_v6_lcl": dict(people=LCL, families={"SD": 1000, "PHR": 10**6, "AL_dup": 12, "AL_unique": 12},
                         max_family_windows=100, phr_test=dict(min_test_bins=20, max_family_windows=800),
                         include="iter2_v6_lcl"),
    # the benchmark: every SD / PHR family with enough data (no window cap; iter3's families kept). Per family of a
    # capped group (groups: {group: (people, copies)}): its `people` people with the most confident bins of the family
    # (people without long-read RNA last), and per person its `copies` copy regions with the most confident bins. PHR
    # families are few and large, so they get looser caps. A bin is kept when both of its copies pass their family's
    # caps. Families (not iter3's) left with < DEV_MIN_CONF confident bins are dropped.
    # As built: ~4,050 families with >= 20 confident bins, ~2.6 million rows, 12,681 pairs of copies.
    "iter4_v6_lcl": dict(people=LCL, families={"SD": 10**6, "PHR": 10**6, "AL_dup": 12, "AL_unique": 12},
                         max_family_windows=None, phr_test=dict(min_test_bins=20, max_family_windows=None),
                         include="iter3_v6_lcl",
                         caps=dict(groups={"SD": (3, 3), "PHR": (10, 6)}, rank_last=("HG002",)),
                         normal_pairs="matched"),
}
DEV_VERSION = os.environ.get("PHR_SUBSET_BUILD") or "iter4_v6_lcl"
OUT_NAME = os.environ.get("PHR_SUBSET_OUT") or DEV_VERSION
os.environ["PHR_SUBSET"] = OUT_NAME                   # lib.subset then loads the subset being built
_S = SUBSETS[DEV_VERSION]
BENCH = P.BENCH
DEV = BENCH / OUT_NAME                                # the subset folder
DX = P.DS                                             # input dataset (read-only)
DX_RELEASE = "6.0.0"
DX_SCRIPTS = P.REPO / "3_benchmark" / "a_dataset" / "scripts"   # dx2.py and the per-split truth readers (step 3)
RES = P.RES / "benchmark"
RES.mkdir(parents=True, exist_ok=True)
DEV_SEED = 20261015
DEV_PEOPLE = _S["people"]
DEV_MIN_CONF = 20                  # a family is eligible with >= this many confident bins in DEV_PEOPLE
DEV_MAX_FAMILY_WINDOWS = _S["max_family_windows"]   # ... and needs <= this many windows (its copies' regions)
DEV_FAMILIES = _S["families"]      # families per fold and kind group (drawn at random; all eligible when fewer)
DEV_PHR_TEST = _S.get("phr_test")  # second PHR rule: >= min_test_bins PHR test bins, <= max_family_windows
DEV_CAPS = _S.get("caps")          # per-family people / copy caps (01_make_dev.cap_rows)
DEV_NORMAL_PAIRS = _S.get("normal_pairs", "random")   # matched: 06_matched_normal_pairs.py
DEV_WINDOW = 114_688               # Enformer output window (896 x 128 bp): the size estimate of a family
BIN = 128
NORMAL_BINS = 896                  # bins per normal region (114,688 bp)
