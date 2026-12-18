"""Load a benchmark subset the same way everywhere (pair rows, normal bins, matched normal pairs, replicates).

A subset is a folder under paths.BENCH written by 3_benchmark/b_subset (iter4_v6_lcl: every label from one person) or
3_benchmark/c_pooled (iter6_v6_lcl: the same rows, labels pooled over people where a copy pair is found in >= 5
people; the final benchmark). The subset is chosen by the environment variable PHR_SUBSET (default iter6_v6_lcl).

    from lib import subset as dev
    b = dev.load_bins_all()                    # one row per pair bin: copy A and copy B of one 128 bp bin
    train, test = dev.split(b, fold=0)         # the dataset's own split rules (dataset_utils.split), unchanged
    n = dev.load_normal_all()                  # normal (single-copy) bins: A, fold, region
    np_ = dev.normal_pairs()                   # matched normal pairs: rows i1, i2 of the normal bins
    h = dev.halves()                           # pseudo-replicates of every row (fibre halves / halves of the people)
    x = dev.sequence("HG002.1", contig, start, end)   # uppercase sequence of a haplotype's assembly, N past contig ends

Family weights and the split rules are the dataset's (dev.du = dataset_utils.py of the dataset release).
"""
import importlib.util
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402

VERSION = os.environ.get("PHR_SUBSET") or "iter6_v6_lcl"
BIN = 128
NORMAL_BINS = 896                  # bins per normal region (114,688 bp)
# targets left out of every readout and score: the dataset also holds methylation, nucleosomes and short-read ATAC /
# RNA columns; the talk uses Fiber-seq accessibility (fire) and long-read RNA (rna) only
DROPPED_TARGETS = ("atac", "srna")

_spec = importlib.util.spec_from_file_location("dataset_utils", P.DS / "dataset_utils.py")
du = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(du)


def path(version=VERSION):
    return P.BENCH / version


def manifest(version=VERSION):
    return json.loads((path(version) / "manifest.json").read_text())


def load_bins(cols=None, version=VERSION):
    return pd.read_parquet(path(version) / "bins.parquet", columns=cols)


def load_pairs(version=VERSION):
    return pd.read_csv(path(version) / "pairs.tsv", sep="\t", low_memory=False)


def intervals(version=VERSION):
    return pd.read_csv(path(version) / "intervals.tsv", sep="\t")


def split(bins, fold, **kw):
    return du.split(bins, fold, **kw)


def load_normal(cols=None, version=VERSION):
    return pd.read_parquet(path(version) / "normal.parquet", columns=cols)


def normal_regions(version=VERSION):
    return pd.read_csv(path(version) / "normal_regions.tsv", sep="\t")


def normal_split(normal, fold):
    """Boolean masks (train, test) of normal bins for fold k (whole autosomes per fold, so a locus is on one side in
    every person), confident bins only."""
    tr, te = du.normal_split(normal, fold)
    ok = normal["confident"].to_numpy(bool)
    return ok & tr, ok & te


@lru_cache(maxsize=None)
def _twobit(hap):
    import py2bit
    return py2bit.open(str(P.CHM13_2BIT if hap == "CHM13" else P.GENOMES / hap / "genome.2bit"))


def sequence(hap, contig, start, end):
    """Uppercase sequence of [start, end) on the haplotype's assembly, padded with N outside the contig."""
    tb = _twobit(hap)
    size = tb.chroms(contig)
    a, e = max(start, 0), min(end, size)
    s = tb.sequence(contig, a, e).upper() if e > a else ""
    return "N" * (a - start) + s + "N" * (end - max(e, a))


def normal_pairs(version=VERSION):
    """Matched normal pairs: two segments of normal test regions of one haplotype and fold, the single-copy analog of
    a copy pair, compared bin by bin. Columns: pair, region1, region2, hap, fold, i1, i2 (rows of load_normal), j."""
    return pd.read_parquet(path(version) / "normal_pairs.parquet")


def halves(version=VERSION):
    """Pseudo-replicates: pair_<mod>_A, pair_<mod>_B (rows of load_bins), normal_<mod> (rows of load_normal); each
    (20 splits, 2 halves, rows), mod fire or meth."""
    import numpy as np
    return dict(np.load(path(version) / "halves.npz"))


def load_modalities(version=VERSION):
    """The dataset's other measurements of every pair row: A_<m>, B_<m>, dT_<m>, m in nuc, rna, atac, srna."""
    return pd.read_parquet(path(version) / "modalities.parquet")


def load_normal_modalities(version=VERSION):
    return pd.read_parquet(path(version) / "normal_modalities.parquet")


def modality_halves(version=VERSION):
    """pair_<m>_A, pair_<m>_B (rows of load_bins), normal_<m> (rows of load_normal): (20 splits, 2 halves, rows)."""
    import numpy as np
    return dict(np.load(path(version) / "modality_halves.npz"))


# targets: FIRE and methylation (bins columns) and the dataset modalities (modality columns)
TARGETS = {"fire": "", "meth": "_m", "nuc": "_nuc", "rna": "_rna", "atac": "_atac", "srna": "_srna"}


def targets(version=VERSION):
    """{target: column suffix} available in this subset, less DROPPED_TARGETS."""
    have = (path(version) / "modalities.parquet").exists()
    return {t: s for t, s in TARGETS.items() if (t in ("fire", "meth") or have) and t not in DROPPED_TARGETS}


def load_bins_all(version=VERSION):
    """load_bins() with the modality columns appended (same rows)."""
    b = load_bins(version=version)
    if (path(version) / "modalities.parquet").exists():
        m = load_modalities(version)
        b = pd.concat([b, m[[c for c in m.columns if c not in b.columns]]], axis=1)
    return b


def load_normal_all(version=VERSION):
    """load_normal() with the normal modality columns appended (same rows)."""
    n = load_normal(version=version)
    if (path(version) / "normal_modalities.parquet").exists():
        n = pd.concat([n, load_normal_modalities(version)], axis=1)
    return n


def target_ok(table, target):
    """Rows usable for a target: the modality's own confident flag (rna); FIRE's confident otherwise."""
    import numpy as np
    c = f"confident_{target}"
    return table[c].to_numpy(bool) if c in table else np.ones(len(table), bool)


def target_halves(target, version=VERSION):
    """Pseudo-replicates of a target, as (pair A, pair B, normal), each (20, 2, rows)."""
    h = halves(version) if target in ("fire", "meth") else modality_halves(version)
    return h[f"pair_{target}_A"], h[f"pair_{target}_B"], h[f"normal_{target}"]
