"""Stage 3 parameters (truth processing). Paths come from common/hw_paths.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from hw_paths import *  # noqa: E402,F401,F403
import hw_paths as _C  # noqa: E402

REGIONS = _C.DATA / "regions"
FIBER = _C.DATA / "fiberseq"                 # per individual: CRAM slices, ft extract tables, diploid ref
TRUTH = _C.DATA / "truth"                    # per haplotype: per-bin truth arrays

SLICE_FLANK = 0                              # regions only (reads overlapping them are kept whole)
N_SPLITS = 20                                # random fiber split-halves (PROTOCOL.md section 5)

# FIRE % accessible, reproduced from the per-fiber data exactly as the FIRE pipeline's track
# (checked on HG01123: r = 1.0 with all.percent.accessible.bw): fibers with >= 10 MSPs and mean
# MSP length >= 10 bp; coverage over each fiber's annotated span (first to last MSP/nucleosome);
# FIRE = MSP with a nonzero FIRE quality; primary alignments only.
FIRE_MIN_MSP = 10
FIRE_MIN_AVE_MSP = 10
CPG_MIN_ML = 128                             # 5mC call: ML >= 128 (p >= 0.5) methylated, else unmethylated

FIRE_SOURCES = {
    # individual -> (CRAM url or local path, crai, sample folder for the official bigWig)
    "CHM13": (str(_C.DATA / "fiberseq/CHM13/CHM13_DSA-fire-v0.1-filtered.cram"),
              str(_C.DATA / "fiberseq/CHM13/CHM13_DSA-fire-v0.1-filtered.cram.crai"),
              None),
}


def fire_source(ind):
    """(cram, crai, official percent-accessible bigWig URL or None) for one individual."""
    if ind in FIRE_SOURCES:
        return FIRE_SOURCES[ind]
    import pandas as pd
    sel = pd.read_csv(_C.INVENTORY / "genome_selection.tsv", sep="\t")
    sel = sel[sel.tier != "B"].set_index("individual")          # HG03516 is also listed in tier B
    sample = "HG002" if ind == "HG002" else sel.loc[ind, "platform"].split("(")[1].rstrip(")")
    cram = f"{_C.FIRE_BUCKET}/public/HPRCv2/FIRE-bams/{sample}.dsa.cram"
    crai = str(_C.DATA / f"fiberseq/{ind}/{sample}.dsa.cram.crai")
    bw = f"{_C.FIRE_BUCKET}/public/HPRCv2/FIRE-tracks/{sample}/trackHub-v0.1/bw/all.percent.accessible.bw"
    return cram, crai, bw


def chm13_official_bw():
    return str(_C.PUB / "fiberseq_chm13/all.percent.accessible.bw")
