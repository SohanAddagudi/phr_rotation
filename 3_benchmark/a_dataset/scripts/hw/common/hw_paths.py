"""Paths and global parameters shared by the homologous_worse modules kept in this folder (hw/).

homologous_worse was the earlier benchmark this build reuses code from: stage 1 (inventory, downloads), stage 2
(covariate tracks, PHR table reader), stage 3 (Fiber-seq slices and per-bin truth) and stage 5 (noise statistics).
Stage-specific parameters live in each stage's config.py, which imports this module. Every path comes from the
repository's paths.py:
  DATA      the dataset build root (paths.DX). The build always ran this code with its data root set to the build's
            (dx2.use_hw), so regions/, covariates/, fiberseq/, truth/ ... are folders of the build.
  HW_DATA   DATA/hw: what homologous_worse kept in its own data root and the build reads: the stage 1 downloads
            (CRAM indexes, the CHM13 CRAM, hg38 masks) and the CHM13 genmap mask (mappability/CHM13).
  GENOMES   the haplotype assemblies (paths.GENOMES; DATA/genomes is a link to it).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))   # repository root (paths.py)
import paths as _P  # noqa: E402

DATA = _P.DX                                                   # large data (the dataset build root)
HW_DATA = DATA / "hw"                                          # stage 1 downloads, CHM13 genmap mask
GENOMES = _P.GENOMES                                           # <hap>/genome.2bit, chrom.sizes, segdups.bed, ...
TMP = _P.TMP                                                   # the only temp location
PUB = _P.PUBLIC
PHR_REPO = _P.PHRS                                             # the PHR repository's tables
INVENTORY = _P.RES / "dataset" / "inventory"                   # stage 1 tables (fire_samples, genome_selection, kinnex_files, ...)

SEED = 0
BIN = 128                     # common resolution (bp)

HPRC_COMMIT = "5a939042026331a823a6307fe36a3d7e0188a6e0"   # human-pangenomics/hprc_intermediate_assembly
HPRC_TABLE_DIR = INVENTORY / "hprc_tables"
HPRC_S3_HTTPS = "https://s3-us-west-2.amazonaws.com/human-pangenomics"
FIRE_BUCKET = "https://s3.kopah.uw.edu/stergachis"

# Keep every tool's temp files inside the data root (never /tmp).
os.environ.setdefault("TMPDIR", str(TMP))
