"""Every path of the project in one place.

Code, result tables and figures live in this repository. All data live under DATA (the NAS). To run the project
somewhere else, set the environment variable PHR_ROTATION_DATA to the new data root; nothing else holds a path.

    import paths as P            # every script adds the repository root to sys.path first (see lib/__init__.py)

Layout of DATA (README.md, "Data", says what writes and reads each folder):
    phrs/          the PHR repository's tables (pangenome/phrs): the source of every PHR coordinate
    public/        public reference data and model weights (CHM13 genome, annotation, Enformer / Borzoi / AlphaGenome)
    genomes/       <haplotype>/genome.2bit and chain to CHM13 for the 50 haplotypes of the 25 cell lines
    dataset_v6/    dataset 6.0.0: every duplicated copy pair of 26 genomes, bin by bin (3_benchmark/a_dataset)
    benchmark/     the subsets the models are trained and scored on: iter4_v6_lcl (one-person labels) and
                   iter6_v6_lcl (labels pooled over people; the final benchmark), and the pooling intermediates
    features/      frozen Enformer / AlphaGenome embeddings of every benchmark row
    runs/          trained readouts: predictions and weights per run
    first_test/    CHM13 regions, model predictions and Fiber-seq truth of the first test (2_first_test)
    analysis/      intermediates of 5_why (AlphaGenome runs of the swap experiments, per-unit tables, ...)
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent
DATA = Path(os.environ.get("PHR_ROTATION_DATA", "/pollard/data/projects/subtelomere_rotation/data"))
TMP = DATA / "tmp"                                   # scratch; never /tmp (shared node)
RES = REPO / "results" / "tables"                    # result tables (small, in git)
FIG = REPO / "results" / "figures"                   # figures (in git)

# ---------------------------------------------------------------- public inputs
PHRS = DATA / "phrs"
PHR_TABLE = PHRS / "all-vs-all.1Mb.p95.id95.len.tsv"   # one row per subtelomeric flank of 465 assemblies: PHR position, partner arms
PUBLIC = DATA / "public"
CHM13_2BIT = PUBLIC / "genome" / "hs1.2bit"
CHM13_SIZES = PUBLIC / "genome" / "hs1.chrom.sizes.txt"
HG38_FA = PUBLIC / "genome" / "hg38.fa"
ENFORMER_TF = PUBLIC / "models" / "enformer"           # TF SavedModel (first test)
BORZOI_DIR = PUBLIC / "models" / "borzoi"              # params_pred.json, f3c<r>/ (first test)
ALPHAGENOME_CKPT = PUBLIC / "models" / "alphagenome" / "all_folds"
HF_HOME = PUBLIC / "models" / "hf"                     # Hugging Face cache: EleutherAI/enformer-official-rough
GENOMES = DATA / "genomes"                             # <hap>/genome.2bit, to_chm13.chain.gz

# ---------------------------------------------------------------- dataset 6.0.0 and the benchmark subsets
DX = DATA / "dataset_v6"                               # build root of dataset 6.0.0
DS = DX / "dataset"                                    # the release: bins tables, dataset_utils.py
BINS, COUNTS, MODS = DS / "bins.v6.0.0.parquet", DS / "bins_counts.parquet", DS / "bins_modalities.v6.0.0.parquet"
BENCH = DATA / "benchmark"
SUB4 = BENCH / "iter4_v6_lcl"                          # one-person labels (every row has an embedding)
SUB6 = BENCH / "iter6_v6_lcl"                          # the same rows, labels pooled over people where possible (final)
POOL = BENCH / "pooling"                               # register/, units/, normal/ of the pooling build (3_benchmark/c_pooled)
LOCUS = BENCH / "locus"                                # CHM13 place of every row, immunoglobulin flag, RefSeq exons

# ---------------------------------------------------------------- features and runs
FEATS = DATA / "features"                              # one row per copy: copy A of every pair row, copy B, normal bins
FEAT_AG = FEATS / "alphagenome"                        # agpc.f16.npy (512 PCs), agraw.f16.npy (3,072, standardised), agpca.npz,
                                                       # jobs.tsv (the 1 Mb windows), ag_heads128.npz (AlphaGenome's own heads)
FEAT_ENF = FEATS / "enformer"                          # views.f16.npy (rows, 2 strands, 512 PCs), pca.npz, jobs.tsv
FEAT_LORA = FEATS / "enformer_lora"                    # z_f<fold>.f16.npy (512 PCs of the adapted model), adapters_f<fold>.pt
RUNS = DATA / "runs"                                   # <subset>/<run>/
RUNS6 = RUNS / "iter6_v6_lcl"
RUNS4 = RUNS / "iter4_v6_lcl"

# ---------------------------------------------------------------- first test, analysis
FIRST = DATA / "first_test"
ANA = DATA / "analysis"

for _d in (TMP,):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
os.environ.setdefault("TMPDIR", str(TMP))
