#!/usr/bin/env bash
# Model inputs of every benchmark copy, step by step (each step resumes where it stopped):
#   bash run.sh enformer        jobs -> one pass per window, shard g of 2 on GPU g (embedding + block-9 cache) -> features
#   bash run.sh alphagenome     jobs -> 6 shards, each taken by whichever GPU is free -> per-copy features -> PCs, raw
#   bash run.sh heads           AlphaGenome's own 128 bp head weights (CPU)
# GPUs: GPUS="0 1" (default). Conda: CONDA_BASE (default ~/miniforge3); envs in ../../envs/. Logs: logs/.
# These are the commands that produced the stored files; they were not re-run after the code was consolidated.
set -uo pipefail
cd "$(dirname "$0")"
source "${CONDA_BASE:-$HOME/miniforge3}/etc/profile.d/conda.sh"
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GPUS=(${GPUS:-0 1})
AG_SHARDS=6
L=logs; mkdir -p $L
say() { echo "[$(date '+%F %T')] $*" | tee -a $L/run.log; }
die() { say "$* FAILED"; exit 1; }

ag_worker() {   # gpu: AlphaGenome shards not yet claimed (mkdir is atomic), one at a time
  local g=$1 s
  conda activate hw_alphagenome
  for s in $(seq 0 $((AG_SHARDS - 1))); do
    grep -qs "shard $s done" $L/ag_embed_s$s.log && continue
    mkdir $L/ag_claim_$s 2>/dev/null || continue
    CUDA_VISIBLE_DEVICES=$g XLA_PYTHON_CLIENT_MEM_FRACTION=${AG_MEM_FRACTION:-0.92} \
      python -W ignore alphagenome_embed.py embed $s $AG_SHARDS >> $L/ag_embed_s$s.log 2>&1
    say "AlphaGenome shard $s on GPU $g exited ($?)"
    rmdir $L/ag_claim_$s
  done
}

case ${1:-} in
  enformer)
    [ ${#GPUS[@]} = 2 ] || die "the Enformer pass is split in 2 shards, one per GPU: set GPUS to two devices"
    conda activate dx2
    python enformer_embed.py jobs > $L/enf_jobs.log 2>&1 || die "Enformer jobs"
    conda activate mt_enformer
    for s in 0 1; do
      CUDA_VISIBLE_DEVICES=${GPUS[$s]} OMP_NUM_THREADS=8 python enformer_embed.py embed $s 2 >> $L/enf_embed_s$s.log 2>&1 &
    done; wait
    grep -q "shard 0 done" $L/enf_embed_s0.log && grep -q "shard 1 done" $L/enf_embed_s1.log || die "Enformer pass"
    CUDA_VISIBLE_DEVICES=${GPUS[0]} OMP_NUM_THREADS=16 python enformer_embed.py features > $L/enf_features.log 2>&1 \
      || die "Enformer features"
    say "Enformer pass + features done" ;;
  alphagenome)
    conda activate dx2
    python alphagenome_embed.py jobs > $L/ag_jobs.log 2>&1 || die "AlphaGenome jobs"
    for g in "${GPUS[@]}"; do ( ag_worker $g ) & done; wait
    for s in $(seq 0 $((AG_SHARDS - 1))); do grep -q "shard $s done" $L/ag_embed_s$s.log || die "AlphaGenome shard $s"; done
    conda activate dx2
    python alphagenome_embed.py features > $L/ag_features.log 2>&1 || die "AlphaGenome features"
    conda activate mp_torch
    python alphagenome_features.py pcs >> $L/ag_features.log 2>&1 || die "AlphaGenome PCs"
    python alphagenome_features.py raw >> $L/ag_features.log 2>&1 || die "AlphaGenome raw features"
    say "AlphaGenome pass + features done" ;;
  heads)
    conda activate hw_alphagenome
    CUDA_VISIBLE_DEVICES= python -W ignore alphagenome_heads.py > $L/ag_heads.log 2>&1 || die "AlphaGenome heads"
    say "AlphaGenome head weights done" ;;
  *) echo "usage: bash run.sh enformer|alphagenome|heads"; exit 1 ;;
esac
