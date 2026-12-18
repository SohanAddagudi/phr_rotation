#!/usr/bin/env bash
# Enformer LoRA (rank 8 in transformer blocks 9-10, learning rate 1e-4, 3 epochs, seed 7) on the one-person labels,
# and each fold's adapted embedding of every copy row:
#   bash run.sh <gpu> [<fold> ...]        (default: the five folds; ~3.5 h on one A30)
# Needs the block-9 cache of ../a_features (bash ../a_features/run.sh enformer). Log: logs/finetune.log.
# Afterwards: python ../c_readouts/train.py ../c_readouts/configs/probe.yaml name=enformer-lora-probe data.features=enformer_lora
# This is the command that produced the stored files; it was not re-run after the code was consolidated.
set -uo pipefail
cd "$(dirname "$0")"
source "${CONDA_BASE:-$HOME/miniforge3}/etc/profile.d/conda.sh"; conda activate mt_enformer
export PHR_SUBSET=iter4_v6_lcl PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
GPU=${1:?usage: bash run.sh <gpu> [<fold> ...]}; shift
mkdir -p logs
CUDA_VISIBLE_DEVICES=$GPU python -W ignore finetune.py "$@" > logs/finetune.log 2>&1
echo "finetune finished ($?)" >> logs/finetune.log
tail -1 logs/finetune.log
