#!/usr/bin/env bash
# The readouts of the talk on the pooled benchmark, and their scores.   bash run.sh [gpu]
# ~5 min per probe run and ~25 min for the depth-aware readout on one GPU (A30); scoring ~15 min on CPU.
set -euo pipefail
cd "$(dirname "$0")"
GPU=${1:-0}
mkdir -p logs
export PYTHONHASHSEED=0 PHR_SUBSET=iter6_v6_lcl
py() { conda run --no-capture-output -n mp_torch python -W ignore "$@"; }
CUDA_VISIBLE_DEVICES=$GPU py train.py configs/probe.yaml name=enformer-probe data.features=enformer > logs/enformer-probe.log 2>&1
CUDA_VISIBLE_DEVICES=$GPU py train.py configs/probe.yaml name=enformer-lora-probe data.features=enformer_lora > logs/enformer-lora-probe.log 2>&1
CUDA_VISIBLE_DEVICES=$GPU py train.py configs/probe.yaml name=ag-probe > logs/ag-probe.log 2>&1
CUDA_VISIBLE_DEVICES=$GPU py glm_readout.py name=ag-glm-nb > logs/ag-glm-nb.log 2>&1
CUDA_VISIBLE_DEVICES= py score.py enformer-probe enformer-lora-probe ag-probe ag-glm-nb vs ag-glm-nb ag-probe enformer-probe > logs/score_test.log 2>&1
tail -30 logs/score_test.log
