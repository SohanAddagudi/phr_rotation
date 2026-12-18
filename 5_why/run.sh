#!/usr/bin/env bash
# What the predictions look like and what drives them: every step in order.
#   bash run.sh                 all CPU steps (uses the stored AlphaGenome outputs of the GPU steps)
#   bash run.sh 20 22           chosen steps only
#   bash run.sh gpu             also the AlphaGenome runs (steps 21, 23, 32) on GPUs 0 and 1: ~3 h, ~1 h and ~1.7 h; resumable
#   bash run.sh map             also step 50 (minimap2 of every sampled copy against hg38; ~1 h with 54 threads)
# Environments: mp_torch (most steps), hw_core (steps 30, 31, 40, 41, 13: scikit-learn / matplotlib),
# dx2 (steps 10 - 12, 50: minimap2, py2bit), hw_alphagenome (steps 21, 23, 32).
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} PYTHONHASHSEED=0     # fixed thread count: tables reproduce to the last printed digit
mkdir -p logs
steps=("$@")
want() { [ ${#steps[@]} -eq 0 ] || [[ " ${steps[*]} " == *" $1 "* ]] || { [[ " ${steps[*]} " == " gpu " || " ${steps[*]} " == " map " ]] && [ "$2" = cpu ]; }; }
run() { echo "== $2 ($1)"; conda run --no-capture-output -n "$1" python -W ignore "$2" "${@:3}" > "logs/${2%.py}.log" 2>&1 || { echo "FAILED: logs/${2%.py}.log"; exit 1; }; }
ag() { # script, then args before the worker index: two workers, one per GPU
  for g in 0 1; do
    CUDA_VISIBLE_DEVICES=$g XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 conda run --no-capture-output -n hw_alphagenome python -W ignore "$1" "${@:2}" $g/2 > "logs/${1%.py}_p$g.log" 2>&1 &
    sleep 60
  done
  wait
}
# ---- per-unit tables, the real differences, direction, identity
want 01 cpu && run mp_torch 01_people.py
want 02 cpu && run mp_torch 02_variance.py
want 03 cpu && run mp_torch 03_annotate.py
want 04 cpu && run mp_torch 04_differential.py
want 05 cpu && run mp_torch 05_predictions.py
want 06 cpu && run mp_torch 06_pair_kinds.py
want 07 cpu && run mp_torch 07_identity_scaling.py
# ---- example tracks (one-person labels, frozen Enformer readout)
want 10 cpu && run dx2 10_examples_units.py
want 11 cpu && run dx2 11_examples_alignment.py
want 12 cpu && run dx2 12_examples_pick.py
want 13 cpu && run hw_core 13_examples_plot.py
# ---- copy sequence or surroundings: the swap, and less input
want 20 cpu && run mp_torch 20_swap_select.py
if [[ " ${steps[*]} " == *" gpu "* || " ${steps[*]} " == *" 21 "* ]]; then echo "== 21_swap_ag.py"; ag 21_swap_ag.py run; fi
want 22 cpu && run mp_torch 22_swap_analyze.py
if [[ " ${steps[*]} " == *" gpu "* || " ${steps[*]} " == *" 23 "* ]]; then
  for L in 16384 131072 524288; do
    echo "== 23_context_ag.py $L"
    CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 conda run --no-capture-output -n hw_alphagenome python -W ignore 23_context_ag.py $L > logs/23_context_ag_$L.log 2>&1
  done
fi
want 24 cpu && run mp_torch 24_context_score.py
# ---- the swap in the model's latent space (what and where)
want 30 cpu && run hw_core 30_blocks.py
want 31 cpu && run hw_core 31_transplant_select.py
if [[ " ${steps[*]} " == *" gpu "* || " ${steps[*]} " == *" 32 "* ]]; then echo "== 32_transplant_ag.py"; ag 32_transplant_ag.py run; fi
want 33 cpu && run mp_torch 33_transplant.py
# ---- the short-read blind spot
want 40 cpu && run hw_core 40_sample.py
want 41 cpu && run hw_core 41_steer.py
want 42 cpu && run mp_torch 42_steer_readout.py
# ---- the reference genome
if [[ " ${steps[*]} " == *" map "* || " ${steps[*]} " == *" 50 "* ]]; then
  for mode in copies anchors map place; do
    echo "== 50_reference_map.py $mode"
    conda run --no-capture-output -n dx2 python -W ignore 50_reference_map.py $mode 54 > logs/50_reference_map_$mode.log 2>&1
  done
fi
want 51 cpu && run mp_torch 51_reference_status.py
echo "done: results/tables/why/"
