#!/bin/bash
# Run the first test end to end: regions -> model predictions -> measured signal -> probe -> scores
# -> the table behind the slide "PHRs are predicted like other duplications".
#
#   bash run.sh              # all steps
#   bash run.sh 4            # start from step 4 (no GPU needed when the predictions exist)
#   GPU=1 bash run.sh        # GPU for Enformer (default 0)
#   GPUS=0 bash run.sh       # GPUs for Borzoi, one worker each (default 0,1)
#
# Step 3 is the only GPU step. It does nothing when every per-region prediction exists, and is
# resumable otherwise. Do not run the two step 5 fits at the same time as other heavy jobs: the
# ridge fits use every CPU core.
# Conda environments: phr_bench, phr_enformer, phr_borzoi (../envs; see README.md for phr_borzoi).
# One log per step in <data>/first_test/logs/.
set -euo pipefail
cd "$(dirname "$0")"
START=${1:-1}
CONDA=$(command -v conda || echo "$HOME/miniforge3/bin/conda")
py() {   # py <env> <script> [args...]
  local env=$1; shift
  "$CONDA" run --no-capture-output -n "$env" python "$@"
}
# data folder and scratch come from ../paths.py; temporary files never go to the node's /tmp
FIRST=$(cd .. && py phr_bench -c "import paths; print(paths.FIRST)")
TMPDIR=$(cd .. && py phr_bench -c "import paths; print(paths.TMP)")
export TMPDIR
export TF_CPP_MIN_LOG_LEVEL=2
IFS=, read -ra GPU_LIST <<< "${GPUS:-0,1}"
LOGS="$FIRST/logs"
mkdir -p "$LOGS" "$TMPDIR"

step() {   # step <number> <log name> <env> <script> [args...]
  local n=$1 log=$2; shift 2
  (( n < START )) && return 0
  echo "[$(date '+%F %T')] step $n: $log"
  py "$@" > "$LOGS/$log.log" 2>&1 || { echo "  FAILED - see $LOGS/$log.log"; exit 1; }
}

step 1 01_build_regions phr_bench 01_build_regions.py
step 2 02_make_windows  phr_bench 02_make_windows.py

# ---------------------------------------------------------------- step 3: GPU
CUDA_VISIBLE_DEVICES=${GPU:-0} step 3 03_predict_enformer phr_enformer 03_predict_enformer.py
if (( START <= 3 )); then
  echo "[$(date '+%F %T')] step 3: 03_predict_borzoi"
  rm -rf "$FIRST/borzoi/pred/claims"            # stale claims from an interrupted run
  pids=()
  for i in "${!GPU_LIST[@]}"; do
    CUDA_VISIBLE_DEVICES=${GPU_LIST[$i]} py phr_borzoi 03_predict_borzoi.py --part "$i" \
      > "$LOGS/03_predict_borzoi_part$i.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || { echo "  FAILED - see $LOGS/03_predict_borzoi_part*.log"; exit 1; }; done
  CUDA_VISIBLE_DEVICES="" step 3 03_predict_borzoi_assemble phr_borzoi 03_predict_borzoi.py --assemble
fi
# ---------------------------------------------------------------- end of the GPU step

step 4 04_extract_truth phr_bench 04_extract_truth.py
for m in enformer borzoi; do
  step 5 "05_fit_probe_$m" "phr_$m" 05_fit_probe.py --model "$m"
  step 6 "06_score_regions_$m" "phr_$m" 06_score_regions.py --model "$m"
done
step 7 07_class_summary phr_bench 07_class_summary.py
echo "[$(date '+%F %T')] done - see ../results/tables/first_test/class_summary.tsv"
