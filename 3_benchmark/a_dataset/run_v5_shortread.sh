#!/usr/bin/env bash
# Release 5.0.0 step 53: matched short-read ATAC / RNA (HG03516, HG002 and the 4 ONT LCLs): download, index, align,
# count. Python from env dx2 (dataset code), aligners from env dx_shortread (envs/dx_shortread.yml). Resumable.
#   bash run_v5_shortread.sh [threads=32]
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/build_env.sh"
cd "$(dirname "$0")/scripts"
T=${1:-32}
source ~/miniforge3/etc/profile.d/conda.sh; conda activate dx2
export PATH="$HOME/miniforge3/envs/dx_shortread/bin:$PATH" PYTHONHASHSEED=0   # TMPDIR: build_env.sh
L=../$LOGS/v5; mkdir -p $L
people=$($HOME/miniforge3/envs/dx2/bin/python -c "import importlib; m = importlib.import_module('53_shortread'); print(' '.join(m.SHORTREAD))")
for i in $people; do
  for s in download index align count; do
    echo "[$(date '+%F %T')] $i $s"
    $HOME/miniforge3/envs/dx2/bin/python -W ignore 53_shortread.py $s $i $T > $L/53_${s}_$i.log 2>&1
  done
done
echo "[$(date '+%F %T')] done"
