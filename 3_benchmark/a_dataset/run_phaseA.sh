#!/usr/bin/env bash
# v2 phase A for one person: duplicated regions (11), self alignment / segments / pairs (12), synteny anchors (13).
#   bash run_phaseA.sh <individual> [threads]
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/build_env.sh"
cd "$(dirname "$0")/scripts"
i=$1; T=${2:-16}
source ~/miniforge3/etc/profile.d/conda.sh; conda activate dx2
export PYTHONHASHSEED=0                                         # TMPDIR: build_env.sh
L=../$LOGS/$i; mkdir -p "$L"
for s in 11_blocks 12_selfaln 13_synteny; do
  echo "[$(date '+%F %T')] $i: $s"
  if [[ $s == 11_blocks ]]; then python -W ignore $s.py "$i" > "$L/$s.log" 2>&1; else python -W ignore $s.py "$i" "$T" > "$L/$s.log" 2>&1; fi
done
echo "[$(date '+%F %T')] $i: phase A done"
