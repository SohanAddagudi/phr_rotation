#!/usr/bin/env bash
# Release 5.0.0 steps: step 50 (Fiber-seq nucleosomes, every person) and step 51 (Kinnex RNA, the people with Kinnex:
# 24 of the 26 of release 6.0.0; not CHM13, HG002).
# Resumable: a person with modalities/<mod>/<ind>.check.tsv / .info.tsv is skipped.
#   bash run_v5_fiber_rna.sh [people in parallel=3]
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/build_env.sh"
cd "$(dirname "$0")/scripts"
P=${1:-3}
source ~/miniforge3/etc/profile.d/conda.sh; conda activate dx2
export PYTHONHASHSEED=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4   # TMPDIR: build_env.sh
L=../$LOGS/v5; mkdir -p $L
people=$(python -c "import dx2; print(' '.join(dx2.PEOPLE))")
printf '%s\n' $people | xargs -P "$P" -I{} bash -c \
  "python -W ignore 50_nucleosomes.py {} 8 > $L/50_{}.log 2>&1 && echo \"[\$(date '+%F %T')] {} nuc done\" || echo \"[\$(date '+%F %T')] {} nuc FAILED\""
kin=$(python -c "import pandas as pd, dx2; k=pd.read_csv(dx2.INVENTORY/'kinnex_files.tsv', sep='\t'); print(' '.join(p for p in dx2.PEOPLE if p in set(k.individual)))")
printf '%s\n' $kin | xargs -P "$P" -I{} bash -c \
  "python -W ignore 51_kinnex.py {} 2 > $L/51_{}.log 2>&1 && echo \"[\$(date '+%F %T')] {} rna done\" || echo \"[\$(date '+%F %T')] {} rna FAILED\""
echo "[$(date '+%F %T')] finished"
