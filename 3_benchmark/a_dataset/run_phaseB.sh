#!/usr/bin/env bash
# v2 phase B for one person (after phase A for everyone and the global steps 14 and 16 --select):
# library mapping (15), allelic pairs (16), Fiber-seq truth (17 a, b), noise v2 (18), per-bin table (19).
#   bash run_phaseB.sh <individual> [threads]
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/build_env.sh"
cd "$(dirname "$0")/scripts"
i=$1; T=${2:-12}
source ~/miniforge3/etc/profile.d/conda.sh
export PYTHONHASHSEED=0                                         # TMPDIR: build_env.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
L=../$LOGS/$i; mkdir -p "$L"
step() { local env=$1 name=$2; shift 2; echo "[$(date '+%F %T')] $i: $name"; conda activate "$env"; python -W ignore "$@" > "$L/$name.log" 2>&1; }
step dx2      15_libmap  15_libmap.py "$i" "$T"
step dx2      16_allelic 16_allelic.py "$i" 4
step hw_fiber 17a_fiber  17_fiber.py a "$i" "$T"
step dx2      17b_fiber  17_fiber.py b "$i"
step dx2      18_noise   18_noise.py "$i" 8
step dx2      19_bins    19_bins.py "$i"
echo "[$(date '+%F %T')] $i: phase B done"
