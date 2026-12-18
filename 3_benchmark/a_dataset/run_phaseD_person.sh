#!/usr/bin/env bash
# v2 phase D for one person (after phase C): per-base tracks (40), assembly alignments (41), exclusions (42),
# pair-bin counts (43). Resumable: finished outputs are skipped.
#   bash run_phaseD_person.sh <individual> [threads]
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/build_env.sh"
cd "$(dirname "$0")/scripts"
i=$1; T=${2:-16}
source ~/miniforge3/etc/profile.d/conda.sh; conda activate dx2
export PYTHONHASHSEED=0                                         # TMPDIR: build_env.sh
L=../$LOGS/$i; mkdir -p "$L"
D=$DDIR
echo "[$(date '+%F %T')] $i 40_tracks"
python -W ignore 40_tracks.py "$i" > "$L/40_tracks.log" 2>&1
echo "[$(date '+%F %T')] $i 41_hapmap"
python -W ignore 41_hapmap.py "$i" "$T" > "$L/41_hapmap.log" 2>&1
echo "[$(date '+%F %T')] $i 42_exclusions"
[ -f "$D/genomewide/exclusions/$i.summary.tsv" ] || python -W ignore 42_exclusions.py "$i" > "$L/42_exclusions.log" 2>&1
echo "[$(date '+%F %T')] $i 43_pair_counts"
[ -f "$D/counts/$i.check.tsv" ] || python -W ignore 43_pair_counts.py "$i" > "$L/43_pair_counts.log" 2>&1
echo "[$(date '+%F %T')] $i done"
