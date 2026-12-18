#!/usr/bin/env bash
# v2 phase D (after phase C): per-base counts, genome-wide table, leakage on the assemblies.
#   bash run_phaseD.sh [P=2]      (P = people at a time; each runs TRACK_WORKERS contigs in parallel)
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/build_env.sh"
cd "$(dirname "$0")"
P=${1:-2}
source ~/miniforge3/etc/profile.d/conda.sh; conda activate dx2
export PYTHONHASHSEED=0                                         # TMPDIR: build_env.sh
mkdir -p $LOGS $RESULTS
PEOPLE=$(cd scripts && python -c "import dx2; print(' '.join(dx2.PEOPLE))")
g() { echo "[$(date '+%F %T')] $1"; (cd scripts && python -W ignore "$@" > ../$LOGS/global_$(basename $1 .py).log 2>&1); }
bash run_queue.sh run_phaseD_person.sh "$P" 16 $PEOPLE          # 40 tracks, 41 assembly alignments, 42 exclusions, 43 counts
for i in $PEOPLE; do [ -f "$DDIR/counts/$i.check.tsv" ] \
  || { echo "phase D incomplete for $i ($LOGS/$i/)"; exit 1; }; done
g 44_gw_table.py 8                                              # genome-wide 2 kb tile table with leakage bits
g 45_correct_bins.py                                            # corrected bins table (corrections/bins_<release>.tsv)
g 46_finish.py                                                  # counts into the dataset (fails if a check fails)
g 47_normal.py 8                                                # release 3.0.0: normal regions, chromosome folds, test sample
echo "[$(date '+%F %T')] phase D done"
