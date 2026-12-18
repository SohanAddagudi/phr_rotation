#!/usr/bin/env bash
# v2 phase C (global, after phase B for everyone): families, folds, leakage, setting choice, compile.
# (As run, 20_synteny_check.py followed 20_v1def.py and 31_report.py followed 30_compile.py: two reports against the
# deleted v1 dataset that feed no later step; they are not part of this repository.)
#   bash run_phaseC.sh [P=6]      (P = people at a time in the per-person leakage step)
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/build_env.sh"
cd "$(dirname "$0")"
P=${1:-6}
source ~/miniforge3/etc/profile.d/conda.sh; conda activate dx2
export PYTHONHASHSEED=0                                         # TMPDIR: build_env.sh
mkdir -p $LOGS $RESULTS
PEOPLE=$(cd scripts && python -c "import dx2; print(' '.join(dx2.PEOPLE))")
SETTINGS=$(cd scripts && python -c "import dx2; print(' '.join(dx2.LINK_SETTINGS))")
g() { echo "[$(date '+%F %T')] $1"; (cd scripts && python -W ignore "$@" > ../$LOGS/global_$(basename $1 .py).log 2>&1); }
g 20_graph.py                                                   # families per setting, bridges
g 20_v1def.py                                                   # v1 definition on v2 data (before/after)
g 21_folds.py $SETTINGS v1def                                   # affinity-aware folds, weights, independent units
g 22_leakage.py --bits $SETTINGS v1def                          # training-sequence bitmasks (clears stale tables)
echo "[$(date '+%F %T')] 22_leakage per person"
printf '%s\n' $PEOPLE | xargs -P "$P" -I{} sh -c "cd scripts && python -W ignore 22_leakage.py {} $SETTINGS v1def > ../$LOGS/{}/22_leakage.log 2>&1"
g 23_genomewide.py $SETTINGS v1def
g 24_select.py                                                  # leakage gate (exits 1 if no setting passes) + choice
g 30_compile.py
echo "[$(date '+%F %T')] phase C done"
