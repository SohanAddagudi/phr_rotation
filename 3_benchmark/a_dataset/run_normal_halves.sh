#!/usr/bin/env bash
# Release 4.0.0: step 48 (fiber split halves of the normal test regions, every person; after phase D and step 47),
# then step 49 (normal test pairs, completeness check, release files).
# Resumable: a person with genomewide/normal/halves/<ind>.check.tsv is skipped.
#   bash run_normal_halves.sh [workers per person] [people in parallel]
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/build_env.sh"
cd "$(dirname "$0")/scripts"
W=${1:-6}; P=${2:-4}
source ~/miniforge3/etc/profile.d/conda.sh; conda activate dx2
export PYTHONHASHSEED=0                                         # TMPDIR: build_env.sh
mkdir -p ../$LOGS/normal_halves
people=$(python -c "import dx2; print(' '.join(dx2.PEOPLE))")
echo "[$(date '+%F %T')] start: $people"
printf '%s\n' $people | xargs -P "$P" -I{} bash -c \
  "python -W ignore 48_normal_halves.py {} $W > ../$LOGS/normal_halves/{}.log 2>&1 && echo \"[\$(date '+%F %T')] {} done\" || echo \"[\$(date '+%F %T')] {} FAILED\""
python -W ignore 49_release4.py > ../$LOGS/49_release4.log 2>&1
echo "[$(date '+%F %T')] finished"
