#!/usr/bin/env bash
# Run one per-person script for a list of people, P at a time; a person already locked (running or done) is skipped.
#   bash run_queue.sh <phase script> <P> <threads> <person> [...]
set -uo pipefail
source "$(cd "$(dirname "$0")" && pwd)/build_env.sh"
cd "$(dirname "$0")"
script=$1; P=$2; T=$3; shift 3
name=$(basename "$script" .sh)
mkdir -p $LOGS/locks
printf '%s\n' "$@" | xargs -P "$P" -I{} sh -c "mkdir $LOGS/locks/$name.{} 2>/dev/null || exit 0; bash $script {} $T >> $LOGS/$name.{}.log 2>&1 && echo '{} ok' || echo '{} FAILED'"
