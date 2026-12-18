#!/usr/bin/env bash
# Build the pooled benchmark (iter6_v6_lcl) from dataset 6.0.0 and the one-person subset iter4_v6_lcl. ~40 min, CPU.
#   bash run.sh
# Steps overwrite their outputs, except the per-haplotype files of steps 1 and 3 (delete <data>/benchmark/pooling/register
# and .../normal/hap to redo them).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
run() { echo "== $2 ($1)"; conda run --no-capture-output -n "$1" python -W ignore "$2" > "logs/${2%.py}.log" 2>&1 || { echo "FAILED: logs/${2%.py}.log"; exit 1; }; }
run mp_torch 01_register.py   # paralog bins of every haplotype -> locus-representative coordinates (local identity)
run mp_torch 02_units.py      # pooled units, sums over people, halves of the people
run dx2 03_normal.py          # normal bins in every haplotype (chains to CHM13), per-person counts
run mp_torch 04_build.py      # the subset: <data>/benchmark/iter6_v6_lcl
run mp_torch 05_check.py      # checks and replicate r -> results/tables/benchmark/checks.txt, normal_pair_balance.tsv
run dx2 06_locus.py           # CHM13 place of every row, immunoglobulin flag, RefSeq exons
tail -40 logs/05_check.log
