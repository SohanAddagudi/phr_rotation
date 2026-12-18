#!/usr/bin/env bash
# The benchmark subset iter4_v6_lcl (one-person labels) from dataset 6.0.0.   bash run.sh [first step: 1-6]
# Steps 1 and 6 run from the data kept on the NAS. Steps 2-4 read build intermediates of dataset 6.0.0 that were
# removed after the rotation (per-base methylation tracks, per-split truth, per-modality sums): rebuild them with
# ../a_dataset first, or keep the stored outputs of these steps (normal.parquet, halves.npz, modalities.parquet, ...).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
FIRST=${1:-1}
run() { [ "$1" -ge "$FIRST" ] || return 0; echo "== $2"; conda run --no-capture-output -n dx2 python -W ignore "$2" > "logs/${2%.py}.log" 2>&1 || { echo "FAILED: logs/${2%.py}.log"; exit 1; }; }
run 1 01_make_dev.py                # families drawn per fold, people x copies caps -> bins.parquet, families.tsv, pairs.tsv, intervals.tsv
run 2 02_make_normal.py             # normal (single-copy) test regions -> normal.parquet
run 3 03_halves.py                  # fibre-half pseudo-replicates of every row -> halves.npz
run 4 04_modalities.py              # long-read RNA (and the dataset's other modalities) of every row, with read halves
run 6 06_matched_normal_pairs.py    # one matched normal pair per copy pair -> normal_pairs.parquet, results/tables/benchmark/normal_match_balance.tsv
