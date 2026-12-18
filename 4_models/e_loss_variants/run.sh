#!/usr/bin/env bash
# Scores of the four training-target variants of the Enformer readout (one-person labels). CPU, ~15 min.
set -euo pipefail
cd "$(dirname "$0")"
conda run --no-capture-output -n mp_torch python -W ignore score.py
