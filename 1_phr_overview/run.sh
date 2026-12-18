#!/usr/bin/env bash
# PHR numbers of the talk's first part, from the PHR repository's table. < 1 min.
set -euo pipefail
cd "$(dirname "$0")"
conda run --no-capture-output -n hw_core python phr_summary.py
