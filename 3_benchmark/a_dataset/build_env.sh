# Sourced by every runner: where the build's data, result tables and scratch are (from scripts/dx2.py, i.e. the
# repository's paths.py), and the log folder. LOGS is relative to this folder (every runner works from it or from
# scripts/); DDIR, RESULTS and TMPDIR are absolute.
STAGE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
read -r DDIR RESULTS TMPDIR < <("$HOME/miniforge3/envs/dx2/bin/python" -c "import sys; sys.path.insert(0, '$STAGE/scripts'); import dx2; print(dx2.DATA, dx2.RES, dx2.TMP)") || true
[ -n "${DDIR:-}" ] && [ -n "${RESULTS:-}" ] && [ -n "${TMPDIR:-}" ] || { echo "build_env.sh: scripts/dx2.py did not give the paths" >&2; exit 1; }
export TMPDIR
LOGS=logs
