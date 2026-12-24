#!/usr/bin/env bash
# Recreate every stored result, check the final test against its stored files, and run the tests. About 2 minutes on 4 cores.
set -euo pipefail
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1; PY=${PYTHON:-python}
"$PY" analysis/01_ranking.py & a=$!; "$PY" analysis/02_segments.py & b=$!; "$PY" analysis/03_explain.py & c=$!
wait $a; wait $b; wait $c
"$PY" analysis/05_final_evaluation.py --verify
"$PY" analysis/04_figures.py
"$PY" -m pytest -q
