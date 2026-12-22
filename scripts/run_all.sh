#!/usr/bin/env bash
# Run the complete pipeline in order (Section "Code and Data Availability").
# Usage: scripts/run_all.sh            full study (results/, figures/)
#        ARBQ_QUICK=1 scripts/run_all.sh   smoke run in minutes (results_quick/, figures_quick/)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
for s in 01_forecasts 02_power 03_penalty 04_replay 05_benchmark 06_analysis; do
  echo "=== $s ($(date '+%H:%M:%S'))"
  "$PY" "scripts/$s.py"
done
echo "=== done ($(date '+%H:%M:%S'))"
