#!/usr/bin/env bash
# Availability-information and agent-layer controls on the reported run's folds and agents.
#
#   JOBS=8 VETTING_THREADS=3 bash experiments/run_controls.sh
#
# Reads the cached nested agent fits of the reported run (run_physical_host_full.sh first);
# one short-lived process per (seed, outer fold); finished folds are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
JOBS=${JOBS:-4}
RUN=runs/2026-12-07_catalog_v4_physical_host
LOG=$RUN/logs
CACHE=$RUN/results/cache
SEEDS="7 42 101 314 555 1337 2023 2024"
S=experiments/physical_host_full.py
mkdir -p "$LOG"

for f in 0 1 2 3 4; do for s in $SEEDS; do
  [ -f "$CACHE/controls_seed${s}_fold${f}.npz" ] || \
    echo "PHF_WAIT_AGENTS=1 $PY $S --stage controls --seeds $s --folds $f >> $LOG/controls_$s.log 2>&1"
done; done | xargs -P "$JOBS" -I{} bash -c "{}"

for s in $SEEDS; do for f in 0 1 2 3 4; do
  [ -f "$CACHE/controls_seed${s}_fold${f}.npz" ] || { echo "INCOMPLETE: rerun" >> "$LOG/controls_report.log"; exit 1; }
done; done
$PY $S --stage controls-report >> "$LOG/controls_report.log" 2>&1
echo "CONTROLS DONE $(date -Is)" >> "$LOG/controls_report.log"
