#!/usr/bin/env bash
# Run every stage of the reported physical-host nested evaluation, resumably.
#
#   JOBS=10 bash experiments/run_physical_host_full.sh
#
# Every (stage, seed, outer fold) is one short-lived Python process, so memory is released
# after each fold, and finished folds (results/cache/*.npz) are skipped. JOBS caps the number
# of concurrent processes (each uses VETTING_THREADS threads, default 2, and ~1.1 GB).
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

jobs_list() {
  for f in 0 1 2 3 4; do for s in $SEEDS; do
    [ -f "$CACHE/members_seed${s}_fold${f}.npz" ] || \
      echo "$PY $S --stage fit --seeds $s --folds $f >> $LOG/fit_$s.log 2>&1"
  done; done
  for f in 0 1 2 3 4; do
    [ -f "$CACHE/shuffle_seed42_fold${f}.npz" ] || \
      echo "$PY $S --stage shuffle --seeds 42 --folds $f >> $LOG/shuffle_42.log 2>&1"
    [ -f "$CACHE/loo_seed42_fold${f}.npz" ] || \
      echo "PHF_WAIT_AGENTS=1 $PY $S --stage loo --seeds 42 --folds $f >> $LOG/loo_42.log 2>&1"
  done
  # search folds wait for their agent fits instead of refitting them
  for f in 0 1 2 3 4; do for s in $SEEDS; do
    [ -f "$CACHE/search_seed${s}_fold${f}.npz" ] || \
      echo "PHF_WAIT_AGENTS=1 $PY $S --stage search --seeds $s --folds $f >> $LOG/search_$s.log 2>&1"
  done; done
}

jobs_list | xargs -P "$JOBS" -I{} bash -c "{}"

missing=0
for s in $SEEDS; do for f in 0 1 2 3 4; do
  for st in members search; do [ -f "$CACHE/${st}_seed${s}_fold${f}.npz" ] || missing=1; done
done; done
if [ $missing -ne 0 ]; then echo "INCOMPLETE: rerun this script" >> "$LOG/report.log"; exit 1; fi

set -e
$PY $S --stage report >> "$LOG/report.log" 2>&1
$PY $S --stage search-report >> "$LOG/report.log" 2>&1
$PY experiments/leakage_audit_physical.py >> "$LOG/report.log" 2>&1
$PY manuscript/build_numbers.py >> "$LOG/report.log" 2>&1
$PY scripts/build_manuscript_tables.py >> "$LOG/report.log" 2>&1
$PY manuscript/generate_figures.py >> "$LOG/report.log" 2>&1
echo "ALL STAGES DONE $(date -Is)" >> "$LOG/report.log"
