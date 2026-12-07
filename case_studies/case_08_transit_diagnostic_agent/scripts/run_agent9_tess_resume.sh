#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3.12}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-agent9}"
LOG_DIR="${LOG_DIR:-case_studies/case_08_transit_diagnostic_agent/results/logs_all_lightcurves}"
STATUS_DIR="${STATUS_DIR:-case_studies/case_08_transit_diagnostic_agent/results/batch_status_all_lightcurves}"

TESS_BATCH_SIZE="${TESS_BATCH_SIZE:-20}"
TESS_WORKERS="${TESS_WORKERS:-3}"
TESS_BATCH_TIMEOUT="${TESS_BATCH_TIMEOUT:-1800}"

mkdir -p "$MPLCONFIGDIR" "$LOG_DIR" "$STATUS_DIR"

count_tess_seed_rows() {
  "$PYTHON_BIN" - <<'PY'
import pandas as pd
df = pd.read_csv("case_studies/case_08_transit_diagnostic_agent/results/agent9_manifest.csv")
df = df[(df["has_agent9_seed"] == True) & (df["source_mission"] == "TESS")]
print(len(df))
PY
}

wait_for_slot() {
  local max_workers="$1"
  while (( $(jobs -pr | wc -l) >= max_workers )); do
    wait -n || true
  done
}

run_tess_batches() {
  local total="$1"
  local index=0
  echo "===== Phase: TESS resume Lightkurve/MAST + Agent 9 views ====="
  echo "rows=$total batch_size=$TESS_BATCH_SIZE workers=$TESS_WORKERS timeout=$TESS_BATCH_TIMEOUT"
  while (( index < total )); do
    local end=$(( index + TESS_BATCH_SIZE ))
    local log_file="$LOG_DIR/tess_lightkurve_${index}_${end}.log"
    local status_file="$STATUS_DIR/tess_lightkurve_${index}_${end}.csv"
    wait_for_slot "$TESS_WORKERS"
    echo "START TESS start_index=$index end=$end log=$log_file"
    (
      timeout "${TESS_BATCH_TIMEOUT}s" env PYTHONUNBUFFERED=1 MPLCONFIGDIR="$MPLCONFIGDIR" "$PYTHON_BIN" \
        case_studies/case_08_transit_diagnostic_agent/scripts/download_agent9_light_curves.py \
        --mission TESS \
        --start-index "$index" \
        --max-candidates "$TESS_BATCH_SIZE" \
        --status "$status_file" \
        >"$log_file" 2>&1
    ) &
    index=$end
  done
  wait || true
}

echo "Agent 9 TESS resume"
echo "PYTHON_BIN=$PYTHON_BIN"
echo "LOG_DIR=$LOG_DIR"
echo "STATUS_DIR=$STATUS_DIR"
echo "disk:"
df -h .

if [[ ! -f case_studies/case_08_transit_diagnostic_agent/results/agent9_manifest.csv ]]; then
  echo "===== Phase: build manifest ====="
  "$PYTHON_BIN" case_studies/case_08_transit_diagnostic_agent/scripts/build_agent9_manifest.py
fi

tess_total="$(count_tess_seed_rows)"
run_tess_batches "$tess_total"

echo "===== Phase: final coverage ====="
"$PYTHON_BIN" pipeline_2/scripts/check_lightcurve_readiness.py | tee "$LOG_DIR/tess_resume_final_readiness.txt"
echo "Agent 9 NPZ files: $(find raw_data/light_curves/agent9/views -name '*.npz' | wc -l)"
