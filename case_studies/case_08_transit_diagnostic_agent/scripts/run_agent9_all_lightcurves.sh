#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3.12}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-agent9}"
LOG_DIR="${LOG_DIR:-case_studies/case_08_transit_diagnostic_agent/results/logs_all_lightcurves}"
STATUS_DIR="${STATUS_DIR:-case_studies/case_08_transit_diagnostic_agent/results/batch_status_all_lightcurves}"

KEPLER_BATCH_SIZE="${KEPLER_BATCH_SIZE:-20}"
KEPLER_WORKERS="${KEPLER_WORKERS:-4}"
KEPLER_BATCH_TIMEOUT="${KEPLER_BATCH_TIMEOUT:-2400}"

K2_BATCH_SIZE="${K2_BATCH_SIZE:-50}"
K2_WORKERS="${K2_WORKERS:-2}"
K2_BATCH_TIMEOUT="${K2_BATCH_TIMEOUT:-1200}"

TESS_BATCH_SIZE="${TESS_BATCH_SIZE:-20}"
TESS_WORKERS="${TESS_WORKERS:-2}"
TESS_BATCH_TIMEOUT="${TESS_BATCH_TIMEOUT:-1800}"

mkdir -p "$MPLCONFIGDIR" "$LOG_DIR" "$STATUS_DIR"

count_seed_rows() {
  local mission="$1"
  "$PYTHON_BIN" - <<PY
import pandas as pd
mission = "$mission"
df = pd.read_csv("case_studies/case_08_transit_diagnostic_agent/results/agent9_manifest.csv")
df = df[df["has_agent9_seed"] == True]
if mission != "all":
    df = df[df["source_mission"] == mission]
print(len(df))
PY
}

count_kepler_targets() {
  "$PYTHON_BIN" - <<'PY'
import pandas as pd
df = pd.read_csv("case_studies/case_08_transit_diagnostic_agent/results/agent9_manifest.csv", dtype={"host_star_id": str})
df = df[(df["source_mission"] == "Kepler") & (df["has_agent9_seed"] == True)]
print(df["host_star_id"].nunique())
PY
}

wait_for_slot() {
  local max_workers="$1"
  while (( $(jobs -pr | wc -l) >= max_workers )); do
    wait -n || true
  done
}

run_kepler_direct_batches() {
  local total="$1"
  local index=0
  echo "===== Phase: Kepler direct FITS + Agent 9 views ====="
  echo "targets=$total batch_size=$KEPLER_BATCH_SIZE workers=$KEPLER_WORKERS timeout=$KEPLER_BATCH_TIMEOUT"
  while (( index < total )); do
    local end=$(( index + KEPLER_BATCH_SIZE ))
    local log_file="$LOG_DIR/kepler_direct_${index}_${end}.log"
    local status_file="$STATUS_DIR/kepler_direct_${index}_${end}.csv"
    wait_for_slot "$KEPLER_WORKERS"
    echo "START Kepler target_index=$index end=$end log=$log_file"
    (
      timeout "${KEPLER_BATCH_TIMEOUT}s" env PYTHONUNBUFFERED=1 MPLCONFIGDIR="$MPLCONFIGDIR" "$PYTHON_BIN" \
        case_studies/case_08_transit_diagnostic_agent/scripts/download_agent9_kepler_direct.py \
        --start-target "$index" \
        --max-targets "$KEPLER_BATCH_SIZE" \
        --status "$status_file" \
        >"$log_file" 2>&1
    ) &
    index=$end
  done
  wait || true
}

run_lightkurve_batches() {
  local mission="$1"
  local total="$2"
  local batch_size="$3"
  local workers="$4"
  local timeout_seconds="$5"
  local index=0
  echo "===== Phase: $mission Lightkurve/MAST fallback + Agent 9 views ====="
  echo "rows=$total batch_size=$batch_size workers=$workers timeout=$timeout_seconds"
  while (( index < total )); do
    local end=$(( index + batch_size ))
    local log_file="$LOG_DIR/${mission,,}_lightkurve_${index}_${end}.log"
    local status_file="$STATUS_DIR/${mission,,}_lightkurve_${index}_${end}.csv"
    wait_for_slot "$workers"
    echo "START $mission start_index=$index end=$end log=$log_file"
    (
      timeout "${timeout_seconds}s" env PYTHONUNBUFFERED=1 MPLCONFIGDIR="$MPLCONFIGDIR" "$PYTHON_BIN" \
        case_studies/case_08_transit_diagnostic_agent/scripts/download_agent9_light_curves.py \
        --mission "$mission" \
        --start-index "$index" \
        --max-candidates "$batch_size" \
        --status "$status_file" \
        >"$log_file" 2>&1
    ) &
    index=$end
  done
  wait || true
}

echo "Agent 9 all-lightcurve preparation"
echo "PYTHON_BIN=$PYTHON_BIN"
echo "LOG_DIR=$LOG_DIR"
echo "STATUS_DIR=$STATUS_DIR"
echo "disk:"
df -h .

echo "===== Phase: rebuild manifest ====="
"$PYTHON_BIN" case_studies/case_08_transit_diagnostic_agent/scripts/build_agent9_manifest.py

echo "===== Phase: K2 local FITS to Agent 9 views ====="
"$PYTHON_BIN" case_studies/case_08_transit_diagnostic_agent/scripts/prepare_agent9_k2_views.py --max-targets 0 \
  >"$LOG_DIR/k2_local_views.log" 2>&1 || true

k2_total="$(count_seed_rows K2)"
kepler_total="$(count_kepler_targets)"
tess_total="$(count_seed_rows TESS)"

run_lightkurve_batches "K2" "$k2_total" "$K2_BATCH_SIZE" "$K2_WORKERS" "$K2_BATCH_TIMEOUT"
run_kepler_direct_batches "$kepler_total"
run_lightkurve_batches "TESS" "$tess_total" "$TESS_BATCH_SIZE" "$TESS_WORKERS" "$TESS_BATCH_TIMEOUT"

echo "===== Phase: final coverage ====="
"$PYTHON_BIN" pipeline_2/scripts/check_lightcurve_readiness.py | tee "$LOG_DIR/final_readiness.txt"
echo "Agent 9 NPZ files: $(find raw_data/light_curves/agent9/views -name '*.npz' | wc -l)"
