#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3.12}"
BATCH_SIZE="${BATCH_SIZE:-20}"
START_TARGET="${START_TARGET:-0}"
TOTAL_TARGETS="${TOTAL_TARGETS:-0}"
BATCH_TIMEOUT="${BATCH_TIMEOUT:-2400}"
LOG_DIR="${LOG_DIR:-case_studies/case_08_transit_diagnostic_agent/results/logs}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-agent9}"

mkdir -p "$LOG_DIR" "$MPLCONFIGDIR"

if [[ "$TOTAL_TARGETS" == "0" ]]; then
  TOTAL_TARGETS="$("$PYTHON_BIN" - <<'PY'
import pandas as pd
df = pd.read_csv("case_studies/case_08_transit_diagnostic_agent/results/agent9_manifest.csv", dtype={"host_star_id": str})
df = df[(df["source_mission"] == "Kepler") & (df["has_agent9_seed"] == True)]
print(df["host_star_id"].nunique())
PY
)"
fi

echo "Agent 9 direct Kepler batch download"
echo "START_TARGET=$START_TARGET"
echo "TOTAL_TARGETS=$TOTAL_TARGETS"
echo "BATCH_SIZE=$BATCH_SIZE"
echo "BATCH_TIMEOUT=$BATCH_TIMEOUT"

index="$START_TARGET"
while (( index < TOTAL_TARGETS )); do
  end=$(( index + BATCH_SIZE ))
  log_file="$LOG_DIR/agent9_kepler_direct_${index}_${end}.log"
  echo "===== direct batch start=$index end=$end log=$log_file ====="
  set +e
  timeout "${BATCH_TIMEOUT}s" env PYTHONUNBUFFERED=1 MPLCONFIGDIR="$MPLCONFIGDIR" "$PYTHON_BIN" \
    case_studies/case_08_transit_diagnostic_agent/scripts/download_agent9_kepler_direct.py \
    --start-target "$index" \
    --max-targets "$BATCH_SIZE" \
    >"$log_file" 2>&1
  status="$?"
  set -e
  if [[ "$status" == "124" ]]; then
    echo "TIMEOUT direct batch start=$index; continuing"
  elif [[ "$status" != "0" ]]; then
    echo "FAIL direct batch start=$index status=$status; continuing"
  else
    echo "OK direct batch start=$index"
  fi
  index=$(( index + BATCH_SIZE ))
done

count="$(find raw_data/light_curves/agent9/views -name '*.npz' | wc -l)"
echo "Agent 9 NPZ files: $count"
