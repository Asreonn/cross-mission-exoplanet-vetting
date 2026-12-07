#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3.12}"
MISSION="${MISSION:-Kepler}"
BATCH_SIZE="${BATCH_SIZE:-50}"
START_INDEX="${START_INDEX:-0}"
TOTAL_CANDIDATES="${TOTAL_CANDIDATES:-0}"
BATCH_TIMEOUT="${BATCH_TIMEOUT:-900}"
CADENCE="${CADENCE:-}"
LOG_DIR="${LOG_DIR:-case_studies/case_08_transit_diagnostic_agent/results/logs}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-agent9}"

mkdir -p "$LOG_DIR" "$MPLCONFIGDIR"

if [[ "$TOTAL_CANDIDATES" == "0" ]]; then
  TOTAL_CANDIDATES="$("$PYTHON_BIN" - <<PY
import pandas as pd
mission = "$MISSION"
df = pd.read_csv("case_studies/case_08_transit_diagnostic_agent/results/agent9_manifest.csv")
df = df[df["has_agent9_seed"] == True]
if mission != "all":
    df = df[df["source_mission"] == mission]
print(len(df))
PY
)"
fi

echo "Agent 9 batch download"
echo "MISSION=$MISSION"
echo "START_INDEX=$START_INDEX"
echo "TOTAL_CANDIDATES=$TOTAL_CANDIDATES"
echo "BATCH_SIZE=$BATCH_SIZE"
echo "BATCH_TIMEOUT=$BATCH_TIMEOUT"
echo "CADENCE=${CADENCE:-auto}"

index="$START_INDEX"
while (( index < TOTAL_CANDIDATES )); do
  end=$(( index + BATCH_SIZE ))
  log_file="$LOG_DIR/agent9_download_${MISSION}_${index}_${end}.log"
  echo "===== batch start=$index end=$end log=$log_file ====="
  set +e
  extra_args=()
  if [[ -n "$CADENCE" ]]; then
    extra_args+=(--cadence "$CADENCE")
  fi
  timeout "${BATCH_TIMEOUT}s" env PYTHONUNBUFFERED=1 MPLCONFIGDIR="$MPLCONFIGDIR" "$PYTHON_BIN" \
    case_studies/case_08_transit_diagnostic_agent/scripts/download_agent9_light_curves.py \
    --mission "$MISSION" \
    --start-index "$index" \
    --max-candidates "$BATCH_SIZE" \
    "${extra_args[@]}" \
    >"$log_file" 2>&1
  status="$?"
  set -e
  if [[ "$status" == "124" ]]; then
    echo "TIMEOUT batch start=$index; continuing with next batch"
  elif [[ "$status" != "0" ]]; then
    echo "FAIL batch start=$index status=$status; continuing with next batch"
  else
    echo "OK batch start=$index"
  fi
  index=$(( index + BATCH_SIZE ))
done

count="$(find raw_data/light_curves/agent9/views -name '*.npz' | wc -l)"
echo "Agent 9 NPZ files: $count"
