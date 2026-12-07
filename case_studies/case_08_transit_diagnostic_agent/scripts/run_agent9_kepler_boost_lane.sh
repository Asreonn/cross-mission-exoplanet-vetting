#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3.12}"
START_TARGET="${START_TARGET:-1200}"
END_TARGET="${END_TARGET:-6639}"
BATCH_SIZE="${BATCH_SIZE:-20}"
WORKERS="${WORKERS:-4}"
BATCH_TIMEOUT="${BATCH_TIMEOUT:-2400}"
LANE_NAME="${LANE_NAME:-boost}"
LOG_DIR="${LOG_DIR:-case_studies/case_08_transit_diagnostic_agent/results/logs_all_lightcurves}"
STATUS_DIR="${STATUS_DIR:-case_studies/case_08_transit_diagnostic_agent/results/batch_status_all_lightcurves}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-agent9}"

mkdir -p "$LOG_DIR" "$STATUS_DIR" "$MPLCONFIGDIR"

wait_for_slot() {
  while (( $(jobs -pr | wc -l) >= WORKERS )); do
    wait -n || true
  done
}

echo "Agent 9 Kepler boost lane"
echo "LANE_NAME=$LANE_NAME"
echo "START_TARGET=$START_TARGET"
echo "END_TARGET=$END_TARGET"
echo "BATCH_SIZE=$BATCH_SIZE"
echo "WORKERS=$WORKERS"
echo "BATCH_TIMEOUT=$BATCH_TIMEOUT"

index="$START_TARGET"
while (( index < END_TARGET )); do
  end=$(( index + BATCH_SIZE ))
  if (( end > END_TARGET )); then
    end="$END_TARGET"
  fi
  count=$(( end - index ))
  status_file="$STATUS_DIR/kepler_${LANE_NAME}_${index}_${end}.csv"
  log_file="$LOG_DIR/kepler_${LANE_NAME}_${index}_${end}.log"

  if [[ -s "$status_file" ]]; then
    if "$PYTHON_BIN" - "$status_file" "$count" <<'PY'
import pandas as pd
import sys
path, expected = sys.argv[1], int(sys.argv[2])
try:
    df = pd.read_csv(path)
except Exception:
    raise SystemExit(1)
statuses = set(df.get("status", []))
raise SystemExit(0 if len(df) >= expected and statuses <= {"ok"} else 1)
PY
    then
      echo "SKIP completed $status_file"
      index="$end"
      continue
    fi
  fi

  wait_for_slot
  echo "START $LANE_NAME target_index=$index end=$end log=$log_file"
  (
    timeout "${BATCH_TIMEOUT}s" env PYTHONUNBUFFERED=1 MPLCONFIGDIR="$MPLCONFIGDIR" "$PYTHON_BIN" \
      case_studies/case_08_transit_diagnostic_agent/scripts/download_agent9_kepler_direct.py \
      --start-target "$index" \
      --max-targets "$count" \
      --status "$status_file" \
      >"$log_file" 2>&1
  ) &
  index="$end"
done

wait || true
echo "DONE $LANE_NAME"
