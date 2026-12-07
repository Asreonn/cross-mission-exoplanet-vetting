#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
POLL_SECONDS="${POLL_SECONDS:-60}"
LOG_FILE="${LOG_FILE:-$REPO_ROOT/pipeline_2/results/agent10_post_tess_download_pipeline.log}"
SUMMARY_FILE="$REPO_ROOT/raw_data/light_curves/mast_lc_missing_downloads/missing_mast_download_summary.json"
MANIFEST_FILE="$REPO_ROOT/raw_data/light_curves/mast_lc_missing_downloads/missing_mast_download_manifest.csv"
AVAILABILITY_FILE="$REPO_ROOT/raw_data/light_curves/external_diagnostic_availability.csv"
AGENT9_MANIFEST_FILE="$REPO_ROOT/case_studies/case_08_transit_diagnostic_agent/results/agent9_manifest.csv"

mkdir -p "$(dirname "$LOG_FILE")" /tmp/matplotlib-pipeline2
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-pipeline2}"

cd "$REPO_ROOT"

{
  echo "Agent 10 post-TESS pipeline"
  echo "Started: $(date --iso-8601=seconds)"
  echo "Waiting for completed TESS data."
  echo "Summary: $SUMMARY_FILE"
  echo "Manifest fallback: $MANIFEST_FILE"
  while true; do
    set +e
    check_output="$("$PYTHON_BIN" - "$SUMMARY_FILE" "$MANIFEST_FILE" "$AVAILABILITY_FILE" "$AGENT9_MANIFEST_FILE" 2>&1 <<'PY'
import json
import sys
from argparse import Namespace
from pathlib import Path

import pandas as pd

from pipeline_2.scripts.download_mast_missing_products import load_inputs

summary_path = Path(sys.argv[1])
manifest_path = Path(sys.argv[2])
availability_path = Path(sys.argv[3])
agent9_manifest_path = Path(sys.argv[4])

if summary_path.exists():
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        tess_summary = int(summary.get("by_mission", {}).get("TESS", 0))
        if tess_summary > 0:
            print(f"done=1 reason=summary tess_rows={tess_summary}")
            raise SystemExit(0)
    except Exception as exc:
        print(f"summary_check_warning={exc!r}")

args = Namespace(
    availability=availability_path,
    agent9_manifest=agent9_manifest_path,
    missions="TESS",
    scope="missing-local",
    no_dedupe_hosts=False,
    limit=None,
)
expected = len(load_inputs(args))
processed = 0
if manifest_path.exists():
    manifest = pd.read_csv(manifest_path)
    if "source_mission" in manifest.columns:
        processed = int(manifest["source_mission"].astype(str).eq("TESS").sum())

remaining = max(expected - processed, 0)
pct = (processed / expected * 100.0) if expected else 0.0
print(f"done=0 processed={processed} expected={expected} remaining={remaining} pct={pct:.2f}")
if expected > 0 and processed >= expected:
    print("done=1 reason=manifest_complete")
    raise SystemExit(0)
raise SystemExit(1)
PY
)"
    status=$?
    set -e
    if [[ "$status" -eq 0 ]]; then
      echo "$check_output"
      break
    fi
    echo "Still waiting for completed TESS data: $(date --iso-8601=seconds) $check_output"
    sleep "$POLL_SECONDS"
  done

  echo "TESS data detected: $(date --iso-8601=seconds)"
  set -e
  "$PYTHON_BIN" pipeline_2/scripts/check_external_diagnostic_availability.py
  "$PYTHON_BIN" pipeline_2/scripts/extract_agent10_centroid_features.py \
    --mode "${AGENT10_MODE:-header}" \
    --progress-every "${AGENT10_PROGRESS_EVERY:-1000}"
  "$PYTHON_BIN" pipeline_2/scripts/train_agent10_centroid_model.py \
    --folds "${AGENT10_FOLDS:-5}" \
    --tune \
    --optimize-metric "${AGENT10_OPTIMIZE_METRIC:-roc_auc}"
  "$PYTHON_BIN" pipeline_2/scripts/build_meta_dataset.py --agents all
  "$PYTHON_BIN" pipeline_2/scripts/train_meta_model.py \
    --exclude-agents "" \
    --selection-objective "${META_SELECTION_OBJECTIVE:-exominer_precision_guard}" \
    --precision-floor "${META_PRECISION_FLOOR:-0.99}" \
    --recall-floor "${META_RECALL_FLOOR:-0.969}"
  "$PYTHON_BIN" pipeline_2/scripts/hard_negative_analysis.py
  "$PYTHON_BIN" pipeline_2/scripts/freeze_pipeline_baseline.py --name post_tess_agent10_tuned
  echo "Finished: $(date --iso-8601=seconds)"
} 2>&1 | tee -a "$LOG_FILE"
