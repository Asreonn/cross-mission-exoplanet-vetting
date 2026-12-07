#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
AGENT10_MODE="${AGENT10_MODE:-header}"
AGENT10_TRAIN="${AGENT10_TRAIN:-1}"
AGENT10_FOLDS="${AGENT10_FOLDS:-5}"

cd "$REPO_ROOT"

printf 'Case 15: Agent 10 Centroid/TPF Study\n'
printf 'AGENT10_MODE=%s\n' "$AGENT10_MODE"

"$PYTHON_BIN" pipeline_2/scripts/extract_agent10_centroid_features.py --mode "$AGENT10_MODE"
if [[ "$AGENT10_TRAIN" == "1" ]]; then
  "$PYTHON_BIN" pipeline_2/scripts/train_agent10_centroid_model.py --folds "$AGENT10_FOLDS"
fi
"$PYTHON_BIN" pipeline_2/scripts/build_meta_dataset.py --agents all
"$PYTHON_BIN" pipeline_2/scripts/train_meta_model.py --exclude-agents ""
"$PYTHON_BIN" pipeline_2/scripts/hard_negative_analysis.py
