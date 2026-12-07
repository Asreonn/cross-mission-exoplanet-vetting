#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
RESULTS_DIR="${RESULTS_DIR:-case_studies/case_17_mission_specific_meta/results}"

cd "$REPO_ROOT"
mkdir -p "$RESULTS_DIR"

"$PYTHON_BIN" case_studies/case_17_mission_specific_meta/scripts/train_mission_specific_meta.py \
  --results-dir "$RESULTS_DIR" \
  "$@"
