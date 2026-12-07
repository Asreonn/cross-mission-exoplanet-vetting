#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
RUN_MAST="${RUN_MAST:-0}"
DOWNLOAD_MISSING="${DOWNLOAD_MISSING:-0}"
MAST_LIMIT="${MAST_LIMIT:-}"
DOWNLOAD_LIMIT="${DOWNLOAD_LIMIT:-$MAST_LIMIT}"
DOWNLOAD_MISSIONS="${DOWNLOAD_MISSIONS:-Kepler,K2,TESS}"
INCLUDE_TPF="${INCLUDE_TPF:-0}"
INCLUDE_DV="${INCLUDE_DV:-0}"

cd "$REPO_ROOT"

printf 'Case 13: External Diagnostic Availability Study\n'
printf 'RUN_MAST=%s\n' "$RUN_MAST"

"$PYTHON_BIN" pipeline_2/scripts/check_external_diagnostic_availability.py

if [[ "$RUN_MAST" == "1" ]]; then
  MAST_ARGS=(--scope missing-local --resume)
  if [[ -n "$MAST_LIMIT" ]]; then
    MAST_ARGS+=(--limit "$MAST_LIMIT")
  fi
  "$PYTHON_BIN" pipeline_2/scripts/query_mast_product_availability.py "${MAST_ARGS[@]}"
else
  printf 'Skipping MAST network query. Set RUN_MAST=1 to query availability metadata without downloads.\n'
fi

if [[ "$DOWNLOAD_MISSING" == "1" ]]; then
  DOWNLOAD_ARGS=(--scope missing-local --missions "$DOWNLOAD_MISSIONS" --resume --download)
  if [[ -n "$DOWNLOAD_LIMIT" ]]; then
    DOWNLOAD_ARGS+=(--limit "$DOWNLOAD_LIMIT")
  fi
  if [[ "$INCLUDE_TPF" == "1" ]]; then
    DOWNLOAD_ARGS+=(--include-tpf)
  fi
  if [[ "$INCLUDE_DV" == "1" ]]; then
    DOWNLOAD_ARGS+=(--include-dv)
  fi
  "$PYTHON_BIN" pipeline_2/scripts/download_mast_missing_products.py "${DOWNLOAD_ARGS[@]}"
else
  printf 'Skipping missing product download. Set DOWNLOAD_MISSING=1 to download selected products.\n'
fi
