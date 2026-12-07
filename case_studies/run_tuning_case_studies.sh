#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3.12}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-case-studies}"
mkdir -p "$MPLCONFIGDIR"

run_case() {
  local label="$1"
  shift
  printf '\n===== %s =====\n' "$label"
  "$@"
}

run_case "Case 10: Selected Agent Hyperparameter Tuning" \
  "$PYTHON_BIN" case_studies/case_10_selected_agent_hyperparameter_tuning/scripts/tune_selected_agents.py \
  --folds "${FOLDS:-5}" \
  --grid "${GRID:-quick}" \
  --max-combinations "${MAX_COMBINATIONS:-0}" \
  --seeds "${TUNING_SEEDS:-42}" \
  --optimize-metric "${AGENT_OPTIMIZE_METRIC:-roc_auc}"

run_case "Case 11: Meta Hyperparameter Tuning" \
  "$PYTHON_BIN" case_studies/case_11_meta_hyperparameter_tuning/scripts/tune_meta_models.py \
  --folds "${FOLDS:-5}" \
  --grid "${GRID:-quick}" \
  --max-combinations "${MAX_COMBINATIONS:-0}" \
  --seeds "${TUNING_SEEDS:-42}" \
  --feature-sets "${META_FEATURE_SETS:-no5,all}" \
  --optimize-metric "${META_OPTIMIZE_METRIC:-f1}"

run_case "Case 12: Final Threshold Selection" \
  "$PYTHON_BIN" case_studies/case_12_final_threshold_selection/scripts/select_final_threshold.py \
  --target-recall "${TARGET_RECALL:-0.95}" \
  --target-precision "${TARGET_PRECISION:-0.90}" \
  --final-strategy "${FINAL_STRATEGY:-best_f1}" \
  --bootstrap-iterations "${BOOTSTRAP_ITERATIONS:-1000}" \
  --bootstrap-seed "${BOOTSTRAP_SEED:-42}"

printf '\nTuning case studies completed.\n'
