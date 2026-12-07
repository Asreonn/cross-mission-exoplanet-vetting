#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
RUN_ID="${CASE16_RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
RESULTS_DIR="${CASE16_RESULTS_DIR:-case_studies/case_16_exominer_reproduction/results/$RUN_ID}"
LOG_DIR="$RESULTS_DIR/logs"

RUN_AGENT9_EXPERIMENTS="${RUN_AGENT9_EXPERIMENTS:-1}"
RUN_AGENT10_EXPERIMENTS="${RUN_AGENT10_EXPERIMENTS:-1}"
RUN_EXTERNAL_DIAGNOSTICS="${RUN_EXTERNAL_DIAGNOSTICS:-0}"
AGENT9_EPOCHS="${AGENT9_EPOCHS:-30}"
AGENT9_FINAL_EPOCHS="${AGENT9_FINAL_EPOCHS:-15}"
AGENT9_BATCH_SIZE="${AGENT9_BATCH_SIZE:-64}"
AGENT9_FOLDS="${AGENT9_FOLDS:-5}"
AGENT9_REPEAT_SEEDS="${AGENT9_REPEAT_SEEDS:-42}"
GPU_MEMORY_LIMIT_MB="${GPU_MEMORY_LIMIT_MB:-3072}"
AGENT10_FOLDS="${AGENT10_FOLDS:-5}"
AGENT10_OPTIMIZE_METRIC="${AGENT10_OPTIMIZE_METRIC:-roc_auc}"
AGENT10_WEIGHT_STEP="${AGENT10_WEIGHT_STEP:-0.1}"
AGENT10_MAX_FITS_PER_CANDIDATE="${AGENT10_MAX_FITS_PER_CANDIDATE:-1}"

cd "$REPO_ROOT"
mkdir -p "$RESULTS_DIR" "$LOG_DIR"

run_step() {
  local name="$1"
  shift
  local log_file="$LOG_DIR/${name}.log"
  printf '\n===== %s =====\n' "$name"
  printf 'log=%s\n' "$log_file"
  "$@" 2>&1 | tee "$log_file"
}

printf 'Case 16 ExoMiner-style suite\n'
printf 'RESULTS_DIR=%s\n' "$RESULTS_DIR"
printf 'RUN_AGENT9_EXPERIMENTS=%s\n' "$RUN_AGENT9_EXPERIMENTS"
printf 'RUN_AGENT10_EXPERIMENTS=%s\n' "$RUN_AGENT10_EXPERIMENTS"
printf 'RUN_EXTERNAL_DIAGNOSTICS=%s\n' "$RUN_EXTERNAL_DIAGNOSTICS"

run_step lightcurve_readiness \
  "$PYTHON_BIN" pipeline_2/scripts/check_lightcurve_readiness.py \
  --output-dir "$RESULTS_DIR"

if [[ "$RUN_EXTERNAL_DIAGNOSTICS" == "1" ]]; then
  run_step external_diagnostics \
    "$PYTHON_BIN" pipeline_2/scripts/check_external_diagnostic_availability.py \
    --output-dir "$RESULTS_DIR"
else
  printf '\n===== external_diagnostics =====\n'
  printf 'Skipped. Set RUN_EXTERNAL_DIAGNOSTICS=1 for the slower non-indexed FITS audit.\n'
fi

run_step tpf_dv_availability \
  "$PYTHON_BIN" pipeline_2/scripts/check_tpf_dv_availability.py \
  --output-dir "$RESULTS_DIR"

run_step exominer_modes \
  "$PYTHON_BIN" pipeline_2/scripts/evaluate_exominer_modes.py \
  --output-dir "$RESULTS_DIR"

if [[ "$RUN_AGENT10_EXPERIMENTS" == "1" ]]; then
  for mode in header timeseries; do
    agent10_dir="$RESULTS_DIR/agent10_$mode"
    mkdir -p "$agent10_dir"
    run_step "agent10_extract_$mode" \
      "$PYTHON_BIN" pipeline_2/scripts/extract_agent10_centroid_features.py \
      --mode "$mode" \
      --results-dir "$agent10_dir" \
      --no-fallback-search \
      --max-fits-per-candidate "$AGENT10_MAX_FITS_PER_CANDIDATE" \
      --progress-every 2000
    run_step "agent10_train_$mode" \
      "$PYTHON_BIN" pipeline_2/scripts/train_agent10_centroid_model.py \
      --features "$agent10_dir/oof_predictions.csv" \
      --results-dir "$agent10_dir" \
      --models-dir "$agent10_dir/models" \
      --folds "$AGENT10_FOLDS" \
      --tune \
      --optimize-metric "$AGENT10_OPTIMIZE_METRIC" \
      --weight-step "$AGENT10_WEIGHT_STEP"
  done
fi

if [[ "$RUN_AGENT9_EXPERIMENTS" == "1" ]]; then
  while read -r experiment architecture transform augment_flag; do
    [[ -z "$experiment" ]] && continue
    agent9_dir="$RESULTS_DIR/agent9_$experiment"
    mkdir -p "$agent9_dir"
    extra_args=()
    if [[ "$augment_flag" == "augment" ]]; then
      extra_args+=(--augment)
    fi
    run_step "agent9_$experiment" \
      "$PYTHON_BIN" case_studies/case_08_transit_diagnostic_agent/scripts/train_agent9_light_curve_agent.py \
      --results-dir "$agent9_dir" \
      --folds "$AGENT9_FOLDS" \
      --epochs "$AGENT9_EPOCHS" \
      --final-epochs "$AGENT9_FINAL_EPOCHS" \
      --batch-size "$AGENT9_BATCH_SIZE" \
      --architecture "$architecture" \
      --view-transform "$transform" \
      --repeat-seeds "$AGENT9_REPEAT_SEEDS" \
      --gpu-memory-limit-mb "$GPU_MEMORY_LIMIT_MB" \
      "${extra_args[@]}"
  done <<'EOF'
baseline_signal baseline signal augment
residual_signal residual_multiview signal augment
residual_centered residual_multiview centered augment
EOF
fi

run_step summarize_suite \
  "$PYTHON_BIN" case_studies/case_16_exominer_reproduction/scripts/summarize_exominer_suite.py \
  --results-dir "$RESULTS_DIR"

printf '\nCase 16 complete: %s\n' "$RESULTS_DIR"
