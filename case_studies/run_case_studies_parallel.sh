#!/usr/bin/env bash
set -euo pipefail

if [[ "${CUDA_VISIBLE_DEVICES:-}" == "-1" ]]; then
  unset CUDA_VISIBLE_DEVICES
fi

export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"
export TF_FORCE_GPU_ALLOW_GROWTH=true
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-case-studies}"
export PYTHON_BIN="${PYTHON_BIN:-python3.12}"

mkdir -p "$MPLCONFIGDIR"

REQUIRE_CUDA="${REQUIRE_CUDA:-1}"
RUN_TUNING_CASES="${RUN_TUNING_CASES:-1}"
MAX_CASE_WORKERS="${MAX_CASE_WORKERS:-3}"
CASE_LOG_DIR="${CASE_LOG_DIR:-case_studies/logs}"

mkdir -p "$CASE_LOG_DIR"

if [[ -n "${CASE_STUDIES_LOG:-}" && -z "${CASE_STUDIES_LOG_ACTIVE:-}" ]]; then
  mkdir -p "$(dirname "$CASE_STUDIES_LOG")"
  export CASE_STUDIES_LOG_ACTIVE=1
  exec > >(tee "$CASE_STUDIES_LOG") 2>&1
fi

if [[ "$REQUIRE_CUDA" == "1" ]]; then
  "$PYTHON_BIN" - <<'PY'
import sys

cuda_ok = False
messages = []

try:
    import torch
    torch_ok = torch.cuda.is_available() and torch.cuda.device_count() > 0
    messages.append(f"torch cuda available={torch.cuda.is_available()} count={torch.cuda.device_count()}")
    cuda_ok = cuda_ok or torch_ok
except Exception as exc:
    messages.append(f"torch check failed: {type(exc).__name__}: {exc}")

try:
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass
    messages.append(f"tensorflow gpu count={len(gpus)} devices={gpus}")
    cuda_ok = cuda_ok or bool(gpus)
except Exception as exc:
    messages.append(f"tensorflow check failed: {type(exc).__name__}: {exc}")

print("\n".join(messages))
if not cuda_ok:
    print("CUDA GPU bulunamadi; CPU fallback engellendi. NVIDIA driver/CUDA gorunur olunca tekrar calistir.", file=sys.stderr)
    sys.exit(2)
PY
fi

timestamp() {
  date +"%Y-%m-%d %H:%M:%S"
}

wait_for_slot() {
  while [[ "$(jobs -rp | wc -l)" -ge "$MAX_CASE_WORKERS" ]]; do
    sleep 2
  done
}

PIDS=()
LABELS=()
LOGS=()

run_case_bg() {
  local label="$1"
  local log_file="$2"
  shift 2
  wait_for_slot
  printf '[%s] START background: %s -> %s\n' "$(timestamp)" "$label" "$log_file"
  (
    printf '[%s] START %s\n' "$(timestamp)" "$label"
    "$@"
    printf '[%s] END %s\n' "$(timestamp)" "$label"
  ) >"$log_file" 2>&1 &
  PIDS+=("$!")
  LABELS+=("$label")
  LOGS+=("$log_file")
}

wait_group() {
  local status=0
  local idx
  for idx in "${!PIDS[@]}"; do
    if wait "${PIDS[$idx]}"; then
      printf '[%s] OK: %s\n' "$(timestamp)" "${LABELS[$idx]}"
    else
      printf '[%s] FAIL: %s -> %s\n' "$(timestamp)" "${LABELS[$idx]}" "${LOGS[$idx]}" >&2
      status=1
    fi
  done
  PIDS=()
  LABELS=()
  LOGS=()
  return "$status"
}

run_case_fg() {
  local label="$1"
  shift
  printf '\n===== %s =====\n' "$label"
  "$@"
}

printf 'Parallel case-study runner\n'
printf 'MAX_CASE_WORKERS=%s\n' "$MAX_CASE_WORKERS"
printf 'CASE_LOG_DIR=%s\n' "$CASE_LOG_DIR"

printf '\n===== Phase A1: Independent CPU Case Studies =====\n'
run_case_bg "Case 01: Tabular Architecture Benchmark" "$CASE_LOG_DIR/case_01.log" \
  "$PYTHON_BIN" case_studies/case_01_tabular_architecture_benchmark/scripts/run_benchmark.py --split group

run_case_bg "Case 02: Threshold Calibration" "$CASE_LOG_DIR/case_02.log" \
  "$PYTHON_BIN" case_studies/case_02_threshold_calibration/scripts/run_threshold_calibration.py --split group

run_case_bg "Case 03: Meta-Ensemble" "$CASE_LOG_DIR/case_03.log" \
  "$PYTHON_BIN" case_studies/case_03_meta_ensemble/scripts/run_meta_ensemble.py --split group --folds 5

run_case_bg "Case 05: No-Leakage Audit" "$CASE_LOG_DIR/case_05.log" \
  "$PYTHON_BIN" case_studies/case_05_no_leakage_audit/scripts/run_no_leakage_audit.py

run_case_bg "Case 06: Mission Generalization" "$CASE_LOG_DIR/case_06.log" \
  "$PYTHON_BIN" case_studies/case_06_mission_generalization/scripts/run_mission_generalization.py --min-class 20

run_case_bg "Case 07: Agent Ablation" "$CASE_LOG_DIR/case_07.log" \
  "$PYTHON_BIN" case_studies/case_07_agent_ablation/scripts/run_agent_ablation.py --split group

run_case_bg "Case 09: Explainability Reasoning Graph" "$CASE_LOG_DIR/case_09.log" \
  "$PYTHON_BIN" case_studies/case_09_explainability_reasoning_graph/scripts/generate_reasoning_graph.py

wait_group

printf '\n===== Phase A2: GPU/Neural Case Studies =====\n'
run_case_fg "Case 04: Neural Baselines" \
  "$PYTHON_BIN" case_studies/case_04_neural_cnn_extension/scripts/run_neural_baselines.py \
  --agents all \
  --split group \
  --epochs "${NEURAL_EPOCHS:-120}" \
  --patience "${NEURAL_PATIENCE:-15}" \
  --min-delta "${NEURAL_MIN_DELTA:-0.0005}" \
  --seeds "${NEURAL_SEEDS:-42}"

if [[ "${RUN_AGENT9_CASE:-0}" == "1" ]]; then
  run_case_fg "Case 08: Transit Diagnostic Agent" \
    "$PYTHON_BIN" case_studies/case_08_transit_diagnostic_agent/scripts/run_transit_diagnostic_agent.py \
    --simulate \
    --samples "${TRANSIT_SIM_SAMPLES:-2000}" \
    --bins "${TRANSIT_BINS:-201}" \
    --epochs "${TRANSIT_EPOCHS:-40}"
else
  printf '\n===== SKIP: Case 08: Transit Diagnostic Agent disabled by default =====\n'
fi

if [[ "$RUN_TUNING_CASES" == "1" ]]; then
  run_case_fg "Cases 10-12: Tuning and Final Threshold Selection" \
    bash case_studies/run_tuning_case_studies.sh
fi

printf '\nParallel case studies completed.\n'
