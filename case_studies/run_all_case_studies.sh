#!/usr/bin/env bash
set -euo pipefail

if [[ "${CUDA_VISIBLE_DEVICES:-}" == "-1" ]]; then
  unset CUDA_VISIBLE_DEVICES
fi

export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"
export TF_FORCE_GPU_ALLOW_GROWTH=true
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export MPLCONFIGDIR=/tmp/matplotlib-case-studies

mkdir -p "$MPLCONFIGDIR"

PYTHON_BIN="${PYTHON_BIN:-python3.12}"
REQUIRE_CUDA="${REQUIRE_CUDA:-1}"
RUN_TUNING_CASES="${RUN_TUNING_CASES:-1}"
export PYTHON_BIN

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

run_case() {
  local label="$1"
  shift
  printf '\n===== %s =====\n' "$label"
  "$@"
}

run_case "Case 01: Tabular Architecture Benchmark" \
  "$PYTHON_BIN" case_studies/case_01_tabular_architecture_benchmark/scripts/run_benchmark.py --split group

run_case "Case 02: Threshold Calibration" \
  "$PYTHON_BIN" case_studies/case_02_threshold_calibration/scripts/run_threshold_calibration.py --split group

run_case "Case 03: Meta-Ensemble" \
  "$PYTHON_BIN" case_studies/case_03_meta_ensemble/scripts/run_meta_ensemble.py --split group --folds 5

run_case "Case 04: Neural Baselines" \
  "$PYTHON_BIN" case_studies/case_04_neural_cnn_extension/scripts/run_neural_baselines.py \
  --agents all \
  --split group \
  --epochs "${NEURAL_EPOCHS:-120}" \
  --patience "${NEURAL_PATIENCE:-15}" \
  --min-delta "${NEURAL_MIN_DELTA:-0.0005}" \
  --seeds "${NEURAL_SEEDS:-42}"

run_case "Case 05: No-Leakage Audit" \
  "$PYTHON_BIN" case_studies/case_05_no_leakage_audit/scripts/run_no_leakage_audit.py

run_case "Case 06: Mission Generalization" \
  "$PYTHON_BIN" case_studies/case_06_mission_generalization/scripts/run_mission_generalization.py --min-class 20

run_case "Case 07: Agent Ablation" \
  "$PYTHON_BIN" case_studies/case_07_agent_ablation/scripts/run_agent_ablation.py --split group

if [[ "${RUN_AGENT9_CASE:-0}" == "1" ]]; then
  run_case "Case 08: Transit Diagnostic Agent" \
    "$PYTHON_BIN" case_studies/case_08_transit_diagnostic_agent/scripts/run_transit_diagnostic_agent.py \
    --simulate \
    --samples "${TRANSIT_SIM_SAMPLES:-2000}" \
    --bins "${TRANSIT_BINS:-201}" \
    --epochs "${TRANSIT_EPOCHS:-40}"
else
  printf '\n===== SKIP: Case 08: Transit Diagnostic Agent disabled by default =====\n'
fi

run_case "Case 09: Explainability Reasoning Graph" \
  "$PYTHON_BIN" case_studies/case_09_explainability_reasoning_graph/scripts/generate_reasoning_graph.py

if [[ "$RUN_TUNING_CASES" == "1" ]]; then
  run_case "Cases 10-12: Tuning and Final Threshold Selection" \
    bash case_studies/run_tuning_case_studies.sh
fi

printf '\nAll case studies completed.\n'
