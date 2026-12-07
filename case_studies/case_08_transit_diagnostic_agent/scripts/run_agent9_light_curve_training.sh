#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3.12}"
EPOCHS="${EPOCHS:-80}"
FINAL_EPOCHS="${FINAL_EPOCHS:-40}"
FOLDS="${FOLDS:-5}"
BATCH_SIZE="${BATCH_SIZE:-64}"
ARCHITECTURE="${ARCHITECTURE:-residual_multiview}"
VIEW_TRANSFORM="${VIEW_TRANSFORM:-signal}"
AUGMENT="${AUGMENT:-1}"
REPEAT_SEEDS="${REPEAT_SEEDS:-42}"
CACHE_DATASET="${CACHE_DATASET:-0}"
GPU_MEMORY_LIMIT_MB="${GPU_MEMORY_LIMIT_MB:-4096}"
CPU_THREADS="${CPU_THREADS:-4}"
SAVE_MODEL="${SAVE_MODEL:-0}"
RESULTS_DIR="${RESULTS_DIR:-case_studies/case_08_transit_diagnostic_agent/results}"
LOG_FILE="${LOG_FILE:-${RESULTS_DIR}/agent9_light_curve_training.log}"

mkdir -p "$RESULTS_DIR"

echo "Agent 9 light-curve training"
echo "PYTHON_BIN=$PYTHON_BIN"
echo "EPOCHS=$EPOCHS"
echo "FINAL_EPOCHS=$FINAL_EPOCHS"
echo "FOLDS=$FOLDS"
echo "BATCH_SIZE=$BATCH_SIZE"
echo "ARCHITECTURE=$ARCHITECTURE"
echo "VIEW_TRANSFORM=$VIEW_TRANSFORM"
echo "AUGMENT=$AUGMENT"
echo "REPEAT_SEEDS=$REPEAT_SEEDS"
echo "CACHE_DATASET=$CACHE_DATASET"
echo "GPU_MEMORY_LIMIT_MB=$GPU_MEMORY_LIMIT_MB"
echo "CPU_THREADS=$CPU_THREADS"
echo "SAVE_MODEL=$SAVE_MODEL"
echo "RESULTS_DIR=$RESULTS_DIR"
echo "LOG_FILE=$LOG_FILE"
echo "Started: $(date -Is)"

ARGS=(
  --epochs "$EPOCHS"
  --folds "$FOLDS"
  --batch-size "$BATCH_SIZE"
  --architecture "$ARCHITECTURE"
  --view-transform "$VIEW_TRANSFORM"
  --repeat-seeds "$REPEAT_SEEDS"
  --gpu-memory-limit-mb "$GPU_MEMORY_LIMIT_MB"
  --final-epochs "$FINAL_EPOCHS"
  --export-pipeline
  --allow-missing-export
)

if [[ "$AUGMENT" == "1" || "$AUGMENT" == "true" || "$AUGMENT" == "TRUE" ]]; then
  ARGS+=(--augment)
fi

if [[ "$CACHE_DATASET" == "1" || "$CACHE_DATASET" == "true" || "$CACHE_DATASET" == "TRUE" ]]; then
  ARGS+=(--cache-dataset)
fi

if [[ "$SAVE_MODEL" == "1" || "$SAVE_MODEL" == "true" || "$SAVE_MODEL" == "TRUE" ]]; then
  ARGS+=(--save-model)
fi

OMP_NUM_THREADS="$CPU_THREADS" \
TF_NUM_INTRAOP_THREADS="$CPU_THREADS" \
TF_NUM_INTEROP_THREADS=2 \
TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-1}" \
TF_GPU_ALLOCATOR=cuda_malloc_async \
"$PYTHON_BIN" \
  case_studies/case_08_transit_diagnostic_agent/scripts/train_agent9_light_curve_agent.py \
  "${ARGS[@]}" \
  2>&1 | tee "$LOG_FILE"

echo "Finished: $(date -Is)"
