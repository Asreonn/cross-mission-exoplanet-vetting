#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"

cd "$REPO_ROOT"

AGENTS_VALUE="all"
FOLDS_VALUE=""
REPEATS_VALUE=""
ARGS=("$@")
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  case "${ARGS[$i]}" in
    --agents)
      if (( i + 1 < ${#ARGS[@]} )); then
        AGENTS_VALUE="${ARGS[$((i + 1))]}"
      fi
      ;;
    --agents=*)
      AGENTS_VALUE="${ARGS[$i]#--agents=}"
      ;;
    --folds)
      if (( i + 1 < ${#ARGS[@]} )); then
        FOLDS_VALUE="${ARGS[$((i + 1))]}"
      fi
      ;;
    --folds=*)
      FOLDS_VALUE="${ARGS[$i]#--folds=}"
      ;;
    --repeats)
      if (( i + 1 < ${#ARGS[@]} )); then
        REPEATS_VALUE="${ARGS[$((i + 1))]}"
      fi
      ;;
    --repeats=*)
      REPEATS_VALUE="${ARGS[$i]#--repeats=}"
      ;;
  esac
done

OOF_EXTRA_ARGS=()
if [[ -n "$FOLDS_VALUE" ]]; then
  OOF_EXTRA_ARGS+=(--folds "$FOLDS_VALUE")
fi
if [[ -n "$REPEATS_VALUE" ]]; then
  OOF_EXTRA_ARGS+=(--repeats "$REPEATS_VALUE")
fi

agent_selected() {
  local agent_name="$1"
  [[ "$AGENTS_VALUE" == "all" || ",$AGENTS_VALUE," == *",$agent_name,"* ]]
}

printf '\n===== Pipeline 2: OOF Agent Training =====\n'
"$PYTHON_BIN" pipeline_2/scripts/train_oof_agents.py --agents "$AGENTS_VALUE" "${OOF_EXTRA_ARGS[@]}"

if agent_selected "agent_10_centroid_pixel_contamination"; then
  printf '\n===== Pipeline 2: Agent 10 Centroid/Crowding Extraction =====\n'
  "$PYTHON_BIN" pipeline_2/scripts/extract_agent10_centroid_features.py \
    --mode "${AGENT10_MODE:-header}" \
    --progress-every "${AGENT10_PROGRESS_EVERY:-1000}"
  printf '\n===== Pipeline 2: Agent 10 Centroid/Crowding Training =====\n'
  AGENT10_TRAIN_ARGS=(--folds "${AGENT10_FOLDS:-5}")
  if [[ "${AGENT10_TUNE:-0}" == "1" ]]; then
    AGENT10_TRAIN_ARGS+=(--tune --optimize-metric "${AGENT10_OPTIMIZE_METRIC:-roc_auc}")
  fi
  "$PYTHON_BIN" pipeline_2/scripts/train_agent10_centroid_model.py "${AGENT10_TRAIN_ARGS[@]}"
fi

printf '\n===== Pipeline 2: Meta Dataset Build =====\n'
"$PYTHON_BIN" pipeline_2/scripts/build_meta_dataset.py --agents "$AGENTS_VALUE"

printf '\n===== Pipeline 2: Meta Model Training =====\n'
META_TRAIN_ARGS=(
  --exclude-agents ""
  --selection-objective "${META_SELECTION_OBJECTIVE:-exominer_precision_guard}"
  --precision-floor "${META_PRECISION_FLOOR:-0.99}"
  --recall-floor "${META_RECALL_FLOOR:-0.969}"
)
if [[ -n "$FOLDS_VALUE" ]]; then
  META_TRAIN_ARGS+=(--folds "$FOLDS_VALUE")
fi
"$PYTHON_BIN" pipeline_2/scripts/train_meta_model.py "${META_TRAIN_ARGS[@]}"

printf '\n===== Pipeline 2: Hard-Negative Analysis =====\n'
"$PYTHON_BIN" pipeline_2/scripts/hard_negative_analysis.py

printf '\nPipeline 2 completed.\n'
