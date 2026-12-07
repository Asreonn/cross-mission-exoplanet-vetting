#!/usr/bin/env bash
set -euo pipefail

export PYTHON_BIN="${PYTHON_BIN:-python3.12}"
export GRID="${GRID:-paper}"
export MAX_COMBINATIONS="${MAX_COMBINATIONS:-40}"
export TUNING_SEEDS="${TUNING_SEEDS:-42,123,2026}"
export META_FEATURE_SETS="${META_FEATURE_SETS:-no5,all,no5_derived,all_derived}"
export NEURAL_EPOCHS="${NEURAL_EPOCHS:-180}"
export NEURAL_PATIENCE="${NEURAL_PATIENCE:-20}"
export NEURAL_SEEDS="${NEURAL_SEEDS:-42,123,2026}"
export TRANSIT_EPOCHS="${TRANSIT_EPOCHS:-80}"
export TRANSIT_SIM_SAMPLES="${TRANSIT_SIM_SAMPLES:-6000}"
export BOOTSTRAP_ITERATIONS="${BOOTSTRAP_ITERATIONS:-2000}"
export RUN_TUNING_CASES=1
export MAX_CASE_WORKERS="${MAX_CASE_WORKERS:-3}"
export CASE_LOG_DIR="${CASE_LOG_DIR:-case_studies/logs_comprehensive}"

bash case_studies/run_case_studies_parallel.sh
