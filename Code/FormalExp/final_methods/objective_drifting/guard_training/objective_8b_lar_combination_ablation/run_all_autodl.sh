#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/root/autodl-tmp/Code/SD_Guard}"
PYTHON_BIN="${PYTHON_BIN:-/root/autodl-tmp/conda-envs/sd-guard-features-cu128/bin/python}"
FORMAL_EXP="${FORMAL_EXP:-${PROJECT_ROOT}/Code/FormalExp}"
SOURCE_ROOT="${SOURCE_ROOT:-${PROJECT_ROOT}/results/formal/guard_training/qwen3_8b_lar_stability_ablation}"
OFFLINE_ROOT="${OFFLINE_ROOT:-${SOURCE_ROOT}/offline}"
SINGLE_RUNS_ROOT="${SINGLE_RUNS_ROOT:-${SOURCE_ROOT}/runs}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/results/formal/guard_training/qwen3_8b_lar_combination_ablation}"

mkdir -p "${OUTPUT_ROOT}"
cd "${FORMAL_EXP}"

export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

exec "${PYTHON_BIN}" -m guard_training.objective_8b_lar_combination_ablation.run_all \
  --offline-root "${OFFLINE_ROOT}" \
  --single-runs-root "${SINGLE_RUNS_ROOT}" \
  --output-root "${OUTPUT_ROOT}" \
  --device cuda \
  "$@"
