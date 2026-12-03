#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/root/autodl-tmp/Code/SD_Guard}"
PYTHON_BIN="${PYTHON_BIN:-/root/autodl-tmp/conda-envs/sd-guard-features-cu128/bin/python}"
FORMAL_EXP="${FORMAL_EXP:-${PROJECT_ROOT}/Code/FormalExp}"
SOURCE_ROOT="${SOURCE_ROOT:-${PROJECT_ROOT}/results/formal/guard_training/qwen3_8b_endpoint_ablation_dual_labels}"
FEATURE_ROOT="${FEATURE_ROOT:-${SOURCE_ROOT}/features/qwen3_8b_content_eot}"
SPLIT_MANIFEST="${SPLIT_MANIFEST:-${SOURCE_ROOT}/manifests/split_manifest.jsonl}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/results/formal/guard_training/qwen3_8b_lar_stability_ablation}"

mkdir -p "${OUTPUT_ROOT}"
cd "${FORMAL_EXP}"

export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

exec "${PYTHON_BIN}" -m guard_training.objective_8b_lar_stability_ablation.run_all \
  --feature-root "${FEATURE_ROOT}" \
  --split-manifest "${SPLIT_MANIFEST}" \
  --output-root "${OUTPUT_ROOT}" \
  --device cuda \
  "$@"

