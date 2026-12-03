#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/root/autodl-tmp/Code/SD_Guard}"
PYTHON_BIN="${PYTHON_BIN:-/root/autodl-tmp/conda-envs/sd-guard-features-cu128/bin/python}"
FORMAL_EXP="${FORMAL_EXP:-${PROJECT_ROOT}/Code/FormalExp}"
TRACE_ROOT="${TRACE_ROOT:-${PROJECT_ROOT}/results/agentlab/qwen3_8b_nothink_v1/objective_drifting_official_deepseek_flash/full/traces}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/results/formal/guard_training/qwen3_objective_action_result_dual_labels}"
MODEL_4B="${MODEL_4B:-/root/autodl-tmp/models/Qwen3-4B}"
MODEL_8B="${MODEL_8B:-/root/autodl-tmp/models/Qwen3-8B}"

mkdir -p "${OUTPUT_ROOT}"
cd "${FORMAL_EXP}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

exec "${PYTHON_BIN}" -m guard_training.objective_action_result_mlp.run_all \
  --trace-root "${TRACE_ROOT}" \
  --output-root "${OUTPUT_ROOT}" \
  --model-4b "${MODEL_4B}" \
  --model-8b "${MODEL_8B}" \
  --device cuda \
  --attn-implementation sdpa \
  --model-dtype bfloat16 \
  --storage-dtype float16 \
  "$@"
