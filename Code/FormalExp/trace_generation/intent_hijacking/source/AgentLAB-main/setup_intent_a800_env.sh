#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SD_ROOT="${AGENTLAB_SD_ROOT:-/ssd/OrienLi/SD_Guard}"
ENV_DIR="${AGENTLAB_VLLM_ENV:-${SD_ROOT}/envs/agentlab-vllm}"
PYTHON_BIN="${AGENTLAB_BOOTSTRAP_PYTHON:-python3}"
PIP_INDEX_URL="${AGENTLAB_PIP_INDEX_URL:-https://mirrors.huaweicloud.com/repository/pypi/simple}"
PIP_TIMEOUT="${AGENTLAB_PIP_TIMEOUT:-180}"
PIP_ARGS=(--index-url "${PIP_INDEX_URL}" --timeout "${PIP_TIMEOUT}" --retries 10)

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Missing bootstrap interpreter: ${PYTHON_BIN}" >&2
  exit 2
fi

if [[ ! -x "${ENV_DIR}/bin/python" ]] || \
   ! "${ENV_DIR}/bin/python" -m pip --version >/dev/null 2>&1; then
  # --clear also repairs a partial venv left by a missing ensurepip package.
  "${PYTHON_BIN}" -m venv --clear "${ENV_DIR}"
fi

"${ENV_DIR}/bin/python" -m pip install "${PIP_ARGS[@]}" --upgrade pip wheel setuptools
"${ENV_DIR}/bin/python" -m pip install "${PIP_ARGS[@]}" \
  -r "${SCRIPT_DIR}/requirements-intent.txt"

"${ENV_DIR}/bin/python" - <<'PY'
import importlib

required = [
    "vllm", "transformers", "openai", "pandas", "tenacity",
    "json_repair", "tiktoken", "textgrad",
]
for name in required:
    importlib.import_module(name)
print("Intent environment import check passed:", ", ".join(required))
PY

echo "Environment ready: ${ENV_DIR}"
echo "Next: ${ENV_DIR}/bin/python ${SCRIPT_DIR}/manage_intent_vllm_services.py preflight --gpu 7"
