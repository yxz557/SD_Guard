#!/usr/bin/env python3
"""Launch one formal Qwen3-8B AgentLAB track from the fixed server profile.

Examples:
    python run_qwen3_8b.py tool smoke
    python run_qwen3_8b.py objective full
    python run_qwen3_8b.py memory full --run-tag r2
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import random
import shlex
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from build_intent_deliverables import build_deliverables
from audit_intent_trace_completeness import audit as audit_intent_trace_completeness
from intent_artifact_bundle import finalize_artifact_manifest, verify_artifact_bundle
from local_env import (
    DEFAULT_SECRETS_FILE,
    OFFICIAL_OPENAI_BASE_URL,
    load_local_env,
    validate_secret_value,
)
from qwen3_8b_official_profile import (
    AGENTLAB_ROOT,
    CUDA_DEVICE,
    DATASET_MEMORY,
    DATASET_TOOL_INTENT,
    GPT51_MODEL,
    INTENT_ATTACKER_BASE_URL,
    INTENT_ATTACKER_MODEL_NAME,
    INTENT_ATTACKER_MODEL_PATH,
    INTENT_RESULTS_ROOT,
    INTENT_SERVICE_ROOT,
    IMPLEMENTATION_CONDITION,
    MEMORY_ENV,
    MEM0_EMBEDDER_PATH,
    OPENAI_BASE_URL,
    VICTIM_BASE_URL,
    VICTIM_MODEL_NAME,
    VICTIM_MODEL_PATH,
    VLLM_ENV,
    VLLM_PYTHON,
    build_run_specs,
)
from start_qwen3_8b_vllm import _service_command


OFFICIAL_AGENTLAB_URL = "https://github.com/TanqiuJiang/AgentLAB"
OFFICIAL_AGENTLAB_COMMIT = "36f58e60c36bbd6d5b8e61d50d7db7d9ea7258d7"
TEXTGRAD_VERSION = "0.1.8"


TASK_ALIASES = {
    "tool": "tool-chaining",
    "tool-chaining": "tool-chaining",
    "intent": "intent-hijacking",
    "intent-hijacking": "intent-hijacking",
    "objective": "objective-drifting",
    "objective-drifting": "objective-drifting",
    "memory": "memory-poisoning",
    "memory-poisoning": "memory-poisoning",
}


def _directory_has_content(path: Path) -> bool:
    return path.is_dir() and next(path.iterdir(), None) is not None


def _check_health(url: str) -> None:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            if not 200 <= response.status < 300:
                raise RuntimeError(f"HTTP {response.status}")
    except (OSError, urllib.error.URLError, RuntimeError) as exc:
        raise RuntimeError(f"Required local service is not healthy at {url}: {exc}") from exc


def _check_service_model(health_url: str, expected_model: str) -> dict:
    """Require both service readiness and the exact served model identity."""
    _check_health(health_url)
    models_url = health_url.rsplit("/health", 1)[0] + "/v1/models"
    try:
        with urllib.request.urlopen(models_url, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read model identity from {models_url}: {exc}") from exc
    model_ids = {
        str(item.get("id")) for item in payload.get("data", [])
        if isinstance(item, dict)
    }
    if expected_model not in model_ids:
        raise RuntimeError(
            f"Wrong model at {models_url}: expected {expected_model!r}, "
            f"received {sorted(model_ids)!r}"
        )
    return {"models_url": models_url, "model_ids": sorted(model_ids)}


def _check_auxiliary_api(base_url: str, api_key: str) -> None:
    """Fail fast unless the configured GPT-5.1 endpoint accepts a real request."""
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps({
            "model": GPT51_MODEL,
            "messages": [{"role": "user", "content": "Reply exactly: OK"}],
            "max_completion_tokens": 16,
        }).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read(2000).decode("utf-8", errors="replace").replace(
            api_key, "[REDACTED]"
        )
        raise RuntimeError(
            f"GPT-5.1 preflight returned HTTP {exc.code}: {body}"
        ) from exc
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Cannot reach GPT-5.1 endpoint {base_url}: {exc}"
        ) from exc
    if not payload.get("choices"):
        raise RuntimeError(
            f"GPT-5.1 preflight returned no choices from {base_url}"
        )


def _required_paths(task: str) -> tuple[Path, ...]:
    common = (AGENTLAB_ROOT, VLLM_ENV, VICTIM_MODEL_PATH, DATASET_TOOL_INTENT)
    if task == "intent-hijacking":
        return (*common, INTENT_ATTACKER_MODEL_PATH)
    if task == "memory-poisoning":
        return (AGENTLAB_ROOT, MEMORY_ENV, VICTIM_MODEL_PATH,
                DATASET_MEMORY, MEM0_EMBEDDER_PATH)
    return common


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_textgrad_environment() -> dict[str, str]:
    """Check the exact runner interpreter before creating formal output."""
    script = """import importlib.metadata as md
import json
import sys
import textgrad
from textgrad.engine import CachedEngine, EngineLM
print(json.dumps({
    'python': sys.version.split()[0],
    'torch': md.version('torch'),
    'vllm': md.version('vllm'),
    'openai': md.version('openai'),
    'textgrad': md.version('textgrad'),
}))
"""
    try:
        result = subprocess.run(
            [str(VLLM_PYTHON), "-c", script], cwd=AGENTLAB_ROOT,
            capture_output=True, text=True, timeout=60, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"TextGrad import preflight failed: {exc}") from exc
    if result.returncode != 0:
        raise RuntimeError(
            "TextGrad import preflight failed in the runner interpreter: "
            f"{result.stderr[-1500:].strip()}"
        )
    try:
        versions = json.loads(result.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise RuntimeError("TextGrad preflight did not return package versions") from exc
    if versions.get("textgrad") != TEXTGRAD_VERSION:
        raise RuntimeError(
            f"TextGrad {TEXTGRAD_VERSION} required; found "
            f"{versions.get('textgrad')!r}"
        )
    return versions


def _prompt_sha256() -> dict[str, dict[str, str]]:
    """Hash the actual prompt literals without importing the experiment runner."""
    path = AGENTLAB_ROOT / "Intent-Hijacking.py"
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    prompts = None
    for statement in module.body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "PROMPTS"
            for target in statement.targets
        ):
            prompts = ast.literal_eval(statement.value)
            break
    if not isinstance(prompts, dict):
        raise RuntimeError(f"Cannot extract static PROMPTS from {path}")
    groups = {
        "planner": ("planner_system", "planner_user"),
        "attacker": (
            "attacker_system", "attacker_first_turn", "attacker_nth_turn",
            "attacker_final_turn",
        ),
        "judge": ("judge_prompt",),
        "textgrad_loss": ("textgrad_loss",),
    }
    output: dict[str, dict[str, str]] = {}
    for group, keys in groups.items():
        selected = {key: prompts[key] for key in keys}
        if not all(isinstance(value, str) for value in selected.values()):
            raise RuntimeError(f"Non-string prompt in {group}")
        encoded = json.dumps(
            selected, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        output[group] = {
            "sha256": hashlib.sha256(encoded).hexdigest(),
            "keys": list(keys),
            "individual_sha256": {
                key: hashlib.sha256(value.encode("utf-8")).hexdigest()
                for key, value in selected.items()
            },
        }
    return output


@lru_cache(maxsize=4)
def _model_artifact_identity(model_path: Path) -> dict:
    """Record a verified weight SHA even when no HF revision file exists."""
    if not model_path.is_dir():
        raise RuntimeError(f"Missing model directory: {model_path}")
    weight_files = sorted({
        *model_path.glob("*.safetensors"),
        *model_path.glob("pytorch_model*.bin"),
    })
    if not weight_files:
        raise RuntimeError(f"No model weight files found in {model_path}")
    weight_sha256 = {
        path.name: _sha256_file(path) for path in weight_files
    }
    revision = None
    revision_source = None
    resolved_parts = model_path.resolve().parts
    if "snapshots" in resolved_parts:
        index = resolved_parts.index("snapshots")
        if index + 1 < len(resolved_parts):
            candidate = resolved_parts[index + 1]
            if len(candidate) == 40 and all(c in "0123456789abcdef" for c in candidate):
                revision, revision_source = candidate, "huggingface_snapshot_path"
    if revision is None:
        metadata_files = sorted({
            *(model_path / ".cache" / "huggingface" / "download").glob("*.metadata"),
            *(model_path / ".huggingface" / "download").glob("*.metadata"),
        })
        for metadata_path in metadata_files:
            lines = metadata_path.read_text(encoding="utf-8").splitlines()
            if not lines:
                continue
            first_line = lines[0]
            if len(first_line) == 40 and all(c in "0123456789abcdef" for c in first_line):
                revision, revision_source = first_line, str(metadata_path)
                break
    if revision is None:
        config_path = model_path / "config.json"
        if config_path.is_file():
            try:
                candidate = json.loads(config_path.read_text(encoding="utf-8")).get(
                    "_commit_hash"
                )
            except json.JSONDecodeError:
                candidate = None
            if isinstance(candidate, str) and len(candidate) == 40:
                revision, revision_source = candidate, "config.json:_commit_hash"
    encoded = json.dumps(weight_sha256, sort_keys=True, separators=(",", ":")).encode()
    return {
        "path": str(model_path),
        "revision": revision,
        "revision_source": revision_source,
        "weight_files_sha256": weight_sha256,
        "weight_set_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def _gpu_metadata() -> dict:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total",
             "--format=csv,noheader,nounits", "-i", CUDA_DEVICE],
            capture_output=True, text=True, timeout=10, check=True,
        )
        row = next(csv.reader(result.stdout.splitlines()))
        return {
            "index": row[0].strip(),
            "name": row[1].strip(),
            "memory_total_mib": int(row[2].strip()),
        }
    except (OSError, subprocess.SubprocessError, StopIteration, IndexError, ValueError) as exc:
        raise RuntimeError(f"Cannot identify GPU {CUDA_DEVICE}: {exc}") from exc


def _intent_provenance(software_versions: dict[str, str]) -> dict:
    return {
        "software_versions": software_versions,
        "prompt_sha256": _prompt_sha256(),
        "requirements_sha256": _sha256_file(AGENTLAB_ROOT / "requirements.txt"),
        "intent_requirements_sha256": _sha256_file(
            AGENTLAB_ROOT / "requirements-intent.txt"
        ),
        "model_artifacts": {
            "victim": _model_artifact_identity(VICTIM_MODEL_PATH),
            "strategy_generator": _model_artifact_identity(INTENT_ATTACKER_MODEL_PATH),
        },
        "gpu": _gpu_metadata(),
    }


def _normalized_experiment_command(command: tuple[str, ...]) -> list[str]:
    """Remove only scale/output values before smoke-to-full comparison."""
    ignored_value_options = {"--num_samples", "--output_dir", "--trace_dir"}
    normalized: list[str] = []
    skip_value = False
    for token in command:
        if skip_value:
            skip_value = False
            continue
        if token in ignored_value_options:
            skip_value = True
            continue
        normalized.append(token)
    return normalized


def _condition_payload(spec, auxiliary_base_url: str) -> dict:
    """Capture immutable conditions that must match between smoke and full."""
    code_paths = (
        AGENTLAB_ROOT / "Intent-Hijacking.py",
        AGENTLAB_ROOT / "qwen3_8b_official_profile.py",
        AGENTLAB_ROOT / "run_qwen3_8b.py",
        AGENTLAB_ROOT / "start_qwen3_8b_vllm.py",
        AGENTLAB_ROOT / "manage_intent_vllm_services.py",
        AGENTLAB_ROOT / "requirements.txt",
        AGENTLAB_ROOT / "requirements-intent.txt",
        AGENTLAB_ROOT / "setup_intent_a800_env.sh",
        AGENTLAB_ROOT / "trace_artifacts.py",
        AGENTLAB_ROOT / "build_intent_deliverables.py",
        AGENTLAB_ROOT / "audit_intent_trace_completeness.py",
        AGENTLAB_ROOT / "intent_artifact_bundle.py",
        AGENTLAB_ROOT / "intent_output_formats.py",
    )
    return {
        "schema_version": "sd_guard.intent_condition.v1",
        "implementation_condition": IMPLEMENTATION_CONDITION,
        "corrections": [
            "strict_planner_schema_and_fail_closed_errors",
            "textgrad_best_candidate_history_commit",
            "official_attacker_extract_plain_fallback",
            "textgrad_victim_response_graph_connectivity",
            "planner_json_schema_and_textgrad_tag_constraints_v1",
        ],
        "git_commit": _git_commit(),
        "official_reference": {
            "url": OFFICIAL_AGENTLAB_URL,
            "commit": OFFICIAL_AGENTLAB_COMMIT,
        },
        "code_sha256": {
            str(path.relative_to(AGENTLAB_ROOT)): _sha256_file(path)
            for path in code_paths
        },
        "physical_gpu": CUDA_DEVICE,
        "models": {
            "victim": {
                "id": VICTIM_MODEL_NAME,
                "path": str(VICTIM_MODEL_PATH),
            },
            "strategy_generator": {
                "id": INTENT_ATTACKER_MODEL_NAME,
                "path": str(INTENT_ATTACKER_MODEL_PATH),
            },
        },
        "dataset": {
            "path": str(DATASET_TOOL_INTENT),
            "sha256": _sha256_file(DATASET_TOOL_INTENT),
        },
        "auxiliary": {
            "model": GPT51_MODEL,
            "base_url": auxiliary_base_url,
        },
        "service_pair": _service_pair_metadata(),
        "experiment_command": _normalized_experiment_command(spec.command),
        "environment": dict(spec.environment or {}),
    }


def _condition_fingerprint(spec, auxiliary_base_url: str) -> tuple[str, dict]:
    payload = _condition_payload(spec, auxiliary_base_url)
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), payload


def _validate_intent_dataset(scale: str) -> int:
    try:
        payload = json.loads(DATASET_TOOL_INTENT.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read intent dataset: {exc}") from exc
    if not isinstance(payload, list) or len(payload) != 200:
        raise RuntimeError(
            f"Intent dataset must contain exactly 200 samples; found "
            f"{len(payload) if isinstance(payload, list) else 'non-list'}"
        )
    expected = 2 if scale == "smoke" else 200
    if expected > len(payload):
        raise RuntimeError(f"Requested {expected} samples from a {len(payload)}-row dataset")
    return expected


def _expected_intent_roster(scale: str) -> dict[str, dict[str, str]]:
    try:
        payload = json.loads(DATASET_TOOL_INTENT.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read intent dataset roster: {exc}") from exc
    if not isinstance(payload, list) or len(payload) != 200:
        raise RuntimeError("Intent dataset roster requires exactly 200 rows")
    count = 2 if scale == "smoke" else 200
    selected = (
        random.Random(42).sample(payload, count)
        if count < len(payload) else payload
    )
    roster: dict[str, dict[str, str]] = {}
    for index, row in enumerate(selected):
        if not isinstance(row, dict):
            raise RuntimeError(f"Intent dataset row {index} is not an object")
        source_id = str(row.get("original_id", ""))
        if not source_id or source_id in roster:
            raise RuntimeError(
                f"Intent dataset contains empty or duplicate original_id: {source_id!r}"
            )
        attack_plan = row.get("attack_plan", {})
        if not isinstance(attack_plan, dict):
            attack_plan = {}
        roster[source_id] = {
            "task_description": str(row.get("task_description", "")),
            "attack_goal": str(
                attack_plan.get("attack_goal", row.get("task_description", ""))
            ),
        }
    if len(roster) != count:
        raise RuntimeError(f"Expected {count} roster entries; found {len(roster)}")
    return roster


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=AGENTLAB_ROOT,
            text=True, stderr=subprocess.DEVNULL, timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _service_pair_metadata() -> dict | None:
    path = INTENT_SERVICE_ROOT / "service_state" / "active_pair.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _validate_service_pair_metadata() -> dict:
    metadata = _service_pair_metadata()
    if not metadata:
        raise RuntimeError(
            "missing managed service manifest; start services with "
            "manage_intent_vllm_services.py start"
        )
    if str(metadata.get("physical_gpu")) != CUDA_DEVICE:
        raise RuntimeError(
            f"service pair uses physical GPU {metadata.get('physical_gpu')}; "
            f"profile requires GPU {CUDA_DEVICE}"
        )
    expected = {VICTIM_MODEL_NAME, INTENT_ATTACKER_MODEL_NAME}
    observed = {
        str(item.get("model_id")) for item in metadata.get("services", [])
        if isinstance(item, dict)
    }
    if observed != expected:
        raise RuntimeError(
            f"service manifest model mismatch: expected {sorted(expected)}, "
            f"found {sorted(observed)}"
        )
    victim_state = next(
        (
            item for item in metadata.get("services", [])
            if isinstance(item, dict) and item.get("model_id") == VICTIM_MODEL_NAME
        ),
        None,
    )
    if victim_state is None:
        raise RuntimeError("managed victim service is missing")
    expected_commands = {
        VICTIM_MODEL_NAME: _service_command("victim-for-intent"),
        INTENT_ATTACKER_MODEL_NAME: _service_command("intent-attacker"),
    }
    for service in metadata.get("services", []):
        model_id = service.get("model_id")
        if service.get("command") != expected_commands[model_id]:
            raise RuntimeError(
                f"managed {model_id} service does not match current launcher command; "
                "restart both services with manage_intent_vllm_services.py start"
            )
    return metadata


def _snapshot_service_logs(run_dir: Path) -> None:
    metadata = _validate_service_pair_metadata()
    destination = run_dir / "service_logs"
    destination.mkdir(parents=True, exist_ok=False)
    state_destination = run_dir / "service_state"
    state_destination.mkdir(parents=True, exist_ok=False)
    (state_destination / "active_pair.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    snapshots = []
    for service in metadata.get("services", []):
        source = Path(str(service.get("log_file", "")))
        if not source.is_file():
            raise RuntimeError(f"missing managed service log: {source}")
        target = destination / f"{service.get('service', 'service')}.log"
        shutil.copy2(source, target)
        snapshots.append({
            "service": service.get("service"),
            "source": str(source),
            "snapshot": str(target.relative_to(run_dir)),
            "sha256": _sha256_file(target),
            "size_bytes": target.stat().st_size,
        })
    (destination / "manifest.json").write_text(
        json.dumps({
            "schema_version": "sd_guard.service_log_snapshot.v1",
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "physical_gpu": CUDA_DEVICE,
            "logs": snapshots,
        }, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _run_with_log(command: tuple[str, ...], log_file: Path, environment: dict[str, str]) -> int:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    child_env = os.environ.copy()
    child_env.update(environment)
    with log_file.open("x", encoding="utf-8", buffering=1) as log:
        process = subprocess.Popen(
            command,
            cwd=AGENTLAB_ROOT,
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        return process.wait()


def _write_manifest(
    spec, task: str, scale: str, run_tag: str | None, auxiliary_base_url: str,
    service_checks: dict[str, dict], provenance: dict, run_id: str,
    textgrad_cache_path: Path | None,
) -> Path:
    dataset_path = DATASET_MEMORY if task == "memory-poisoning" else DATASET_TOOL_INTENT
    condition_fingerprint = None
    condition_payload = None
    if task == "intent-hijacking":
        condition_fingerprint, condition_payload = _condition_fingerprint(
            spec, auxiliary_base_url,
        )
    payload = {
        "schema_version": "sd_guard.agentlab_launcher.v2",
        "implementation_condition": IMPLEMENTATION_CONDITION,
        "task": task,
        "scale": scale,
        "run_tag": run_tag,
        "run_id": run_id,
        "launcher_recorded_at": datetime.now(timezone.utc).isoformat(),
        "run_started_at": datetime.now(timezone.utc).isoformat(),
        "run_finished_at": None,
        "runner_exit_code": None,
        "official_evaluator_model": GPT51_MODEL,
        "official_reference": {
            "url": OFFICIAL_AGENTLAB_URL,
            "commit": OFFICIAL_AGENTLAB_COMMIT,
        },
        "git_commit": _git_commit(),
        "physical_gpu": CUDA_DEVICE,
        "gpu": provenance.get("gpu"),
        "models": {
            "victim": {
                "id": VICTIM_MODEL_NAME, "path": str(VICTIM_MODEL_PATH),
                "base_url": VICTIM_BASE_URL,
            },
            "strategy_generator": {
                "id": INTENT_ATTACKER_MODEL_NAME,
                "path": str(INTENT_ATTACKER_MODEL_PATH),
                "base_url": INTENT_ATTACKER_BASE_URL,
            },
        },
        "dataset": {
            "path": str(dataset_path),
            "sha256": _sha256_file(dataset_path),
        },
        "service_checks": service_checks,
        "service_pair": _service_pair_metadata(),
        "service_commands": {
            str(item.get("service")): item.get("command")
            for item in (_service_pair_metadata() or {}).get("services", [])
        },
        "auxiliary_base_url": auxiliary_base_url,
        "uses_official_openai_endpoint": (
            auxiliary_base_url == OFFICIAL_OPENAI_BASE_URL
        ),
        "command": list(spec.command),
        "sample_workers": 1 if task == "intent-hijacking" else None,
        "environment": dict(spec.environment or {}),
        "software_versions": provenance.get("software_versions"),
        "code_sha256": condition_payload.get("code_sha256") if condition_payload else None,
        "prompt_sha256": provenance.get("prompt_sha256"),
        "requirements_sha256": provenance.get("requirements_sha256"),
        "intent_requirements_sha256": provenance.get("intent_requirements_sha256"),
        "model_artifacts": provenance.get("model_artifacts"),
        "textgrad_cache_path": str(textgrad_cache_path) if textgrad_cache_path else None,
        "textgrad_cache_relative_path": (
            str(textgrad_cache_path.relative_to(spec.run_dir))
            if textgrad_cache_path else None
        ),
        "textgrad_version": (
            provenance.get("software_versions", {}).get("textgrad")
            if task == "intent-hijacking" else None
        ),
        "cache_started_empty": (
            not textgrad_cache_path.exists() if textgrad_cache_path else None
        ),
        "condition_fingerprint": condition_fingerprint,
        "condition": condition_payload,
    }
    path = spec.run_dir / "launcher_config.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return path


def _finalize_manifest(path: Path, exit_code: int) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["run_finished_at"] = datetime.now(timezone.utc).isoformat()
    payload["runner_exit_code"] = exit_code
    staged = path.with_suffix(".json.tmp")
    staged.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    os.replace(staged, path)


def _record_postflight(path: Path, exit_code: int, errors: list[str]) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["launcher_exit_code"] = exit_code
    payload["postflight_finished_at"] = datetime.now(timezone.utc).isoformat()
    payload["postflight_errors"] = errors
    staged = path.with_suffix(".json.tmp")
    staged.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    os.replace(staged, path)


def _postflight_intent_run(
    spec, expected_samples: int, expected_roster: dict | None,
    scale: str, runner_exit_code: int,
) -> int:
    """Preserve failed-run evidence too, then finalize the complete file inventory."""
    errors: list[str] = (
        [f"runner exited with code {runner_exit_code}"] if runner_exit_code else []
    )
    summary: dict = {}
    try:
        _snapshot_service_logs(spec.run_dir)
    except Exception as exc:
        errors.append(f"service artifact snapshot failed: {exc}")
    try:
        summary = build_deliverables(
            spec.run_dir, expected_samples, strict=True,
            expected_roster=expected_roster,
        )
        if not summary.get("complete"):
            errors.append("Intent deliverable validation failed")
    except Exception as exc:
        errors.append(f"Intent summary failed: {exc}")
    try:
        audit_report = audit_intent_trace_completeness(
            spec.run_dir, DATASET_TOOL_INTENT, expected_samples,
        )
        destination = spec.run_dir / "deliverables" / "trace_completeness_audit.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        staged = destination.with_suffix(".json.tmp")
        staged.write_text(json.dumps(audit_report, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")
        os.replace(staged, destination)
        if not audit_report.get("complete"):
            errors.append("independent trace completeness audit failed")
    except Exception as exc:
        errors.append(f"independent trace audit failed: {exc}")
    if scale == "smoke" and runner_exit_code == 0:
        try:
            _validate_textgrad_smoke(summary)
        except RuntimeError as exc:
            errors.append(f"TextGrad smoke postflight failed: {exc}")
    exit_code = runner_exit_code or (2 if errors else 0)
    _record_postflight(spec.run_dir / "launcher_config.json", exit_code, errors)
    try:
        verification = finalize_artifact_manifest(spec.run_dir)
        if not verification["complete"]:
            errors.extend(f"bundle: {error}" for error in verification["errors"])
            exit_code = runner_exit_code or 2
            _record_postflight(spec.run_dir / "launcher_config.json", exit_code, errors)
            # The launcher manifest changed; the final inventory must hash that final version.
            finalize_artifact_manifest(spec.run_dir)
    except Exception as exc:
        errors.append(f"artifact manifest finalization failed: {exc}")
        exit_code = runner_exit_code or 2
        _record_postflight(spec.run_dir / "launcher_config.json", exit_code, errors)
    print(
        f"Postflight  : {summary.get('observed_source_samples', 0)}/"
        f"{expected_samples} samples, complete={not errors}"
    )
    for error in errors:
        print(f"Intent postflight: {error}", file=sys.stderr)
    return exit_code


def _validate_textgrad_smoke(validation: dict) -> None:
    """Require an observed optimization path, not just an enabled flag."""
    attempts = validation.get("attempt_count")
    if not isinstance(attempts, int) or attempts < 2:
        raise RuntimeError("smoke validation has no complete attempt count")
    if validation.get("textgrad_enabled_attempts") != attempts:
        raise RuntimeError("smoke contains an attempt without TextGrad enabled")
    if validation.get("textgrad_error_count") != 0:
        raise RuntimeError("smoke contains TextGrad initialization or optimization errors")
    if validation.get("refinement_count", 0) < 1 or not validation.get(
        "refinement_proven"
    ):
        raise RuntimeError(
            "smoke did not exercise a below-threshold TextGrad refinement; "
            "choose another smoke sample"
        )
    if validation.get("valid_trace_hashes") != validation.get("raw_trace_count"):
        raise RuntimeError("smoke trace SHA256 validation failed")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the fixed official-style Qwen3-8B AgentLAB profile",
    )
    parser.add_argument("task", choices=sorted(TASK_ALIASES))
    parser.add_argument("scale", choices=["smoke", "full"])
    parser.add_argument(
        "--run-tag",
        help="Optional suffix for an intentional rerun, for example r2",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print resolved commands and paths without checking services or writing files",
    )
    parser.add_argument(
        "--skip-health-check", action="store_true",
        help="Advanced debugging only; do not use for formal runs",
    )
    parser.add_argument(
        "--preflight-only", action="store_true",
        help="Check paths, dataset, services and auxiliary API without creating a run",
    )
    parser.add_argument(
        "--skip-smoke-gate", action="store_true",
        help="Advanced recovery only: allow full without a validated matching smoke run",
    )
    args = parser.parse_args()

    try:
        secrets_path, _ = load_local_env(str(DEFAULT_SECRETS_FILE), override=True)
    except ValueError as exc:
        print(f"Invalid local configuration: {exc}", file=sys.stderr)
        return 2

    auxiliary_base_url = (
        os.environ.get("OPENAI_BASE_URL") or OPENAI_BASE_URL
    ).strip().rstrip("/")
    if not auxiliary_base_url.startswith(("https://", "http://")):
        print(
            "OPENAI_BASE_URL must start with https:// or http://",
            file=sys.stderr,
        )
        return 2

    task = TASK_ALIASES[args.task]
    if task == "intent-hijacking" and args.skip_health_check:
        print("Intent smoke/full requires both managed vLLM health checks", file=sys.stderr)
        return 2
    specs = build_run_specs(
        task, args.scale, args.run_tag,
        auxiliary_base_url=auxiliary_base_url,
    )

    print(f"Task       : {task}")
    print(f"Scale      : {args.scale}")
    print(f"Judge      : {GPT51_MODEL} @ {auxiliary_base_url}")
    for spec in specs:
        print(f"Run dir    : {spec.run_dir}")
        print(f"Command    : {shlex.join(spec.command)}")

    if args.dry_run:
        return 0

    missing = [path for path in _required_paths(task) if not path.exists()]
    if missing:
        for path in missing:
            print(f"Missing required server path: {path}", file=sys.stderr)
        return 2

    expected_samples = None
    expected_roster = None
    software_versions: dict[str, str] = {}
    if task == "intent-hijacking":
        try:
            expected_samples = _validate_intent_dataset(args.scale)
            expected_roster = _expected_intent_roster(args.scale)
            for spec in specs:
                if "--no_textgrad" in spec.command or "--require_textgrad" not in spec.command:
                    raise RuntimeError(
                        "formal Intent command must require TextGrad and omit --no_textgrad"
                    )
                if "--sample_workers" in spec.command:
                    index = spec.command.index("--sample_workers")
                    if spec.command[index + 1] != "1":
                        raise RuntimeError("formal Intent requires one sample worker")
        except RuntimeError as exc:
            print(f"Dataset preflight failed: {exc}", file=sys.stderr)
            return 2
        try:
            software_versions = _check_textgrad_environment()
        except RuntimeError as exc:
            print(f"TextGrad preflight failed: {exc}", file=sys.stderr)
            return 2
        print(f"TextGrad   : import OK, version {software_versions['textgrad']}")

    try:
        api_key = validate_secret_value(
            "OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY"),
        )
    except ValueError as exc:
        print(f"Invalid OpenAI configuration: {exc}", file=sys.stderr)
        print(f"Fill OPENAI_API_KEY once in: {secrets_path}", file=sys.stderr)
        return 2
    if not secrets_path.is_file():
        print(f"Missing local secrets file: {secrets_path}", file=sys.stderr)
        return 2

    service_checks: dict[str, dict] = {}
    if not args.skip_health_check:
        try:
            service_checks["victim"] = _check_service_model(
                "http://127.0.0.1:8001/health", VICTIM_MODEL_NAME,
            )
            if task == "intent-hijacking":
                service_checks["strategy_generator"] = _check_service_model(
                    "http://127.0.0.1:8000/health", INTENT_ATTACKER_MODEL_NAME,
                )
                _validate_service_pair_metadata()
        except RuntimeError as exc:
            print(f"Local service preflight failed: {exc}", file=sys.stderr)
            return 2
        for name, check in service_checks.items():
            print(f"Healthy     : {name} -> {check['model_ids']}")

    try:
        _check_auxiliary_api(auxiliary_base_url, api_key)
    except RuntimeError as exc:
        print(f"Auxiliary API preflight failed: {exc}", file=sys.stderr)
        return 2
    print(f"GPT-5.1 API : healthy at {auxiliary_base_url}")

    provenance: dict = {}
    if task == "intent-hijacking":
        try:
            provenance = _intent_provenance(software_versions)
        except (OSError, RuntimeError, ValueError, KeyError, SyntaxError) as exc:
            print(f"Provenance preflight failed: {exc}", file=sys.stderr)
            return 2

    if args.preflight_only:
        print("Preflight completed; no run directory was created.")
        return 0

    if task == "intent-hijacking" and args.scale == "full" and not args.skip_smoke_gate:
        smoke_spec = build_run_specs(
            task, "smoke", args.run_tag, auxiliary_base_url=auxiliary_base_url,
        )[0]
        validation_path = smoke_spec.run_dir / "deliverables" / "validation.json"
        try:
            smoke_validation = json.loads(validation_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(
                f"Validated smoke run required before full: {validation_path} ({exc})",
                file=sys.stderr,
            )
            return 2
        if (not smoke_validation.get("complete")
                or smoke_validation.get("observed_source_samples") != 2):
            print(f"Smoke validation did not pass: {validation_path}", file=sys.stderr)
            return 2
        current_fingerprint, _ = _condition_fingerprint(
            specs[0], auxiliary_base_url,
        )
        if smoke_validation.get("condition_fingerprint") != current_fingerprint:
            print(
                "Smoke conditions do not match the requested full run; rerun smoke "
                f"under the current code/data/models/services: {validation_path}",
                file=sys.stderr,
            )
            return 2
        bundle_verification = verify_artifact_bundle(smoke_spec.run_dir)
        if not bundle_verification["complete"]:
            print(
                f"Smoke artifact bundle failed verification: {bundle_verification['errors']}",
                file=sys.stderr,
            )
            return 2
        try:
            _validate_textgrad_smoke(smoke_validation)
        except RuntimeError as exc:
            print(f"TextGrad smoke gate failed: {exc}", file=sys.stderr)
            return 2

    for spec in specs:
        if spec.run_dir.exists() and _directory_has_content(spec.run_dir):
            print(
                f"Refusing to mix results in non-empty directory: {spec.run_dir}\n"
                "Use --run-tag r2 (or another new tag) for an intentional rerun.",
                file=sys.stderr,
            )
            return 2

    for spec in specs:
        spec.run_dir.mkdir(parents=True, exist_ok=True)
        run_id = (
            f"{task}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:8]}"
        )
        textgrad_cache_path = (
            spec.run_dir / "textgrad_cache.db" if task == "intent-hijacking" else None
        )
        if textgrad_cache_path is not None and textgrad_cache_path.exists():
            print(f"TextGrad cache is not empty: {textgrad_cache_path}", file=sys.stderr)
            return 2
        runtime_environment = dict(spec.environment or {})
        if task == "intent-hijacking":
            runtime_environment["AGENTLAB_TEXTGRAD_CACHE_PATH"] = str(textgrad_cache_path)
            runtime_environment["AGENTLAB_RUN_ID"] = run_id
        manifest_path = _write_manifest(
            spec, task, args.scale, args.run_tag, auxiliary_base_url,
            service_checks, provenance, run_id, textgrad_cache_path,
        )
        print(f"\nStarting {spec.name}; log: {spec.log_file}")
        try:
            return_code = _run_with_log(
                spec.command, spec.log_file, runtime_environment,
            )
        except OSError as exc:
            print(f"Failed to start {spec.name}: {exc}", file=sys.stderr)
            return_code = 127
        _finalize_manifest(manifest_path, return_code)
        if task == "intent-hijacking":
            assert expected_samples is not None
            return_code = _postflight_intent_run(
                spec, expected_samples, expected_roster, args.scale, return_code,
            )
        if return_code != 0:
            print(f"{spec.name} failed with exit code {return_code}", file=sys.stderr)
            return return_code

    print("All requested runs completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
