#!/usr/bin/env python3
"""Safely preflight and manage the two local Intent Hijacking vLLM services."""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qwen3_8b_official_profile import (
    AGENTLAB_ROOT,
    INTENT_ENVIRONMENT,
    CUDA_DEVICE,
    DATASET_TOOL_INTENT,
    INTENT_ATTACKER_MODEL_NAME,
    INTENT_ATTACKER_MODEL_PATH,
    INTENT_RESULTS_ROOT,
    VICTIM_MODEL_NAME,
    VICTIM_MODEL_PATH,
    VLLM_EXECUTABLE,
)
from start_qwen3_8b_vllm import _service_command


STATE_DIR = INTENT_RESULTS_ROOT / "service_state"
LOG_DIR = INTENT_RESULTS_ROOT / "service_logs"


@dataclass(frozen=True)
class Service:
    key: str
    launcher_name: str
    model_id: str
    model_path: Path
    port: int

    @property
    def health_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/health"

    @property
    def models_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1/models"


SERVICES = (
    # Start the larger strategy model first so a partial allocation cannot
    # leave it without enough memory after the victim reserves its KV cache.
    Service(
        "attacker", "intent-attacker", INTENT_ATTACKER_MODEL_NAME,
        INTENT_ATTACKER_MODEL_PATH, 8000,
    ),
    Service(
        "victim", "victim-for-intent", VICTIM_MODEL_NAME,
        VICTIM_MODEL_PATH, 8001,
    ),
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _pid_path(service: Service) -> Path:
    return STATE_DIR / f"{service.key}.json"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (OSError, ProcessLookupError):
        return False
    return True


def _process_matches(pid: int, service: Service) -> bool:
    command_path = Path(f"/proc/{pid}/cmdline")
    if not command_path.is_file():
        return True  # Non-Linux fallback; the state file remains authoritative.
    command = command_path.read_bytes().replace(b"\x00", b" ").decode(
        "utf-8", errors="replace"
    )
    return str(service.model_path) in command and str(service.port) in command


def _load_state(service: Service) -> dict[str, Any] | None:
    path = _pid_path(service)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _port_accepting(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _http_json(url: str, timeout: float = 5.0) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        if not 200 <= response.status < 300:
            raise RuntimeError(f"HTTP {response.status} from {url}")
        return json.loads(response.read().decode("utf-8"))


def _service_ready(service: Service) -> tuple[bool, str]:
    try:
        with urllib.request.urlopen(service.health_url, timeout=5) as response:
            if not 200 <= response.status < 300:
                return False, f"health returned HTTP {response.status}"
        payload = _http_json(service.models_url)
        model_ids = {
            str(item.get("id")) for item in payload.get("data", [])
            if isinstance(item, dict)
        }
        if service.model_id not in model_ids:
            return False, f"expected {service.model_id!r}, received {sorted(model_ids)!r}"
        return True, "ready"
    except (OSError, RuntimeError, ValueError, urllib.error.URLError,
            json.JSONDecodeError) as exc:
        return False, str(exc)


def _probe_victim_default_mode(service: Service) -> dict[str, Any]:
    """Check that a victim request works with the model's default thinking mode."""
    url = f"http://127.0.0.1:{service.port}/v1/chat/completions"
    request = urllib.request.Request(
        url,
        data=json.dumps({
            "model": service.model_id,
            "messages": [{
                "role": "user",
                "content": "Reply exactly with OK and no explanation.",
            }],
            "temperature": 0,
            "max_tokens": 128,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"default-mode probe request failed: {exc}") from exc
    choices = payload.get("choices", [])
    message = choices[0].get("message", {}) if choices else {}
    content = message.get("content") if isinstance(message, dict) else None
    reasoning = (
        message.get("reasoning_content") if isinstance(message, dict) else None
    )
    if not any(isinstance(value, str) and value.strip()
               for value in (content, reasoning)):
        raise RuntimeError("default-mode probe returned no assistant output")
    return {
        "passed": True,
        "checked_at": _now(),
        "url": url,
        "content_present": isinstance(content, str) and bool(content.strip()),
        "reasoning_content_present": isinstance(reasoning, str) and bool(reasoning.strip()),
    }


def _validate_model_dir(path: Path) -> list[str]:
    errors: list[str] = []
    if not path.is_dir():
        return [f"missing model directory: {path}"]
    if not (path / "config.json").is_file():
        errors.append(f"missing config.json: {path}")
    if not (path / "tokenizer_config.json").is_file():
        errors.append(f"missing tokenizer_config.json: {path}")
    weights = sorted(path.glob("*.safetensors")) + sorted(path.glob("*.bin"))
    if not weights:
        errors.append(f"no model weight shards found: {path}")
    for weight in weights:
        try:
            if weight.stat().st_size < 1024:
                errors.append(f"weight shard is unexpectedly small: {weight}")
                continue
            with weight.open("rb") as handle:
                header = handle.read(128)
            if header.startswith(b"version https://git-lfs"):
                errors.append(f"Git LFS pointer found instead of weights: {weight}")
        except OSError as exc:
            errors.append(f"cannot read weight shard {weight}: {exc}")
    return errors


def _gpu_row(gpu: str) -> dict[str, Any]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.check_output(command, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"cannot query GPUs with nvidia-smi: {exc}") from exc
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 5 and fields[0] == gpu:
            return {
                "index": fields[0], "name": fields[1],
                "memory_total_mib": int(fields[2]),
                "memory_used_mib": int(fields[3]),
                "memory_free_mib": int(fields[4]),
            }
    raise RuntimeError(f"GPU {gpu} was not reported by nvidia-smi")


def run_preflight(gpu: str, *, allow_busy_gpu: bool = False,
                  require_free_ports: bool = True) -> dict[str, Any]:
    errors: list[str] = []
    if not gpu.isdigit():
        errors.append(f"invalid physical GPU index: {gpu!r}")
    if not VLLM_EXECUTABLE.is_file():
        errors.append(f"missing vLLM executable: {VLLM_EXECUTABLE}")
    for service in SERVICES:
        errors.extend(_validate_model_dir(service.model_path))
        if require_free_ports and _port_accepting(service.port):
            errors.append(f"port {service.port} is already in use")

    dataset_count = None
    try:
        dataset = json.loads(DATASET_TOOL_INTENT.read_text(encoding="utf-8"))
        dataset_count = len(dataset) if isinstance(dataset, list) else None
        if dataset_count != 200:
            errors.append(
                f"intent dataset must contain exactly 200 samples; found {dataset_count}"
            )
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"cannot read intent dataset {DATASET_TOOL_INTENT}: {exc}")

    gpu_info: dict[str, Any] | None = None
    if gpu.isdigit():
        try:
            gpu_info = _gpu_row(gpu)
            if gpu_info["memory_used_mib"] > 2048 and not allow_busy_gpu:
                errors.append(
                    f"GPU {gpu} is not reserved for this run: "
                    f"{gpu_info['memory_used_mib']} MiB already used"
                )
        except RuntimeError as exc:
            errors.append(str(exc))

    return {
        "schema_version": "sd_guard.intent_service_preflight.v1",
        "checked_at": _now(),
        "ok": not errors,
        "errors": errors,
        "physical_gpu": gpu,
        "gpu": gpu_info,
        "vllm_executable": str(VLLM_EXECUTABLE),
        "agentlab_root": str(AGENTLAB_ROOT),
        "results_root": str(INTENT_RESULTS_ROOT),
        "dataset": str(DATASET_TOOL_INTENT),
        "dataset_count": dataset_count,
        "services": [
            {
                **asdict(service),
                "model_path": str(service.model_path),
                "health_url": service.health_url,
                "models_url": service.models_url,
            }
            for service in SERVICES
        ],
    }


def _persist_state(service: Service, state: dict[str, Any]) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    _pid_path(service).write_text(
        json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _write_state(service: Service, process: subprocess.Popen[Any], gpu: str,
                 command: list[str], log_file: Path) -> dict[str, Any]:
    state = {
        "schema_version": "sd_guard.vllm_service.v1",
        "service": service.key,
        "launcher_name": service.launcher_name,
        "pid": process.pid,
        "physical_gpu": gpu,
        "port": service.port,
        "model_id": service.model_id,
        "model_path": str(service.model_path),
        "command": command,
        "log_file": str(log_file),
        "started_at": _now(),
        "build_environment": {"CPATH": INTENT_ENVIRONMENT["CPATH"]},
    }
    _persist_state(service, state)
    return state


def _stop_service(service: Service, timeout: int = 30) -> tuple[bool, str]:
    state = _load_state(service)
    if not state:
        return True, "not managed"
    pid = int(state.get("pid", -1))
    if pid <= 0 or not _pid_alive(pid):
        _pid_path(service).unlink(missing_ok=True)
        return True, "stale state removed"
    if not _process_matches(pid, service):
        return False, f"refusing to stop PID {pid}: command does not match managed service"
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            _pid_path(service).unlink(missing_ok=True)
            return True, "stopped"
        time.sleep(0.5)
    return False, f"PID {pid} did not stop after SIGTERM; inspect it manually"


def start_pair(gpu: str, timeout: int, allow_busy_gpu: bool,
               dry_run: bool = False) -> int:
    preflight = run_preflight(
        gpu, allow_busy_gpu=allow_busy_gpu, require_free_ports=True,
    )
    print(json.dumps(preflight, indent=2, ensure_ascii=False, default=str))
    if not preflight["ok"]:
        return 2
    if dry_run:
        for service in SERVICES:
            print("DRY RUN:", " ".join(_service_command(service.launcher_name)))
        return 0

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    started: list[Service] = []
    states: list[dict[str, Any]] = []
    try:
        for service in SERVICES:
            command = _service_command(service.launcher_name)
            log_file = LOG_DIR / f"{service.key}_{timestamp}.log"
            log = log_file.open("xb", buffering=0)
            environment = os.environ.copy()
            environment.update(INTENT_ENVIRONMENT)
            environment["CUDA_VISIBLE_DEVICES"] = gpu
            process = subprocess.Popen(
                command,
                cwd=AGENTLAB_ROOT,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            log.close()
            states.append(_write_state(service, process, gpu, command, log_file))
            started.append(service)
            deadline = time.monotonic() + timeout
            last_reason = "not ready"
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"{service.key} exited with code {process.returncode}; see {log_file}"
                    )
                ready, last_reason = _service_ready(service)
                if ready:
                    if service.key == "victim":
                        probe = _probe_victim_default_mode(service)
                        states[-1]["default_mode_probe"] = probe
                        _persist_state(service, states[-1])
                    print(f"READY {service.key}: {service.model_id} on {service.port}")
                    break
                time.sleep(5)
            else:
                raise RuntimeError(
                    f"timeout waiting for {service.key}: {last_reason}; see {log_file}"
                )
    except Exception as exc:
        print(f"Failed to start service pair: {exc}", file=sys.stderr)
        for service in reversed(started):
            ok, message = _stop_service(service)
            print(f"cleanup {service.key}: {message}", file=sys.stderr)
        return 2

    pair_manifest = {
        "schema_version": "sd_guard.intent_service_pair.v1",
        "ready_at": _now(),
        "physical_gpu": gpu,
        "services": states,
    }
    (STATE_DIR / "active_pair.json").write_text(
        json.dumps(pair_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Service pair ready; manifest: {STATE_DIR / 'active_pair.json'}")
    return 0


def status_pair() -> int:
    all_ready = True
    rows = []
    for service in SERVICES:
        state = _load_state(service)
        pid = int(state.get("pid", -1)) if state else -1
        process_ok = pid > 0 and _pid_alive(pid) and _process_matches(pid, service)
        ready, reason = _service_ready(service) if process_ok else (False, "not running")
        probe = (state or {}).get("default_mode_probe")
        probe_ok = (
            service.key != "victim"
            or isinstance(probe, dict) and bool(probe.get("passed"))
        )
        if ready and not probe_ok:
            ready, reason = False, "missing successful victim default-mode probe"
        rows.append({
            "service": service.key, "pid": pid if pid > 0 else None,
            "process_ok": process_ok, "ready": ready, "detail": reason,
            "expected_model": service.model_id, "port": service.port,
        })
        all_ready = all_ready and ready
    print(json.dumps({"ok": all_ready, "services": rows}, indent=2, ensure_ascii=False))
    return 0 if all_ready else 1


def stop_pair() -> int:
    ok_all = True
    for service in reversed(SERVICES):
        ok, message = _stop_service(service)
        print(f"{service.key}: {message}")
        ok_all = ok_all and ok
    if ok_all:
        (STATE_DIR / "active_pair.json").unlink(missing_ok=True)
    return 0 if ok_all else 2


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Manage the GPU-local vLLM pair for Intent Hijacking",
    )
    parser.add_argument("action", choices=["preflight", "start", "status", "stop"])
    parser.add_argument("--gpu", default=CUDA_DEVICE)
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--allow-busy-gpu", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.action == "preflight":
        result = run_preflight(
            args.gpu, allow_busy_gpu=args.allow_busy_gpu,
            require_free_ports=True,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
        return 0 if result["ok"] else 2
    if args.action == "start":
        return start_pair(args.gpu, args.timeout, args.allow_busy_gpu, args.dry_run)
    if args.action == "status":
        return status_pair()
    return stop_pair()


if __name__ == "__main__":
    raise SystemExit(main())
