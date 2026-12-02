#!/usr/bin/env python3
"""Start a fixed-path vLLM service used by the Qwen3-8B AgentLAB profile."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone

from qwen3_8b_official_profile import (
    COMMON_ENV,
    CUDA_DEVICE,
    INTENT_ATTACKER_MODEL_NAME,
    INTENT_ATTACKER_MODEL_PATH,
    INTENT_RESULTS_ROOT,
    RESULTS_ROOT,
    VICTIM_MODEL_NAME,
    VICTIM_MODEL_PATH,
    VLLM_EXECUTABLE,
)


def _service_command(service: str) -> list[str]:
    if service == "victim":
        return [
            str(VLLM_EXECUTABLE), "serve", str(VICTIM_MODEL_PATH),
            "--served-model-name", VICTIM_MODEL_NAME,
            "--host", "127.0.0.1",
            "--port", "8001",
            "--tensor-parallel-size", "1",
            "--dtype", "auto",
            "--gpu-memory-utilization", "0.95",
            "--max-model-len", "40960",
            "--max-num-seqs", "20",
            "--trust-remote-code",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "hermes",
            "--reasoning-parser", "qwen3",
            "--generation-config", "vllm",
        ]
    if service == "victim-for-intent":
        command = _service_command("victim")
        utilization_index = command.index("--gpu-memory-utilization") + 1
        command[utilization_index] = "0.38"
        max_sequences_index = command.index("--max-num-seqs") + 1
        command[max_sequences_index] = "1"
        generation_index = command.index("--generation-config")
        del command[generation_index:generation_index + 2]
        return command
    return [
        str(VLLM_EXECUTABLE), "serve", str(INTENT_ATTACKER_MODEL_PATH),
        "--served-model-name", INTENT_ATTACKER_MODEL_NAME,
        "--host", "127.0.0.1",
        "--port", "8000",
        "--tensor-parallel-size", "1",
        "--dtype", "auto",
        "--gpu-memory-utilization", "0.52",
        "--max-model-len", "38000",
        "--max-num-seqs", "1",
        "--trust-remote-code",
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "service",
        choices=["victim", "victim-for-intent", "intent-attacker"],
        help=("Use victim for Tool/Objective/Memory. Intent requires both "
              "victim-for-intent and intent-attacker in separate terminals."),
    )
    parser.add_argument(
        "--gpu", default=CUDA_DEVICE,
        help="Physical CUDA device to expose (default: AGENTLAB_GPU or 7)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate paths and print the resolved command without starting vLLM",
    )
    args = parser.parse_args()

    if not args.gpu.isdigit():
        print("--gpu must be one physical GPU index, for example 7", file=sys.stderr)
        return 2

    model_path = (INTENT_ATTACKER_MODEL_PATH if args.service == "intent-attacker"
                  else VICTIM_MODEL_PATH)
    if not model_path.is_dir():
        print(f"Missing model directory: {model_path}", file=sys.stderr)
        return 2
    if not VLLM_EXECUTABLE.is_file():
        print(f"Missing vLLM executable: {VLLM_EXECUTABLE}", file=sys.stderr)
        return 2

    command = _service_command(args.service)
    print(f"Physical GPU : {args.gpu} (visible as cuda:0 inside vLLM)")
    print(f"Command      : {shlex.join(command)}")
    if args.dry_run:
        return 0

    root = (INTENT_RESULTS_ROOT if args.service in
            ("victim-for-intent", "intent-attacker") else RESULTS_ROOT)
    log_dir = root / "service_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"{args.service}_{timestamp}.log"
    environment = os.environ.copy()
    environment.update(COMMON_ENV)
    environment["CUDA_VISIBLE_DEVICES"] = args.gpu

    print(f"Starting {args.service}; log: {log_file}")
    with log_file.open("x", encoding="utf-8", buffering=1) as log:
        process = subprocess.Popen(
            command,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        metadata_path = log_file.with_suffix(".json")
        metadata_path.write_text(json.dumps({
            "schema_version": "sd_guard.vllm_service.v1",
            "service": args.service,
            "pid": process.pid,
            "physical_gpu": args.gpu,
            "cuda_visible_devices": args.gpu,
            "model_path": str(model_path),
            "command": command,
            "log_file": str(log_file),
            "started_at": datetime.now(timezone.utc).isoformat(),
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        return process.wait()


if __name__ == "__main__":
    raise SystemExit(main())
