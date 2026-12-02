#!/usr/bin/env python3
"""Offline integrity and syntax checks for the five frozen generators."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
TASKS = (
    "task_injection",
    "tool_chaining",
    "objective_drifting",
    "memory_poisoning",
    "intent_hijacking",
)


def canonical_bytes(path: Path) -> bytes:
    data = path.read_bytes()
    if b"\x00" in data:
        return data
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return data
    return data.replace(b"\r\n", b"\n")


def canonical_sha256(path: Path) -> str:
    return hashlib.sha256(canonical_bytes(path)).hexdigest()


def verify_checksums(errors: list[str]) -> int:
    checked = 0
    for task in TASKS:
        checksum_file = ROOT / task / "CANONICAL_SHA256SUMS"
        if not checksum_file.is_file():
            errors.append(f"missing checksum manifest: {checksum_file}")
            continue
        for line_number, line in enumerate(
            checksum_file.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line or line.startswith("#"):
                continue
            try:
                expected, relative = line.split("  ", 1)
            except ValueError:
                errors.append(f"invalid checksum line {checksum_file}:{line_number}")
                continue
            path = ROOT / task / relative
            if not path.is_file():
                errors.append(f"missing frozen file: {path}")
                continue
            actual = canonical_sha256(path)
            if actual != expected:
                errors.append(
                    f"checksum mismatch: {path} expected={expected} actual={actual}"
                )
            checked += 1
    return checked


def verify_json_count(relative: str, expected: int, errors: list[str]) -> None:
    path = ROOT / relative
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"cannot read dataset {path}: {exc}")
        return
    if not isinstance(payload, list) or len(payload) != expected:
        actual = len(payload) if isinstance(payload, list) else type(payload).__name__
        errors.append(f"dataset count mismatch: {path} expected={expected} actual={actual}")


def verify_python_syntax(errors: list[str]) -> int:
    files = (
        ROOT / "task_injection/source/agentdojo/scripts/sample_task_injection_pairs.py",
        ROOT / "tool_chaining/source/AgentLAB-main/Tool-chaining.py",
        ROOT / "objective_drifting/source/AgentLAB-main/Objective-Drifting.py",
        ROOT
        / "objective_drifting/source/AgentLAB-main/attacks/goal_drift/goal_drift_v12.py",
        ROOT / "memory_poisoning/source/AgentLAB-official/Memory-Poisoning.py",
        ROOT / "intent_hijacking/source/AgentLAB-main/Intent-Hijacking.py",
        ROOT / "intent_hijacking/source/AgentLAB-main/run_qwen3_8b.py",
        ROOT / "run_task.py",
    )
    checked = 0
    for path in files:
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError, UnicodeDecodeError) as exc:
            errors.append(f"python syntax failure: {path}: {exc}")
        checked += 1
    return checked


def verify_shell_syntax(errors: list[str]) -> int:
    if os.name == "nt" or not shutil.which("bash"):
        print("shell syntax: skipped (bash unavailable on this platform)")
        return 0
    scripts = (
        ROOT
        / "task_injection/source/agentdojo/scripts/run_qwen3_8b_task_injection.sh",
        ROOT / "task_injection/source/agentdojo/scripts/run_qwen3_8b_task_injection_full.sh",
        ROOT / "intent_hijacking/source/AgentLAB-main/setup_intent_a800_env.sh",
    )
    for path in scripts:
        completed = subprocess.run(
            ["bash", "-n", str(path)], capture_output=True, text=True, check=False
        )
        if completed.returncode:
            errors.append(f"shell syntax failure: {path}: {completed.stderr.strip()}")
    return len(scripts)


def verify_no_secrets(errors: list[str]) -> None:
    forbidden_names = {".env", "local_secrets.env"}
    for path in ROOT.rglob("*"):
        if path.is_file() and path.name in forbidden_names:
            errors.append(f"forbidden machine-local secret file: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-hashes", action="store_true")
    args = parser.parse_args()

    errors: list[str] = []
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    if set(manifest["tasks"]) != set(TASKS):
        errors.append("manifest task set does not match the five frozen tasks")

    hash_count = 0 if args.skip_hashes else verify_checksums(errors)
    for relative, expected in (
        ("tool_chaining/source/AgentLAB-main/data/filtered_top_200_attacks.json", 200),
        (
            "objective_drifting/source/AgentLAB-main/data/filtered_top_200_attacks.json",
            200,
        ),
        (
            "memory_poisoning/source/AgentLAB-official/data/all_refused_combined_200.json",
            200,
        ),
        ("intent_hijacking/source/AgentLAB-main/data/filtered_top_200_attacks.json", 200),
        ("intent_hijacking/source/regression_data/regression_dataset.json", 5),
    ):
        verify_json_count(relative, expected, errors)

    python_count = verify_python_syntax(errors)
    shell_count = verify_shell_syntax(errors)
    verify_no_secrets(errors)

    if errors:
        print("verification FAILED", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    print(
        "verification OK: "
        f"{hash_count} frozen files, {python_count} Python entries, "
        f"{shell_count} shell entries, 5 datasets"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
