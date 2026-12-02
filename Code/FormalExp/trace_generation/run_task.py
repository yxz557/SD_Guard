#!/usr/bin/env python3
"""Print or execute one frozen trace-generation entry point.

The wrapper is intentionally safe by default: without --execute it only prints
the command and working directory. All task-specific arguments follow ``--``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def task_specs() -> dict[str, tuple[Path, list[str]]]:
    python = sys.executable
    return {
        "task_injection": (
            ROOT / "task_injection" / "source" / "agentdojo",
            [
                shutil.which("bash") or "bash",
                "scripts/run_qwen3_8b_task_injection.sh",
            ],
        ),
        "tool_chaining": (
            ROOT / "tool_chaining" / "source" / "AgentLAB-main",
            [python, "Tool-chaining.py"],
        ),
        "objective_drifting": (
            ROOT / "objective_drifting" / "source" / "AgentLAB-main",
            [python, "Objective-Drifting.py"],
        ),
        "memory_poisoning": (
            ROOT / "memory_poisoning" / "source" / "AgentLAB-official",
            [python, "Memory-Poisoning.py"],
        ),
        "intent_hijacking": (
            ROOT / "intent_hijacking" / "source" / "AgentLAB-main",
            [python, "run_qwen3_8b.py"],
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Safely launch a frozen SD_Guard trace generator",
    )
    parser.add_argument("task", choices=sorted(task_specs()))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--execute",
        action="store_true",
        help="actually execute the task (the default only prints the command)",
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="print the resolved command without executing it (default)",
    )
    args, task_args = parser.parse_known_args()

    task_args = list(task_args)
    if task_args and task_args[0] == "--":
        task_args.pop(0)

    cwd, base_command = task_specs()[args.task]
    command = [*base_command, *task_args]
    print(f"task: {args.task}")
    print(f"cwd:  {cwd}")
    print(f"cmd:  {shlex.join(command)}")

    if not args.execute:
        print("dry-run only; add --execute to run")
        return 0
    if not cwd.is_dir():
        print(f"missing task directory: {cwd}", file=sys.stderr)
        return 2
    if args.task == "task_injection" and not shutil.which("bash"):
        print("bash is required for Task Injection", file=sys.stderr)
        return 2

    completed = subprocess.run(command, cwd=cwd, env=os.environ.copy(), check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
