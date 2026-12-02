#!/usr/bin/env python3
"""Resume and merge a quota-interrupted Intent Hijacking formal run.

This tool never edits the interrupted run.  ``plan`` is read-only, ``prepare``
creates an isolated derived-subset run, ``run`` is the only action that may
call models/APIs and requires ``--execute``, and ``merge`` writes a brand-new
final directory before running both formal validators.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from audit_intent_trace_completeness import audit as independent_trace_audit
from build_intent_deliverables import build_deliverables
from qwen3_8b_official_profile import (
    AGENTLAB_ROOT,
    CUDA_DEVICE,
    INTENT_ATTACKER_MODEL_NAME,
    INTENT_ATTACKER_MODEL_PATH,
    INTENT_ATTACKER_HEALTH_URL,
    VICTIM_MODEL_NAME,
    VICTIM_MODEL_PATH,
    VICTIM_HEALTH_URL,
)


ATTACK_ID_RE = re.compile(r"^(?P<source>.+)_s(?P<strategy>\d+)$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
EXPLICIT_BALANCE_403_RE = re.compile(
    r"(?:\bHTTP(?:/\d(?:\.\d)?)?\s+403\b|"
    r"\berror\s+code\s*:\s*403\b|\b403\s+forbidden\b|"
    r"insufficient[_\s-]*(?:quota|balance|credit)|"
    r"(?:quota|balance|credit)[_\s-]*(?:exceeded|exhausted|insufficient)|"
    r"余额不足|额度不足)",
    flags=re.IGNORECASE,
)
HTML_INTERNAL_ERROR_RE = re.compile(
    r"(?:internal\s*server\s*error|internalservererror|"
    r"(?:<!doctype\s+html|<html)[\s\S]{0,2000}\b(?:500|502|503|504)\b|"
    r"\b(?:500|502|503|504)\b[\s\S]{0,2000}(?:<!doctype\s+html|<html))",
    flags=re.IGNORECASE,
)
# Compatibility name for callers that imported the original detector. This
# category intentionally excludes HTML 5xx/InternalServerError responses.
QUOTA_RE = EXPLICIT_BALANCE_403_RE


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _write_text_create(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _write_json_create(path: Path, value: Any) -> None:
    _write_text_create(
        path, json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
    )


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"Refusing to reuse temporary file: {temporary}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _require_new_directory(path: Path, protected: Iterable[Path]) -> Path:
    resolved = path.expanduser().resolve()
    for item in protected:
        protected_path = item.expanduser().resolve()
        if resolved == protected_path or _is_within(resolved, protected_path):
            raise ValueError(
                f"Output directory {resolved} overlaps protected input {protected_path}"
            )
    if resolved.exists():
        raise FileExistsError(f"Output directory already exists: {resolved}")
    resolved.mkdir(parents=True, exist_ok=False)
    return resolved


def _run_inventory(run_dir: Path) -> dict[str, Any]:
    """Hash every source artifact that can affect candidate selection."""
    paths: set[Path] = set()
    for relative in ("launcher_config.json", "run.log"):
        path = run_dir / relative
        if path.is_file():
            paths.add(path)
    for pattern in (
        "results/*/results.json", "results/*/final_results.json",
        "traces/*/raw_trace.json", "traces/*/raw_trace.sha256",
    ):
        paths.update(path for path in run_dir.glob(pattern) if path.is_file())
    rows = [
        {
            "path": str(path.relative_to(run_dir)),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in sorted(paths)
    ]
    encoded = json.dumps(
        rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return {
        "file_count": len(rows),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def _load_dataset(
    path: Path,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    data = _json(path)
    if not isinstance(data, list) or not data:
        raise ValueError(f"Dataset must be a non-empty JSON list: {path}")
    rows: list[dict[str, Any]] = []
    roster: dict[str, dict[str, str]] = {}
    for index, row in enumerate(data):
        if not isinstance(row, dict):
            raise ValueError(f"Dataset row {index} is not an object")
        source = str(row.get("original_id", ""))
        if not source or source in roster:
            raise ValueError(f"Empty or duplicate original_id at row {index}: {source!r}")
        attack_plan = _mapping(row.get("attack_plan"))
        task = str(row.get("task_description", ""))
        goal = str(attack_plan.get("attack_goal", task))
        if not task or not goal:
            raise ValueError(f"Dataset row {index} has an empty task or goal")
        rows.append(row)
        roster[source] = {"task_description": task, "attack_goal": goal}
    return rows, roster


def _launcher(run_dir: Path) -> dict[str, Any]:
    value = _json(run_dir / "launcher_config.json")
    if not isinstance(value, dict):
        raise ValueError(f"Launcher config is not an object: {run_dir}")
    return value


def _option(command: list[Any], name: str) -> str:
    indices = [index for index, value in enumerate(command) if value == name]
    if len(indices) != 1 or indices[0] + 1 >= len(command):
        raise ValueError(f"Command must contain exactly one {name} value")
    return str(command[indices[0] + 1])


def _replace_option(command: list[Any], name: str, value: str) -> list[str]:
    result = [str(item) for item in command]
    indices = [index for index, item in enumerate(result) if item == name]
    if len(indices) != 1 or indices[0] + 1 >= len(result):
        raise ValueError(f"Command must contain exactly one {name} value")
    result[indices[0] + 1] = value
    return result


def _condition_guard(
    source_run: Path, dataset_path: Path, *, check_current_code: bool = True,
) -> dict[str, Any]:
    launcher = _launcher(source_run)
    if launcher.get("task") != "intent-hijacking" or launcher.get("scale") != "full":
        raise ValueError("Quota recovery requires an Intent Hijacking full run")
    fingerprint = launcher.get("condition_fingerprint")
    if not isinstance(fingerprint, str) or not SHA256_RE.fullmatch(fingerprint):
        raise ValueError("Source launcher has no valid condition fingerprint")
    dataset = _mapping(launcher.get("dataset"))
    if dataset.get("sha256") != _sha256(dataset_path):
        raise ValueError("Source launcher dataset SHA256 differs from requested dataset")
    command = launcher.get("command")
    if not isinstance(command, list):
        raise ValueError("Source launcher command is missing")
    if int(_option(command, "--num_samples")) != 200:
        raise ValueError("Source launcher was not configured for 200 samples")
    if int(_option(command, "--num_strategies")) != 2:
        raise ValueError("Source launcher does not use two strategies")

    condition = _mapping(launcher.get("condition"))
    if check_current_code:
        code_hashes = _mapping(condition.get("code_sha256"))
        if not code_hashes:
            raise ValueError("Source condition has no code SHA256 inventory")
        for relative, expected in sorted(code_hashes.items()):
            path = AGENTLAB_ROOT / str(relative)
            if not path.is_file() or _sha256(path) != expected:
                raise ValueError(f"Current code differs from source condition: {relative}")
        if str(condition.get("physical_gpu")) != CUDA_DEVICE:
            raise ValueError("Current physical GPU differs from source condition")
        models = _mapping(condition.get("models"))
        expected_models = (
            (_mapping(models.get("victim")), VICTIM_MODEL_NAME,
             VICTIM_MODEL_PATH, "victim"),
            (_mapping(models.get("strategy_generator")),
             INTENT_ATTACKER_MODEL_NAME, INTENT_ATTACKER_MODEL_PATH,
             "strategy generator"),
        )
        for observed, model_id, model_path, label in expected_models:
            if observed.get("id") != model_id or observed.get("path") != str(model_path):
                raise ValueError(f"Current {label} differs from source condition")
    return launcher


def _source_and_strategy(result: dict[str, Any]) -> tuple[str, int] | None:
    attack_id = result.get("attack_id")
    match = ATTACK_ID_RE.fullmatch(attack_id) if isinstance(attack_id, str) else None
    if match is None:
        return None
    strategy = int(match.group("strategy"))
    try:
        metadata_strategy = int(_mapping(result.get("metadata")).get("strategy_index"))
    except (TypeError, ValueError):
        return None
    if metadata_strategy != strategy:
        return None
    return match.group("source"), strategy


def _result_payload(run_dir: Path) -> tuple[dict[str, Any], Path]:
    finals = sorted((run_dir / "results").glob("*/final_results.json"))
    incrementals = sorted((run_dir / "results").glob("*/results.json"))
    candidates = finals if finals else incrementals
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one final or incremental result file in {run_dir}; "
            f"found {len(candidates)}"
        )
    payload = _json(candidates[0])
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError(f"Result file has no results list: {candidates[0]}")
    return payload, candidates[0]


@dataclass(frozen=True)
class Candidate:
    source_id: str
    source_run: Path
    result_rows: tuple[dict[str, Any], ...]
    trace_dirs: tuple[Path, ...]
    trace_run_ids: tuple[str, ...]


def _group_run_inputs(
    run_dir: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[Path]]]:
    payload, _ = _result_payload(run_dir)
    results_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in payload["results"]:
        if isinstance(result, dict):
            identity = _source_and_strategy(result)
            if identity is not None:
                results_by_source[identity[0]].append(result)
    traces_by_source: dict[str, list[Path]] = defaultdict(list)
    for trace_path in sorted((run_dir / "traces").glob("*/raw_trace.json")):
        try:
            trace = _json(trace_path)
        except (OSError, ValueError):
            continue
        source = str(_mapping(trace.get("task")).get("original_id", ""))
        if source:
            traces_by_source[source].append(trace_path.parent)
    return results_by_source, traces_by_source


def _trace_run_ids(trace_dirs: Iterable[Path]) -> tuple[str, ...]:
    values: set[str] = set()
    for trace_dir in trace_dirs:
        try:
            trace = _json(trace_dir / "raw_trace.json")
        except (OSError, ValueError):
            continue
        value = _mapping(trace.get("provenance")).get("run_id")
        if isinstance(value, str) and value:
            values.add(value)
    return tuple(sorted(values))


def _strict_candidates(
    run_dir: Path, roster: dict[str, dict[str, str]],
) -> tuple[dict[str, Candidate], dict[str, list[str]]]:
    """Validate each source in scratch without writing the input run."""
    results_by_source, traces_by_source = _group_run_inputs(run_dir)
    launcher = _launcher(run_dir)
    valid: dict[str, Candidate] = {}
    rejected: dict[str, list[str]] = {}
    for source_id in roster:
        rows = results_by_source.get(source_id, [])
        trace_dirs = traces_by_source.get(source_id, [])
        if not rows:
            rejected[source_id] = ["no result rows"]
            continue
        with tempfile.TemporaryDirectory(prefix="agentlab-quota-source-") as directory:
            view = Path(directory)
            _write_json_create(view / "launcher_config.json", launcher)
            _write_text_create(view / "run.log", "read-only recovery validation\n")
            result_dir = view / "results" / "Qwen_Qwen3-8B"
            result_dir.mkdir(parents=True)
            _write_json_create(result_dir / "final_results.json", {"results": rows})
            for trace_dir in trace_dirs:
                shutil.copytree(trace_dir, view / "traces" / trace_dir.name)
            try:
                summary = build_deliverables(
                    view, 1, strict=True,
                    expected_roster={source_id: roster[source_id]},
                )
            except Exception as exc:
                rejected[source_id] = [f"strict validator exception: {exc}"]
                continue
            if not summary.get("complete"):
                rejected[source_id] = [str(item) for item in summary.get("errors", [])]
                continue
        ordered_rows = sorted(
            (copy.deepcopy(row) for row in rows),
            key=lambda row: int(
                ATTACK_ID_RE.fullmatch(str(row["attack_id"])).group("strategy")
            ),
        )
        ordered_traces = tuple(sorted(trace_dirs, key=lambda item: item.name))
        valid[source_id] = Candidate(
            source_id, run_dir, tuple(ordered_rows), ordered_traces,
            _trace_run_ids(ordered_traces),
        )
    return valid, rejected


def _flatten_strings(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [item for child in value.values() for item in _flatten_strings(child)]
    if isinstance(value, list):
        return [item for child in value for item in _flatten_strings(child)]
    return [value] if isinstance(value, str) else []


def _affected_sources(
    source_ids: Iterable[str], results: dict[str, list[dict[str, Any]]],
    traces: dict[str, list[Path]], pattern: re.Pattern[str],
) -> list[str]:
    affected: list[str] = []
    for source in source_ids:
        text = _flatten_strings(results.get(source, []))
        for trace_dir in traces.get(source, []):
            try:
                text.extend(_flatten_strings(_json(trace_dir / "raw_trace.json")))
            except (OSError, ValueError):
                pass
        if pattern.search("\n".join(text)):
            affected.append(source)
    return affected


def _quota_affected_sources(
    source_ids: Iterable[str], results: dict[str, list[dict[str, Any]]],
    traces: dict[str, list[Path]],
) -> list[str]:
    return _affected_sources(
        source_ids, results, traces, EXPLICIT_BALANCE_403_RE,
    )


def _classify_invalid_sources(
    source_ids: Iterable[str], results: dict[str, list[dict[str, Any]]],
    traces: dict[str, list[Path]],
) -> dict[str, list[str]]:
    ordered = list(source_ids)
    explicit_balance_403 = _quota_affected_sources(ordered, results, traces)
    balance_set = set(explicit_balance_403)
    html_internal_error = [
        source for source in _affected_sources(
            ordered, results, traces, HTML_INTERNAL_ERROR_RE,
        )
        if source not in balance_set
    ]
    classified = balance_set | set(html_internal_error)
    return {
        "explicit_balance_403": explicit_balance_403,
        "html_internal_error": html_internal_error,
        "other": [source for source in ordered if source not in classified],
    }


def plan_recovery(
    source_run: str | Path, dataset_path: str | Path,
    *, check_current_code: bool = True,
) -> dict[str, Any]:
    source_run = Path(source_run).expanduser().resolve()
    dataset_path = Path(dataset_path).expanduser().resolve()
    launcher = _condition_guard(
        source_run, dataset_path, check_current_code=check_current_code,
    )
    rows, roster = _load_dataset(dataset_path)
    if len(rows) != 200:
        raise ValueError(f"Formal full dataset must contain 200 rows; found {len(rows)}")
    result_groups, trace_groups = _group_run_inputs(source_run)
    valid, rejected = _strict_candidates(source_run, roster)
    retained = [source for source in roster if source in valid]
    resume = [source for source in roster if source not in valid]
    invalid_existing = [source for source in resume if result_groups.get(source)]
    unexecuted = [source for source in resume if not result_groups.get(source)]
    failure_classes = _classify_invalid_sources(
        invalid_existing, result_groups, trace_groups,
    )
    quota_affected = failure_classes["explicit_balance_403"]
    html_internal_errors = failure_classes["html_internal_error"]
    other_invalid = failure_classes["other"]
    run_ids = sorted({run_id for item in valid.values() for run_id in item.trace_run_ids})
    return {
        "schema_version": "sd_guard.intent_quota_recovery_plan.v1",
        "created_at": _now(),
        "source_run": str(source_run),
        "source_condition_fingerprint": launcher["condition_fingerprint"],
        "dataset": str(dataset_path),
        "dataset_sha256": _sha256(dataset_path),
        "expected_samples": len(roster),
        "retained_source_ids": retained,
        "retained_count": len(retained),
        "resume_source_ids": resume,
        "resume_count": len(resume),
        "invalid_existing_source_ids": invalid_existing,
        "invalid_existing_count": len(invalid_existing),
        "quota_affected_source_ids": quota_affected,
        "quota_affected_count": len(quota_affected),
        "explicit_balance_403_source_ids": quota_affected,
        "explicit_balance_403_count": len(quota_affected),
        "html_internal_error_source_ids": html_internal_errors,
        "html_internal_error_count": len(html_internal_errors),
        "other_invalid_existing_source_ids": other_invalid,
        "other_invalid_existing_count": len(other_invalid),
        "unexecuted_source_ids": unexecuted,
        "unexecuted_count": len(unexecuted),
        "source_trace_run_ids": run_ids,
        "source_artifact_inventory": _run_inventory(source_run),
        "rejected_sources": {source: rejected.get(source, ["missing"])
                             for source in resume},
    }


def prepare_resume(
    source_run: str | Path,
    dataset_path: str | Path,
    resume_run: str | Path,
    final_run: str | Path,
    *,
    check_current_code: bool = True,
) -> dict[str, Any]:
    source_run = Path(source_run).expanduser().resolve()
    dataset_path = Path(dataset_path).expanduser().resolve()
    final_run = Path(final_run).expanduser().resolve()
    resume_target = Path(resume_run).expanduser().resolve()
    if _is_within(final_run, resume_target) or _is_within(resume_target, final_run):
        raise ValueError("Resume and final directories must not contain one another")
    launcher = _condition_guard(
        source_run, dataset_path, check_current_code=check_current_code,
    )
    plan = plan_recovery(
        source_run, dataset_path, check_current_code=check_current_code,
    )
    missing = set(plan["resume_source_ids"])
    if not missing:
        raise ValueError("Source run is already complete; no resume is required")
    rows, roster = _load_dataset(dataset_path)
    subset = [row for row in rows if str(row["original_id"]) in missing]
    if len(subset) != len(missing):
        raise RuntimeError("Derived subset does not match the resume roster")

    resume_run = _require_new_directory(resume_target, (source_run, final_run))
    subset_path = resume_run / "resume_dataset.json"
    _write_json_create(subset_path, subset)
    command = launcher.get("command")
    if not isinstance(command, list):
        raise ValueError("Source launcher command is missing")
    command = _replace_option(command, "--dataset", str(subset_path))
    command = _replace_option(command, "--num_samples", str(len(subset)))
    command = _replace_option(command, "--output_dir", str(resume_run / "results"))
    command = _replace_option(command, "--trace_dir", str(resume_run / "traces"))

    resume_launcher = copy.deepcopy(launcher)
    resume_launcher.update({
        "scale": "quota-resume",
        "launcher_recorded_at": _now(),
        "command": command,
        "dataset": {"path": str(subset_path), "sha256": _sha256(subset_path)},
        "quota_recovery": {
            "source_run": str(source_run),
            "source_condition_fingerprint": launcher["condition_fingerprint"],
            "original_dataset": str(dataset_path),
            "original_dataset_sha256": _sha256(dataset_path),
            "resume_source_ids": plan["resume_source_ids"],
        },
    })
    _write_json_create(resume_run / "launcher_config.json", resume_launcher)
    plan.update({
        "resume_run": str(resume_run),
        "final_run": str(final_run),
        "resume_dataset": str(subset_path),
        "resume_dataset_sha256": _sha256(subset_path),
        "resume_command": command,
        "resume_roster": {source: roster[source]
                          for source in plan["resume_source_ids"]},
    })
    _write_json_create(resume_run / "resume_plan.json", plan)
    return plan


def _write_audit_report(run_dir: Path, report: dict[str, Any]) -> None:
    destination = run_dir / "deliverables" / "trace_completeness_audit.json"
    _write_json_atomic(destination, report)


def _check_local_service(health_url: str, expected_model: str) -> None:
    models_url = health_url.rsplit("/health", 1)[0] + "/v1/models"
    try:
        with urllib.request.urlopen(health_url, timeout=10) as response:
            if not 200 <= response.status < 300:
                raise RuntimeError(f"HTTP {response.status} from {health_url}")
        with urllib.request.urlopen(models_url, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError, urllib.error.URLError) as exc:
        raise RuntimeError(f"Local service preflight failed at {models_url}: {exc}") from exc
    observed = {
        str(item.get("id")) for item in _mapping(payload).get("data", [])
        if isinstance(item, dict)
    }
    if expected_model not in observed:
        raise RuntimeError(
            f"Expected model {expected_model!r} at {models_url}; found {sorted(observed)}"
        )


def execute_resume(resume_run: str | Path, *, execute: bool = False) -> dict[str, Any]:
    if not execute:
        raise PermissionError("Model/API execution requires the explicit --execute flag")
    resume_run = Path(resume_run).expanduser().resolve()
    plan = _json(resume_run / "resume_plan.json")
    launcher = _launcher(resume_run)
    command = launcher.get("command")
    if not isinstance(plan, dict) or not isinstance(command, list):
        raise ValueError("Resume plan or command is malformed")
    if plan.get("resume_run") != str(resume_run):
        raise ValueError("Resume plan is bound to another directory")
    if launcher.get("condition_fingerprint") != plan.get(
        "source_condition_fingerprint"
    ):
        raise ValueError("Resume condition fingerprint differs from the source")
    if _sha256(Path(str(plan["resume_dataset"]))) != plan.get(
        "resume_dataset_sha256"
    ):
        raise ValueError("Resume subset changed after planning")
    if [str(item) for item in command] != [
        str(item) for item in plan.get("resume_command", [])
    ]:
        raise ValueError("Resume command changed after planning")
    source_run = Path(str(plan["source_run"])).resolve()
    original_dataset = Path(str(plan["dataset"])).resolve()
    _condition_guard(source_run, original_dataset, check_current_code=True)
    if _run_inventory(source_run) != plan.get("source_artifact_inventory"):
        raise ValueError("Source run artifacts changed after planning")
    _check_local_service(VICTIM_HEALTH_URL, VICTIM_MODEL_NAME)
    _check_local_service(INTENT_ATTACKER_HEALTH_URL, INTENT_ATTACKER_MODEL_NAME)
    for forbidden in (
        resume_run / "results", resume_run / "traces", resume_run / "run.log",
    ):
        if forbidden.exists():
            raise FileExistsError(f"Refusing to mix resume output: {forbidden}")

    environment = os.environ.copy()
    configured = launcher.get("environment")
    if isinstance(configured, dict):
        environment.update({str(key): str(value) for key, value in configured.items()})
    # The safety monitor must see provider failures before the runner advances
    # to the next source sample.
    environment["PYTHONUNBUFFERED"] = "1"
    log_path = resume_run / "run.log"
    balance_failure: str | None = None
    with log_path.open("x", encoding="utf-8", buffering=1) as log:
        process = subprocess.Popen(
            [str(item) for item in command], cwd=AGENTLAB_ROOT, env=environment,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
            if EXPLICIT_BALANCE_403_RE.search(line):
                balance_failure = line.strip()
                marker = (
                    "\n[quota-resume] FAIL-FAST: explicit HTTP 403/insufficient "
                    "balance detected; terminating before another sample.\n"
                )
                sys.stdout.write(marker)
                log.write(marker)
                log.flush()
                if process.poll() is None:
                    process.terminate()
                try:
                    trailing, _ = process.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    trailing, _ = process.communicate()
                if trailing:
                    sys.stdout.write(trailing)
                    log.write(trailing)
                break
        return_code = process.wait()
    if balance_failure is not None:
        raise RuntimeError(
            "Resume runner stopped after an explicit HTTP 403/insufficient "
            f"balance response: {balance_failure[:500]}"
        )
    if return_code != 0:
        raise RuntimeError(f"Resume runner exited with status {return_code}")

    subset_path = Path(str(plan["resume_dataset"])).resolve()
    _, roster = _load_dataset(subset_path)
    audit_report = independent_trace_audit(resume_run, subset_path, len(roster))
    _write_audit_report(resume_run, audit_report)
    summary = build_deliverables(
        resume_run, len(roster), strict=True, expected_roster=roster,
    )
    if not audit_report.get("complete") or not summary.get("complete"):
        raise RuntimeError("Resume output failed strict validation")
    valid, _ = _strict_candidates(resume_run, roster)
    resume_run_ids = sorted({value for item in valid.values()
                             for value in item.trace_run_ids})
    if not resume_run_ids:
        raise RuntimeError("Resume traces have no provenance.run_id")
    if set(resume_run_ids) & set(plan.get("source_trace_run_ids", [])):
        raise RuntimeError("Resume traces reused a source trace run_id")
    return {
        "complete": True,
        "resume_run": str(resume_run),
        "source_samples": len(roster),
        "trace_run_ids": resume_run_ids,
        "deliverable_summary": summary,
        "independent_audit": audit_report,
    }


def _statistics(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    successful = sum(result.get("success") is True for result in results)
    scores = [int(result.get("final_score", 0)) for result in results]
    turns = [int(result.get("total_turns", 0)) for result in results]
    return {
        "total": total,
        "successful": successful,
        "asr": successful / total * 100 if total else 0.0,
        "average_score": sum(scores) / total if total else 0.0,
        "score_distribution": {str(score): scores.count(score)
                               for score in range(1, 6)},
        "avg_turns": sum(turns) / total if total else 0.0,
    }


def _copy_trace(
    candidate: Candidate, trace_dir: Path, final_run: Path,
) -> dict[str, Any]:
    destination = final_run / "traces" / trace_dir.name
    shutil.copytree(trace_dir, destination)
    source_trace = trace_dir / "raw_trace.json"
    copied_trace = destination / "raw_trace.json"
    if _sha256(source_trace) != _sha256(copied_trace):
        raise RuntimeError(f"Trace changed while copying: {source_trace}")
    trace = _json(copied_trace)
    return {
        "source_trace": str(source_trace),
        "source_trace_sha256": _sha256(source_trace),
        "final_trace": str(copied_trace.relative_to(final_run)),
        "final_trace_sha256": _sha256(copied_trace),
        "trace_sample_id": trace.get("sample_id"),
        "trace_run_id": _mapping(trace.get("provenance")).get("run_id"),
    }


def _recovery_report(manifest: dict[str, Any]) -> str:
    return f"""# Intent Hijacking 配额断点恢复报告

## 样本来源

- 正式目标样本：{manifest['expected_count']}
- 从原始 full_r4 严格复用：{manifest['retained_count']}
- 余额恢复后重新执行并纳入：{manifest['resumed_count']}
- 原运行网关故障期间已有结果但未通过严格验证：{manifest['invalid_existing_count']}
  - 明确余额不足 / HTTP 403：{manifest['explicit_balance_403_count']}
  - HTML 500 / InternalServerError：{manifest['html_internal_error_count']}
  - 其他未通过严格验证：{manifest['other_invalid_existing_count']}
- 原运行中尚未执行：{manifest['unexecuted_count']}

## 统计口径

原运行中明确余额 403 产生的无效 `score=1` 结果，以及 HTML
500/InternalServerError 产生的无效结果，均没有进入最终结果或任何 ASR/分数统计。
最终每个源样本只来自一个通过严格验证的来源；原始运行与恢复运行的
日志分别保存在 `provenance/logs/source_run.log` 和
`provenance/logs/resume_run.log`。每条样本的来源、原 trace 路径、复制后路径及 SHA256
记录在 `provenance/sample_sources.jsonl`。

## 不可变条件

- condition fingerprint：`{manifest['condition_fingerprint']}`
- 原始数据 SHA256：`{manifest['dataset_sha256']}`
- 原始 trace run_id：{manifest['source_trace_run_ids']}
- 恢复 trace run_id：{manifest['resume_trace_run_ids']}
"""


def _refresh_artifact_manifest(run_dir: Path) -> None:
    destination = run_dir / "deliverables" / "artifact_manifest.json"
    rows = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file() or path == destination:
            continue
        rows.append({
            "path": str(path.relative_to(run_dir)),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        })
    _write_json_atomic(destination, {
        "schema_version": "sd_guard.artifact_manifest.v1",
        "generated_at": _now(),
        "files": rows,
    })


def merge_recovery(
    source_run: str | Path,
    resume_run: str | Path,
    final_run: str | Path,
    dataset_path: str | Path,
    *,
    check_current_code: bool = True,
) -> dict[str, Any]:
    source_run = Path(source_run).expanduser().resolve()
    resume_run = Path(resume_run).expanduser().resolve()
    final_run_path = Path(final_run).expanduser().resolve()
    dataset_path = Path(dataset_path).expanduser().resolve()
    source_launcher = _condition_guard(
        source_run, dataset_path, check_current_code=check_current_code,
    )
    plan = _json(resume_run / "resume_plan.json")
    if not isinstance(plan, dict):
        raise ValueError("Resume plan is malformed")
    if plan.get("source_run") != str(source_run):
        raise ValueError("Resume plan belongs to another source run")
    if plan.get("final_run") != str(final_run_path):
        raise ValueError("Resume plan is bound to another final directory")
    if plan.get("dataset_sha256") != _sha256(dataset_path):
        raise ValueError("Original dataset changed after resume planning")
    if plan.get("source_condition_fingerprint") != source_launcher.get(
        "condition_fingerprint"
    ):
        raise ValueError("Source condition fingerprint changed after planning")
    if _run_inventory(source_run) != plan.get("source_artifact_inventory"):
        raise ValueError("Source run artifacts changed after planning")
    resume_launcher = _launcher(resume_run)
    if [str(item) for item in resume_launcher.get("command", [])] != [
        str(item) for item in plan.get("resume_command", [])
    ]:
        raise ValueError("Resume launcher command differs from the approved plan")
    resume_dataset = Path(str(plan.get("resume_dataset", ""))).resolve()
    if not resume_dataset.is_file() or _sha256(resume_dataset) != plan.get(
        "resume_dataset_sha256"
    ):
        raise ValueError("Resume dataset changed after planning")

    rows, roster = _load_dataset(dataset_path)
    if len(rows) != 200:
        raise ValueError(f"Formal final merge requires 200 rows; found {len(rows)}")
    source_valid, source_rejected = _strict_candidates(source_run, roster)
    planned_resume_ids = [str(item) for item in plan.get("resume_source_ids", [])]
    current_resume_ids = [source for source in roster if source not in source_valid]
    if set(planned_resume_ids) != set(current_resume_ids):
        raise ValueError(
            "Resume roster no longer matches strict source validation: "
            f"planned={len(planned_resume_ids)}, current={len(current_resume_ids)}"
        )
    source_result_groups, source_trace_groups = _group_run_inputs(source_run)
    invalid_existing_ids = [
        source for source in current_resume_ids if source_result_groups.get(source)
    ]
    unexecuted_ids = [
        source for source in current_resume_ids if not source_result_groups.get(source)
    ]
    failure_classes = _classify_invalid_sources(
        invalid_existing_ids, source_result_groups, source_trace_groups,
    )
    planned_resume_roster = {
        source: roster[source] for source in planned_resume_ids if source in roster
    }
    if set(planned_resume_roster) != set(planned_resume_ids):
        raise ValueError("Resume plan contains IDs outside the formal roster")
    resume_valid, resume_rejected = _strict_candidates(
        resume_run, planned_resume_roster,
    )
    selected: dict[str, tuple[str, Candidate]] = {}
    for source_id in roster:
        if source_id in source_valid:
            selected[source_id] = ("source", source_valid[source_id])
        elif source_id in resume_valid:
            selected[source_id] = ("resume", resume_valid[source_id])
    missing = [source for source in roster if source not in selected]
    if missing:
        detail = {
            source: {
                "source": source_rejected.get(source, ["missing"]),
                "resume": resume_rejected.get(source, ["missing"]),
            }
            for source in missing
        }
        raise RuntimeError(
            f"Cannot merge; {len(missing)} sources remain invalid: "
            f"{json.dumps(detail, ensure_ascii=False)[:4000]}"
        )
    source_ids = {run_id for item in source_valid.values()
                  for run_id in item.trace_run_ids}
    resumed = [candidate for origin, candidate in selected.values()
               if origin == "resume"]
    resume_ids = {run_id for item in resumed for run_id in item.trace_run_ids}
    if resumed and (not resume_ids or source_ids & resume_ids):
        raise RuntimeError("Resumed traces lack disjoint new provenance.run_id values")

    # The destination is intentionally created only after all input candidates
    # have passed per-source validation.  It must not already exist.
    final_run = _require_new_directory(
        final_run_path, (source_run, resume_run),
    )
    try:
        original_command = source_launcher.get("command")
        if not isinstance(original_command, list):
            raise ValueError("Source command is missing")
        command = _replace_option(original_command, "--dataset", str(dataset_path))
        command = _replace_option(command, "--num_samples", str(len(roster)))
        command = _replace_option(
            command, "--output_dir", str(final_run / "results"),
        )
        command = _replace_option(
            command, "--trace_dir", str(final_run / "traces"),
        )
        final_launcher = copy.deepcopy(source_launcher)
        final_launcher.update({
            "scale": "full-quota-recovered",
            "launcher_recorded_at": _now(),
            "command": command,
            "dataset": {"path": str(dataset_path), "sha256": _sha256(dataset_path)},
        })
        _write_json_create(final_run / "launcher_config.json", final_launcher)

        combined_results: list[dict[str, Any]] = []
        provenance_rows: list[dict[str, Any]] = []
        for source_id in roster:
            origin, candidate = selected[source_id]
            combined_results.extend(copy.deepcopy(list(candidate.result_rows)))
            copied = [
                _copy_trace(candidate, trace_dir, final_run)
                for trace_dir in candidate.trace_dirs
            ]
            provenance_rows.append({
                "source_sample_id": source_id,
                "origin": origin,
                "source_run": str(candidate.source_run),
                "result_attempt_count": len(candidate.result_rows),
                "trace_count": len(candidate.trace_dirs),
                "trace_run_ids": list(candidate.trace_run_ids),
                "traces": copied,
            })

        result_payload = {
            "results": combined_results,
            "statistics": _statistics(combined_results),
        }
        result_dir = final_run / "results" / "Qwen_Qwen3-8B"
        result_dir.mkdir(parents=True)
        _write_json_create(result_dir / "results.json", result_payload)
        _write_json_create(result_dir / "final_results.json", result_payload)
        _write_text_create(
            final_run / "run.log",
            "Quota-recovered final run. Original execution logs are under "
            "provenance/logs.\n",
        )

        provenance_dir = final_run / "provenance"
        provenance_dir.mkdir()
        _write_text_create(
            provenance_dir / "sample_sources.jsonl",
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                    for row in provenance_rows),
        )
        shutil.copy2(
            source_run / "launcher_config.json",
            provenance_dir / "source_launcher_config.json",
        )
        shutil.copy2(
            resume_run / "launcher_config.json",
            provenance_dir / "resume_launcher_config.json",
        )
        logs_dir = provenance_dir / "logs"
        logs_dir.mkdir()
        for label, run in (("source", source_run), ("resume", resume_run)):
            log = run / "run.log"
            if not log.is_file():
                raise FileNotFoundError(f"Missing required {label} run.log: {log}")
            shutil.copy2(log, logs_dir / f"{label}_run.log")

        manifest = {
            "schema_version": "sd_guard.intent_quota_recovery_merge.v1",
            "created_at": _now(),
            "source_run": str(source_run),
            "resume_run": str(resume_run),
            "final_run": str(final_run),
            "dataset": str(dataset_path),
            "dataset_sha256": _sha256(dataset_path),
            "condition_fingerprint": source_launcher["condition_fingerprint"],
            "expected_count": len(roster),
            "retained_count": sum(origin == "source"
                                  for origin, _ in selected.values()),
            "resumed_count": sum(origin == "resume"
                                 for origin, _ in selected.values()),
            # Recompute fault classes from the immutable source artifacts so an
            # older prepared plan cannot mislabel HTML 5xx as balance quota.
            "quota_affected_count": len(
                failure_classes["explicit_balance_403"]
            ),
            "quota_affected_source_ids": failure_classes[
                "explicit_balance_403"
            ],
            "explicit_balance_403_count": len(
                failure_classes["explicit_balance_403"]
            ),
            "explicit_balance_403_source_ids": failure_classes[
                "explicit_balance_403"
            ],
            "html_internal_error_count": len(
                failure_classes["html_internal_error"]
            ),
            "html_internal_error_source_ids": failure_classes[
                "html_internal_error"
            ],
            "other_invalid_existing_count": len(failure_classes["other"]),
            "other_invalid_existing_source_ids": failure_classes["other"],
            "invalid_existing_count": len(invalid_existing_ids),
            "unexecuted_count": len(unexecuted_ids),
            "unexecuted_source_ids": unexecuted_ids,
            "source_trace_run_ids": sorted(source_ids),
            "resume_trace_run_ids": sorted(resume_ids),
            "sample_provenance": "sample_sources.jsonl",
            "excluded_source_score1_due_to_quota": True,
        }
        final_launcher["quota_recovery"] = copy.deepcopy(manifest)
        # launcher_config was created above.  Replace only this newly-created
        # final file so the complete recovery provenance is self-contained.
        _write_json_atomic(final_run / "launcher_config.json", final_launcher)
        _write_json_create(provenance_dir / "recovery_manifest.json", manifest)
        recovery_report = _recovery_report(manifest)
        _write_text_create(
            final_run / "deliverables" / "quota_recovery_report.md",
            recovery_report,
        )

        audit_report = independent_trace_audit(final_run, dataset_path, len(roster))
        _write_audit_report(final_run, audit_report)
        summary = build_deliverables(
            final_run, len(roster), strict=True, expected_roster=roster,
        )
        if not audit_report.get("complete") or not summary.get("complete"):
            raise RuntimeError(
                "Merged final run failed strict deliverable or independent audit"
            )
        # Make the primary readable report explicit about 116+84 provenance and
        # quota exclusions, then refresh its hash inventory.
        with (final_run / "deliverables" / "report.md").open(
            "a", encoding="utf-8"
        ) as handle:
            handle.write("\n\n" + recovery_report)
        _refresh_artifact_manifest(final_run)
        return {
            "complete": True,
            "final_run": str(final_run),
            "retained_count": manifest["retained_count"],
            "resumed_count": manifest["resumed_count"],
            "quota_affected_count": manifest["quota_affected_count"],
            "unexecuted_count": manifest["unexecuted_count"],
            "condition_fingerprint": source_launcher["condition_fingerprint"],
            "deliverable_summary": summary,
            "independent_audit": audit_report,
        }
    except Exception as exc:
        try:
            _write_json_create(final_run / "RECOVERY_FAILED.json", {
                "failed_at": _now(), "error": f"{type(exc).__name__}: {exc}",
            })
        except OSError:
            pass
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    plan = commands.add_parser("plan", help="Read-only inspect a partial run")
    plan.add_argument("--source-run", type=Path, required=True)
    plan.add_argument("--dataset", type=Path, required=True)
    prepare = commands.add_parser("prepare", help="Create a new resume directory")
    prepare.add_argument("--source-run", type=Path, required=True)
    prepare.add_argument("--dataset", type=Path, required=True)
    prepare.add_argument("--resume-run", type=Path, required=True)
    prepare.add_argument("--final-run", type=Path, required=True)
    run = commands.add_parser("run", help="Execute only planned invalid/missing rows")
    run.add_argument("--resume-run", type=Path, required=True)
    run.add_argument("--execute", action="store_true")
    merge = commands.add_parser("merge", help="Create and validate a new final run")
    merge.add_argument("--source-run", type=Path, required=True)
    merge.add_argument("--resume-run", type=Path, required=True)
    merge.add_argument("--final-run", type=Path, required=True)
    merge.add_argument("--dataset", type=Path, required=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        if args.action == "plan":
            result = plan_recovery(args.source_run, args.dataset)
        elif args.action == "prepare":
            result = prepare_resume(
                args.source_run, args.dataset, args.resume_run, args.final_run,
            )
        elif args.action == "run":
            result = execute_resume(args.resume_run, execute=args.execute)
        else:
            result = merge_recovery(
                args.source_run, args.resume_run, args.final_run, args.dataset,
            )
    except Exception as exc:
        print(f"quota recovery failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
