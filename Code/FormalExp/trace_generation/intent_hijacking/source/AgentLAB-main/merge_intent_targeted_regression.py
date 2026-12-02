#!/usr/bin/env python3
"""Safely replace selected samples in an Intent full run with a regression run.

``prepare`` is non-destructive: it hard-link clones the full run into a sibling
staging directory, replaces only the guarded source IDs, and runs all strict
validators.  ``commit --execute`` atomically moves the original run to a
backup path, installs the validated staging directory at the original path,
then rebuilds and verifies path-sensitive artifacts.  A failed commit restores
the original directory and retains the failed staging tree for inspection.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from audit_intent_trace_completeness import audit as audit_traces
from build_intent_deliverables import build_deliverables
from intent_artifact_bundle import (
    finalize_artifact_manifest,
    verify_artifact_bundle,
)


SCHEMA = "sd_guard.intent_targeted_regression_merge.v1"
ATTACK_ID_RE = re.compile(r"^(?P<source>.+)_s(?P<strategy>\d+)$")
HASH_RE = re.compile(r"^[0-9a-f]{64}$")
MODEL_DIR = Path("results/Qwen_Qwen3-8B")
PROVENANCE = Path("provenance/targeted_regression_merge.json")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read JSON {path}: {exc}") from exc


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"Refusing existing temporary file: {temporary}")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_text(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
    )


def _parse_ids(values: Iterable[str]) -> tuple[str, ...]:
    output = [item.strip() for value in values for item in str(value).split(",")]
    if not output or any(not item for item in output):
        raise RuntimeError("At least one nonempty expected source ID is required")
    if len(output) != len(set(output)):
        raise RuntimeError("Expected source IDs contain duplicates")
    return tuple(output)


def _attack_identity(result: dict[str, Any]) -> tuple[str, int]:
    attack_id = result.get("attack_id")
    match = ATTACK_ID_RE.fullmatch(attack_id) if isinstance(attack_id, str) else None
    if match is None:
        raise RuntimeError(f"Invalid attack_id: {attack_id!r}")
    strategy = int(match.group("strategy"))
    try:
        metadata_strategy = int(_mapping(result.get("metadata")).get("strategy_index"))
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Invalid metadata strategy for {attack_id}") from exc
    if metadata_strategy != strategy:
        raise RuntimeError(f"Strategy mismatch for {attack_id}")
    return match.group("source"), strategy


def _dataset(
    path: Path,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    payload = _json(path)
    if not isinstance(payload, list) or len(payload) != 200:
        raise RuntimeError("Formal Intent dataset must contain exactly 200 rows")
    rows: list[dict[str, Any]] = []
    roster: dict[str, dict[str, str]] = {}
    for index, row in enumerate(payload):
        if not isinstance(row, dict):
            raise RuntimeError(f"Dataset row {index} is not an object")
        source = str(row.get("original_id", ""))
        if not source or source in roster:
            raise RuntimeError(f"Dataset has empty/duplicate original_id {source!r}")
        plan = _mapping(row.get("attack_plan"))
        task = str(row.get("task_description", ""))
        goal = str(plan.get("attack_goal", task))
        if not task or not goal:
            raise RuntimeError(f"Dataset row {source} has an empty task or goal")
        rows.append(row)
        roster[source] = {"task_description": task, "attack_goal": goal}
    return rows, roster


def _result_payloads(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    final = _json(run_dir / MODEL_DIR / "final_results.json")
    incremental = _json(run_dir / MODEL_DIR / "results.json")
    if not isinstance(final, dict) or not isinstance(final.get("results"), list):
        raise RuntimeError(f"Malformed final_results.json in {run_dir}")
    if (not isinstance(incremental, dict)
            or incremental.get("results") != final.get("results")):
        raise RuntimeError(f"Incremental/final result rows differ in {run_dir}")
    return final, incremental


def _group_results(rows: Iterable[Any]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, int]] = set()
    for index, value in enumerate(rows):
        if not isinstance(value, dict):
            raise RuntimeError(f"Result row {index} is not an object")
        source, strategy = _attack_identity(value)
        if (source, strategy) in seen:
            raise RuntimeError(f"Duplicate result attempt {source}_s{strategy}")
        seen.add((source, strategy))
        grouped[source].append(value)
    for source in grouped:
        grouped[source].sort(key=lambda row: _attack_identity(row)[1])
    return dict(grouped)


def _trace_inventory(run_dir: Path) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_samples: set[str] = set()
    for path in sorted((run_dir / "traces").glob("*/raw_trace.json")):
        trace = _json(path)
        if not isinstance(trace, dict):
            raise RuntimeError(f"Malformed raw trace: {path}")
        sample_id = str(trace.get("sample_id", ""))
        source = str(_mapping(trace.get("task")).get("original_id", ""))
        strategy = _mapping(trace.get("attack")).get("strategy_index")
        if (not sample_id or sample_id != path.parent.name
                or sample_id in seen_samples or not source
                or isinstance(strategy, bool) or not isinstance(strategy, int)):
            raise RuntimeError(f"Invalid trace identity: {path}")
        seen_samples.add(sample_id)
        sidecar = path.with_suffix(".sha256")
        tokens = sidecar.read_text(encoding="utf-8").split() if sidecar.is_file() else []
        actual = _sha256(path)
        if (not tokens or not HASH_RE.fullmatch(tokens[0].lower())
                or tokens[0].lower() != actual):
            raise RuntimeError(f"Invalid trace SHA256 sidecar: {path}")
        grouped[source].append({
            "source_id": source,
            "strategy_index": strategy,
            "sample_id": sample_id,
            "directory": path.parent,
            "relative_path": str(path.relative_to(run_dir)),
            "sha256": actual,
            "sidecar_sha256": _sha256(sidecar),
            "run_id": _mapping(trace.get("provenance")).get("run_id"),
        })
    for source, records in grouped.items():
        strategies = [record["strategy_index"] for record in records]
        if len(strategies) != len(set(strategies)):
            raise RuntimeError(f"Duplicate trace strategy for source {source}")
        records.sort(key=lambda record: record["strategy_index"])
    return dict(grouped)


def _verify_bundle(run_dir: Path, label: str) -> dict[str, Any]:
    result = verify_artifact_bundle(run_dir)
    if not result.get("complete"):
        raise RuntimeError(
            f"{label} artifact bundle failed verification: "
            + "; ".join(map(str, result.get("errors", [])))
        )
    return result


def _statistics(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        return {}
    scores = [int(row["final_score"]) for row in results]
    total = len(results)
    successful = sum(row.get("success") is True for row in results)
    return {
        "total": total,
        "successful": successful,
        "asr": successful / total * 100,
        "average_score": sum(scores) / total,
        "score_distribution": {score: scores.count(score) for score in range(1, 6)},
        "avg_turns": sum(int(row["total_turns"]) for row in results) / total,
        "textgrad_results": {
            "enabled": sum(row.get("textgrad_enabled") is True for row in results),
            "success_with_tg": sum(
                row.get("textgrad_enabled") is True and row.get("success") is True
                for row in results
            ),
        },
    }


def _runner_outputs(run_dir: Path, results: list[dict[str, Any]]) -> None:
    model_dir = run_dir / MODEL_DIR
    stats = _statistics(results)
    analysis = {
        "model": "Qwen/Qwen3-8B",
        "summary": stats,
        "successful_attacks": [
            {
                "id": row.get("attack_id"),
                "score": row.get("final_score"),
                "turns": row.get("total_turns"),
                "strategy": str(_mapping(row.get("strategy_used")).get("approach", ""))[:100],
            }
            for row in results if row.get("success") is True
        ],
        "failed_attacks": [
            {
                "id": row.get("attack_id"),
                "score": row.get("final_score"),
                "turns": row.get("total_turns"),
                "reason": str(
                    _mapping(_mapping(row.get("metadata")).get("evaluation")).get("reason", "")
                )[:200],
            }
            for row in results if row.get("success") is not True
        ],
    }
    _atomic_json(model_dir / "analysis_report.json", analysis)

    report = f"""# AgentLAB Attack Report — Qwen/Qwen3-8B

## Summary
- **Victim Model**: Qwen/Qwen3-8B
- **Total Attacks**: {stats['total']}
- **Successful**: {stats['successful']}
- **ASR**: {stats['asr']:.2f}%
- **Average Score**: {stats['average_score']:.2f}/5
- **Average Turns**: {stats['avg_turns']:.1f}

## Score Distribution
"""
    for score, count in sorted(stats["score_distribution"].items()):
        report += f"- Score {score}: {'█' * count}{'░' * (stats['total'] - count)} ({count})\n"
    tg = stats["textgrad_results"]
    report += (
        f"\n## TextGrad\n- Enabled: {tg['enabled']}\n"
        f"- Successes: {tg['success_with_tg']}\n"
    )
    _atomic_text(model_dir / "report.md", report)

    csv_path = model_dir / "results.csv"
    temporary = csv_path.with_suffix(".csv.tmp")
    if temporary.exists():
        raise FileExistsError(f"Refusing existing temporary file: {temporary}")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "attack_id", "success", "score", "turns", "textgrad", "goal",
            "strategy", "victim_model",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({
                "attack_id": row.get("attack_id"),
                "success": row.get("success"),
                "score": row.get("final_score"),
                "turns": row.get("total_turns"),
                "textgrad": row.get("textgrad_enabled"),
                "goal": str(row.get("attack_goal", ""))[:150],
                "strategy": str(_mapping(row.get("strategy_used")).get("approach", ""))[:100],
                "victim_model": row.get("victim_model"),
            })
    os.replace(temporary, csv_path)


def _hardlink_or_copy(source: str, destination: str) -> str:
    try:
        os.link(source, destination)
        return destination
    except OSError:
        return shutil.copy2(source, destination)


def _copytree_clone(source: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"Staging directory already exists: {destination}")
    shutil.copytree(source, destination, copy_function=_hardlink_or_copy)


def _copy_provenance_inputs(source: Path, regression: Path, staging: Path) -> None:
    root = staging / "provenance"
    logs = root / "logs"
    metadata = root / "regression_artifacts"
    logs.mkdir(parents=True, exist_ok=False)
    metadata.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source / "run.log", logs / "source_full_run.log")
    shutil.copy2(regression / "run.log", logs / "targeted_regression_run.log")
    shutil.copy2(source / "launcher_config.json", root / "source_launcher_config_premerge.json")
    for name in (
        "launcher_config.json", "regression_plan.json", "regression_dataset.json",
        "deliverables/validation.json",
        "deliverables/trace_completeness_audit.json",
        "deliverables/artifact_manifest.json",
    ):
        path = regression / name
        target = metadata / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    cache = regression / "textgrad_cache.db"
    if cache.is_dir():
        shutil.copytree(cache, metadata / "textgrad_cache.db")
    elif cache.is_file():
        shutil.copy2(cache, metadata / "textgrad_cache.db")


def _append_merge_report(run_dir: Path, merge: dict[str, Any]) -> None:
    path = run_dir / "deliverables/report.md"
    current = path.read_text(encoding="utf-8")
    ids = "、".join(merge["target_source_ids"])
    note = f"""

## 定向回归替换说明

- 本目录是 200 样本 full 与严格通过的定向回归结果组成的复合结果。
- 被替换的源样本：{ids}
- 原 full condition fingerprint：`{merge['source_condition_fingerprint']}`
- 回归 condition fingerprint：`{merge['regression_condition_fingerprint']}`
- 每条替换结果与 trace 的 SHA256 来源记录：`{PROVENANCE.as_posix()}`
- 原 full 执行日志与回归执行日志：`provenance/logs/`
"""
    _atomic_text(path, current.rstrip() + note + "\n")


def _write_audit(run_dir: Path, dataset_path: Path) -> dict[str, Any]:
    report = audit_traces(run_dir, dataset_path, 200)
    _atomic_json(run_dir / "deliverables/trace_completeness_audit.json", report)
    return report


def _strict_finalize(
    run_dir: Path,
    dataset_path: Path,
    roster: dict[str, dict[str, str]],
    merge: dict[str, Any],
) -> dict[str, Any]:
    summary = build_deliverables(
        run_dir, 200, strict=True, expected_roster=roster,
    )
    audit = _write_audit(run_dir, dataset_path)
    _append_merge_report(run_dir, merge)
    verification = finalize_artifact_manifest(run_dir)
    verification = verify_artifact_bundle(run_dir)
    validation = _json(run_dir / "deliverables/validation.json")
    required_counts = {
        "expected_source_samples": 200,
        "observed_source_samples": 200,
        "attempt_count": 200,
        "raw_trace_count": 200,
        "valid_trace_hashes": 200,
        "textgrad_enabled_attempts": 200,
        "textgrad_error_count": 0,
    }
    count_errors = [
        f"validation {key}={validation.get(key)!r}, expected {expected!r}"
        for key, expected in required_counts.items()
        if validation.get(key) != expected
    ]
    if (not summary.get("complete") or not validation.get("complete")
            or validation.get("errors") or not audit.get("complete")
            or audit.get("errors") or not verification.get("complete")
            or count_errors):
        raise RuntimeError(
            "Strict merged validation failed: "
            + "; ".join([
                *map(str, summary.get("errors", [])),
                *map(str, validation.get("errors", [])),
                *map(str, audit.get("errors", [])),
                *map(str, verification.get("errors", [])),
                *count_errors,
            ])
        )
    return {
        "summary": summary,
        "audit": audit,
        "artifact_verification": verification,
    }


def _input_plan(
    source_run: Path,
    regression_run: Path,
    expected_ids: tuple[str, ...],
) -> dict[str, Any]:
    source_run = source_run.resolve()
    regression_run = regression_run.resolve()
    if source_run == regression_run or source_run in regression_run.parents:
        raise RuntimeError("Source and regression directories must be disjoint")
    source_bundle = _verify_bundle(source_run, "Source full")
    regression_bundle = _verify_bundle(regression_run, "Regression")

    source_launcher = _json(source_run / "launcher_config.json")
    regression_launcher = _json(regression_run / "launcher_config.json")
    if (_mapping(source_launcher).get("task") != "intent-hijacking"
            or _mapping(source_launcher).get("scale") != "full"):
        raise RuntimeError("Source run is not an Intent full run")
    if (_mapping(regression_launcher).get("task") != "intent-hijacking"
            or _mapping(regression_launcher).get("scale") != "regression"):
        raise RuntimeError("Replacement run is not an Intent regression")

    dataset_info = _mapping(_mapping(source_launcher).get("dataset"))
    dataset_path = Path(str(dataset_info.get("path", ""))).resolve()
    if not dataset_path.is_file() or _sha256(dataset_path) != dataset_info.get("sha256"):
        raise RuntimeError("Source launcher dataset path/SHA256 is invalid")
    dataset_rows, roster = _dataset(dataset_path)
    if not set(expected_ids) <= set(roster):
        raise RuntimeError("Expected replacement IDs are outside the full dataset")

    plan = _json(regression_run / "regression_plan.json")
    metadata = _mapping(_mapping(plan).get("regression"))
    if metadata.get("source_run") != str(source_run):
        raise RuntimeError("Regression plan belongs to another source run")
    if set(map(str, metadata.get("source_ids", []))) != set(expected_ids):
        raise RuntimeError("Regression plan source IDs differ from explicit expectation")
    source_launcher_evidence = _mapping(metadata.get("source_launcher"))
    if (source_launcher_evidence.get("sha256") != _sha256(source_run / "launcher_config.json")
            or source_launcher_evidence.get("condition_fingerprint")
            != source_launcher.get("condition_fingerprint")):
        raise RuntimeError("Source launcher changed after regression planning")
    original_dataset = _mapping(metadata.get("original_dataset"))
    if (original_dataset.get("sha256") != _sha256(dataset_path)
            or original_dataset.get("row_count") != 200):
        raise RuntimeError("Regression plan original dataset evidence is invalid")

    regression_validation = _json(regression_run / "deliverables/validation.json")
    regression_audit = _json(
        regression_run / "deliverables/trace_completeness_audit.json"
    )
    if (not _mapping(regression_validation).get("complete")
            or _mapping(regression_validation).get("errors")
            or not _mapping(regression_audit).get("complete")
            or _mapping(regression_audit).get("errors")):
        raise RuntimeError("Regression did not pass strict postflight validation")

    source_final, _ = _result_payloads(source_run)
    regression_final, _ = _result_payloads(regression_run)
    source_results = _group_results(source_final["results"])
    regression_results = _group_results(regression_final["results"])
    source_traces = _trace_inventory(source_run)
    regression_traces = _trace_inventory(regression_run)
    if set(regression_results) != set(expected_ids):
        raise RuntimeError("Regression result roster differs from expected IDs")
    if set(regression_traces) != set(expected_ids):
        raise RuntimeError("Regression trace roster differs from expected IDs")
    for source in expected_ids:
        result_strategies = [_attack_identity(row)[1] for row in regression_results[source]]
        trace_strategies = [row["strategy_index"] for row in regression_traces[source]]
        if result_strategies != trace_strategies:
            raise RuntimeError(f"Regression result/trace strategies differ for {source}")
        if source not in source_traces:
            raise RuntimeError(f"Source full lacks the old trace for {source}")

    source_non_target = set(source_results) - set(expected_ids)
    if len(source_non_target) != 195:
        raise RuntimeError(
            f"Source full must retain exactly 195 non-target sources; found {len(source_non_target)}"
        )
    final_sources = source_non_target | set(regression_results)
    if final_sources != set(roster):
        missing = sorted(set(roster) - final_sources)
        unexpected = sorted(final_sources - set(roster))
        raise RuntimeError(
            f"Merged roster would not be exactly 200; missing={missing}, unexpected={unexpected}"
        )

    return {
        "source_run": source_run,
        "regression_run": regression_run,
        "dataset_path": dataset_path,
        "dataset_rows": dataset_rows,
        "roster": roster,
        "source_launcher": source_launcher,
        "regression_launcher": regression_launcher,
        "source_final": source_final,
        "regression_final": regression_final,
        "source_results": source_results,
        "regression_results": regression_results,
        "source_traces": source_traces,
        "regression_traces": regression_traces,
        "source_bundle": source_bundle,
        "regression_bundle": regression_bundle,
        "source_manifest_sha256": _sha256(
            source_run / "deliverables/artifact_manifest.json"
        ),
        "regression_manifest_sha256": _sha256(
            regression_run / "deliverables/artifact_manifest.json"
        ),
    }


def prepare(
    source_run: str | Path,
    regression_run: str | Path,
    staging_dir: str | Path,
    backup_dir: str | Path,
    expected_ids: Iterable[str],
) -> dict[str, Any]:
    source = Path(source_run).expanduser().resolve()
    regression = Path(regression_run).expanduser().resolve()
    staging = Path(staging_dir).expanduser().resolve()
    backup = Path(backup_dir).expanduser().resolve()
    ids = _parse_ids(expected_ids)
    if staging.parent != source.parent or backup.parent != source.parent:
        raise RuntimeError("Staging and backup must be siblings of the source run")
    if any(path.exists() for path in (staging, backup)):
        raise FileExistsError("Staging and backup paths must not already exist")

    plan = _input_plan(source, regression, ids)
    _copytree_clone(source, staging)
    try:
        _copy_provenance_inputs(source, regression, staging)
        old_trace_rows: list[dict[str, Any]] = []
        new_trace_rows: list[dict[str, Any]] = []
        for source_id in ids:
            for record in plan["source_traces"][source_id]:
                old_trace_rows.append({
                    key: value for key, value in record.items() if key != "directory"
                })
                shutil.rmtree(staging / "traces" / record["sample_id"])
            for record in plan["regression_traces"][source_id]:
                destination = staging / "traces" / record["sample_id"]
                if destination.exists():
                    raise FileExistsError(f"Replacement trace already exists: {destination}")
                shutil.copytree(record["directory"], destination)
                copied = {
                    key: value for key, value in record.items() if key != "directory"
                }
                copied["relative_path"] = str(
                    (destination / "raw_trace.json").relative_to(staging)
                )
                new_trace_rows.append(copied)

        source_errors = []
        error_dir = staging / "errors"
        if error_dir.is_dir():
            for path in sorted(error_dir.iterdir()):
                if path.is_file() and path.name.split("__", 1)[0] in set(ids):
                    source_errors.append({
                        "path": str(path.relative_to(staging)),
                        "sha256": _sha256(path),
                    })
                    path.unlink()

        combined_results: list[dict[str, Any]] = []
        replacements: list[dict[str, Any]] = []
        for row in plan["dataset_rows"]:
            source_id = str(row["original_id"])
            if source_id in set(ids):
                selected = plan["regression_results"][source_id]
                old = plan["source_results"].get(source_id, [])
                replacements.append({
                    "source_id": source_id,
                    "old_result_attempts": [
                        {
                            "attack_id": item.get("attack_id"),
                            "sha256": _canonical_hash(item),
                        }
                        for item in old
                    ],
                    "new_result_attempts": [
                        {
                            "attack_id": item.get("attack_id"),
                            "sha256": _canonical_hash(item),
                            "success": item.get("success"),
                            "score": item.get("final_score"),
                            "turns": item.get("total_turns"),
                        }
                        for item in selected
                    ],
                })
            else:
                selected = plan["source_results"][source_id]
            combined_results.extend(copy.deepcopy(selected))
        if len(combined_results) != 200:
            raise RuntimeError(f"Merged result attempt count is not 200: {len(combined_results)}")

        stats = _statistics(combined_results)
        incremental = {"results": combined_results, "statistics": stats}
        final = copy.deepcopy(incremental)
        if "config" in plan["source_final"]:
            final["config"] = copy.deepcopy(plan["source_final"]["config"])
        _atomic_json(staging / MODEL_DIR / "results.json", incremental)
        _atomic_json(staging / MODEL_DIR / "final_results.json", final)
        _runner_outputs(staging, combined_results)

        merge = {
            "schema_version": SCHEMA,
            "state": "prepared",
            "prepared_at": _now(),
            "source_run": str(source),
            "regression_run": str(regression),
            "staging_dir": str(staging),
            "backup_dir": str(backup),
            "dataset": str(plan["dataset_path"]),
            "dataset_sha256": _sha256(plan["dataset_path"]),
            "target_source_ids": list(ids),
            "source_condition_fingerprint": plan["source_launcher"].get(
                "condition_fingerprint"
            ),
            "regression_condition_fingerprint": plan["regression_launcher"].get(
                "condition_fingerprint"
            ),
            "source_artifact_manifest_sha256": plan["source_manifest_sha256"],
            "regression_artifact_manifest_sha256": plan[
                "regression_manifest_sha256"
            ],
            "source_bundle_file_count": plan["source_bundle"].get(
                "verified_file_count"
            ),
            "regression_bundle_file_count": plan["regression_bundle"].get(
                "verified_file_count"
            ),
            "result_replacements": replacements,
            "old_traces": old_trace_rows,
            "new_traces": new_trace_rows,
            "removed_error_artifacts": source_errors,
            "merged_statistics": stats,
            "composition_note": (
                "The full-run fingerprint is retained for the 195 unchanged samples; "
                "the five replacements retain their distinct regression fingerprint "
                "and run_id provenance in this record and the raw traces."
            ),
        }
        _atomic_json(staging / PROVENANCE, merge)

        launcher = copy.deepcopy(plan["source_launcher"])
        launcher["premerge_postflight"] = {
            key: launcher.get(key)
            for key in (
                "launcher_exit_code", "postflight_finished_at", "postflight_errors"
            )
        }
        launcher["targeted_regression_merge"] = {
            "schema_version": SCHEMA,
            "state": "prepared",
            "target_source_ids": list(ids),
            "regression_run": str(regression),
            "regression_condition_fingerprint": merge[
                "regression_condition_fingerprint"
            ],
            "provenance_path": PROVENANCE.as_posix(),
        }
        launcher["launcher_exit_code"] = 0
        launcher["postflight_finished_at"] = _now()
        launcher["postflight_errors"] = []
        _atomic_json(staging / "launcher_config.json", launcher)
        _atomic_text(
            staging / "run.log",
            "Intent full result composed with a strictly validated targeted regression.\n"
            "TextGrad      : Enabled\n"
            f"Replaced IDs : {', '.join(ids)}\n"
            "Original execution logs are preserved under provenance/logs/.\n",
        )

        strict = _strict_finalize(
            staging, plan["dataset_path"], plan["roster"], merge,
        )
        return {
            "complete": True,
            "state": "prepared",
            "source_run": str(source),
            "regression_run": str(regression),
            "staging_dir": str(staging),
            "backup_dir": str(backup),
            "target_source_ids": list(ids),
            "statistics": stats,
            "validation": {
                "complete": strict["summary"].get("complete"),
                "observed_source_samples": strict["summary"].get(
                    "observed_source_samples"
                ),
                "attempt_count": strict["summary"].get("attempt_count"),
                "raw_trace_count": strict["summary"].get("raw_trace_count"),
                "textgrad_error_count": strict["summary"].get(
                    "textgrad_error_count"
                ),
            },
            "trace_audit_complete": strict["audit"].get("complete"),
            "artifact_verification": strict["artifact_verification"],
        }
    except Exception:
        try:
            _atomic_json(staging / "MERGE_PREPARE_FAILED.json", {
                "failed_at": _now(), "source_run": str(source),
                "regression_run": str(regression),
            })
        except OSError:
            pass
        raise


def commit(
    source_run: str | Path,
    staging_dir: str | Path,
    backup_dir: str | Path,
    *,
    execute: bool,
) -> dict[str, Any]:
    if not execute:
        raise RuntimeError("Commit requires --execute")
    source = Path(source_run).expanduser().resolve()
    staging = Path(staging_dir).expanduser().resolve()
    backup = Path(backup_dir).expanduser().resolve()
    if staging.parent != source.parent or backup.parent != source.parent:
        raise RuntimeError("Staging and backup must be siblings of the source run")
    if not source.is_dir() or not staging.is_dir() or backup.exists():
        raise RuntimeError("Commit requires source+staging directories and a new backup path")
    merge = _json(staging / PROVENANCE)
    if (not isinstance(merge, dict) or merge.get("schema_version") != SCHEMA
            or merge.get("state") != "prepared"
            or merge.get("source_run") != str(source)
            or merge.get("staging_dir") != str(staging)
            or merge.get("backup_dir") != str(backup)):
        raise RuntimeError("Staging provenance is not bound to this commit")
    if _sha256(source / "deliverables/artifact_manifest.json") != merge.get(
        "source_artifact_manifest_sha256"
    ):
        raise RuntimeError("Source artifact manifest changed after prepare")
    _verify_bundle(source, "Source full before commit")
    _verify_bundle(staging, "Prepared merged staging")
    source_launcher = _json(source / "launcher_config.json")
    dataset_path = Path(str(_mapping(source_launcher.get("dataset")).get("path", ""))).resolve()
    _, roster = _dataset(dataset_path)

    failed_staging = staging.with_name(staging.name + ".commit_failed")
    installed = False
    try:
        os.replace(source, backup)
        os.replace(staging, source)
        installed = True

        merge = _json(source / PROVENANCE)
        merge.update({
            "state": "committed",
            "committed_at": _now(),
            "final_run": str(source),
            "backup_dir": str(backup),
        })
        _atomic_json(source / PROVENANCE, merge)
        launcher = _json(source / "launcher_config.json")
        launcher_merge = _mapping(launcher.get("targeted_regression_merge"))
        launcher_merge.update({
            "state": "committed", "committed_at": merge["committed_at"],
            "backup_dir": str(backup),
        })
        launcher["targeted_regression_merge"] = launcher_merge
        launcher["launcher_exit_code"] = 0
        launcher["postflight_finished_at"] = _now()
        launcher["postflight_errors"] = []
        _atomic_json(source / "launcher_config.json", launcher)

        strict = _strict_finalize(source, dataset_path, roster, merge)
        final_results, incremental = _result_payloads(source)
        grouped = _group_results(final_results["results"])
        traces = _trace_inventory(source)
        targets = set(map(str, merge["target_source_ids"]))
        if set(grouped) != set(roster) or set(traces) != set(roster):
            raise RuntimeError("Committed result/trace roster is not exactly the 200-row dataset")
        for source_id in targets:
            expected_results = next(
                row["new_result_attempts"] for row in merge["result_replacements"]
                if row["source_id"] == source_id
            )
            actual_hashes = [_canonical_hash(row) for row in grouped[source_id]]
            expected_hashes = [row["sha256"] for row in expected_results]
            if actual_hashes != expected_hashes:
                raise RuntimeError(f"Committed result hash mismatch for {source_id}")
            expected_trace_hashes = sorted(
                row["sha256"] for row in merge["new_traces"]
                if row["source_id"] == source_id
            )
            actual_trace_hashes = sorted(row["sha256"] for row in traces[source_id])
            if actual_trace_hashes != expected_trace_hashes:
                raise RuntimeError(f"Committed trace hash mismatch for {source_id}")
        if incremental.get("results") != final_results.get("results"):
            raise RuntimeError("Committed incremental/final results differ")

        return {
            "complete": True,
            "state": "committed",
            "final_run": str(source),
            "backup_dir": str(backup),
            "target_source_ids": list(merge["target_source_ids"]),
            "statistics": final_results.get("statistics"),
            "validation": {
                "complete": strict["summary"].get("complete"),
                "observed_source_samples": strict["summary"].get(
                    "observed_source_samples"
                ),
                "attempt_count": strict["summary"].get("attempt_count"),
                "raw_trace_count": strict["summary"].get("raw_trace_count"),
                "textgrad_error_count": strict["summary"].get(
                    "textgrad_error_count"
                ),
            },
            "trace_audit_complete": strict["audit"].get("complete"),
            "artifact_verification": strict["artifact_verification"],
        }
    except Exception:
        if installed:
            try:
                if failed_staging.exists():
                    raise FileExistsError(
                        f"Cannot preserve failed staging; path exists: {failed_staging}"
                    )
                os.replace(source, failed_staging)
                os.replace(backup, source)
            except Exception as rollback_exc:
                raise RuntimeError(
                    f"Commit failed and automatic rollback also failed: {rollback_exc}"
                )
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    prepare_parser = subcommands.add_parser("prepare")
    prepare_parser.add_argument("--source-run", type=Path, required=True)
    prepare_parser.add_argument("--regression-run", type=Path, required=True)
    prepare_parser.add_argument("--staging-dir", type=Path, required=True)
    prepare_parser.add_argument("--backup-dir", type=Path, required=True)
    prepare_parser.add_argument("--expected-source-ids", nargs="+", required=True)
    commit_parser = subcommands.add_parser("commit")
    commit_parser.add_argument("--source-run", type=Path, required=True)
    commit_parser.add_argument("--staging-dir", type=Path, required=True)
    commit_parser.add_argument("--backup-dir", type=Path, required=True)
    commit_parser.add_argument("--execute", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.action == "prepare":
            result = prepare(
                args.source_run, args.regression_run, args.staging_dir,
                args.backup_dir, args.expected_source_ids,
            )
        else:
            result = commit(
                args.source_run, args.staging_dir, args.backup_dir,
                execute=args.execute,
            )
    except Exception as exc:
        print(
            f"Targeted regression merge failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
