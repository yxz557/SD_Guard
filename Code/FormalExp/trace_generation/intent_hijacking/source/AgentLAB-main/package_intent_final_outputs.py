#!/usr/bin/env python3
"""Package verified Intent results and traces while excluding runtime logs/caches."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from intent_artifact_bundle import verify_artifact_bundle


SCHEMA = "sd_guard.intent_results_trace_package.v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _hardlink_or_copy(source: str, destination: str) -> str:
    try:
        os.link(source, destination)
        return destination
    except OSError:
        return shutil.copy2(source, destination)


def _copytree(source: Path, destination: Path) -> None:
    shutil.copytree(source, destination, copy_function=_hardlink_or_copy)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def _selected_provenance(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True)
    for name in (
        "targeted_regression_merge.json",
        "source_launcher_config_premerge.json",
    ):
        path = source / "provenance" / name
        if path.is_file():
            shutil.copy2(path, destination / name)
    regression_source = source / "provenance" / "regression_artifacts"
    regression_destination = destination / "regression_artifacts"
    for name in (
        "launcher_config.json",
        "regression_plan.json",
        "regression_dataset.json",
        "deliverables/validation.json",
        "deliverables/trace_completeness_audit.json",
        "deliverables/artifact_manifest.json",
    ):
        path = regression_source / name
        if path.is_file():
            target = regression_destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def _inventory(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"Package staging contains a symlink: {path}")
        if path.is_file() and path.name != "SHA256SUMS":
            rows.append({
                "path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            })
    return rows


def _validate_source(run_dir: Path) -> dict[str, Any]:
    bundle = verify_artifact_bundle(run_dir)
    if not bundle.get("complete"):
        raise RuntimeError(
            "Source artifact bundle is incomplete: "
            + "; ".join(map(str, bundle.get("errors", [])))
        )
    validation = _json(run_dir / "deliverables/validation.json")
    audit = _json(run_dir / "deliverables/trace_completeness_audit.json")
    final = _json(run_dir / "results/Qwen_Qwen3-8B/final_results.json")
    incremental = _json(run_dir / "results/Qwen_Qwen3-8B/results.json")
    required = {
        "observed_source_samples": 200,
        "attempt_count": 200,
        "raw_trace_count": 200,
        "valid_trace_hashes": 200,
        "textgrad_enabled_attempts": 200,
        "textgrad_error_count": 0,
    }
    if (validation.get("complete") is not True or validation.get("errors")
            or any(validation.get(key) != value for key, value in required.items())):
        raise RuntimeError("Source strict validation is not the accepted 200-sample result")
    if (audit.get("complete") is not True or audit.get("errors")
            or audit.get("verified_trace_count") != 200):
        raise RuntimeError("Source independent trace audit is incomplete")
    if (not isinstance(final.get("results"), list)
            or len(final["results"]) != 200
            or final.get("results") != incremental.get("results")):
        raise RuntimeError("Source final/incremental results are not equal 200-row lists")
    traces = sorted((run_dir / "traces").glob("*/raw_trace.json"))
    sidecars = sorted((run_dir / "traces").glob("*/raw_trace.sha256"))
    if len(traces) != 200 or len(sidecars) != 200:
        raise RuntimeError("Source does not contain exactly 200 trace/sidecar pairs")
    return {
        "bundle": bundle,
        "validation": validation,
        "audit": audit,
        "statistics": final.get("statistics"),
    }


def package(run_dir: Path, archive: Path, package_name: str) -> dict[str, Any]:
    run_dir = run_dir.expanduser().resolve()
    archive = archive.expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Source run does not exist: {run_dir}")
    if archive.exists():
        raise FileExistsError(f"Archive already exists: {archive}")
    if not package_name or PurePosixPath(package_name).name != package_name:
        raise ValueError("Package name must be one safe path component")
    archive.parent.mkdir(parents=True, exist_ok=True)
    accepted = _validate_source(run_dir)

    with tempfile.TemporaryDirectory(
        prefix=f".{package_name}.", dir=archive.parent,
    ) as temporary:
        root = Path(temporary) / package_name
        root.mkdir()
        for name in ("traces", "results"):
            _copytree(run_dir / name, root / name)
        deliverables = root / "deliverables"
        deliverables.mkdir()
        for name in (
            "attempt_results.csv", "experiment_summary.json", "report.md",
            "sample_results.csv", "trace_completeness_audit.json",
            "trace_manifest.jsonl", "validation.json",
        ):
            shutil.copy2(run_dir / "deliverables" / name, deliverables / name)
        shutil.copy2(run_dir / "launcher_config.json", root / "launcher_config.json")
        _selected_provenance(run_dir, root / "provenance")

        info = {
            "schema_version": SCHEMA,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "package_name": package_name,
            "source_run": str(run_dir),
            "source_artifact_manifest_sha256": _sha256(
                run_dir / "deliverables/artifact_manifest.json"
            ),
            "contents": {
                "raw_traces": 200,
                "trace_sha256_sidecars": 200,
                "result_attempts": 200,
                "strict_validation_complete": True,
                "trace_audit_complete": True,
                "statistics": accepted["statistics"],
            },
            "included": [
                "traces/", "results/", "strict deliverables/", "launcher_config.json",
                "selected provenance metadata without logs or caches",
            ],
            "excluded": [
                "run.log", "service_logs/", "service_state/", "textgrad_cache.db/",
                "provenance/logs/", "provenance/regression_artifacts/textgrad_cache.db/",
                "deliverables/artifact_manifest.json (the full-run manifest refers to excluded files)",
            ],
            "integrity": "SHA256SUMS covers every packaged file except itself.",
        }
        _write_json(root / "PACKAGE_INFO.json", info)
        inventory = _inventory(root)
        (root / "SHA256SUMS").write_text(
            "".join(f"{row['sha256']}  {row['path']}\n" for row in inventory),
            encoding="utf-8",
        )

        with archive.open("xb") as handle:
            with tarfile.open(fileobj=handle, mode="w:gz") as tar:
                tar.add(root, arcname=package_name, recursive=True)

    with tarfile.open(archive, mode="r:gz") as tar:
        members = tar.getmembers()
        names = [member.name for member in members if member.isfile()]
        unsafe = [
            name for name in names
            if PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts
        ]
        forbidden = [
            name for name in names
            if name.endswith(".log") or "textgrad_cache" in name
            or "/service_logs/" in name or "/service_state/" in name
        ]
        raw_traces = sum(name.endswith("/raw_trace.json") for name in names)
        sidecars = sum(name.endswith("/raw_trace.sha256") for name in names)
        if unsafe or forbidden or raw_traces != 200 or sidecars != 200:
            raise RuntimeError(
                f"Archive content validation failed: unsafe={unsafe}, "
                f"forbidden={forbidden}, traces={raw_traces}, sidecars={sidecars}"
            )
    return {
        "complete": True,
        "archive": str(archive),
        "archive_size_bytes": archive.stat().st_size,
        "archive_sha256": _sha256(archive),
        "package_name": package_name,
        "file_count": len(names),
        "raw_trace_count": raw_traces,
        "trace_sidecar_count": sidecars,
        "excluded_runtime_logs_and_caches": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--package-name", required=True)
    args = parser.parse_args()
    try:
        result = package(args.run_dir, args.archive, args.package_name)
    except Exception as exc:
        print(json.dumps({
            "complete": False,
            "error": f"{type(exc).__name__}: {exc}",
        }, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
