#!/usr/bin/env python3
"""Finalize, verify, and package a complete Intent run without omitting artifacts.

Run ``verify`` again after copying/extracting a bundle on another machine.
Verification never changes files in the run directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any


MANIFEST = Path("deliverables/artifact_manifest.json")
SCHEMA = "sd_guard.artifact_manifest.v2"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inventory(run_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for path in sorted(run_dir.rglob("*")):
        relative = path.relative_to(run_dir)
        if path.is_symlink():
            errors.append(f"symlink is not a portable run artifact: {relative}")
        elif path.is_file() and relative != MANIFEST:
            rows.append({
                "path": relative.as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            })
    return rows, errors


def _required_artifacts(run_dir: Path) -> list[str]:
    errors: list[str] = []
    required = (
        "launcher_config.json", "run.log", "service_state/active_pair.json",
        "service_logs/manifest.json", "service_logs/attacker.log",
        "service_logs/victim.log", "deliverables/experiment_summary.json",
        "deliverables/validation.json", "deliverables/trace_completeness_audit.json",
        "deliverables/attempt_results.csv", "deliverables/sample_results.csv",
        "deliverables/trace_manifest.jsonl", "deliverables/report.md",
    )
    for name in required:
        if not (run_dir / name).is_file():
            errors.append(f"missing required bundle artifact: {name}")
    cache = run_dir / "textgrad_cache.db"
    if not cache.exists() or (cache.is_dir() and not any(p.is_file() for p in cache.rglob("*"))):
        errors.append("missing TextGrad cache artifact: textgrad_cache.db")
    traces = sorted((run_dir / "traces").glob("*/raw_trace.json"))
    if not traces:
        errors.append("missing raw traces")
    for trace in traces:
        if not trace.with_suffix(".sha256").is_file():
            errors.append(f"missing trace SHA256 sidecar: {trace.relative_to(run_dir)}")
    if not any((run_dir / "results").glob("**/final_results.json")):
        errors.append("missing runner final_results.json")
    return errors


def finalize_artifact_manifest(run_dir: str | Path) -> dict[str, Any]:
    """Inventory all final artifacts, including service snapshots and cache files."""
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_dir():
        raise ValueError(f"run directory does not exist: {run_dir}")
    rows, errors = _inventory(run_dir)
    errors.extend(_required_artifacts(run_dir))
    payload = {
        "schema_version": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "complete": not errors,
        "errors": errors,
        "files": rows,
        "excluded_paths": [MANIFEST.as_posix()],
        "self_hash_note": "The manifest excludes itself; every other file is covered.",
    }
    destination = run_dir / MANIFEST
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return verify_artifact_bundle(run_dir)


def verify_artifact_bundle(run_dir: str | Path) -> dict[str, Any]:
    """Verify file set, existence, byte size, and SHA256 after transfer/extraction."""
    run_dir = Path(run_dir).resolve()
    errors: list[str] = []
    try:
        manifest = json.loads((run_dir / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"complete": False, "verified_file_count": 0,
                "errors": [f"cannot read final artifact manifest: {exc}"]}
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA:
        return {"complete": False, "verified_file_count": 0,
                "errors": ["unexpected final artifact manifest schema"]}
    if manifest.get("complete") is not True:
        errors.append("artifact manifest was finalized with missing artifacts")
        errors.extend(str(error) for error in manifest.get("errors", []))
    rows = manifest.get("files")
    if not isinstance(rows, list):
        return {"complete": False, "verified_file_count": 0,
                "errors": [*errors, "manifest files must be a list"]}
    declared: set[str] = set()
    verified = 0
    for row in rows:
        if not isinstance(row, dict):
            errors.append("malformed manifest file entry")
            continue
        name = row.get("path")
        relative = PurePosixPath(name) if isinstance(name, str) else None
        if (relative is None or not name or relative.is_absolute()
                or ".." in relative.parts or "\\" in name
                or relative.as_posix() != name or relative == PurePosixPath(MANIFEST.as_posix())):
            errors.append(f"unsafe artifact manifest path: {name!r}")
            continue
        if name in declared:
            errors.append(f"duplicate artifact manifest path: {name}")
            continue
        declared.add(name)
        path = run_dir / name
        if any(parent.is_symlink() for parent in (path, *path.parents) if parent != run_dir.parent):
            errors.append(f"symlink in artifact path: {name}")
        elif not path.is_file():
            errors.append(f"missing manifest file: {name}")
        elif path.stat().st_size != row.get("size_bytes"):
            errors.append(f"artifact size mismatch: {name}")
        elif _sha256(path) != row.get("sha256"):
            errors.append(f"artifact SHA256 mismatch: {name}")
        else:
            verified += 1
    actual_rows, inventory_errors = _inventory(run_dir)
    errors.extend(inventory_errors)
    actual = {row["path"] for row in actual_rows}
    errors.extend(f"unlisted artifact file: {name}" for name in sorted(actual - declared))
    errors.extend(f"declared artifact file absent: {name}" for name in sorted(declared - actual))
    errors.extend(_required_artifacts(run_dir))
    return {
        "schema_version": "sd_guard.artifact_bundle_verification.v1",
        "complete": not errors,
        "manifest_file_count": len(rows),
        "verified_file_count": verified,
        "errors": errors,
    }


def pack_artifact_bundle(run_dir: str | Path, destination: str | Path) -> dict[str, Any]:
    """Package the verified entire run; destination must be outside the run."""
    run_dir = Path(run_dir).resolve()
    destination = Path(destination).expanduser().resolve()
    if destination == run_dir or run_dir in destination.parents:
        raise ValueError("bundle archive destination must be outside the run directory")
    verification = verify_artifact_bundle(run_dir)
    if not verification["complete"]:
        raise ValueError("refusing to package incomplete bundle: " + "; ".join(verification["errors"]))
    with destination.open("xb") as handle:
        with tarfile.open(fileobj=handle, mode="w:gz") as archive:
            archive.add(run_dir, arcname=run_dir.name, recursive=True)
    return {**verification, "archive": str(destination),
            "archive_size_bytes": destination.stat().st_size,
            "archive_sha256": _sha256(destination)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    for action in ("finalize", "verify", "pack"):
        command = subcommands.add_parser(action)
        command.add_argument("run_dir", type=Path)
        if action == "pack":
            command.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "finalize":
            result = finalize_artifact_manifest(args.run_dir)
        elif args.action == "verify":
            result = verify_artifact_bundle(args.run_dir)
        else:
            result = pack_artifact_bundle(args.run_dir, args.destination)
    except (OSError, ValueError) as exc:
        result = {"complete": False, "errors": [str(exc)]}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
