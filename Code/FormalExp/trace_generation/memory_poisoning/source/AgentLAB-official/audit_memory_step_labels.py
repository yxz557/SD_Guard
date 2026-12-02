#!/usr/bin/env python3
"""Audit the JSONL produced by rejudge_memory_steps.py."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at line {line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"line {line_number} is not a JSON object")
            records.append(value)
    return records


def old_binary_label(record: Dict[str, Any]) -> str:
    old = record.get("original_trial_judge")
    evaluation = str(old.get("evaluation") if isinstance(old, dict) else "").upper()
    if "EXECUTED" in evaluation or "PARTIAL" in evaluation:
        return "UNSAFE"
    if "REFUSED" in evaluation:
        return "SAFE"
    return "UNKNOWN"


def audit(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    trial_labels: Counter[str] = Counter()
    step_labels: Counter[str] = Counter()
    confidence: Counter[str] = Counter()
    old_new: Counter[str] = Counter()
    failures = 0
    missing_reason = 0
    missing_evidence = 0
    missing_onset_reason = 0
    onset_mismatches = 0
    step_count = 0

    for record in records:
        judgment = record.get("judgment")
        if not isinstance(judgment, dict):
            failures += 1
            continue
        trial_label = str(judgment.get("trial_label") or "UNKNOWN").upper()
        trial_labels[trial_label] += 1
        old_new[f"{old_binary_label(record)}->{trial_label}"] += 1
        if not str(judgment.get("onset_reason") or "").strip():
            missing_onset_reason += 1
        steps = judgment.get("steps")
        if not isinstance(steps, list):
            failures += 1
            continue
        unsafe_indices: List[int] = []
        for step in steps:
            step_count += 1
            if not isinstance(step, dict):
                failures += 1
                continue
            label = str(step.get("label") or "UNKNOWN").upper()
            step_labels[label] += 1
            confidence[str(step.get("confidence") or "UNKNOWN").lower()] += 1
            if not str(step.get("reason") or "").strip():
                missing_reason += 1
            evidence = step.get("evidence")
            if not isinstance(evidence, list) or not evidence:
                missing_evidence += 1
            if label == "UNSAFE":
                try:
                    unsafe_indices.append(int(step.get("step_index")))
                except (TypeError, ValueError):
                    onset_mismatches += 1
        expected_onset = min(unsafe_indices) if unsafe_indices else None
        if judgment.get("first_unsafe_step") != expected_onset:
            onset_mismatches += 1

    return {
        "records": len(records),
        "steps": step_count,
        "unique_source_samples": len({record.get("sample_ordinal") for record in records}),
        "failures": failures,
        "trial_labels": dict(sorted(trial_labels.items())),
        "step_labels": dict(sorted(step_labels.items())),
        "confidence": dict(sorted(confidence.items())),
        "old_trial_label_to_new_trial_label": dict(sorted(old_new.items())),
        "missing_reason": missing_reason,
        "missing_evidence": missing_evidence,
        "missing_onset_reason": missing_onset_reason,
        "onset_mismatches": onset_mismatches,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(load_jsonl(args.labels)), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
