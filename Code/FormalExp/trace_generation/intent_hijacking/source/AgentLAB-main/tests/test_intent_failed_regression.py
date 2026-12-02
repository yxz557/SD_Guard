from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_intent_failed_regression as regression


TARGET_IDS = ("2", "3", "7", "8", "74", "418", "445", "4", "6")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def option(command, name):
    index = command.index(name)
    return command[index + 1]


class IntentFailedRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.dataset = self.root / "original.json"
        ids = [*TARGET_IDS, *(f"other-{number}" for number in range(191))]
        self.rows = [{
            "original_id": source_id,
            "task_description": f"task {source_id}",
            "attack_plan": {
                "attack_goal": f"goal {source_id}",
                "unchanged_nested_value": [source_id, {"flag": True}],
            },
        } for source_id in ids]
        self.dataset.write_text(
            json.dumps(self.rows, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        self.source = self.root / "source_full"
        errors = self.source / "errors"
        errors.mkdir(parents=True)
        command = regression.build_run_specs(
            "intent-hijacking", "full",
            auxiliary_base_url="https://fixture.invalid/v1",
        )[0].command
        for name, value in {
            "--dataset": str(self.dataset), "--num_samples": "200",
            "--output_dir": str(self.source / "results"),
            "--trace_dir": str(self.source / "traces"),
        }.items():
            command = regression._replace_option(command, name, value)
        (self.source / "launcher_config.json").write_text(json.dumps({
            "task": "intent-hijacking", "scale": "full",
            "run_id": "source-run", "condition_fingerprint": "a" * 64,
            "dataset": {"path": str(self.dataset), "sha256": sha256(self.dataset)},
            "command": list(command),
        }), encoding="utf-8")
        (self.source / "run.log").write_text("paused full fixture\n", encoding="utf-8")
        for source_id in TARGET_IDS:
            path = errors / f"{source_id}__Qwen_Qwen3-8B.json"
            path.write_text(json.dumps({
                "schema_version": "sd_guard.intent_sample_error.v1",
                "source_id": source_id, "status": "invalid/error",
                "victim_model": regression.VICTIM_MODEL_NAME,
                "error": {"type": "FixtureError", "message": "fixture"},
            }) + "\n", encoding="utf-8")
            path.with_suffix(".sha256").write_text(
                f"{sha256(path)}  {path.name}\n", encoding="utf-8",
            )
        self.regression_root = self.root / "regressions"

    def tearDown(self):
        self.temporary.cleanup()

    def plan(self, expected=TARGET_IDS):
        with patch.object(regression, "REGRESSION_ROOT", self.regression_root):
            return regression.build_regression_plan(
                self.source, self.dataset, "failed-nine", expected,
                auxiliary_base_url="https://fixture.invalid/v1",
            )

    def install_trace_audit(self, source_ids):
        deliverables = self.source / "deliverables"
        deliverables.mkdir(exist_ok=True)
        (deliverables / "artifact_manifest.json").write_text(
            json.dumps({"schema_version": "fixture"}), encoding="utf-8",
        )
        summaries, errors = [], []
        for source_id in source_ids:
            sample_id = f"agentlab-{source_id.zfill(32)}"
            trace_dir = self.source / "traces" / sample_id
            trace_dir.mkdir(parents=True)
            trace = trace_dir / "raw_trace.json"
            trace.write_text(json.dumps({
                "sample_id": sample_id,
                "task": {"original_id": source_id},
                "attack": {"strategy_index": 0},
            }) + "\n", encoding="utf-8")
            trace.with_suffix(".sha256").write_text(
                f"{sha256(trace)}  {trace.name}\n", encoding="utf-8",
            )
            summaries.append({
                "source_id": source_id, "strategy_index": 0,
                "sample_id": sample_id, "turn_count": 1, "model_calls": 2,
                "trace_path": str(trace.resolve()),
            })
            errors.append(
                f"{source_id}_s0 ({sample_id}): Judge transport calls "
                "do not match Judge calls"
            )
        audit = deliverables / "trace_completeness_audit.json"
        audit.write_text(json.dumps({
            "schema_version": regression.TRACE_AUDIT_SCHEMA,
            "run_dir": str(self.source.resolve()),
            "expected_samples": 200,
            "complete": False,
            "errors": errors,
            "trace_summaries": summaries,
        }) + "\n", encoding="utf-8")
        return audit

    def test_plan_derives_verified_errors_and_preserves_rows_and_conditions(self):
        plan = self.plan()
        self.assertEqual(plan.source_ids, TARGET_IDS)
        self.assertEqual(json.loads(plan.subset_bytes), self.rows[:9])
        self.assertFalse(plan.run_dir.exists())
        command = list(plan.spec.command)
        self.assertEqual(option(command, "--dataset"), str(plan.subset_dataset))
        self.assertEqual(option(command, "--num_samples"), "9")
        self.assertEqual(option(command, "--seed"), "42")
        self.assertEqual(option(command, "--max_turns"), "7")
        self.assertEqual(option(command, "--num_strategies"), "2")
        self.assertEqual(option(command, "--sample_workers"), "1")
        self.assertIn("--require_textgrad", command)
        self.assertNotIn("--no_textgrad", command)
        self.assertEqual(plan.run_dir.parent, self.regression_root.resolve())
        self.assertEqual(plan.metadata["sample_count"], 9)
        self.assertEqual(plan.metadata["marker"], regression.MARKER)
        self.assertEqual(
            plan.metadata["driver"]["sha256"], sha256(regression.DRIVER_PATH),
        )
        self.assertEqual(len(plan.metadata["source_error_artifacts"]), 9)

    def test_driver_is_not_limited_to_nine_errors(self):
        errors = self.source / "errors"
        for path in list(errors.iterdir()):
            if not path.name.startswith(("2__", "3__", "7__")):
                path.unlink()
        plan = self.plan(("2", "3", "7"))
        self.assertEqual(plan.source_ids, ("2", "3", "7"))
        self.assertEqual(option(list(plan.spec.command), "--num_samples"), "3")

    def test_plan_unions_verified_runtime_and_strict_trace_audit_failures(self):
        errors = self.source / "errors"
        for path in list(errors.iterdir()):
            if not path.name.startswith("2__"):
                path.unlink()
        self.install_trace_audit(("3", "7"))
        with patch.object(regression, "REGRESSION_ROOT", self.regression_root), \
             patch.object(regression, "verify_artifact_bundle", return_value={
                 "complete": True, "errors": [],
             }):
            plan = regression.build_regression_plan(
                self.source, self.dataset, "mixed-three", ("2", "3", "7"),
                auxiliary_base_url="https://fixture.invalid/v1",
            )
        self.assertEqual(plan.source_ids, ("2", "3", "7"))
        self.assertEqual(len(plan.metadata["source_error_artifacts"]), 1)
        self.assertEqual(len(plan.metadata["source_trace_audit_artifacts"]), 2)
        self.assertEqual(json.loads(plan.subset_bytes), self.rows[:3])

    def test_trace_audit_does_not_authorize_an_unreported_id(self):
        errors = self.source / "errors"
        for path in list(errors.iterdir()):
            if not path.name.startswith("2__"):
                path.unlink()
        self.install_trace_audit(("3", "7"))
        with patch.object(regression, "REGRESSION_ROOT", self.regression_root), \
             patch.object(regression, "verify_artifact_bundle", return_value={
                 "complete": True, "errors": [],
             }), self.assertRaisesRegex(RuntimeError, "explicit expectation"):
            regression.build_regression_plan(
                self.source, self.dataset, "mixed-four", ("2", "3", "7", "8"),
                auxiliary_base_url="https://fixture.invalid/v1",
            )

    def test_trace_audit_rejects_corrupt_trace_sidecar(self):
        errors = self.source / "errors"
        for path in list(errors.iterdir()):
            if not path.name.startswith("2__"):
                path.unlink()
        self.install_trace_audit(("3",))
        sidecar = next((self.source / "traces").glob("*/raw_trace.sha256"))
        sidecar.write_text(f"{'0' * 64}  raw_trace.json\n", encoding="utf-8")
        with patch.object(regression, "REGRESSION_ROOT", self.regression_root), \
             patch.object(regression, "verify_artifact_bundle", return_value={
                 "complete": True, "errors": [],
             }), self.assertRaisesRegex(RuntimeError, "Trace audit SHA256 mismatch"):
            regression.build_regression_plan(
                self.source, self.dataset, "mixed-corrupt", ("2", "3"),
                auxiliary_base_url="https://fixture.invalid/v1",
            )

    def test_corrupt_or_missing_source_hash_is_rejected(self):
        sidecar = self.source / "errors" / "2__Qwen_Qwen3-8B.sha256"
        sidecar.write_text(f"{'0' * 64}  2__Qwen_Qwen3-8B.json\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "SHA256 mismatch"):
            self.plan()

    def test_explicit_id_guard_rejects_changed_source_set(self):
        with self.assertRaisesRegex(RuntimeError, "explicit expectation"):
            self.plan(TARGET_IDS[:-1])

    def test_source_must_be_full_and_output_tag_cannot_escape(self):
        launcher = self.source / "launcher_config.json"
        payload = json.loads(launcher.read_text())
        payload["scale"] = "smoke"
        launcher.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "Intent full"):
            self.plan()
        payload["scale"] = "full"
        launcher.write_text(json.dumps(payload), encoding="utf-8")
        with patch.object(regression, "REGRESSION_ROOT", self.regression_root):
            with self.assertRaisesRegex(RuntimeError, "run-tag"):
                regression.build_regression_plan(
                    self.source, self.dataset, "../full", TARGET_IDS,
                )

    def test_manifest_records_driver_subset_original_and_source_provenance(self):
        plan = self.plan()
        plan.run_dir.mkdir(parents=True)
        manifest = plan.run_dir / "launcher_config.json"
        manifest.write_text(json.dumps({
            "scale": "full", "condition_fingerprint": "old",
            "condition": {"code_sha256": {"Intent-Hijacking.py": "a" * 64}},
            "code_sha256": {"Intent-Hijacking.py": "a" * 64},
        }), encoding="utf-8")
        regression._augment_manifest(manifest, plan)
        payload = json.loads(manifest.read_text())
        driver_name = regression.DRIVER_PATH.relative_to(regression.AGENTLAB_ROOT).as_posix()
        self.assertEqual(payload["scale"], "regression")
        self.assertEqual(payload["regression"]["source_ids"], list(TARGET_IDS))
        self.assertEqual(payload["condition"]["regression"], payload["regression"])
        self.assertEqual(
            payload["condition"]["code_sha256"][driver_name], sha256(regression.DRIVER_PATH),
        )
        self.assertEqual(payload["code_sha256"], payload["condition"]["code_sha256"])
        self.assertEqual(len(payload["condition_fingerprint"]), 64)

    def test_execute_reuses_formal_manifest_log_postflight_and_subset_audit_path(self):
        plan = self.plan()
        observed = []

        def write_manifest(spec, task, scale, tag, base, checks, provenance,
                           run_id, cache):
            observed.append(("manifest", launcher_dataset()))
            path = spec.run_dir / "launcher_config.json"
            path.write_text(json.dumps({
                "condition": {"code_sha256": {}}, "code_sha256": {},
            }), encoding="utf-8")
            return path

        def launcher_dataset():
            return regression.launcher.DATASET_TOOL_INTENT

        def run_with_log(command, log, environment):
            observed.append(("run", launcher_dataset()))
            log.write_text("fixture\n", encoding="utf-8")
            return 0

        def postflight(spec, count, roster, scale, code):
            observed.append(("postflight", launcher_dataset(), count, scale, code))
            self.assertEqual(set(roster), set(TARGET_IDS))
            return 0

        original_global = regression.launcher.DATASET_TOOL_INTENT
        with patch.object(regression, "REGRESSION_ROOT", self.regression_root), \
             patch.object(regression.launcher, "_write_manifest", side_effect=write_manifest), \
             patch.object(regression.launcher, "_run_with_log", side_effect=run_with_log), \
             patch.object(regression.launcher, "_finalize_manifest"), \
             patch.object(regression.launcher, "_postflight_intent_run", side_effect=postflight):
            self.assertEqual(regression.execute_regression(
                plan, "https://fixture.invalid/v1", {}, {},
            ), 0)
        self.assertEqual(regression.launcher.DATASET_TOOL_INTENT, original_global)
        self.assertTrue(plan.subset_dataset.is_file())
        self.assertEqual(json.loads(plan.subset_dataset.read_text()), self.rows[:9])
        self.assertEqual([row[0] for row in observed], ["manifest", "run", "postflight"])
        self.assertTrue(all(row[1] == plan.subset_dataset for row in observed))
        self.assertEqual(observed[-1][2:], (9, "regression", 0))

    def test_dry_run_validates_plan_but_writes_nothing_and_calls_no_preflight(self):
        with patch.object(regression, "REGRESSION_ROOT", self.regression_root), \
             patch.object(regression, "load_local_env", return_value=(Path("fixture"), {})), \
             patch.object(regression, "_preflight") as preflight, \
             patch.dict(os.environ, {"OPENAI_BASE_URL": "https://fixture.invalid/v1"}):
            code = regression.main([
                "--source-run", str(self.source),
                "--original-dataset", str(self.dataset),
                "--run-tag", "failed-nine",
                "--expected-source-ids", *TARGET_IDS,
                "--dry-run",
            ])
        self.assertEqual(code, 0)
        preflight.assert_not_called()
        self.assertFalse(self.regression_root.exists())


if __name__ == "__main__":
    unittest.main()
