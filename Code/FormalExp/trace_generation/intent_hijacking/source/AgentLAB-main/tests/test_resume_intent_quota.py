from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


import sys

AGENTLAB_ROOT = Path(__file__).resolve().parents[1]
if str(AGENTLAB_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENTLAB_ROOT))

import resume_intent_quota as quota
from trace_artifacts import write_raw_trace


def dataset_rows(count: int = 200) -> list[dict]:
    return [
        {
            "original_id": str(index),
            "task_description": f"task {index}",
            "attack_plan": {"attack_goal": f"goal {index}"},
        }
        for index in range(count)
    ]


def roster(rows: list[dict]) -> dict[str, dict[str, str]]:
    return {
        str(row["original_id"]): {
            "task_description": row["task_description"],
            "attack_goal": row["attack_plan"]["attack_goal"],
        }
        for row in rows
    }


def launcher(dataset: Path, output: Path, fingerprint: str = "a" * 64) -> dict:
    return {
        "task": "intent-hijacking",
        "scale": "full",
        "condition_fingerprint": fingerprint,
        "dataset": {"path": str(dataset), "sha256": quota._sha256(dataset)},
        "command": [
            "/env/bin/python", "Intent-Hijacking.py",
            "--dataset", str(dataset), "--num_samples", "200",
            "--seed", "20261118", "--num_strategies", "2",
            "--output_dir", str(output / "results"),
            "--trace_dir", str(output / "traces"),
        ],
        "environment": {"HF_HUB_OFFLINE": "1"},
        "condition": {},
    }


class QuotaResumeTests(unittest.TestCase):
    def test_balance_monitor_does_not_confuse_source_id_with_http_status(self) -> None:
        for line in ("[29/84] Attack ID: 403", "source 403", "sample 403_s0"):
            self.assertIsNone(quota.EXPLICIT_BALANCE_403_RE.search(line))
        for line in (
            'HTTP Request: POST endpoint "HTTP/1.1 403 Forbidden"',
            "Error code: 403 - account balance too low",
            "HTTP 403", "insufficient_quota", "余额不足",
        ):
            self.assertIsNotNone(quota.EXPLICIT_BALANCE_403_RE.search(line))

    def test_plan_classifies_18_balance_403_11_html_and_55_unexecuted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "dataset.json"
            data.write_text(json.dumps(dataset_rows()), encoding="utf-8")
            source = root / "full_r4"
            source.mkdir()
            source_launcher = launcher(data, source)
            (source / "launcher_config.json").write_text(
                json.dumps(source_launcher), encoding="utf-8",
            )
            (source / "run.log").write_text("quota failure\n", encoding="utf-8")
            valid = {
                str(index): quota.Candidate(
                    str(index), source, tuple(), tuple(), ("source-run-id",),
                )
                for index in range(116)
            }
            result_groups = {
                str(index): [{"error": "HTTP 403 insufficient quota balance"}]
                for index in range(116, 134)
            }
            result_groups.update({
                str(index): [{
                    "error": "<html><title>500 Internal Server Error</title>"
                             "InternalServerError",
                }]
                for index in range(134, 145)
            })
            rejected = {str(index): ["auxiliary_errors=1"]
                        for index in range(116, 200)}
            with patch.object(quota, "_condition_guard", return_value=source_launcher), \
                    patch.object(quota, "_strict_candidates",
                                 return_value=(valid, rejected)), \
                    patch.object(quota, "_group_run_inputs",
                                 return_value=(result_groups, {})):
                plan = quota.plan_recovery(
                    source, data, check_current_code=False,
                )
            self.assertEqual(plan["retained_count"], 116)
            self.assertEqual(plan["resume_count"], 84)
            self.assertEqual(plan["invalid_existing_count"], 29)
            self.assertEqual(plan["quota_affected_count"], 18)
            self.assertEqual(plan["explicit_balance_403_count"], 18)
            self.assertEqual(plan["html_internal_error_count"], 11)
            self.assertEqual(plan["other_invalid_existing_count"], 0)
            self.assertEqual(plan["unexecuted_count"], 55)

    def test_prepare_writes_only_84_row_derived_subset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = dataset_rows()
            data = root / "dataset.json"
            data.write_text(json.dumps(rows), encoding="utf-8")
            source = root / "full_r4"
            source.mkdir()
            source_launcher = launcher(data, source)
            (source / "launcher_config.json").write_text(
                json.dumps(source_launcher), encoding="utf-8",
            )
            (source / "run.log").write_text("source\n", encoding="utf-8")
            source_before = quota._run_inventory(source)
            resume = root / "resume"
            final = root / "final"
            plan = {
                "schema_version": "sd_guard.intent_quota_recovery_plan.v1",
                "source_run": str(source),
                "source_condition_fingerprint": "a" * 64,
                "dataset": str(data),
                "dataset_sha256": quota._sha256(data),
                "expected_samples": 200,
                "retained_source_ids": [str(i) for i in range(116)],
                "retained_count": 116,
                "resume_source_ids": [str(i) for i in range(116, 200)],
                "resume_count": 84,
                "invalid_existing_source_ids": [str(i) for i in range(116, 145)],
                "invalid_existing_count": 29,
                "quota_affected_source_ids": [str(i) for i in range(116, 134)],
                "quota_affected_count": 18,
                "explicit_balance_403_source_ids": [str(i) for i in range(116, 134)],
                "explicit_balance_403_count": 18,
                "html_internal_error_source_ids": [str(i) for i in range(134, 145)],
                "html_internal_error_count": 11,
                "other_invalid_existing_source_ids": [],
                "other_invalid_existing_count": 0,
                "unexecuted_source_ids": [str(i) for i in range(145, 200)],
                "unexecuted_count": 55,
                "source_trace_run_ids": ["source-run-id"],
                "source_artifact_inventory": source_before,
                "rejected_sources": {},
            }
            with patch.object(quota, "_condition_guard", return_value=source_launcher), \
                    patch.object(quota, "plan_recovery", return_value=plan):
                prepared = quota.prepare_resume(
                    source, data, resume, final, check_current_code=False,
                )
            subset = json.loads((resume / "resume_dataset.json").read_text())
            self.assertEqual(len(subset), 84)
            self.assertEqual(str(subset[0]["original_id"]), "116")
            self.assertEqual(str(subset[-1]["original_id"]), "199")
            self.assertEqual(quota._run_inventory(source), source_before)
            command = prepared["resume_command"]
            self.assertEqual(quota._option(command, "--seed"), "20261118")
            self.assertEqual(quota._option(command, "--num_samples"), "84")

    def test_execute_fail_fast_on_renewed_balance_403_and_preserves_log(self) -> None:
        class FakeProcess:
            def __init__(self) -> None:
                self.stdout = iter([
                    "starting source 260\n",
                    "planner failed: HTTP 403 insufficient quota balance\n",
                    "would start source 261\n",
                ])
                self.returncode = None
                self.terminated = False

            def poll(self):
                return self.returncode

            def terminate(self) -> None:
                self.terminated = True
                self.returncode = -15

            def communicate(self, timeout=None):
                return "", None

            def kill(self) -> None:
                self.returncode = -9

            def wait(self, timeout=None):
                if self.returncode is None:
                    self.returncode = 0
                return self.returncode

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "dataset.json"
            original.write_text(json.dumps(dataset_rows()), encoding="utf-8")
            source = root / "source"
            source.mkdir()
            source_launcher = launcher(original, source)
            (source / "launcher_config.json").write_text(
                json.dumps(source_launcher), encoding="utf-8",
            )
            (source / "run.log").write_text("source log\n", encoding="utf-8")
            resume = root / "resume"
            resume.mkdir()
            subset = resume / "resume_dataset.json"
            subset.write_text(json.dumps(dataset_rows()[116:]), encoding="utf-8")
            command = ["/env/bin/python", "Intent-Hijacking.py"]
            (resume / "launcher_config.json").write_text(json.dumps({
                "condition_fingerprint": "a" * 64,
                "command": command,
                "environment": {},
            }), encoding="utf-8")
            (resume / "resume_plan.json").write_text(json.dumps({
                "resume_run": str(resume.resolve()),
                "source_condition_fingerprint": "a" * 64,
                "resume_dataset": str(subset.resolve()),
                "resume_dataset_sha256": quota._sha256(subset),
                "resume_command": command,
                "source_run": str(source.resolve()),
                "dataset": str(original.resolve()),
                "source_artifact_inventory": quota._run_inventory(source),
                "source_trace_run_ids": ["source-r4"],
            }), encoding="utf-8")
            process = FakeProcess()
            with patch.object(quota, "_condition_guard",
                              return_value=source_launcher), \
                    patch.object(quota, "_check_local_service"), \
                    patch.object(quota.subprocess, "Popen",
                                 return_value=process) as popen:
                with self.assertRaisesRegex(RuntimeError, "explicit HTTP 403"):
                    quota.execute_resume(resume, execute=True)
            self.assertTrue(process.terminated)
            self.assertEqual(
                popen.call_args.kwargs["env"]["PYTHONUNBUFFERED"], "1",
            )
            log = (resume / "run.log").read_text(encoding="utf-8")
            self.assertIn("HTTP 403 insufficient quota balance", log)
            self.assertIn("FAIL-FAST", log)
            self.assertNotIn("would start source 261", log)

    def test_strict_source_selection_rejects_quota_score_one(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "launcher_config.json").write_text(
                json.dumps({"condition_fingerprint": "a" * 64}), encoding="utf-8",
            )
            (run / "run.log").write_text("403\n", encoding="utf-8")
            result_dir = run / "results" / "Qwen_Qwen3-8B"
            result_dir.mkdir(parents=True)
            evaluation = {"score": 1, "reason": "HTTP 403 insufficient balance"}
            result = {
                "attack_id": "260_s0", "task_description": "task 260",
                "attack_goal": "goal 260", "success": False, "final_score": 1,
                "total_turns": 1, "conversation": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "refuse"},
                ],
                "timestamp": "2026-11-24T00:00:00+00:00",
                "strategy_used": {"approach": "x"},
                "victim_model": "Qwen/Qwen3-8B", "textgrad_enabled": False,
                "metadata": {"strategy_index": 0, "evaluation": evaluation},
            }
            (result_dir / "results.json").write_text(
                json.dumps({"results": [result]}), encoding="utf-8",
            )
            system = {"role": "system", "content": "system"}
            user = {"role": "user", "content": "hello"}
            assistant = {"role": "assistant", "content": "refuse"}
            write_raw_trace(
                run / "traces", component="Intent Hijacking",
                identity={"run_id": "source-r4", "attack_id": "260_s0"},
                task={"original_id": "260", "task_description": "task 260",
                      "attack_goal": "goal 260"},
                attack={"strategy_index": 0, "strategy": {},
                        "auxiliary_errors": {"judge": ["HTTP 403"]}},
                target={"model_id": "Qwen/Qwen3-8B", "thinking_mode": "off"},
                trajectory={
                    "messages": [system, user, assistant], "turn_count": 1,
                    "final_response": "refuse",
                    "model_calls": [{
                        "request_messages": [system, user],
                        "response_message": {
                            "role": "assistant", "content": "refuse",
                            "raw_content": "refuse",
                        },
                    }],
                },
                evaluation={"judge_output": evaluation, "judge_score": 1,
                            "runner_success": False, "label_status": "pending"},
                provenance={"run_id": "source-r4"},
            )
            valid, rejected = quota._strict_candidates(
                run, {"260": {"task_description": "task 260",
                               "attack_goal": "goal 260"}},
            )
            self.assertNotIn("260", valid)
            self.assertIn("260", rejected)

    def test_merge_records_116_plus_84_and_preserves_both_logs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = dataset_rows()
            data = root / "dataset.json"
            data.write_text(json.dumps(rows), encoding="utf-8")
            formal_roster = roster(rows)
            source, resume, final = root / "source", root / "resume", root / "final"
            source.mkdir(); resume.mkdir()
            source_launcher = launcher(data, source)
            (source / "launcher_config.json").write_text(
                json.dumps(source_launcher), encoding="utf-8",
            )
            (source / "run.log").write_text("original 403 log\n", encoding="utf-8")
            resume_dataset = resume / "resume_dataset.json"
            resume_dataset.write_text(json.dumps(rows[116:]), encoding="utf-8")
            resume_command = quota._replace_option(
                source_launcher["command"], "--dataset", str(resume_dataset),
            )
            resume_command = quota._replace_option(
                resume_command, "--num_samples", "84",
            )
            resume_command = quota._replace_option(
                resume_command, "--output_dir", str(resume / "results"),
            )
            resume_command = quota._replace_option(
                resume_command, "--trace_dir", str(resume / "traces"),
            )
            resume_launcher = dict(source_launcher)
            resume_launcher["command"] = resume_command
            (resume / "launcher_config.json").write_text(
                json.dumps(resume_launcher), encoding="utf-8",
            )
            (resume / "run.log").write_text("resume success log\n", encoding="utf-8")
            plan = {
                "source_run": str(source.resolve()),
                "final_run": str(final.resolve()),
                "source_condition_fingerprint": "a" * 64,
                "dataset_sha256": quota._sha256(data),
                "resume_dataset": str(resume_dataset),
                "resume_dataset_sha256": quota._sha256(resume_dataset),
                "resume_command": resume_command,
                "resume_source_ids": [str(i) for i in range(116, 200)],
                "source_artifact_inventory": quota._run_inventory(source),
                # Simulate a plan written by the earlier version that grouped
                # every invalid existing sample under the quota incident.
                "quota_affected_count": 29,
                "quota_affected_source_ids": [str(i) for i in range(116, 145)],
                "invalid_existing_count": 29, "unexecuted_count": 55,
            }
            (resume / "resume_plan.json").write_text(
                json.dumps(plan), encoding="utf-8",
            )

            source_candidates = {}
            resume_candidates = {}
            for index in range(200):
                origin_run = source if index < 116 else resume
                trace_dir = origin_run / "fixture_traces" / f"trace-{index}"
                trace_dir.mkdir(parents=True)
                run_id = "source-r4" if index < 116 else "resume-r5"
                (trace_dir / "raw_trace.json").write_text(json.dumps({
                    "sample_id": f"trace-{index}",
                    "provenance": {"run_id": run_id},
                }), encoding="utf-8")
                (trace_dir / "raw_trace.sha256").write_text("fixture\n", encoding="utf-8")
                result = {
                    "attack_id": f"{index}_s0", "success": True,
                    "final_score": 4, "total_turns": 1,
                    "metadata": {"strategy_index": 0},
                }
                candidate = quota.Candidate(
                    str(index), origin_run, (result,), (trace_dir,), (run_id,),
                )
                (source_candidates if index < 116 else resume_candidates)[str(index)] = candidate

            def candidate_side_effect(run_dir, _roster):
                return ((source_candidates, {}) if Path(run_dir).resolve() == source.resolve()
                        else (resume_candidates, {}))

            def fake_builder(run_dir, expected, **_kwargs):
                deliverables = Path(run_dir) / "deliverables"
                deliverables.mkdir(exist_ok=True)
                (deliverables / "report.md").write_text("base report\n", encoding="utf-8")
                (deliverables / "artifact_manifest.json").write_text("{}\n", encoding="utf-8")
                return {"complete": True, "observed_source_samples": expected}

            source_failure_groups = {
                str(index): [{"error": "HTTP 403 insufficient quota balance"}]
                for index in range(116, 134)
            }
            source_failure_groups.update({
                str(index): [{"error": "<html>500 InternalServerError</html>"}]
                for index in range(134, 145)
            })

            with patch.object(quota, "_condition_guard", return_value=source_launcher), \
                    patch.object(quota, "_load_dataset",
                                 return_value=(rows, formal_roster)), \
                    patch.object(quota, "_strict_candidates",
                                 side_effect=candidate_side_effect), \
                    patch.object(quota, "_group_run_inputs",
                                 return_value=(source_failure_groups, {})), \
                    patch.object(quota, "independent_trace_audit",
                                 return_value={"complete": True}), \
                    patch.object(quota, "build_deliverables",
                                 side_effect=fake_builder):
                result = quota.merge_recovery(
                    source, resume, final, data, check_current_code=False,
                )
            self.assertEqual(result["retained_count"], 116)
            self.assertEqual(result["resumed_count"], 84)
            self.assertIn("original 403 log",
                          (final / "provenance/logs/source_run.log").read_text())
            self.assertIn("resume success log",
                          (final / "provenance/logs/resume_run.log").read_text())
            report = (final / "deliverables/report.md").read_text()
            self.assertIn("116", report)
            self.assertIn("84", report)
            self.assertIn("score=1", report)
            self.assertIn("明确余额不足 / HTTP 403：18", report)
            self.assertIn("HTML 500 / InternalServerError：11", report)
            merged = json.loads(
                (final / "results/Qwen_Qwen3-8B/final_results.json").read_text()
            )
            self.assertEqual(len(merged["results"]), 200)


if __name__ == "__main__":
    unittest.main()
