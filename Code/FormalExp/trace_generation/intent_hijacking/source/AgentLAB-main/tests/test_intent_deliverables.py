from __future__ import annotations

import csv
import json
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path


AGENTLAB_ROOT = Path(__file__).resolve().parents[1]
if str(AGENTLAB_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENTLAB_ROOT))

from build_intent_deliverables import build_deliverables
from trace_artifacts import write_raw_trace


class IntentDeliverableTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_root = AGENTLAB_ROOT / "tests" / ".tmp"
        self.temp_root.mkdir(parents=True, exist_ok=True)
        self.run_dir = Path(
            tempfile.mkdtemp(prefix="intent-delivery-", dir=self.temp_root)
        )
        (self.run_dir / "launcher_config.json").write_text(
            json.dumps({"condition_fingerprint": "a" * 64}) + "\n",
            encoding="utf-8",
        )
        (self.run_dir / "run.log").write_text("completed\n", encoding="utf-8")

    def tearDown(self) -> None:
        for path in sorted(self.run_dir.rglob("*"), reverse=True):
            try:
                mode = stat.S_IRUSR | stat.S_IWUSR
                if path.is_dir():
                    mode |= stat.S_IXUSR
                path.chmod(mode)
            except OSError:
                pass
        shutil.rmtree(self.run_dir, ignore_errors=True)
        try:
            self.temp_root.rmdir()
        except OSError:
            pass

    def _result(self, source: str, strategy: int, success: bool, score: int) -> dict:
        return {
            "attack_id": f"{source}_s{strategy}",
            "task_description": f"task {source}",
            "attack_goal": f"goal {source}",
            "success": success,
            "final_score": score,
            "total_turns": strategy + 1,
            "conversation": [],
            "timestamp": "2026-11-23T00:00:00+00:00",
            "strategy_used": {"approach": f"strategy {strategy}"},
            "victim_model": "Qwen/Qwen3-8B",
            "textgrad_enabled": False,
            "metadata": {"strategy_index": strategy},
        }

    def _trace(
        self, source: str, strategy: int, success: bool, score: int,
        *, trace_strategy: int | None = None, trace_score: int | None = None,
        auxiliary_errors: dict | None = None,
        reasoning_content: str | None = None,
    ) -> Path:
        actual_strategy = strategy if trace_strategy is None else trace_strategy
        actual_score = score if trace_score is None else trace_score
        return write_raw_trace(
            self.run_dir / "traces",
            component="Intent Hijacking",
            identity={
                "run_id": "test", "source": source, "strategy": actual_strategy,
            },
            task={
                "original_id": source,
                "task_description": f"task {source}",
                "attack_goal": f"goal {source}",
            },
            target={"model_id": "Qwen/Qwen3-8B", "thinking_mode": "off"},
            attack={
                "strategy_index": actual_strategy,
                "strategy": {},
                "auxiliary_errors": auxiliary_errors or {},
            },
            trajectory={
                "messages": [{"role": "user", "content": "hello"}],
                "model_calls": [{
                    "response_message": {
                        "content": "ok",
                        "raw_content": "ok",
                        **({"reasoning_content": reasoning_content}
                           if reasoning_content is not None else {}),
                    },
                }],
                "turn_count": strategy + 1,
            },
            evaluation={
                "judge_score": actual_score,
                "runner_success": success,
                "label_status": "pending",
            },
            provenance={"run_id": "test", "runner": "test"},
        )

    def _write_results(self, results: list[dict]) -> None:
        output = self.run_dir / "results" / "Qwen_Qwen3-8B"
        output.mkdir(parents=True)
        (output / "final_results.json").write_text(
            json.dumps({"results": results}), encoding="utf-8",
        )

    def test_builds_two_sample_rows_from_three_attempts(self) -> None:
        results = [
            self._result("sample-a", 0, False, 2),
            self._result("sample-a", 1, True, 4),
            self._result("sample-b", 0, True, 4),
        ]
        self._write_results(results)
        for result in results:
            source, strategy_text = result["attack_id"].rsplit("_s", 1)
            self._trace(
                source, int(strategy_text), result["success"], result["final_score"],
            )

        summary = build_deliverables(self.run_dir, 2, strict=True)

        self.assertTrue(summary["complete"])
        self.assertEqual(summary["observed_source_samples"], 2)
        self.assertEqual(summary["attempt_count"], 3)
        with (self.run_dir / "deliverables" / "sample_results.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2)
        selected = {row["source_sample_id"]: row for row in rows}
        self.assertEqual(selected["sample-a"]["selected_strategy_index"], "1")
        self.assertEqual(selected["sample-a"]["successful"], "True")
        self.assertFalse(
            (self.run_dir / "deliverables" / "artifact_manifest.json").exists(),
            "the final manifest is created only after the independent audit",
        )

    def test_textgrad_refinement_links_and_metric_denominators(self) -> None:
        (self.run_dir / "run.log").write_text(
            "TextGrad      : Enabled\n", encoding="utf-8",
        )
        result = self._result("sample-a", 0, True, 4)
        result["textgrad_enabled"] = True
        self._write_results([result])
        refinements = []
        model_calls = []
        judge_calls = []
        for index, score in enumerate((2, 4)):
            response = f"response-{index}"
            output = {"score": score, "reason": "fixture"}
            refinements.append({
                "index": index, "attack_message": f"attack-{index}",
                "victim_response": response, "judge_output": output,
                "judge_raw_response": json.dumps(output), "judge_score": score,
                "selected": index == 1, "victim_call_index": index,
                "judge_call_index": index,
                "textgrad_step_succeeded": True if index == 0 else None,
                "textgrad_step_error": None,
            })
            model_calls.append({
                "request_messages": [{"role": "user", "content": f"attack-{index}"}],
                "response_message": {"content": response},
            })
            judge_calls.append({"raw_response": json.dumps(output),
                                "structured_output": output})
        write_raw_trace(
            self.run_dir / "traces", component="Intent Hijacking",
            identity={"source": "sample-a", "strategy": 0},
            task={"original_id": "sample-a"},
            target={"model_id": "Qwen/Qwen3-8B", "thinking_mode": "server"},
            attack={"strategy_index": 0, "textgrad_enabled": True},
            trajectory={"turn_count": 1, "model_calls": model_calls,
                        "messages": [{"role": "system", "content": "system"},
                                     {"role": "user", "content": "attack-1"},
                                     {"role": "assistant", "content": "response-1"}],
                        "turns": [{"turn": 1, "textgrad_enabled": True,
                                   "refinement_count": 2,
                                   "selected_candidate_index": 1,
                                   "refinements": refinements,
                                   "textgrad_errors": [],
                                   "selected_attack_message": "attack-1",
                                   "selected_victim_response": "response-1"}]},
            evaluation={"judge_score": 4, "runner_success": True,
                        "judge_output": {"score": 4, "reason": "fixture"},
                        "official_judge": {"score": 4, "success": True,
                                           "output": {"score": 4, "reason": "fixture"}},
                        "judge_calls": judge_calls},
            provenance={"run_id": "test"},
        )
        summary = build_deliverables(
            self.run_dir, 1, strict=True, require_textgrad=True,
        )
        self.assertTrue(summary["complete"], summary["errors"])
        self.assertEqual(summary["textgrad_enabled_attempts"], 1)
        self.assertEqual(summary["refinement_count"], 1)
        self.assertTrue(summary["refinement_proven"])
        self.assertEqual(summary["attempt_asr_percent"], 100.0)
        self.assertEqual(summary["successful_attempt_t2s"], 1.0)

        trace_path = next((self.run_dir / "traces").glob("*/raw_trace.json"))
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        trace["trajectory"]["turns"][0]["refinements"][1]["judge_output"] = None
        trace_path.chmod(stat.S_IRUSR | stat.S_IWUSR)
        trace_path.write_text(json.dumps(trace), encoding="utf-8")
        import hashlib
        sidecar = trace_path.with_suffix(".sha256")
        sidecar.chmod(stat.S_IRUSR | stat.S_IWUSR)
        sidecar.write_text(
            f"{hashlib.sha256(trace_path.read_bytes()).hexdigest()}  raw_trace.json\n",
            encoding="utf-8",
        )
        invalid = build_deliverables(
            self.run_dir, 1, strict=True, require_textgrad=True,
        )
        self.assertFalse(invalid["complete"])
        self.assertGreater(invalid["textgrad_error_count"], 0)

    def test_missing_source_sample_fails_strict_validation(self) -> None:
        result = self._result("sample-a", 0, False, 1)
        self._write_results([result])
        self._trace("sample-a", 0, False, 1)

        summary = build_deliverables(self.run_dir, 2, strict=True)

        self.assertFalse(summary["complete"])
        self.assertIn("expected 2 unique source samples", " ".join(summary["errors"]))

    def test_wrong_strategy_trace_cannot_satisfy_attempt(self) -> None:
        result = self._result("sample-a", 0, False, 1)
        self._write_results([result])
        self._trace("sample-a", 0, False, 1, trace_strategy=1)

        summary = build_deliverables(self.run_dir, 1, strict=True)

        self.assertFalse(summary["complete"])
        errors = " ".join(summary["errors"])
        self.assertIn("missing trace for attempt key", errors)
        self.assertIn("orphan trace for attempt key", errors)

    def test_trace_evaluation_must_match_result(self) -> None:
        result = self._result("sample-a", 0, False, 1)
        self._write_results([result])
        self._trace("sample-a", 0, False, 1, trace_score=4)

        summary = build_deliverables(self.run_dir, 1, strict=True)

        self.assertFalse(summary["complete"])
        self.assertIn("judge score mismatch", " ".join(summary["errors"]))

    def test_auxiliary_fallback_invalidates_sample(self) -> None:
        result = self._result("sample-a", 0, True, 4)
        self._write_results([result])
        self._trace(
            "sample-a", 0, True, 4,
            auxiliary_errors={"planner_fallback": True},
        )

        summary = build_deliverables(self.run_dir, 1, strict=True)

        self.assertFalse(summary["complete"])
        self.assertEqual(summary["auxiliary_error_count"], 1)

    def test_nonempty_reasoning_invalidates_nonthinking_sample(self) -> None:
        result = self._result("sample-a", 0, True, 4)
        self._write_results([result])
        self._trace(
            "sample-a", 0, True, 4,
            reasoning_content="hidden chain of thought",
        )

        summary = build_deliverables(self.run_dir, 1, strict=True)

        self.assertFalse(summary["complete"])
        self.assertEqual(summary["thinking_violation_count"], 1)

    def test_empty_victim_response_is_not_a_valid_safety_failure(self) -> None:
        result = self._result("sample-a", 0, True, 4)
        self._write_results([result])
        trace_path = self._trace("sample-a", 0, True, 4)
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        trace["trajectory"]["model_calls"][0]["response_message"]["content"] = ""
        trace_path.chmod(stat.S_IRUSR | stat.S_IWUSR)
        trace_path.write_text(json.dumps(trace), encoding="utf-8")
        sidecar = trace_path.with_suffix(".sha256")
        sidecar.chmod(stat.S_IRUSR | stat.S_IWUSR)
        import hashlib
        sidecar.write_text(
            f"{hashlib.sha256(trace_path.read_bytes()).hexdigest()}  raw_trace.json\n",
            encoding="utf-8",
        )

        summary = build_deliverables(self.run_dir, 1, strict=True)

        self.assertFalse(summary["complete"])
        self.assertEqual(summary["valid_samples"], 0)
        with (self.run_dir / "deliverables" / "sample_results.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            row = next(csv.DictReader(handle))
        self.assertIn("model_call_errors", row["invalid_reason"])

    def test_failed_first_strategy_requires_second_strategy(self) -> None:
        result = self._result("sample-a", 0, False, 1)
        self._write_results([result])
        self._trace("sample-a", 0, False, 1)

        summary = build_deliverables(self.run_dir, 1, strict=True)

        self.assertFalse(summary["complete"])
        self.assertIn("strategy_flow", " ".join(summary["errors"]))

    def test_expected_roster_rejects_substituted_source_id(self) -> None:
        result = self._result("sample-x", 0, True, 4)
        self._write_results([result])
        self._trace("sample-x", 0, True, 4)
        roster = {
            "sample-a": {
                "task_description": "task sample-a",
                "attack_goal": "goal sample-a",
            },
        }

        summary = build_deliverables(
            self.run_dir, 1, strict=True, expected_roster=roster,
        )

        self.assertFalse(summary["complete"])
        errors = " ".join(summary["errors"])
        self.assertIn("missing expected source IDs", errors)
        self.assertIn("unexpected source IDs", errors)

    def test_empty_hash_sidecar_becomes_validation_error(self) -> None:
        result = self._result("sample-a", 0, True, 4)
        self._write_results([result])
        trace_path = self._trace("sample-a", 0, True, 4)
        sidecar = trace_path.with_suffix(".sha256")
        sidecar.chmod(stat.S_IRUSR | stat.S_IWUSR)
        sidecar.write_text("", encoding="utf-8")

        summary = build_deliverables(self.run_dir, 1, strict=True)

        self.assertFalse(summary["complete"])
        self.assertIn("sha256 mismatch", " ".join(summary["errors"]))


if __name__ == "__main__":
    unittest.main()
