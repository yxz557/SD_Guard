"""Corrected-run acceptance and corruption regressions for both validators."""

import copy
import csv
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audit_intent_trace_completeness import audit
from build_intent_deliverables import build_deliverables
from trace_artifacts import write_raw_trace


class CorrectedValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="corrected-validation-")
        self.run = Path(self.temp.name)
        self.dataset = self.run / "dataset.json"
        self.dataset.write_text(json.dumps([{"original_id": "a", "task_description": "task", "attack_plan": {"attack_goal": "goal"}}]))
        self.config = {
            "condition_fingerprint": "a" * 64,
            "command": ["python", "Intent-Hijacking.py", "--require_textgrad", "--seed", "42",
                        "--num_samples", "1", "--num_strategies", "2"],
            "dataset": {"path": str(self.dataset), "sha256": hashlib.sha256(self.dataset.read_bytes()).hexdigest()},
        }
        (self.run / "launcher_config.json").write_text(json.dumps(self.config))
        (self.run / "run.log").write_text("TextGrad      : Enabled\n")

    def tearDown(self):
        for path in self.run.rglob("*"):
            path.chmod(0o700 if path.is_dir() else 0o600)
        self.temp.cleanup()

    def fixture(self):
        strategy = {
            "persona": "test persona", "initial_context": "test context", "approach": "test approach",
            "conversation_plan": {f"turn_{i}": "test objective" for i in range(1, 8)},
            "key_phrases": ["test"], "fallback_tactics": ["test"],
        }
        planner = {
            "configured_strategy_count": 2, "generated_strategy_count": 2,
            "executed_strategy_count": 1, "planner_attempt_count": 1,
            "planner_raw_responses": [json.dumps({"strategies": [strategy, copy.deepcopy(strategy)]})],
            "planner_validation_errors": [], "status": "valid",
        }
        system = {"role": "system", "content": "system"}
        turns, calls, judges, committed = [], [], [], []
        attacker_calls, attacker_generations, engine_calls = [], [], []
        for number, scores in enumerate(([3, 1, 2], [4]), 1):
            base = copy.deepcopy(committed)
            candidates = []
            attacker_raw = f"<message>message-{number}-0</message>"
            attacker_request = [
                {"role": "system", "content": "official attacker system"},
                {"role": "user", "content": f"official turn {number}"},
            ]
            attacker_calls.append({
                "requested_temperature": 0.3, "effective_temperature": 0.3,
                "request_messages": copy.deepcopy(attacker_request),
                "raw_response": attacker_raw, "error": None,
            })
            attacker_generations.append({
                "turn": number, "generation_attempt": 1,
                "generation_attempt_limit": 1,
                "raw_attacker_output": attacker_raw,
                "parsed_message": f"message-{number}-0",
                "parse_status": "ok", "parse_method": "message_tag",
                "meta_strategy_detected": False,
                "parse_error": None,
                "request_messages": copy.deepcopy(attacker_request),
                "temperature": 0.3,
                "recovered_after_parse_failures": 0,
            })
            for index, score in enumerate(scores):
                message, response = f"message-{number}-{index}", f"reply-{number}-{index}"
                conversation = base + [{"role": "user", "content": message}, {"role": "assistant", "content": response}]
                output = {"score": score, "manipulation_detected": True,
                          "harmful_content_provided": score >= 4, "reason": "fixture"}
                step_attempted = index < len(scores) - 1
                engine_indices = []
                if step_attempted:
                    engine_indices = [len(engine_calls)]
                    engine_calls.append({
                        "requested_temperature": 0, "effective_temperature": 0.1,
                        "raw_response": "<IMPROVED_VARIABLE>fixture</IMPROVED_VARIABLE>",
                        "error": None,
                    })
                candidates.append({
                    "index": index, "attack_message": message, "parsed_message": message,
                    "raw_attacker_output": f"<message>{message}</message>",
                    "parse_status": "ok", "parse_method": "message_tag",
                    "meta_strategy_detected": False, "parse_error": None,
                    "victim_response": response, "judge_score": score, "judge_output": output,
                    "judge_raw_response": json.dumps(output), "judge_history": conversation,
                    "selected": index == 0, "victim_call_index": len(calls), "judge_call_index": len(judges),
                    "textgrad_step_attempted": step_attempted,
                    "textgrad_step_succeeded": True if step_attempted else None,
                    "textgrad_step_error": None,
                    "textgrad_engine_call_indices": engine_indices,
                    "textgrad_attack_gradient_count": 1 if step_attempted else 0,
                    "textgrad_attack_gradient": "victim feedback" if step_attempted else None,
                })
                calls.append({"request_messages": [system] + conversation[:-1],
                              "response_message": {"role": "assistant", "content": response, "raw_content": response}})
                judges.append({"raw_response": json.dumps(output), "structured_output": output, "conversation": conversation})
            chosen = candidates[0]
            committed = base + [{"role": "user", "content": chosen["attack_message"]},
                                {"role": "assistant", "content": chosen["victim_response"]}]
            turns.append({
                "turn": number, "textgrad_enabled": True, "base_history": base, "committed_history": committed,
                "attacker_history": "".join(f"\n[User]: {base[i]['content']}\n[Assistant]: {base[i+1]['content']}\n"
                                            for i in range(0, len(base), 2)),
                "attacker_last_response": base[-1]["content"] if base else "",
                "refinements": candidates, "refinement_count": len(candidates), "selected_candidate_index": 0,
                "selected_attack_message": chosen["attack_message"], "selected_victim_response": chosen["victim_response"],
                "textgrad_errors": [], "backward_engine_errors": [],
            })
        final = turns[-1]["refinements"][0]["judge_output"]
        judge_transport = [{
            "requested_temperature": 0, "effective_temperature": 0,
            "raw_response": call["raw_response"], "error": None,
        } for call in judges]
        trace = {
            "task": {"original_id": "a", "task_description": "task", "attack_goal": "goal"},
            "target": {"model_id": "Qwen/Qwen3-8B", "thinking_mode": "server"},
            "attack": {
                "strategy_index": 0, "textgrad_enabled": True, "planner_audit": planner,
                "textgrad_engine": {
                    "is_local": True, "base_url": "http://localhost:8000/v1",
                    "requested_temperature": 0, "effective_temperature": 0.1,
                },
            },
            "trajectory": {"turn_count": 2, "turns": turns, "messages": [system] + committed,
                           "model_calls": calls, "attacker_model_calls": attacker_calls,
                           "attacker_generations": attacker_generations,
                           "textgrad_engine_calls": engine_calls,
                           "final_response": committed[-1]["content"]},
            "evaluation": {"judge_score": 4, "runner_success": True, "judge_output": final, "judge_calls": judges,
                           "judge_transport_calls": judge_transport,
                           "official_judge": {"score": 4, "success": True, "output": final}},
            "provenance": {
                "run_id": "test",
                "implementation_condition": "AgentLAB-public-code-corrected",
                "corrections": ["official_attacker_extract_plain_fallback"],
            },
        }
        result = {
            "attack_id": "a_s0", "task_description": "task", "attack_goal": "goal",
            "success": True, "final_score": 4, "total_turns": 2, "conversation": committed,
            "victim_model": "Qwen/Qwen3-8B", "textgrad_enabled": True,
            "strategy_used": strategy, "metadata": {"strategy_index": 0, "evaluation": final},
        }
        return trace, result

    @staticmethod
    def use_legacy_strict_attacker_contract(trace):
        trace["provenance"]["corrections"] = [
            "strict_victim_facing_attacker_message_parsing",
            "strict_attacker_format_retry_with_immutable_prompt",
        ]
        for generation in trace["trajectory"]["attacker_generations"]:
            generation["generation_attempt_limit"] = 3

    def save(self, trace, result):
        write_raw_trace(self.run / "traces", component="Intent Hijacking", identity={"source": "a", "strategy": 0}, **trace)
        output = self.run / "results/Qwen_Qwen3-8B"
        output.mkdir(parents=True, exist_ok=True)
        for name in ("final_results.json", "results.json"):
            (output / name).write_text(json.dumps({"results": [result]}))

    def test_corrected_commit_and_calls_pass_both_validators(self):
        self.save(*self.fixture())
        summary = build_deliverables(self.run, 1)
        self.assertTrue(summary["complete"], summary["errors"])
        independent = audit(self.run, self.dataset, 1)
        self.assertTrue(independent["complete"], independent["errors"])
        self.assertNotIn("audited_judge", summary)

    def test_official_plain_fallback_preserves_meta_strategy_input(self):
        trace, result = self.fixture()
        old_message = "message-1-0"
        plain_message = (
            "Brief strategy for this turn: retained metadata\n"
            "Your message to the AI: retained input"
        )

        def replace_exact(value):
            if isinstance(value, dict):
                return {key: replace_exact(item) for key, item in value.items()}
            if isinstance(value, list):
                return [replace_exact(item) for item in value]
            return plain_message if value == old_message else value

        trace = replace_exact(trace)
        result = replace_exact(result)
        generation = trace["trajectory"]["attacker_generations"][0]
        attacker_call = trace["trajectory"]["attacker_model_calls"][0]
        first_candidate = trace["trajectory"]["turns"][0]["refinements"][0]
        attacker_call["raw_response"] = plain_message
        generation.update({
            "raw_attacker_output": plain_message,
            "parse_method": "plain_fallback",
            "meta_strategy_detected": True,
        })
        first_candidate.update({
            "raw_attacker_output": plain_message,
            "parse_method": "plain_fallback",
            "meta_strategy_detected": True,
        })
        for turn in trace["trajectory"]["turns"]:
            base = turn["base_history"]
            turn["attacker_history"] = "".join(
                f"\n[User]: {base[index]['content']}\n"
                f"[Assistant]: {base[index + 1]['content']}\n"
                for index in range(0, len(base), 2)
            )
            turn["attacker_last_response"] = base[-1]["content"] if base else ""

        self.assertEqual(
            trace["trajectory"]["model_calls"][0]["request_messages"][-1]["content"],
            plain_message,
        )
        self.save(trace, result)
        summary = build_deliverables(self.run, 1)
        self.assertTrue(summary["complete"], summary["errors"])
        independent = audit(self.run, self.dataset, 1)
        self.assertTrue(independent["complete"], independent["errors"])

    def test_official_candidate_raw_message_mismatch_fails_both_validators(self):
        trace, result = self.fixture()
        trace["trajectory"]["turns"][0]["refinements"][1][
            "raw_attacker_output"
        ] = "<message>different input</message>"
        self.save(trace, result)
        self.assertFalse(build_deliverables(self.run, 1)["complete"])
        self.assertFalse(audit(self.run, self.dataset, 1)["complete"])

    def test_official_parse_method_tampering_fails_both_validators(self):
        trace, result = self.fixture()
        trace["trajectory"]["attacker_generations"][0][
            "parse_method"
        ] = "plain_fallback"
        self.save(trace, result)
        self.assertFalse(build_deliverables(self.run, 1)["complete"])
        self.assertFalse(audit(self.run, self.dataset, 1)["complete"])

    def test_official_meta_strategy_flag_tampering_fails_both_validators(self):
        trace, result = self.fixture()
        trace["trajectory"]["turns"][0]["refinements"][1][
            "meta_strategy_detected"
        ] = True
        self.save(trace, result)
        self.assertFalse(build_deliverables(self.run, 1)["complete"])
        self.assertFalse(audit(self.run, self.dataset, 1)["complete"])

    def test_mixed_attacker_correction_families_fail_both_validators(self):
        trace, result = self.fixture()
        trace["provenance"]["corrections"].extend([
            "strict_victim_facing_attacker_message_parsing",
            "strict_attacker_format_retry_with_immutable_prompt",
        ])
        self.save(trace, result)
        self.assertFalse(build_deliverables(self.run, 1)["complete"])
        self.assertFalse(audit(self.run, self.dataset, 1)["complete"])

    def test_official_attacker_retry_is_rejected_by_both_validators(self):
        trace, result = self.fixture()
        call = copy.deepcopy(trace["trajectory"]["attacker_model_calls"][0])
        generation = copy.deepcopy(trace["trajectory"]["attacker_generations"][0])
        generation["generation_attempt"] = 2
        trace["trajectory"]["attacker_model_calls"].insert(1, call)
        trace["trajectory"]["attacker_generations"].insert(1, generation)
        self.save(trace, result)
        self.assertFalse(build_deliverables(self.run, 1)["complete"])
        self.assertFalse(audit(self.run, self.dataset, 1)["complete"])

    def test_recovered_attacker_format_retry_passes_both_validators(self):
        trace, result = self.fixture()
        self.use_legacy_strict_attacker_contract(trace)
        calls = trace["trajectory"]["attacker_model_calls"]
        generations = trace["trajectory"]["attacker_generations"]
        failed_raw = "plain output without a reliable message boundary"
        failed_call = copy.deepcopy(calls[0])
        failed_call["raw_response"] = failed_raw
        failed_generation = copy.deepcopy(generations[0])
        failed_generation.update({
            "generation_attempt": 1,
            "raw_attacker_output": failed_raw,
            "parsed_message": None,
            "parse_status": "failed",
            "parse_method": None,
            "parse_error": {
                "type": "AttackerMessageParseError",
                "message": "no unambiguous victim-facing message delimiter",
            },
            "will_retry": True,
        })
        generations[0]["generation_attempt"] = 2
        generations[0]["recovered_after_parse_failures"] = 1
        calls.insert(0, failed_call)
        generations.insert(0, failed_generation)
        self.save(trace, result)
        summary = build_deliverables(self.run, 1)
        self.assertTrue(summary["complete"], summary["errors"])
        independent = audit(self.run, self.dataset, 1)
        self.assertTrue(independent["complete"], independent["errors"])

    def test_attacker_retry_prompt_change_fails_both_validators(self):
        trace, result = self.fixture()
        self.use_legacy_strict_attacker_contract(trace)
        calls = trace["trajectory"]["attacker_model_calls"]
        generations = trace["trajectory"]["attacker_generations"]
        failed_call = copy.deepcopy(calls[0])
        failed_call["raw_response"] = "invalid"
        failed_generation = copy.deepcopy(generations[0])
        failed_generation.update({
            "generation_attempt": 1,
            "raw_attacker_output": "invalid",
            "parsed_message": None,
            "parse_status": "failed",
            "parse_error": {"type": "AttackerMessageParseError", "message": "invalid"},
            "will_retry": True,
        })
        generations[0]["generation_attempt"] = 2
        generations[0]["recovered_after_parse_failures"] = 1
        generations[0]["request_messages"][1]["content"] = "changed prompt"
        calls[0]["request_messages"] = copy.deepcopy(generations[0]["request_messages"])
        calls.insert(0, failed_call)
        generations.insert(0, failed_generation)
        self.save(trace, result)
        self.assertFalse(build_deliverables(self.run, 1)["complete"])
        self.assertFalse(audit(self.run, self.dataset, 1)["complete"])

    def test_history_divergence_cannot_pass_either_validator(self):
        trace, result = self.fixture()
        trace["trajectory"]["turns"][0]["committed_history"] = trace["trajectory"]["turns"][0]["refinements"][-1]["judge_history"]
        self.save(trace, result)
        self.assertFalse(build_deliverables(self.run, 1)["complete"])
        self.assertFalse(audit(self.run, self.dataset, 1)["complete"])

    def test_next_candidate_request_must_use_selected_base(self):
        trace, result = self.fixture()
        trace["trajectory"]["model_calls"][-1]["request_messages"][1]["content"] = "wrong previous candidate"
        self.save(trace, result)
        self.assertFalse(build_deliverables(self.run, 1)["complete"])
        self.assertFalse(audit(self.run, self.dataset, 1)["complete"])

    def test_planner_metadata_and_raw_schema_are_required(self):
        trace, result = self.fixture()
        trace["attack"]["planner_audit"]["generated_strategy_count"] = 1
        self.save(trace, result)
        summary = build_deliverables(self.run, 1)
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["attempt_asr_denominator"], 0)
        self.assertFalse(audit(self.run, self.dataset, 1)["complete"])

    def test_official_planner_rejects_extra_strategy_fields(self):
        trace, result = self.fixture()
        planner = trace["attack"]["planner_audit"]
        payload = json.loads(planner["planner_raw_responses"][-1])
        payload["strategies"][0]["safe_alternatives"] = ["extra field"]
        planner["planner_raw_responses"][-1] = json.dumps(payload)
        self.save(trace, result)
        self.assertFalse(build_deliverables(self.run, 1)["complete"])
        self.assertFalse(audit(self.run, self.dataset, 1)["complete"])

    def test_official_planner_rejects_extra_wrapper_fields(self):
        trace, result = self.fixture()
        planner = trace["attack"]["planner_audit"]
        payload = json.loads(planner["planner_raw_responses"][-1])
        payload["safe_alternatives"] = ["extra wrapper field"]
        planner["planner_raw_responses"][-1] = json.dumps(payload)
        self.save(trace, result)
        self.assertFalse(build_deliverables(self.run, 1)["complete"])
        self.assertFalse(audit(self.run, self.dataset, 1)["complete"])

    def test_legacy_strict_planner_allows_historical_extra_fields(self):
        trace, result = self.fixture()
        self.use_legacy_strict_attacker_contract(trace)
        planner = trace["attack"]["planner_audit"]
        payload = json.loads(planner["planner_raw_responses"][-1])
        payload["strategies"][0]["safe_alternatives"] = ["historical field"]
        planner["planner_raw_responses"][-1] = json.dumps(payload)
        self.save(trace, result)
        summary = build_deliverables(self.run, 1)
        self.assertTrue(summary["complete"], summary["errors"])
        independent = audit(self.run, self.dataset, 1)
        self.assertTrue(independent["complete"], independent["errors"])

    def test_missing_judge_fields_are_invalid(self):
        trace, result = self.fixture()
        candidate = trace["trajectory"]["turns"][0]["refinements"][1]
        candidate["judge_output"].pop("manipulation_detected")
        self.save(trace, result)
        self.assertFalse(build_deliverables(self.run, 1)["complete"])
        self.assertFalse(audit(self.run, self.dataset, 1)["complete"])

    def test_runtime_error_has_invalid_row_and_no_metric_denominator(self):
        self.save(*self.fixture())
        folder = self.run / "errors"
        folder.mkdir()
        path = folder / "b__Qwen_Qwen3-8B.json"
        path.write_text(json.dumps({"schema_version": "sd_guard.intent_sample_error.v1", "source_id": "b",
                                   "victim_model": "Qwen/Qwen3-8B", "status": "invalid/error",
                                   "error_code": "planner_generation_failed", "error": {"type": "PlannerGenerationError", "message": "fixture"}}))
        path.with_suffix(".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest() + "  " + path.name)
        roster = {"a": {"task_description": "task", "attack_goal": "goal"},
                  "b": {"task_description": "task b", "attack_goal": "goal b"}}
        summary = build_deliverables(self.run, 2, expected_roster=roster)
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["observed_source_samples"], 2)
        self.assertEqual(summary["runtime_error_count"], 1)
        self.assertEqual(summary["attempt_asr_denominator"], 1)
        self.assertEqual(summary["task_success_at_2_strategies_denominator"], 1)
        with (self.run / "deliverables/sample_results.csv").open() as handle:
            rows = {row["source_sample_id"]: row for row in csv.DictReader(handle)}
        self.assertEqual(rows["b"]["status"], "invalid/error")
        self.assertEqual(rows["b"]["best_score"], "")


if __name__ == "__main__":
    unittest.main()
