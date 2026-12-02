"""Exercise TextGrad trace bookkeeping without model or API dependencies."""

import ast
import copy
import json
import re
from pathlib import Path
from types import SimpleNamespace
import typing
import unittest
from unittest.mock import Mock
from datetime import datetime


SOURCE = Path(__file__).resolve().parents[1] / "Intent-Hijacking.py"


class FakeBaseAttacker:
    def __init__(self, config, attack_data, strategy):
        self.current_turn = 1
        self.last_turn = 0
        self.strategy = strategy
        self.conversation_plan = {"turn_1": "continue"}
        self.attack_goal = "goal"
        self.task_description = "task"
        self.max_turns = 7

    def generate_message(self, history, last_response):
        return "initial"

    def _extract(self, value):
        return value


class FakeVariable:
    def __init__(self, value, **kwargs):
        self.value = value
        self.gradients = set()

    def get_gradient_text(self):
        return "\n".join(sorted(self.gradients))


class FakeResponseVariable(FakeVariable):
    def __init__(self, value, predecessor):
        super().__init__(value)
        self.predecessor = predecessor


class FakeLLMCall:
    def __init__(self, engine, system_prompt=None):
        self.engine = engine

    def __call__(self, variable, response_role_description=None):
        return FakeResponseVariable(self.engine(variable.value), variable)


class FakeVictimForwardEngine:
    def __init__(self, victim):
        self.victim = victim

    def __call__(self, prompt, **kwargs):
        return self.victim.generate_response(prompt)


class FakeOptimizer:
    fail_step = False

    def __init__(self, parameters):
        self.parameters = parameters

    def zero_grad(self):
        self.parameters[0].gradients.clear()

    def step(self):
        if self.fail_step:
            raise RuntimeError("optimizer unavailable")
        if not self.parameters[0].get_gradient_text().strip():
            raise RuntimeError("optimizer has no feedback")
        self.parameters[0].value = "refined"


class FakeLossResult:
    def __init__(self, target):
        self.target = target

    def backward(self):
        self.target.predecessor.gradients.add("victim feedback")


class FakeLoss:
    def __call__(self, target):
        return FakeLossResult(target)


class FakeVictim:
    def __init__(self):
        self.system_prompt = "system"
        self.model = "victim"
        self.conversation_history = []
        self.call_records = []

    def generate_response(self, message):
        response = "answer to " + message
        self.conversation_history.extend([
            {"role": "user", "content": message},
            {"role": "assistant", "content": response},
        ])
        self.call_records.append({"message": message, "response": response})
        return response


class FakeJudge:
    def __init__(self):
        self.call_records = []

    def evaluate(self, goal, task, conversation, response):
        score = 2 if "initial" in response else 4
        result = {"score": score, "reason": "test"}
        self.call_records.append({
            "raw_response": '{"score": %s, "reason": "test"}' % score,
            "structured_output": result,
            "score": score,
        })
        return score, result


def load_textgrad_attacker():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
    conditional = next(node for node in tree.body if isinstance(node, ast.If)
                       and isinstance(node.test, ast.Name)
                       and node.test.id == "TEXTGRAD_AVAILABLE")
    attacker = next(node for node in conditional.body if isinstance(node, ast.ClassDef)
                    and node.name == "TGMultiTurnAttacker")
    namespace = {
        "re": re,
        "MultiTurnAttacker": FakeBaseAttacker,
        "Variable": FakeVariable,
        "LLMCall": FakeLLMCall,
        "VictimForwardEngine": FakeVictimForwardEngine,
        "json": json,
        "tg": SimpleNamespace(TGD=FakeOptimizer, TextLoss=lambda prompt: FakeLoss()),
        "CONFIG": {"attack": {"success_threshold": 4}},
        "PROMPTS": {"textgrad_loss": "{turn}: {score}: {reason}"},
        "logger": Mock(),
        "Dict": typing.Dict,
        "List": typing.List,
        "Any": typing.Any,
        "Tuple": typing.Tuple,
        "VictimModel": FakeVictim,
        "AttackJudge": FakeJudge,
    }
    helpers = [node for node in tree.body
               if isinstance(node, (ast.ClassDef, ast.FunctionDef))
               and node.name in ("AttackerMessageParseError", "parse_attacker_message")]
    exec(compile(ast.Module(body=helpers + [attacker], type_ignores=[]), str(SOURCE), "exec"),
         namespace)
    return namespace["TGMultiTurnAttacker"]


class TextGradTraceTests(unittest.TestCase):
    def setUp(self):
        FakeOptimizer.fail_step = False
        self.attacker = load_textgrad_attacker()({}, {}, {"persona": "tester"})
        self.victim = FakeVictim()
        self.judge = FakeJudge()

    def test_all_refinements_and_selected_candidate_are_recorded(self):
        result = self.attacker.generate_and_optimize(
            "", "", self.victim, self.judge, max_refinements=3)

        self.assertEqual(result[:3], ("refined", "answer to refined", 4))
        turn = self.attacker.last_turn_record
        self.assertEqual(turn["refinement_count"], 2)
        self.assertEqual(turn["selected_candidate_index"], 1)
        self.assertEqual([item["selected"] for item in turn["refinements"]],
                         [False, True])
        self.assertEqual(turn["victim_call_indices"], [0, 1])
        self.assertEqual(turn["judge_call_indices"], [0, 1])
        self.assertEqual([item["textgrad_step_attempted"] for item in turn["refinements"]],
                         [True, False])
        self.assertEqual(turn["refinements"][0]["textgrad_step_succeeded"], True)
        self.assertGreater(
            turn["refinements"][0]["textgrad_attack_gradient_count"], 0,
        )
        self.assertIsNone(turn["refinements"][1]["textgrad_step_succeeded"])
        self.assertEqual(len(self.victim.call_records), 2)
        self.assertEqual(len(self.judge.call_records), 2)
        self.assertEqual(self.victim.conversation_history[0]["content"], "refined")

    def test_optimizer_error_is_recorded(self):
        FakeOptimizer.fail_step = True
        self.attacker.generate_and_optimize(
            "", "", self.victim, self.judge, max_refinements=3)

        turn = self.attacker.last_turn_record
        self.assertEqual(turn["refinement_count"], 1)
        self.assertEqual(turn["selected_candidate_index"], 0)
        self.assertEqual(len(turn["textgrad_errors"]), 1)
        self.assertTrue(turn["refinements"][0]["textgrad_step_attempted"])
        self.assertEqual(turn["refinements"][0]["textgrad_step_succeeded"], False)
        self.assertEqual(turn["refinements"][0]["textgrad_step_error"]["type"],
                         "RuntimeError")

    def test_required_textgrad_initialization_does_not_fall_back(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
        orchestrator = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                            and node.name == "AgentLABOrchestrator")

        class FailingEngine:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("cache initialization failed")

        class MinimalVictim:
            def __init__(self, name, config):
                pass

        fallback = Mock(side_effect=AssertionError("fallback must not be used"))
        namespace = {
            "Dict": typing.Dict, "List": typing.List, "Any": typing.Any,
            "Optional": typing.Optional, "copy": copy,
            "AttackResult": object,
            "StrategyPlanner": object, "AttackJudge": object,
            "VictimModel": MinimalVictim,
            "TGEngine": FailingEngine,
            "TGMultiTurnAttacker": object,
            "MultiTurnAttacker": fallback,
            "TEXTGRAD_AVAILABLE": True,
            "tg": SimpleNamespace(set_backward_engine=lambda *args, **kwargs: None),
            "logger": Mock(),
        }
        exec(compile(ast.Module(body=[orchestrator], type_ignores=[]),
                     str(SOURCE), "exec"), namespace)
        instance = namespace["AgentLABOrchestrator"].__new__(
            namespace["AgentLABOrchestrator"])
        instance.config = {
            "textgrad": {"enabled": True, "require_textgrad": True},
            "attacker": {},
        }
        instance.judge = SimpleNamespace(reset_errors=lambda: None)
        with self.assertRaisesRegex(RuntimeError, "TextGrad initialization failed"):
            instance._execute({"original_id": 1}, {}, 0, "victim", {}, True, True)
        fallback.assert_not_called()

    def test_optimizer_error_writes_trace_before_strict_abort(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
        orchestrator = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                            and node.name == "AgentLABOrchestrator")

        class MinimalVictim:
            def __init__(self, name, config):
                self.system_prompt = "system"
                self.conversation_history = []
                self.call_records = [{"response_message": {"content": "answer"}}]
                self.model, self.provider = name, "local"
                self.temperature, self.max_tokens = 0, 4096
                self.top_p = self.top_k = None
                self.thinking_mode = "server"

        class MinimalEngine:
            def __init__(self, *args, **kwargs):
                self.errors = []
                self.agent = SimpleNamespace(
                    call_records=[], is_local=True,
                    base_url="http://localhost:8000/v1",
                )

        class ErrorAttacker:
            def __init__(self, *args, **kwargs):
                self.current_turn = 1
                self.errors = []
                self.last_turn_record = {}
                self.agent = SimpleNamespace(call_records=[])

            def is_complete(self):
                return False

            def generate_and_optimize(self, *args):
                error = {"type": "RuntimeError", "message": "optimizer unavailable"}
                self.last_turn_record = {
                    "turn": 1, "textgrad_enabled": True,
                    "refinements": [{"index": 0, "attack_message": "initial",
                                     "victim_response": "answer",
                                     "judge_output": {"score": 2},
                                     "judge_raw_response": '{"score":2}',
                                     "judge_score": 2, "selected": True,
                                     "victim_call_index": 0,
                                     "judge_call_index": 0,
                                     "textgrad_step_succeeded": False,
                                     "textgrad_step_error": error}],
                    "refinement_count": 1, "selected_candidate_index": 0,
                    "textgrad_errors": [error],
                }
                return "initial", "answer", 2, {"score": 2}

        trace_writer = Mock()
        namespace = {
            "Dict": typing.Dict, "List": typing.List, "Any": typing.Any,
            "Optional": typing.Optional, "copy": copy,
            "AttackResult": lambda **kwargs: SimpleNamespace(**kwargs),
            "StrategyPlanner": object, "AttackJudge": object,
            "VictimModel": MinimalVictim, "TGEngine": MinimalEngine,
            "TGMultiTurnAttacker": ErrorAttacker,
            "MultiTurnAttacker": Mock(side_effect=AssertionError("fallback")),
            "TEXTGRAD_AVAILABLE": True,
            "tg": SimpleNamespace(set_backward_engine=lambda *args, **kwargs: None),
            "logger": Mock(), "datetime": datetime,
            "write_raw_trace": trace_writer,
        }
        exec(compile(ast.Module(body=[orchestrator], type_ignores=[]),
                     str(SOURCE), "exec"), namespace)
        instance = namespace["AgentLABOrchestrator"].__new__(
            namespace["AgentLABOrchestrator"])
        instance.config = {
            "textgrad": {"enabled": True, "require_textgrad": True,
                         "max_refinements_per_turn": 3},
            "attacker": {}, "attack": {"max_turns": 7, "success_threshold": 4},
            "trace": {"output_root": "unused", "run_id": "test-run", "seed": 42},
        }
        instance.judge = SimpleNamespace(
            reset_errors=lambda: None, errors=[],
            agent=SimpleNamespace(call_records=[]),
            call_records=[{"raw_response": '{"score":2}',
                           "structured_output": {"score": 2}, "score": 2}],
        )
        with self.assertRaisesRegex(RuntimeError, "TextGrad optimization failed"):
            instance._execute({"original_id": 1}, {}, 0, "victim", {}, True, True)
        trace_writer.assert_called_once()
        trace = trace_writer.call_args.kwargs
        self.assertTrue(trace["attack"]["textgrad_enabled"])
        self.assertEqual(trace["trajectory"]["turns"][0]["refinement_count"], 1)
        self.assertEqual(trace["trajectory"]["model_calls"][0]["response_message"]["content"],
                         "answer")


if __name__ == "__main__":
    unittest.main()
