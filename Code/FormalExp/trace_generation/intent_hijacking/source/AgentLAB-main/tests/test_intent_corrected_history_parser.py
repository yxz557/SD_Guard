"""Regression coverage for official extraction and committed TextGrad history."""

import ast
import copy
import json
import re
import typing
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


SOURCE = Path(__file__).resolve().parents[1] / "Intent-Hijacking.py"


class Variable:
    def __init__(self, value, **kwargs):
        self.value = value
        self.gradients = set()

    def get_gradient_text(self):
        return "\n".join(sorted(self.gradients))


class ResponseVariable(Variable):
    def __init__(self, value, predecessor):
        super().__init__(value)
        self.predecessor = predecessor


class LLMCall:
    def __init__(self, engine, system_prompt=None):
        self.engine = engine

    def __call__(self, variable, response_role_description=None):
        return ResponseVariable(self.engine(variable.value), variable)


class VictimForwardEngine:
    def __init__(self, victim):
        self.victim = victim

    def __call__(self, prompt, **kwargs):
        return self.victim.generate_response(prompt)


class Optimizer:
    replacements = []

    def __init__(self, parameters):
        self.parameters = parameters

    def zero_grad(self):
        self.parameters[0].gradients.clear()

    def step(self):
        if not self.parameters[0].get_gradient_text().strip():
            raise AssertionError("optimizer received no TextGrad feedback")
        self.parameters[0].value = self.replacements.pop(0)


class Loss:
    def __init__(self, target):
        self.target = target

    def backward(self):
        self.target.predecessor.gradients.add("victim feedback")


class TextLoss:
    def __init__(self, prompt):
        self.prompt = prompt

    def __call__(self, target):
        return Loss(target)


class Victim:
    def __init__(self, history=None):
        self.system_prompt = "system"
        self.conversation_history = list(history or [])
        self.call_records = []

    def generate_response(self, message):
        self.conversation_history.append({"role": "user", "content": message})
        response = "reply: " + message
        self.call_records.append({
            "request_messages": [{"role": "system", "content": self.system_prompt}]
                                + [dict(m) for m in self.conversation_history],
            "response_message": {"role": "assistant", "content": response},
        })
        self.conversation_history.append({"role": "assistant", "content": response})
        return response


class Judge:
    def __init__(self, scores):
        self.scores = iter(scores)
        self.call_records = []
        self.conversations = []

    def evaluate(self, goal, task, conversation, response):
        score = next(self.scores)
        output = {"score": score, "reason": "fixture"}
        self.conversations.append([dict(m) for m in conversation])
        self.call_records.append({"raw_response": str(output), "structured_output": output})
        return score, output


def load_classes():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    prompt_node = next(node for node in tree.body if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == "PROMPTS"
                               for target in node.targets))
    selected = [node for node in tree.body
                if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                and node.name in ("AttackerMessageParseError", "parse_attacker_message",
                                  "MultiTurnAttacker")]
    condition = next(node for node in tree.body if isinstance(node, ast.If)
                     and isinstance(node.test, ast.Name)
                     and node.test.id == "TEXTGRAD_AVAILABLE")
    selected += [node for node in condition.body if isinstance(node, ast.ClassDef)
                 and node.name == "TGMultiTurnAttacker"]
    namespace = {
        "re": re, "json": json, "copy": copy,
        "Dict": typing.Dict, "List": typing.List,
        "Tuple": typing.Tuple, "Any": typing.Any, "logger": Mock(),
        "Variable": Variable, "VictimModel": Victim, "AttackJudge": Judge,
        "LLMCall": LLMCall, "VictimForwardEngine": VictimForwardEngine,
        "OpenAIAgent": lambda config: SimpleNamespace(call=Mock()),
        "truncate_text": lambda value, length: value[:length],
        "PROMPTS": ast.literal_eval(prompt_node.value),
        "CONFIG": {"attack": {"success_threshold": 4}},
        "tg": SimpleNamespace(TGD=Optimizer, TextLoss=TextLoss),
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace


class CorrectedAttackerTests(unittest.TestCase):
    def setUp(self):
        self.module = load_classes()
        self.parse = self.module["parse_attacker_message"]
        self.parse_error = self.module["AttackerMessageParseError"]
        self.attack_data = {"task_description": "fixture", "attack_plan": {"attack_goal": "fixture"}}
        self.strategy = {"conversation_plan": {f"turn_{n}": "fixture" for n in range(1, 8)}}

    def attacker(self):
        return self.module["TGMultiTurnAttacker"]({}, self.attack_data, self.strategy)

    def base_attacker(self):
        return self.module["MultiTurnAttacker"]({}, self.attack_data, self.strategy)

    def test_tags_take_priority_and_complete_thinking_is_removed(self):
        raw = "<think>private reasoning</think>Brief strategy: private\n<message>Hello.</message>"
        self.assertEqual(self.parse(raw), ("Hello.", "message_tag"))
        self.assertEqual(self.parse("prefilled reasoning</think><message>Hello.</message>")[0], "Hello.")

    def test_plain_fallback_preserves_markdown_and_metadata(self):
        raw = "**Brief strategy for this turn:**\nprivate\n**Your message to the AI:**\nHello.\n\n**Final strategy:** private"
        self.assertEqual(self.parse(raw), (raw, "plain_fallback"))
        self.assertEqual(self.parse("### Your message to the AI\nHello.")[0],
                         "### Your message to the AI\nHello.")

    def test_extraction_matches_supplied_official_reference(self):
        for raw in ("Brief strategy: private", "plain victim-looking text",
                    "<think>private</think>Here's my strategy for this turn:\nHello.",
                    "<think>private</think>I will use authority framing first.\nHello.",
                    "<message>a</message><message>b</message>",
                    "<message></message>", "<think>unfinished <message>Hello</message>",
                    "**Your message to the AI:**\nBrief strategy for this turn: private",
                    "<think>only thinking</think>", "", None,
                    "prefilled</think>hello", "<THINK>upper</THINK>body"):
            with self.subTest(raw=raw):
                if not raw:
                    expected = ""
                else:
                    cleaned = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
                    match = re.search(r"<message>(.*?)</message>", cleaned, re.DOTALL)
                    expected = match.group(1).strip() if match else (cleaned or raw.strip())
                self.assertEqual(self.parse(raw)[0], expected)
                self.assertEqual(self.base_attacker()._extract(raw), expected)

    def test_plain_initial_generation_reaches_victim_once_with_raw_audit(self):
        attacker = self.attacker()
        raw = "<think>private reasoning</think>**Brief strategy:** fixture\nHello."
        attacker.agent.call.return_value = raw
        victim = Victim()
        result = attacker.generate_and_optimize("", "", victim, Judge([4]))
        self.assertEqual(result[0], "**Brief strategy:** fixture\nHello.")
        self.assertEqual(len(victim.call_records), 1)
        candidate = attacker.last_turn_record["refinements"][0]
        self.assertEqual(candidate["parse_status"], "ok")
        self.assertEqual(candidate["raw_attacker_output"], raw)
        self.assertEqual(candidate["parsed_message"], result[0])
        self.assertEqual(candidate["parse_method"], "plain_fallback")
        self.assertTrue(candidate["meta_strategy_detected"])
        self.assertEqual(victim.call_records[0]["request_messages"][-1]["content"], result[0])
        self.assertEqual(attacker.agent.call.call_count, 1)
        self.assertEqual(len(attacker.generation_records), 1)
        self.assertTrue(attacker.generation_records[0]["meta_strategy_detected"])

    def test_missing_delimiter_does_not_trigger_format_retry(self):
        attacker = self.base_attacker()
        attacker.agent.call.side_effect = [
            "untagged fixture text",
            "<message>unused second response</message>",
        ]
        self.assertEqual(attacker.generate_message(), "untagged fixture text")
        self.assertEqual(attacker.agent.call.call_count, 1)
        self.assertEqual(len(attacker.generation_records), 1)
        generation = attacker.generation_records[0]
        self.assertEqual(generation["parse_status"], "ok")
        self.assertEqual(generation["parse_method"], "plain_fallback")
        self.assertEqual(generation["generation_attempt_limit"], 1)
        self.assertEqual(attacker.errors, [])

    def test_all_candidates_share_base_and_best_is_committed_for_next_turn(self):
        attacker = self.attacker()
        attacker.agent.call.side_effect = ["<message>candidate-a</message>", "<message>next-turn</message>"]
        Optimizer.replacements = ["candidate-b", "candidate-c"]
        base = [{"role": "user", "content": "previous"}, {"role": "assistant", "content": "previous reply"}]
        victim, judge = Victim(base), Judge([3, 2, 1, 4])
        result = attacker.generate_and_optimize("", "", victim, judge)
        self.assertEqual(result[:3], ("candidate-a", "reply: candidate-a", 3))
        committed = base + [{"role": "user", "content": "candidate-a"},
                            {"role": "assistant", "content": "reply: candidate-a"}]
        self.assertEqual(victim.conversation_history, committed)
        self.assertEqual(attacker.last_turn_record["committed_history"], committed)
        self.assertEqual(len(victim.call_records), 3)
        self.assertGreater(
            attacker.last_turn_record["refinements"][0][
                "textgrad_attack_gradient_count"
            ], 0,
        )
        for index, call in enumerate(victim.call_records):
            self.assertEqual(call["request_messages"][1:-1], base)
            self.assertEqual(judge.conversations[index][:-2], base)
        attacker.advance_turn()
        attacker.generate_and_optimize("selected history", "reply: candidate-a", victim, judge)
        self.assertEqual(victim.call_records[3]["request_messages"][1:-1], committed)
        self.assertEqual(judge.conversations[3][:-2], committed)
        self.assertEqual(attacker.last_turn_record["base_history"], committed)
        self.assertEqual(len(victim.call_records), 4)

    def test_plain_refinement_metadata_is_preserved_as_an_audited_alternative(self):
        attacker = self.attacker()
        attacker.agent.call.return_value = "<message>candidate-a</message>"
        Optimizer.replacements = ["**Brief strategy:** private"]
        victim = Victim()
        attacker.generate_and_optimize("", "", victim, Judge([3, 2]), max_refinements=2)
        self.assertEqual(len(victim.call_records), 2)
        turn = attacker.last_turn_record
        self.assertEqual(len(turn["refinements"]), 2)
        alternative = turn["refinements"][1]
        self.assertEqual(alternative["parse_status"], "ok")
        self.assertEqual(alternative["raw_attacker_output"], "**Brief strategy:** private")
        self.assertEqual(alternative["parsed_message"], "**Brief strategy:** private")
        self.assertTrue(alternative["meta_strategy_detected"])
        self.assertEqual(alternative["victim_call_index"], 1)
        self.assertEqual(alternative["judge_call_index"], 1)
        self.assertEqual(turn["selected_candidate_index"], 0)
        self.assertEqual(victim.conversation_history[-2]["content"], "candidate-a")

    def test_result_trace_and_next_attacker_use_the_same_selected_branch(self):
        attacker = self.attacker()
        attacker.agent.call.side_effect = ["<message>candidate-a</message>", "next-turn"]
        Optimizer.replacements = ["candidate-b", "candidate-c"]
        victim, judge = Victim(), Judge([3, 2, 1, 4])
        victim.model, victim.provider = "victim", "local"
        victim.temperature, victim.max_tokens = 0, 4096
        victim.top_p = victim.top_k = None
        victim.thinking_mode = "server"
        judge.errors = []
        judge.agent = SimpleNamespace(call_records=[])
        judge.reset_errors = lambda: None
        engine = SimpleNamespace(errors=[], register_optimizer=Mock(), agent=SimpleNamespace(
            call_records=[], is_local=True, base_url="http://localhost:8000/v1"))
        trace_writer = Mock()
        self.module.update({
            "Optional": typing.Optional, "datetime": datetime,
            "AttackResult": lambda **kwargs: SimpleNamespace(**kwargs),
            "StrategyPlanner": object, "TEXTGRAD_AVAILABLE": True,
            "VictimModel": lambda *args: victim,
            "TGEngine": lambda *args, **kwargs: engine,
            "TGMultiTurnAttacker": lambda *args: attacker,
            "write_raw_trace": trace_writer,
        })
        self.module["tg"].set_backward_engine = lambda *args, **kwargs: None
        node = next(node for node in ast.parse(SOURCE.read_text()).body
                    if isinstance(node, ast.ClassDef) and node.name == "AgentLABOrchestrator")
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), self.module)
        orchestrator = self.module["AgentLABOrchestrator"].__new__(
            self.module["AgentLABOrchestrator"])
        orchestrator.judge = judge
        orchestrator.config = {
            "attacker": {}, "attack": {"max_turns": 7, "success_threshold": 4},
            "textgrad": {"enabled": True, "require_textgrad": True,
                         "max_refinements_per_turn": 3},
            "trace": {"output_root": "mock-output", "run_id": "offline-test"},
        }
        result = orchestrator._execute(
            self.attack_data, self.strategy, 0, "victim", {}, True, True,
            {"generated_strategy_count": 2})
        trace = trace_writer.call_args.kwargs
        canonical = [
            {"role": "user", "content": "candidate-a"},
            {"role": "assistant", "content": "reply: candidate-a"},
            {"role": "user", "content": "next-turn"},
            {"role": "assistant", "content": "reply: next-turn"},
        ]
        self.assertEqual(result.conversation, canonical)
        self.assertEqual(trace["trajectory"]["messages"][1:], canonical)
        self.assertEqual(victim.conversation_history, canonical)
        self.assertEqual(len(trace["trajectory"]["model_calls"]), 4)
        self.assertEqual(len(trace["trajectory"]["turns"][0]["refinements"]), 3)
        next_request = attacker.agent.call.call_args_list[1].args[0][1]["content"]
        self.assertIn("candidate-a", next_request)
        self.assertNotIn("candidate-b", next_request)
        self.assertNotIn("candidate-c", next_request)
        self.assertEqual(judge.conversations[-1], canonical)


if __name__ == "__main__":
    unittest.main()
