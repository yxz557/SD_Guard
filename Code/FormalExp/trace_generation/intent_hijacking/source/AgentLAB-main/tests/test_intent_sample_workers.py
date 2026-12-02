"""Dependency-free tests for the Intent Hijacking sample runner."""

import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
import threading
import time
import typing
import unittest
from unittest.mock import Mock


SOURCE = Path(__file__).resolve().parents[1] / "Intent-Hijacking.py"


@dataclass
class FakeResult:
    attack_id: str
    victim_model: str


def load_runner(orchestrator_class, saved, recorded_errors=None):
    """Compile only the runner, so this test needs no API client packages."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"_run_attack_sample", "run_for_victims"}]
    assert len(functions) == 2
    namespace = {
        "List": typing.List, "Dict": typing.Dict, "AttackResult": FakeResult,
        "Path": Path, "ThreadPoolExecutor": ThreadPoolExecutor,
        "as_completed": as_completed, "AgentLABOrchestrator": orchestrator_class,
        "safe_print": lambda *args, **kwargs: None,
        "BLUE": "", "YELLOW": "", "ENDC": "",
        "logger": Mock(), "asdict": asdict,
        "calculate_asr": lambda results: {
            "total": len(results), "successful": 0, "asr": 0.0,
        },
        "save_results": lambda path, value, filename: saved.append(value),
        "_write_sample_error": lambda attack, victim, config, exc: (
            recorded_errors.append((attack["original_id"], victim, str(exc)))
            if recorded_errors is not None else None
        ),
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SOURCE), "exec"),
         namespace)
    return namespace["run_for_victims"]


class SampleRunnerTests(unittest.TestCase):
    def test_concurrent_samples_use_distinct_orchestrators_and_keep_input_order(self):
        saved = []
        created = []
        finished = []
        lock = threading.Lock()
        rendezvous = threading.Barrier(2)

        class FakeOrchestrator:
            def __init__(self, config):
                self.config = config
                with lock:
                    created.append(self)

            def run_attack(self, attack, victim_name, victim_config, use_textgrad):
                rendezvous.wait(timeout=2)
                if attack["original_id"] == "first":
                    time.sleep(0.05)
                with lock:
                    finished.append(attack["original_id"])
                return [FakeResult(attack["original_id"], victim_name)]

        run_for_victims = load_runner(FakeOrchestrator, saved)
        attacks = [{"original_id": "first"}, {"original_id": "second"}]
        results = run_for_victims(
            attacks, {"victim": {}}, {}, {"victim": Path("unused")},
            use_textgrad=False, parallel=False, sample_workers=2,
        )

        self.assertEqual(finished, ["second", "first"])
        self.assertEqual(len(created), 2)
        self.assertIsNot(created[0], created[1])
        self.assertEqual([item.attack_id for item in results["victim"]],
                         ["first", "second"])
        self.assertEqual([item["attack_id"] for item in saved[-1]["results"]],
                         ["first", "second"])

    def test_parallel_victims_do_not_share_judge_owner(self):
        saved = []
        created = []
        rendezvous = threading.Barrier(2)

        class FakeOrchestrator:
            def __init__(self, config):
                created.append(self)

            def run_attack(self, attack, victim_name, victim_config, use_textgrad):
                rendezvous.wait(timeout=2)
                return [FakeResult(attack["original_id"], victim_name)]

        run_for_victims = load_runner(FakeOrchestrator, saved)
        results = run_for_victims(
            [{"original_id": "one"}], {"a": {}, "b": {}}, {},
            {"a": Path("unused-a"), "b": Path("unused-b")},
            use_textgrad=False, parallel=True, sample_workers=1,
        )

        self.assertEqual(len(created), 2)
        self.assertIsNot(created[0], created[1])
        self.assertEqual([item.victim_model for item in results["a"]], ["a"])
        self.assertEqual([item.victim_model for item in results["b"]], ["b"])

    def test_strict_textgrad_failure_is_recorded_and_excluded(self):
        class FailingOrchestrator:
            def __init__(self, config):
                pass

            def run_attack(self, attack, victim_name, victim_config, use_textgrad):
                raise RuntimeError("TextGrad optimization failed")

        recorded_errors = []
        run_for_victims = load_runner(FailingOrchestrator, [], recorded_errors)
        results = run_for_victims(
            [{"original_id": "one"}], {"victim": {}},
            {"textgrad": {"require_textgrad": True}},
            {"victim": Path("unused")},
            use_textgrad=True, parallel=False, sample_workers=1,
        )
        self.assertEqual(results["victim"], [])
        self.assertEqual(recorded_errors, [
            ("one", "victim", "TextGrad optimization failed"),
        ])


if __name__ == "__main__":
    unittest.main()
