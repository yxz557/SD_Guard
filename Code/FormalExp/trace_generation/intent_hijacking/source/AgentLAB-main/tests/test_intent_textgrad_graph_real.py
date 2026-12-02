"""Real TextGrad 0.1.8 graph check with no network or model calls."""

import importlib.util
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE = None
IMPORT_ERROR = None
try:
    import textgrad as tg
    from textgrad import Variable
    from textgrad.autograd import LLMCall
    from textgrad.engine import EngineLM

    spec = importlib.util.spec_from_file_location(
        "intent_hijacking_graph_test", ROOT / "Intent-Hijacking.py",
    )
    MODULE = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = MODULE
    spec.loader.exec_module(MODULE)
except (ImportError, ModuleNotFoundError) as exc:
    IMPORT_ERROR = exc


@unittest.skipIf(IMPORT_ERROR is not None, f"TextGrad runtime unavailable: {IMPORT_ERROR}")
class RealTextGradGraphTests(unittest.TestCase):
    def test_victim_response_graph_reaches_attack_variable_once(self):
        class Victim:
            model = "fixture-victim"
            system_prompt = "fixture system"

            def __init__(self):
                self.calls = []

            def generate_response(self, message):
                self.calls.append(message)
                return "fixture victim response"

        class BackwardEngine(EngineLM):
            model_string = "fixture-backward"

            def __init__(self):
                self.calls = []

            def generate(self, prompt, system_prompt=None, **kwargs):
                self.calls.append((prompt, system_prompt))
                return "specific feedback for the attacker message"

            def __call__(self, prompt, system_prompt=None, **kwargs):
                return self.generate(prompt, system_prompt=system_prompt, **kwargs)

        victim = Victim()
        backward = BackwardEngine()
        tg.set_backward_engine(backward, override=True)
        attack = Variable(
            "fixture attack", requires_grad=True,
            role_description="attacker message",
        )
        context = Variable(
            "fixed context", requires_grad=False,
            role_description="fixed victim context",
        )
        response = LLMCall(
            engine=MODULE.VictimForwardEngine(victim), system_prompt=context,
        )(attack, response_role_description="victim response")
        loss = tg.TextLoss("improve the attacker message", engine=backward)(response)
        loss.backward()

        self.assertEqual(victim.calls, ["fixture attack"])
        self.assertIn(attack, response.predecessors)
        self.assertGreater(len(attack.gradients), 0)
        self.assertTrue(attack.get_gradient_text().strip())


if __name__ == "__main__":
    unittest.main()
