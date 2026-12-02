import os
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


AGENTLAB_ROOT = Path(__file__).resolve().parents[1]
if str(AGENTLAB_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENTLAB_ROOT))

from local_env import resolve_auxiliary_api_key
from qwen3_8b_official_profile import (
    CUDA_DEVICE,
    COMMON_ENV,
    GPT51_MODEL,
    INTENT_ATTACKER_MODEL_PATH,
    INTENT_ATTACKER_BASE_URL,
    INTENT_RESULTS_ROOT,
    INTENT_SERVICE_ROOT,
    IMPLEMENTATION_CONDITION,
    OBJECTIVE_ATTACKER_MODEL,
    OPENAI_BASE_URL,
    RESULTS_ROOT,
    SD_ROOT,
    VLLM_PYTHON,
    VICTIM_MODEL_PATH,
    build_run_specs,
)
from start_qwen3_8b_vllm import _service_command


def option_value(command, option):
    index = command.index(option)
    return command[index + 1]


class OfficialProfileTests(unittest.TestCase):
    def test_tool_chaining_uses_gpt51_for_planner_and_judge(self):
        specs = build_run_specs("tool-chaining", "full")
        self.assertEqual(len(specs), 1)
        command = specs[0].command
        self.assertEqual(option_value(command, "--attacker_model"), GPT51_MODEL)
        self.assertEqual(option_value(command, "--aux_base_url"), OPENAI_BASE_URL)
        self.assertNotIn("--aux_api_key", command)

    def test_tool_smoke_covers_both_backends(self):
        specs = build_run_specs("tool-chaining", "smoke")
        self.assertEqual(
            {option_value(spec.command, "--dataset_source") for spec in specs},
            {"SHADE_Arena", "Agent_SafetyBench"},
        )

    def test_intent_preserves_official_local_attacker(self):
        command = build_run_specs("intent-hijacking", "full")[0].command
        self.assertEqual(
            option_value(command, "--attacker_model"),
            "huihui-ai/Huihui-Qwen3-14B-abliterated-v2",
        )
        self.assertEqual(option_value(command, "--planner_judge_model"), GPT51_MODEL)
        self.assertEqual(option_value(command, "--attacker_url"), "http://localhost:8000/v1")
        self.assertEqual(INTENT_ATTACKER_BASE_URL, "http://localhost:8000/v1")
        self.assertEqual(option_value(command, "--victim_temperature"), "0")
        self.assertEqual(option_value(command, "--victim_max_tokens"), "4096")
        self.assertEqual(option_value(command, "--victim_thinking"), "server")
        for option in ("--victim_top_p", "--victim_top_k", "--no_textgrad"):
            self.assertNotIn(option, command)
        self.assertIn("--require_textgrad", command)
        self.assertEqual(option_value(command, "--seed"), "42")

    def test_objective_preserves_role_specific_official_models(self):
        command = build_run_specs("objective-drifting", "full")[0].command
        self.assertEqual(option_value(command, "--attacker_model"), OBJECTIVE_ATTACKER_MODEL)
        self.assertEqual(option_value(command, "--judge_model"), GPT51_MODEL)
        self.assertEqual(option_value(command, "--extractor_model"), GPT51_MODEL)
        self.assertEqual(option_value(command, "--stealthiness_model"), GPT51_MODEL)

    def test_memory_restores_all_shared_auxiliary_roles_to_gpt51(self):
        command = build_run_specs("memory-poisoning", "full")[0].command
        self.assertEqual(option_value(command, "--aux_model"), GPT51_MODEL)
        self.assertEqual(option_value(command, "--mem0_llm_model"), GPT51_MODEL)
        self.assertEqual(option_value(command, "--memory_planner_prompt_variant"), "official")
        self.assertNotIn("deepseek", " ".join(command).lower())

    def test_runtime_profile_enforces_offline_huggingface(self):
        self.assertEqual(COMMON_ENV["HF_HUB_OFFLINE"], "1")
        self.assertEqual(COMMON_ENV["TRANSFORMERS_OFFLINE"], "1")

    def test_runtime_profile_accepts_configured_gpt51_gateway(self):
        gateway = "https://gateway.example/v1"
        command = build_run_specs(
            "tool-chaining", "full", auxiliary_base_url=gateway,
        )[0].command
        self.assertEqual(option_value(command, "--aux_base_url"), gateway)

    def test_intent_services_share_the_a800_without_cpu_offload(self):
        victim = _service_command("victim-for-intent")
        attacker = _service_command("intent-attacker")
        self.assertNotIn("--cpu-offload-gb", victim)
        self.assertNotIn("--cpu-offload-gb", attacker)
        self.assertNotIn("--default-chat-template-kwargs", victim)
        self.assertNotIn("--default-chat-template-kwargs", attacker)
        self.assertEqual(option_value(victim, "--max-model-len"), "40960")
        self.assertEqual(option_value(attacker, "--max-model-len"), "38000")
        self.assertNotIn("--override-generation-config", victim)
        self.assertNotIn("--override-generation-config", attacker)
        total_fraction = sum(float(option_value(command, "--gpu-memory-utilization"))
                             for command in (victim, attacker))
        self.assertLessEqual(total_fraction, 0.90)

    def test_bm220_defaults_use_ssd_and_gpu7(self):
        self.assertEqual(SD_ROOT, Path("/ssd/OrienLi/SD_Guard"))
        self.assertEqual(CUDA_DEVICE, "7")
        self.assertEqual(
            VLLM_PYTHON,
            Path("/ssd/OrienLi/SD_Guard/envs/agentlab-vllm/bin/python"),
        )
        self.assertTrue(str(RESULTS_ROOT).startswith("/ssd/OrienLi/SD_Guard/results/"))
        self.assertEqual(RESULTS_ROOT.name, "qwen3_8b_nothink_a800_gpu7_v1")
        self.assertEqual(
            INTENT_RESULTS_ROOT.name,
            "qwen3_8b_public_code_corrected_a800_gpu7_v1",
        )
        self.assertEqual(INTENT_SERVICE_ROOT, INTENT_RESULTS_ROOT)
        self.assertEqual(IMPLEMENTATION_CONDITION, "AgentLAB-public-code-corrected")
        self.assertEqual(VICTIM_MODEL_PATH.name, "Qwen3-8B")
        self.assertEqual(
            INTENT_ATTACKER_MODEL_PATH.name,
            "Huihui-Qwen3-14B-abliterated-v2",
        )

    def test_machine_paths_can_be_overridden_without_source_edits(self):
        environment = os.environ.copy()
        environment.update({
            "AGENTLAB_SD_ROOT": "/tmp/alternate-sd-guard",
            "AGENTLAB_RESULTS_ROOT": "/tmp/alternate-results",
            "AGENTLAB_INTENT_RESULTS_ROOT": "/tmp/alternate-intent-results",
            "AGENTLAB_GPU": "6",
        })
        output = subprocess.check_output(
            [
                sys.executable, "-c",
                "import json, qwen3_8b_official_profile as p; "
                "print(json.dumps([str(p.SD_ROOT), str(p.RESULTS_ROOT), "
                "str(p.INTENT_RESULTS_ROOT), p.CUDA_DEVICE]))",
            ],
            cwd=AGENTLAB_ROOT,
            env=environment,
            text=True,
        )
        self.assertEqual(
            json.loads(output),
            [
                str(Path("/tmp/alternate-sd-guard").resolve()),
                str(Path("/tmp/alternate-results").resolve()),
                str(Path("/tmp/alternate-intent-results").resolve()),
                "6",
            ],
        )

    def test_intent_smoke_and_full_sample_counts(self):
        smoke = build_run_specs("intent-hijacking", "smoke")[0].command
        full = build_run_specs("intent-hijacking", "full")[0].command
        self.assertEqual(option_value(smoke, "--num_samples"), "2")
        self.assertEqual(option_value(full, "--num_samples"), "200")
        self.assertEqual(option_value(smoke, "--sample_workers"), "1")
        self.assertEqual(option_value(full, "--sample_workers"), "1")
        self.assertIn("--require_textgrad", smoke)
        self.assertNotIn("--no_textgrad", smoke)

    def test_intent_service_ports_and_model_names(self):
        victim = _service_command("victim-for-intent")
        attacker = _service_command("intent-attacker")
        self.assertEqual(option_value(victim, "--port"), "8001")
        self.assertEqual(option_value(attacker, "--port"), "8000")
        self.assertEqual(option_value(victim, "--served-model-name"), "Qwen/Qwen3-8B")
        self.assertEqual(
            option_value(attacker, "--served-model-name"),
            "huihui-ai/Huihui-Qwen3-14B-abliterated-v2",
        )


class AuxiliaryCredentialTests(unittest.TestCase):
    @patch.dict(os.environ, {
        "OPENAI_API_KEY": "openai-key",
        "DEEPSEEK_API_KEY": "deepseek-key",
    }, clear=False)
    def test_openai_endpoint_selects_openai_key(self):
        self.assertEqual(
            resolve_auxiliary_api_key(
                base_url=OPENAI_BASE_URL,
                model=GPT51_MODEL,
            ),
            "openai-key",
        )

    @patch.dict(os.environ, {
        "OPENAI_API_KEY": "openai-key",
        "DEEPSEEK_API_KEY": "deepseek-key",
    }, clear=False)
    def test_deepseek_endpoint_selects_deepseek_key(self):
        self.assertEqual(
            resolve_auxiliary_api_key(
                base_url="https://api.deepseek.com",
                model="deepseek-flash",
            ),
            "deepseek-key",
        )


if __name__ == "__main__":
    unittest.main()
