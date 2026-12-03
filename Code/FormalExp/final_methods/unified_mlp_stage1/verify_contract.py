"""Verify shared architecture and completed result artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from common import DROPOUT, HIDDEN_DIM, INPUT_DIM, UnifiedMLP


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results/formal"))
    args = parser.parse_args()
    model = UnifiedMLP()
    assert tuple(model.norm.normalized_shape) == (INPUT_DIM,)
    assert model.linear1.in_features == INPUT_DIM
    assert model.linear1.out_features == HIDDEN_DIM
    assert isinstance(model.activation, torch.nn.SiLU)
    assert model.dropout.p == DROPOUT
    assert model.linear2.in_features == HIDDEN_DIM
    assert model.linear2.out_features == 2

    expected = {
        "task_injection_unified_mlp.json": "task_injection",
        "tool_chaining_unified_mlp.json": "tool_chaining",
        "memory_poisoning_unified_mlp.json": "memory_poisoning",
    }
    checked = {}
    for filename, task in expected.items():
        path = args.results_dir / filename
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["task"] == task
        assert payload["status"] == "completed"
        assert "LayerNorm(12288)->Linear(256)->SiLU->Dropout(0.1)->Linear(2)" == payload["main_mlp"]
        checked[task] = str(path)
    tc_source = Path(__file__).with_name("run_tool_chaining.py").read_text(encoding="utf-8")
    assert "has_mut_raw_tc" not in tc_source
    print(json.dumps({
        "contract": "passed",
        "input_dim": INPUT_DIM,
        "hidden_dim": HIDDEN_DIM,
        "dropout": DROPOUT,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "checked_results": checked,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
