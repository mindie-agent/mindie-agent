# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for the standalone Wave-12 model catalog."""

import json

import pytest
from mindie_agent.integrations.profiler_adapter import _sim_export_services
from mindie_agent.profiler import sim_export
from mindie_agent.profiler.sim_export.sim_bridge import export_sim_case
from mindie_agent.profiler.sim_export.sim_bridge_catalog import resolve_sim_model_key
from mindie_agent.profiler.sources.events import ProfilerUsageError
from mindie_agent.sim.prediction.structure import parse_case

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize("model", [
    "qwen3.8-flash-next",
    "glm-5.3-flash",
    "kimi-k3",
    "kimi-k3.1",
    "glm-5.3",
])
@pytest.mark.parametrize("suffix", ["", "-w8a8", "_W4A8_DYNAMIC"])
def test_standalone_model_catalog(model: str, suffix: str) -> None:
    assert sim_export.current_sim_export_services() is None
    assert resolve_sim_model_key(f"{model}{suffix}") == model


@pytest.mark.parametrize(("model", "expected"), [
    ("kimi-k3.1-pro-w4a8-mxfp", "kimi-k3.1"),
    ("deepseek-v4-flash", "deepseek-v4-flash-0731"),
    ("deepseek-v3.2-prune-3l", "deepseek-v3.2-prune-3l"),
    ("synth-qwen3.8-flash-next-w8a8-l2-e8-k2", "qwen3.8-flash-next"),
])
def test_standalone_alias_and_cell_spellings(model: str, expected: str) -> None:
    assert resolve_sim_model_key(model) == expected


def _declared_capture():
    return {"run_meta": {
        "graph_mode": "eager",
        "parallel": {"tp": 1, "dp": 1, "ep": 1, "pp": 1, "cp": 1, "pcp": 1},
        "workload": {"batch_size": 1, "prompt_len": 128, "output_len": 8, "prefix_len": 0, "phase": "decode"},
        "runtime": {"max_model_len": 256, "max_num_seqs": 4, "max_num_batched_tokens": 256,
                    "kv_block_size": 128, "enable_chunked_prefill": True},
    }}


def test_export_custom_model_with_config(tmp_path) -> None:
    config = {
        "model_type": "llama",
        "torch_dtype": "bfloat16",
        "hidden_size": 1024,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "num_hidden_layers": 6,
        "intermediate_size": 2816,
        "vocab_size": 32000,
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"text_config": config}), encoding="utf-8")

    with sim_export.use_sim_export_services(_sim_export_services()):
        case = export_sim_case(
            _declared_capture(), chip="a3", model="my-private-checkpoint", model_config=config_path,
        )
    parsed = parse_case(case)
    assert parsed.model.layers == 6
    assert parsed.model.hidden_size == 1024
    assert (
        case["runtime"]["metadata"]["profiler_provenance"]["extracted_model"]
        == "my-private-checkpoint"
    )


@pytest.mark.parametrize("model", ["bogus-wave12-model", "kimi-k3.11-w8a8"])
def test_unknown_models_fail_closed(model: str) -> None:
    with pytest.raises(ProfilerUsageError, match="unsupported or unrecognized model"):
        resolve_sim_model_key(model)
    with pytest.raises(ProfilerUsageError, match="unsupported or unrecognized model"):
        export_sim_case({}, model=model, diagnostic=True)
    with pytest.raises(ProfilerUsageError, match="unsupported or unrecognized model"):
        export_sim_case({}, model=model, model_config={"hidden_size": 1024}, diagnostic=True)


@pytest.mark.parametrize("phantom_model", ["llama-3.1-8b-missing", "qwen3-14b"])
def test_phantom_aliases_without_model_config_fail_closed_and_pass_with_config(
    tmp_path, phantom_model: str
) -> None:
    with pytest.raises(ProfilerUsageError, match="unsupported or unrecognized model"):
        resolve_sim_model_key(phantom_model)
    with pytest.raises(ProfilerUsageError, match="unsupported or unrecognized model"):
        export_sim_case({}, model=phantom_model, diagnostic=True)

    config = {
        "model_type": "llama",
        "torch_dtype": "bfloat16",
        "hidden_size": 1024,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "num_hidden_layers": 6,
        "intermediate_size": 2816,
        "vocab_size": 32000,
    }
    config_path = tmp_path / f"{phantom_model}.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with sim_export.use_sim_export_services(_sim_export_services()):
        case = export_sim_case(_declared_capture(), chip="a3", model=phantom_model, model_config=config_path)
    assert parse_case(case).model.layers == 6
    assert case["runtime"]["metadata"]["profiler_provenance"]["extracted_model"] == phantom_model
