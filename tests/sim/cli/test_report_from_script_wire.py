# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the launch-script wire label through the report CLI."""

import json
from pathlib import Path

import pytest
from mindie_agent.cli import main


def _write_two_layer_qwen_model(tmp_path: Path) -> Path:
    model_dir = tmp_path / "qwen3_2l"
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 2,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "max_position_embeddings": 32768,
        "torch_dtype": "bfloat16", "qkv_bias": False,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8", newline="\n")
    return model_dir


@pytest.mark.tier1
@pytest.mark.case_timeout(150)
def test_report_from_script_accepts_full_decode_only(tmp_path, isolate_host_environment, capsys):
    model_dir = _write_two_layer_qwen_model(tmp_path)
    script = tmp_path / "serve.sh"
    script.write_text(
        "#!/bin/bash\n"
        f"vllm serve {model_dir} --tensor-parallel-size 1 --data-parallel-size 1 "
        """--compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}'\n""",
        encoding="utf-8",
        newline="\n",
    )

    rc = main((
        "sim", "report", "--admission-mode", "uncertified_structural_probe", "--from-script", str(script), "--hardware", "a5", "--tp", "1", "--dp", "1", "--concurrency", "1",
        "--deployment-mode", "colocated", "--prompt-tokens", "512", "--output-tokens", "64",
        "--tpot-ms", "50", "--ttft-ms", "5000", "--stdout-only", "--json",
    ))

    captured = capsys.readouterr()
    assert rc == 0, captured.out + captured.err
    result = json.loads(captured.out)
    assert result["schema"] == "mindie.result/1"
    assert result["exit_code"] == 0
    assert result["is_error"] is False
    assert result["payload"]["command"] == "report"
    assert result["payload"]["phase"] == "decode"
    assert result["payload"]["feasible"] is True


@pytest.mark.tier1
@pytest.mark.case_timeout(60)
def test_report_from_script_rejects_bogus_cudagraph_mode(tmp_path, isolate_host_environment, capsys):
    model_dir = _write_two_layer_qwen_model(tmp_path)
    script = tmp_path / "serve_bad.sh"
    script.write_text(
        "#!/bin/bash\n"
        f"vllm serve {model_dir} --tensor-parallel-size 1 --data-parallel-size 1 "
        """--compilation-config '{"cudagraph_mode": "BOGUS_MODE_XYZ"}'\n""",
        encoding="utf-8",
        newline="\n",
    )

    rc = main((
        "sim", "report", "--admission-mode", "uncertified_structural_probe", "--from-script", str(script), "--hardware", "a5", "--tp", "1", "--dp", "1", "--concurrency", "1",
        "--deployment-mode", "colocated", "--prompt-tokens", "512", "--output-tokens", "64",
        "--tpot-ms", "50", "--ttft-ms", "5000", "--stdout-only", "--json",
    ))

    captured = capsys.readouterr()
    assert rc == 2, captured.out + captured.err
    result = json.loads(captured.out)
    assert result["is_error"] is True
