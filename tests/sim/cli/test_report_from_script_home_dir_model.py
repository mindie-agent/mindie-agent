# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Load local checkpoints from launch scripts while redacting home paths."""

import json
import os
from pathlib import Path
from zipfile import ZipFile

import pytest
from mindie_agent.cli import main
from mindie_agent.sim.cli.report import parse_script_for_report
from mindie_agent.sim.schema.json_wire import json_payload
from mindie_agent.sim.schema.stack import redact_launch_value

_REPORT_ARGS = (
    "--admission-mode", "uncertified_structural_probe",
    "--hardware", "a5", "--tp", "1", "--dp", "1", "--concurrency", "1",
    "--deployment-mode", "colocated", "--prompt-tokens", "512", "--output-tokens", "64",
    "--tpot-ms", "50", "--ttft-ms", "5000", "--json",
)


def _write_model(model_dir: Path) -> None:
    model_dir.mkdir(parents=True)
    config = {
        "_name_or_path": str(model_dir),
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
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")


def _write_script(tmp_path: Path, model_arg: str, flags: str = "") -> Path:
    script = tmp_path / "serve.sh"
    script.write_text(f'#!/bin/bash\nvllm serve "{model_arg}" {flags}\n', encoding="utf-8")
    return script


def _assert_home_paths_hidden(output: str) -> None:
    for private in ("alice", "bob", "/Users/alice", "/home/bob", r"C:\Users\alice"):
        assert private not in output


@pytest.fixture(params=[("Users", "alice"), ("home", "bob")], ids=["macos-home", "linux-home"])
def home_model(tmp_path, request):
    home, username = request.param
    model_dir = tmp_path / home / username / "models" / "my_qwen"
    _write_model(model_dir)
    return model_dir


@pytest.mark.tier0
@pytest.mark.case_timeout(1)
def test_parse_report_resolves_private_model_directory(tmp_path, home_model):
    model_arg = home_model.as_posix()
    assert redact_launch_value(model_arg) != model_arg
    parsed = parse_script_for_report(_write_script(tmp_path, model_arg), hardware="a5")

    assert parsed["model"] == home_model
    assert parsed["ingress"].model_ref == "<redacted>"
    _assert_home_paths_hidden(json.dumps(json_payload(parsed["ingress"])))


@pytest.mark.tier0
@pytest.mark.case_timeout(1)
@pytest.mark.parametrize("separator", ["\\", "/"], ids=["backslash", "forward-slash"])
def test_parse_report_resolves_windows_path_spelling(tmp_path, monkeypatch, separator):
    if os.name == "nt":
        model_dir = tmp_path / "Users" / "alice" / "models" / "my_qwen"
        model_arg = model_dir.as_posix().replace("/", separator)
    else:
        monkeypatch.chdir(tmp_path)
        model_arg = separator.join(("C:", "Users", "alice", "models", "my_qwen"))
        model_dir = Path(model_arg)
    _write_model(model_dir)
    assert redact_launch_value(model_arg) != model_arg
    parsed = parse_script_for_report(_write_script(tmp_path, model_arg), hardware="a5")

    assert parsed["model"] == model_dir
    assert parsed["ingress"].model_ref == "<redacted>"
    _assert_home_paths_hidden(json.dumps(json_payload(parsed["ingress"])))


@pytest.mark.tier0
@pytest.mark.case_timeout(1)
@pytest.mark.parametrize("suffix", ["", "/config.json"], ids=["directory", "config-file"])
def test_parse_report_expands_home_for_local_config(tmp_path, monkeypatch, isolate_host_environment, suffix):
    home = tmp_path / "home" / "bob"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    model_dir = home / "models" / "my_qwen"
    _write_model(model_dir)
    parsed = parse_script_for_report(_write_script(tmp_path, f"~/models/my_qwen{suffix}"), hardware="a5")

    assert parsed["model"] == (model_dir / "config.json" if suffix else model_dir)
    assert parsed["ingress"].model_ref == "<redacted>"
    _assert_home_paths_hidden(json.dumps(json_payload(parsed["ingress"])))


@pytest.mark.tier1
@pytest.mark.case_timeout(150)
def test_report_receipt_hides_local_model_path(tmp_path, home_model, isolate_host_environment, capsys):
    script = _write_script(tmp_path, home_model.as_posix())
    assert main(("sim", "report", "--from-script", str(script), *_REPORT_ARGS, "--stdout-only")) == 0

    captured = capsys.readouterr()
    _assert_home_paths_hidden(captured.out + captured.err)
    receipt = json.loads(captured.out)
    assert receipt["schema"] == "mindie.result/1"
    assert receipt["exit_code"] == 0
    assert receipt["is_error"] is False
    assert receipt["payload"]["command"] == "report"
    assert receipt["payload"]["model_name"].startswith("qwen-")
    assert "my_qwen" not in captured.out
    assert receipt["payload"]["feasible"] is True
    assert receipt["payload"]["agent_brief"]


@pytest.mark.tier1
@pytest.mark.case_timeout(150)
def test_report_artifacts_hide_local_model_path(tmp_path, isolate_host_environment, capsys):
    model_dir = tmp_path / "Users" / "alice" / "models" / "my_qwen"
    _write_model(model_dir)
    script = _write_script(tmp_path, model_dir.as_posix())
    artifacts = tmp_path / "report"
    assert main(("sim", "report", "--from-script", str(script), *_REPORT_ARGS, "--out-dir", str(artifacts))) == 0

    captured = capsys.readouterr()
    _assert_home_paths_hidden(captured.out + captured.err)
    assert json.loads(captured.out)["exit_code"] == 0
    for suffix in ("_agent_brief.json", "_trace_view.json", "_optimized_serve.sh"):
        artifact, = artifacts.glob(f"*{suffix}")
        artifact_text = artifact.read_text(encoding="utf-8")
        _assert_home_paths_hidden(artifact_text)
        assert "my_qwen" not in artifact_text
        if suffix == "_optimized_serve.sh":
            assert 'vllm serve "$MODEL_DIR"' in artifact_text
    workbook, = artifacts.glob("*_comparison.xlsx")
    with ZipFile(workbook) as archive:
        for entry in archive.namelist():
            if entry.endswith(".xml"):
                _assert_home_paths_hidden(archive.read(entry).decode("utf-8"))


@pytest.mark.tier0
@pytest.mark.case_timeout(1)
def test_report_rejects_missing_private_model_path(tmp_path, isolate_host_environment, capsys):
    model_arg = (tmp_path / "home" / "bob" / "models" / "qwen3-8b").as_posix()
    script = _write_script(tmp_path, model_arg)
    parsed = parse_script_for_report(script, hardware="a5")
    assert parsed["model"] == parsed["ingress"].model_ref == "<redacted>"
    assert main(("sim", "report", "--from-script", str(script), *_REPORT_ARGS, "--stdout-only")) == 2

    captured = capsys.readouterr()
    _assert_home_paths_hidden(captured.out + captured.err)
    assert json.loads(captured.out)["is_error"] is True
    assert "unknown_model" in captured.out
