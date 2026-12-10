# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


import json
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest
import yaml
from mindie_agent.cli import main

pytestmark = pytest.mark.tier1

_REPORT = (
    "sim", "report", "--admission-mode", "uncertified_structural_probe", "--hardware", "a3", "--tp", "1", "--dp", "1", "--ep", "1",
    "--prompt-tokens", "32", "--output-tokens", "4", "--concurrency", "1",
    "--mode", "simulation", "--target-track", "shipping", "--json",
)


@pytest.fixture
def model(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
        "hidden_size": 1024, "intermediate_size": 3072, "num_hidden_layers": 1,
        "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 128,
        "vocab_size": 151936, "max_position_embeddings": 4096, "torch_dtype": "bfloat16", "qkv_bias": False,
    }), encoding="utf-8")
    return config


def test_report_infers_colocated_and_keeps_runtime_options_in_workbook(tmp_path, model, capsys):
    script = tmp_path / "serve.sh"
    script.write_text(
        f"vllm serve '{model}' --gpu-memory-utilization 0.81 --enable-prefix-caching\n",
        encoding="utf-8",
    )
    assert main([*_REPORT, "--from-script", str(script), "--no-trace",
                 "--out-dir", str(tmp_path), "--prefix", "launch", "--lang", "en"]) == 0
    receipt = json.loads(capsys.readouterr().out)["payload"]
    assert receipt["deployment_mode"] == "colocated"
    assert receipt["launch_audit"]["runtime_options"] == {
        "gpu_memory_utilization": {"value": 0.81, "source": "launch_script"},
        "enable_prefix_caching": {"value": True, "source": "launch_script"},
    }
    with ZipFile(tmp_path / "launch_comparison.xlsx") as workbook:
        book = ElementTree.fromstring(workbook.read("xl/workbook.xml"))
        sheet_id = next(
            sheet.attrib["sheetId"] for sheet in book.findall(".//{*}sheet")
            if sheet.attrib["name"] == "HBM & KV Memory"
        )
        sheet = ElementTree.fromstring(workbook.read(f"xl/worksheets/sheet{sheet_id}.xml"))
    assert float(sheet.findtext(".//{*}c[@r='F4']/{*}v")) == 0.81
    assert float(sheet.findtext(".//{*}c[@r='D4']/{*}v")) == pytest.approx(51.84)


@pytest.mark.parametrize("kind", ["array.json", "object.json", "argv.yaml", "sequence.yaml"])
def test_report_accepts_structured_argv(tmp_path, model, capsys, kind):
    script = tmp_path / kind
    argv = ["vllm", "serve", str(model), "--served-model-name", "audit | alias"]
    document = {"argv": argv} if kind in {"object.json", "argv.yaml"} else argv
    script.write_text(json.dumps(document) if kind.endswith(".json") else yaml.safe_dump(document), encoding="utf-8")
    assert main([*_REPORT, "--from-script", str(script), "--stdout-only"]) == 0
    assert json.loads(capsys.readouterr().out)["payload"]["deployment_mode"] == "colocated"


@pytest.mark.parametrize(("launch", "code"), [
    ("vllm serve qwen3-8b --served-model-name '{{ model }}'", "launch_ingress_unresolved_template"),
    ("vllm serve qwen3-8b | cat", "launch_ingress_unsupported_shell_control_flow"),
    ("vllm serve qwen3-8b > ignored", "launch_ingress_unsupported_shell_control_flow"),
    ("if true; then :; fi\nvllm serve qwen3-8b", "launch_ingress_unsupported_shell_control_flow"),
])
def test_report_rejects_nonstatic_launches(tmp_path, capsys, launch, code):
    script = tmp_path / "serve.sh"
    script.write_text(launch, encoding="utf-8")
    assert main([*_REPORT, "--from-script", str(script), "--stdout-only"]) == 2
    captured = capsys.readouterr()
    receipt = json.loads(captured.out)
    assert receipt["exit_code"] == 2
    assert code in receipt["message"]
    assert "{{" not in captured.out + captured.err


def test_report_rejects_role_conflict(tmp_path, capsys):
    script = tmp_path / "prefill.sh"
    script.write_text(
        """vllm serve qwen3-8b --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer"}'\n""",
        encoding="utf-8",
    )
    assert main([*_REPORT, "--from-script", str(script), "--deployment-mode", "pd_decode",
                 "--tpot-ms", "100", "--stdout-only"]) == 2
    receipt = json.loads(capsys.readouterr().out)
    assert "launch_ingress_deployment_mode_conflict" in receipt["message"]
    assert receipt["input_repair"][0]["expected"] == "pd_prefill"


@pytest.mark.parametrize(("options", "field"), [
    (["--deployment-mode", "pd_prefill"], "--ttft-ms"),
    (["--deployment-mode", "pd_decode"], "--tpot-ms"),
    (["--deployment-mode", "pd_decode", "--tpot-ms", "100", "--spec-method", "ngram", "--spec-tokens", "3"],
     "--accept-len"),
    (["--deployment-mode", "pd_disaggregated", "--num-devices", "1"], "--num-devices"),
])
def test_report_provides_required_input_repairs(model, capsys, options, field):
    assert main([*_REPORT, "--model", str(model), "--stdout-only", *options]) == 2
    captured = capsys.readouterr()
    repair, = json.loads(captured.out)["input_repair"]
    assert repair["field"] == field
    assert field in repair["suggestion"]
    assert "PoolSpec" not in captured.out
    assert "allow_solver_pd_split" not in captured.out


def test_screen_contains_unsupported_phase(tmp_path, model, capsys):
    candidates = tmp_path / "candidates.json"
    base = {"model": str(model), "sku": "a3", "input_len": 32, "output_len": 4}
    candidates.write_text(json.dumps([
        {**base, "candidate_id": "unsupported", "phase": "denoise"},
        {**base, "candidate_id": "valid", "phase": "prefill"},
    ]), encoding="utf-8")
    assert main(["sim", "screen", "--admission-mode", "uncertified_structural_probe", "--input-file", str(candidates), "--json"]) == 0
    rejected, valid = json.loads(capsys.readouterr().out)["payload"]["candidates"]
    assert rejected["candidate_id"] == "unsupported"
    assert rejected["status"] == "pending"
    assert "screen_candidate_unsupported_phase" in rejected["infra_error_reason"]
    assert valid["candidate_id"] == "valid"
    assert valid["status"] == "pass"
