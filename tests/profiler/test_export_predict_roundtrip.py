# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for exported HCCL modes at the public CLI boundary."""

import json

import pytest
from mindie_agent.cli import main

pytestmark = pytest.mark.tier0

_CHIPS = (("Ascend950DT_9582", "A5"), ("Ascend910_9362", "A3"))


@pytest.fixture
def capture(tmp_path):
    data = {
        "graph_mode": "eager",
        "parallelism": dict.fromkeys(("tp", "dp", "ep", "pp", "cp", "pcp"), 1),
        "workload": {
            "batch_size": 1, "seq_len": 128, "decode_steps": 8,
            "prefix_len": 0, "phase": "decode",
        },
        "runtime": {
            "max_num_seqs": 1, "max_num_batched_tokens": 512,
            "max_model_len": 4096, "kv_block_size": 128, "enable_chunked_prefill": False,
        },
    }
    path = tmp_path / "run_meta.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _export_args(capture, chip, exported):
    return [
        "profiler", "export-sim-case", str(capture), "--model", "qwen3-8b",
        "--chip", chip, "--output", str(exported),
    ]


@pytest.mark.parametrize(("chip", "arch"), _CHIPS)
@pytest.mark.case_timeout(60)
def test_export_roundtrips_without_an_expansion_mode(capture, tmp_path, capsys, chip, arch):
    exported = tmp_path / "exported.json"
    assert main(_export_args(capture, chip, exported)) == 0
    summary = json.loads(capsys.readouterr().out)
    case = json.loads(exported.read_text(encoding="utf-8"))
    predict_args = ["sim", "predict-step", str(exported)]
    assert summary["stage_e_admission_mode"] == "uncertified_structural_probe"
    assert summary["stage_e_admission_mode"] == case["runtime"]["admission"]["stage_e_admission_mode"]
    assert summary["predict_step_args"] == ["--admission-mode", "uncertified_structural_probe"]
    assert main(predict_args) == 2
    assert "stage_e_certified_request_conflicts_with_probe_case" in capsys.readouterr().err
    predict_args += summary["predict_step_args"]
    assert main(predict_args) == 0
    assert capsys.readouterr().out

    metadata = case["runtime"]["metadata"]
    assert "hccl_op_expansion_mode" not in metadata
    assert "hccl_op_expansion_mode" not in metadata["bridge_summary"]["system"]
    assert metadata["profiler_provenance"]["hccl_op_expansion_mode"] == "unspecified"

    # Old exports carry this sentinel in the executable metadata.
    metadata["hccl_op_expansion_mode"] = " UnSpEcIfIeD "
    exported.write_text(json.dumps(case), encoding="utf-8")
    assert main(predict_args) == 0
    capsys.readouterr()

    metadata["hccl_op_expansion_mode"] = "BOGUS_MODE"
    exported.write_text(json.dumps(case), encoding="utf-8")
    assert main(predict_args) == 2
    assert f"hccl_op_expansion_mode_invalid:{arch}:BOGUS_MODE" in capsys.readouterr().err


def test_export_diagnostic_has_no_prediction_command(capture, tmp_path, capsys):
    exported = tmp_path / "diagnostic.json"
    assert main([*_export_args(capture, _CHIPS[0][0], exported), "--diagnostic"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["production_prediction"] is False
    assert "predict_step_args" not in summary


def test_export_omits_blank_capture_expansion_mode(capture, tmp_path):
    data = json.loads(capture.read_text(encoding="utf-8"))
    data["env"] = {"HCCL_OP_EXPANSION_MODE": " "}
    capture.write_text(json.dumps(data), encoding="utf-8")

    exported = tmp_path / "exported.json"
    assert main(_export_args(capture, _CHIPS[0][0], exported)) == 0
    metadata = json.loads(exported.read_text(encoding="utf-8"))["runtime"]["metadata"]
    assert "hccl_op_expansion_mode" not in metadata
    assert metadata["profiler_provenance"]["hccl_op_expansion_mode"] == "unspecified"


@pytest.mark.parametrize("mode", ("BOGUS_MODE", "BOGUS_AIV"))
def test_export_rejects_invalid_expansion_override(capture, tmp_path, capsys, mode):
    exported = tmp_path / "exported.json"
    assert main([*_export_args(capture, _CHIPS[0][0], exported), "--hccl-expansion-mode", mode]) == 2
    assert f"unknown_hccl_expansion_mode:{mode}" in capsys.readouterr().err
    assert not exported.exists()
