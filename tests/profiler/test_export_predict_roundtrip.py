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
    predict_args = ["sim", "predict", "--step", "--from-script", str(exported)]
    assert summary["stage_e_admission_mode"] == "uncertified_structural_probe"
    assert summary["stage_e_admission_mode"] == case["runtime"]["admission"]["stage_e_admission_mode"]
    assert summary["predict_step_args"] == ["--admission-tier", "structural_probe"]
    assert main(predict_args) == 2
    assert "stage_e_certified_request_conflicts_with_probe_case" in capsys.readouterr().err
    predict_args += summary["predict_step_args"]
    assert main([*predict_args, "--format", "json"]) == 0
    prediction = json.loads(capsys.readouterr().out)
    assert prediction["schema"] == "mindie-sim.predict-step/2"
    assert prediction["phase"] == "decode"
    assert prediction["calibration"]["sku"] == chip
    assert prediction["admission_tier"] == "structural_probe"
    assert prediction["span_ns"] > 0

    metadata = case["runtime"]["metadata"]
    assert "hccl_op_expansion_mode" not in metadata
    assert "hccl_op_expansion_mode" not in metadata["bridge_summary"]["system"]
    assert metadata["profiler_provenance"]["hccl_op_expansion_mode"] == "unspecified"

    # Old exports carry this sentinel in the executable metadata.
    metadata["hccl_op_expansion_mode"] = " UnSpEcIfIeD "
    exported.write_text(json.dumps(case), encoding="utf-8")
    assert main([*predict_args, "--format", "json"]) == 0
    replay = json.loads(capsys.readouterr().out)
    assert replay["digests"]["realized_execution_sha256"] == prediction["digests"]["realized_execution_sha256"]
    assert replay["span_ns"] == prediction["span_ns"]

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


@pytest.mark.parametrize("options, reason", [
    (["--phase", "prefill"], "profiler_step_phase_mismatch"),
    (["--tp", "4"], "profiler_step_incompatible_options:tp"),
])
def test_step_replay_rejects_geometry_overrides(capture, tmp_path, capsys, options, reason):
    exported = tmp_path / "exported.json"
    assert main(_export_args(capture, _CHIPS[0][0], exported)) == 0
    capsys.readouterr()
    assert main([
        "sim", "predict", "--step", "--from-script", str(exported), "--json",
        "--admission-tier", "structural_probe", *options,
    ]) == 2
    error = json.loads(capsys.readouterr().out)
    assert error["error_code"] == "INVALID_ARGUMENTS"
    assert reason in error["message"]


def test_c7_runtime_aliases_preserve_the_source_and_reject_conflicts(capture, tmp_path):
    from mindie_agent.integrations.profiler_adapter import canonical_profiler_case
    from mindie_agent.sim.agent import read_profiler_case

    exported = tmp_path / "case.json"
    assert main(_export_args(capture, "Ascend910_9362", exported)) == 0
    raw = json.loads(exported.read_text(encoding="utf-8"))
    runtime = raw["runtime"]
    runtime["metadata"].update(hccl_op_expansion_mode="AIV", draft_max_model_len=4096)
    canonical = canonical_profiler_case(raw)
    replay = read_profiler_case(canonical)
    assert replay.runtime.environment_declaration.expansion_mode == "AIV"
    assert replay.runtime.speculative_input.draft_max_model_len == 4096
    assert replay.runtime.profiler_provenance.present
    assert "expansion_mode" not in runtime["environment"]
    assert "draft_max_model_len" not in runtime["speculative_input"]
    runtime["environment"]["expansion_mode"] = "HOST"
    with pytest.raises(ValueError, match="conflicting_profiler_expansion_modes"):
        canonical_profiler_case(raw)
    runtime["metadata"]["hccl_op_expansion_mode"] = " UnSpEcIfIeD "
    assert canonical_profiler_case(raw)["runtime"]["environment"]["expansion_mode"] == "HOST"
    runtime["speculative_input"]["draft_max_model_len"] = 8192
    with pytest.raises(ValueError, match="conflicting_profiler_draft_max_model_len"):
        canonical_profiler_case(raw)


def test_c7_preserves_split_step_geometry_and_rejects_inconsistent_evidence(capture, tmp_path):
    from mindie_agent.integrations.profiler_adapter import canonical_profiler_case
    from mindie_agent.sim.agent import read_profiler_case
    from mindie_agent.sim.schema.step import ProfileStepEvidence, resolve_step_request

    exported = tmp_path / "case.json"
    assert main(_export_args(capture, "Ascend910_9362", exported)) == 0
    raw = json.loads(exported.read_text(encoding="utf-8"))
    runtime = raw["runtime"]
    declared = runtime.pop("profiler_provenance")
    legacy = runtime["metadata"]
    assert "profile_step" not in legacy["profiler_provenance"]
    replay = read_profiler_case(canonical_profiler_case(raw))
    evidence = ProfileStepEvidence.from_software(replay.runtime)
    selected = resolve_step_request(replay, evidence=evidence)
    assert selected.request.phase == "decode"
    assert selected.request.context == 128
    assert [(v.request_id, v.context) for v in selected.request.requests] == [
        (legacy["profile_step"]["sequences"][0]["request_id"], 128),
    ]
    assert "profiler_provenance" not in runtime
    assert "profile_step" not in legacy["profiler_provenance"]
    runtime["profiler_provenance"] = declared
    legacy["profile_step"]["context_tokens"] = 129
    with pytest.raises(ValueError, match="conflicting_profiler_provenance:profile_step"):
        canonical_profiler_case(raw)
    legacy["profile_step"]["context_tokens"] = 128
    legacy["profiler_provenance"]["no_forward_latency_leakage"] = False
    with pytest.raises(ValueError, match="conflicting_profiler_provenance:no_forward_latency_leakage"):
        canonical_profiler_case(raw)


@pytest.mark.parametrize("flags", [
    ["--cp", "1", "--dcp", "2"],
    ["--dcp=1", "--cp=2"],
])
def test_profiler_export_rejects_conflicting_cp_aliases_before_writing(capture, tmp_path, capsys, flags):
    exported = tmp_path / "case.json"
    assert main([*_export_args(capture, _CHIPS[0][0], exported), *flags]) == 2
    assert "cp_dcp_conflict" in capsys.readouterr().err
    assert not exported.exists()


def test_profiler_export_accepts_matching_cp_and_preserves_diagnostic_flags(capture, tmp_path, capsys):
    exported = tmp_path / "case.json"
    args = [*_export_args(capture, _CHIPS[0][0], exported), "--cp", "1", "--dcp=1", "--no-async-scheduling"]
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["predict_step_args"] == ["--admission-tier", "structural_probe"]
    assert summary["hardware"] == _CHIPS[0][0]
    assert summary["model"] == "qwen3-8b"
    document = json.loads(exported.read_text(encoding="utf-8"))
    assert document["runtime"]["async_scheduling"] is False
    assert document["runtime"]["parallel"]["cp"] == 1


def test_profiler_stdout_export_is_the_case_without_a_receipt(capture, capsys):
    args = ["profiler", "export-sim-case", str(capture), "--model", "qwen3-8b", "--chip", _CHIPS[0][0]]
    assert main(args) == 0
    case = json.loads(capsys.readouterr().out)
    assert set(case) == {"machine", "model", "runtime", "workload", "slo"}
    assert case["runtime"]["admission"]["production_prediction"] is True
