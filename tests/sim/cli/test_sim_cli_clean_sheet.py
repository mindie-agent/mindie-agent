# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""End-to-end clean-sheet tests for ``mindie sim`` CLI (zero mocks, real Engine)."""

from __future__ import annotations

import csv
import gc
import json
from pathlib import Path

import pytest
from mindie_agent.cli.main import main as root_cli_main
from mindie_agent.sim.__main__ import main as sim_module_main
from mindie_agent.sim.cli import SIM_SUBCOMMANDS, SimCliArgs, _main
from mindie_agent.sim.cli import main as sim_cli_main

pytestmark = pytest.mark.tier1


def _write_serve_sh(tmp_path: Path) -> Path:
    script = tmp_path / "serve.sh"
    script.write_text(
        "#!/usr/bin/env bash\n"
        "export HCCL_OP_EXPANSION_MODE=AIV\n"
        "export TASK_QUEUE_ENABLE=2\n"
        "vllm serve qwen3-32b \\\n"
        "  --tensor-parallel-size 1 \\\n"
        "  --data-parallel-size 1 \\\n"
        "  --max-model-len 8192 \\\n"
        "  --compilation-config '{\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}' \\\n"
        "  --custom-telemetry-probe 42\n",
        encoding="utf-8",
    )
    return script


def test_catalog_models_hardware_and_entry_lookup(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = sim_cli_main(["catalog", "qwen3-32b", "--format", "json"])
    assert rc == 0
    entry = json.loads(capsys.readouterr().out)
    assert entry["kind"] == "model"
    assert entry["name"] == "qwen3-32b"
    assert entry["layers"] == 64

    out_md = tmp_path / "catalog.md"
    rc = sim_cli_main(["catalog", "--hardware", "--quant", "--format", "md", "--out", str(out_md)])
    assert rc == 0
    stdout_md = capsys.readouterr().out
    assert "Hardware SKUs" in stdout_md
    assert "Quantization Presets" in stdout_md
    assert out_md.read_text(encoding="utf-8").strip() == stdout_md.strip()

    rc = root_cli_main(["sim", "catalog", "Ascend950DT_9582", "--json"])
    assert rc == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["schema"] == "mindie.result/1"
    assert envelope["outcome"] == "succeeded"
    assert envelope["payload"]["sku"] == "Ascend950DT_9582"
    assert envelope["payload"]["architecture"] == "A5"


def test_graph_collection_policy_is_confined_to_the_standalone_cli() -> None:
    from mindie_agent.sim.sweep.mapreduce import _WORKER_GC_THRESHOLDS

    argv = ["predict", "--model", "qwen3-32b", "--hardware", "a5", "--layers", "2", "--step"]
    previous = gc.get_threshold()
    observed = []

    def inspect_policy(_args: SimCliArgs) -> None:
        observed.append(gc.get_threshold())
        raise InterruptedError("preflight interrupted")

    for standalone in (True, False):
        with pytest.raises(InterruptedError, match="preflight interrupted"):
            _main(argv, standalone=standalone, preflight=inspect_policy)
        assert gc.get_threshold() == previous
    expected = _WORKER_GC_THRESHOLDS if gc.isenabled() and previous[0] else previous
    assert observed == [expected, previous]


def test_predict_step_and_service_formats_and_badge(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = sim_cli_main([
        "predict", "--model", "qwen3-32b", "--hardware", "a5",
        "--layers", "2", "--bs", "2", "--ctx", "128", "--step",
    ])
    assert rc == 0
    text_out = capsys.readouterr().out
    first_line = text_out.splitlines()[0]
    assert first_line.startswith("[SKU:Ascend950DT_9582 |")
    assert "[DEGRADED:" in first_line
    assert "[UNCONSUMED_FLAGS:0]" in first_line
    assert "Step:" in text_out
    assert "Memory:" in text_out

    svc_out = tmp_path / "service.json"
    rc = sim_cli_main([
        "predict", "--model", "qwen3-32b", "--hardware", "a5",
        "--layers", "2", "--prompt-tokens", "128", "--output-tokens", "16",
        "--concurrency", "2", "--service", "--format", "json", "--out", str(svc_out),
    ])
    assert rc == 0
    svc_doc = json.loads(capsys.readouterr().out)
    assert svc_doc["schema"] == "mindie-sim.predict-service/2"
    assert svc_doc["mode"] == "service"
    assert svc_doc["ttft_ms"] > 0.0
    assert svc_doc["tpot_ms"] > 0.0
    assert svc_doc["throughput_tokens_per_s"] > 0.0
    assert json.loads(svc_out.read_text(encoding="utf-8")) == svc_doc


def test_serve_sh_three_step_loop_explain_predict_compare(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    serve_sh = _write_serve_sh(tmp_path)

    # Step 1: explain --from-script serve.sh (surfaces unconsumed flag alert on line 1)
    rc = sim_cli_main([
        "explain", "--from-script", str(serve_sh), "--hardware", "a5",
        "--layers", "2", "--bs", "2", "--ctx", "128",
        "--bottleneck", "hbm_shared",
    ])
    assert rc == 0
    explain_text = capsys.readouterr().out
    line1 = explain_text.splitlines()[0]
    assert "[SKU:Ascend950DT_9582 |" in line1
    assert "[UNCONSUMED_FLAGS:1 --custom-telemetry-probe]" in line1
    assert "Backward[bottleneck:hbm_shared]" in explain_text

    # Step 2: predict --from-script serve.sh --format json
    rc = sim_cli_main([
        "predict", "--from-script", str(serve_sh), "--hardware", "a5",
        "--layers", "2", "--bs", "2", "--ctx", "128", "--format", "json",
    ])
    assert rc == 0
    pred_doc = json.loads(capsys.readouterr().out)
    assert pred_doc["span_ns"] > 0
    assert "--custom-telemetry-probe" in pred_doc["unconsumed_flags"]

    # Step 3: compare --from-script serve.sh with two arms + combined hypothesis
    rc = sim_cli_main([
        "compare", "--from-script", str(serve_sh), "--hardware", "a5",
        "--layers", "2", "--bs", "2", "--ctx", "128",
        "--arm", "eager:opt.graph_capture=eager",
        "--arm", "w8a8:opt.quant=w8a8",
        "--combine", "eager_w8a8:eager+w8a8",
        "--format", "json",
    ])
    assert rc == 0
    cmp_doc = json.loads(capsys.readouterr().out)
    assert cmp_doc["schema"] == "mindie-sim.compare/2"
    assert cmp_doc["baseline_span_ns"] == pred_doc["span_ns"]
    arm_ids = [arm["arm_id"] for arm in cmp_doc["arms"]]
    assert arm_ids == ["eager", "w8a8", "eager_w8a8"]
    assert all(arm["admission_tier"] == "counterfactual_hypothesis" for arm in cmp_doc["arms"])


def test_explain_against_trace_and_reconcile_csv(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    trace_csv = tmp_path / "kernel_details.csv"
    with trace_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Name", "Type", "Stream Id", "Duration(us)"])
        writer.writerow(["aclnnRmsNorm", "RmsNorm", "0", "4.5"])
        writer.writerow(["UnexpectedExtraKernel", "UnexpectedExtraKernel", "0", "9.0"])

    rc = sim_cli_main([
        "explain", "--model", "qwen3-32b", "--hardware", "a5",
        "--layers", "2", "--bs", "1", "--ctx", "128",
        "--against-trace", str(trace_csv), "--format", "json",
    ])
    assert rc == 0
    exp_doc = json.loads(capsys.readouterr().out)
    assert exp_doc["trace_diff"] is not None
    assert exp_doc["trace_diff"]["exact_order_match"] is False
    assert exp_doc["trace_diff"]["first_divergence_index"] == 0

    rc = sim_cli_main([
        "reconcile", "--model", "qwen3-32b", "--hardware", "a5",
        "--layers", "2", "--bs", "1", "--ctx", "128",
        "--trace", str(trace_csv),
    ])
    assert rc == 0
    rec_text = capsys.readouterr().out
    assert "TraceDiff[DIVERGED@0]" in rec_text


def test_sweep_and_calibrate_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    rc = sim_cli_main([
        "sweep", "--model", "qwen3-32b", "--hardware", "a5",
        "--layers", "2", "--ctx", "128", "--batch-grid", "1,2", "--format", "json",
    ])
    assert rc == 0
    sw_doc = json.loads(capsys.readouterr().out)
    assert sw_doc["schema"] == "mindie-sim.sweep/2"
    assert sw_doc["candidate_count"] == 2
    assert len(sw_doc["pareto_labels"]) == 2

    rc = sim_cli_main(["calibrate", "--sku", "Ascend950DT_9582", "--format", "json"])
    assert rc == 0
    cal_doc = json.loads(capsys.readouterr().out)
    assert cal_doc["schema"] == "mindie-sim.calibrate-status/2"
    assert len(cal_doc["skus"]) == 1
    assert cal_doc["skus"][0]["sku"] == "Ascend950DT_9582"
    assert cal_doc["skus"][0]["total_primitives"] == 20


def test_diagnostic_errors_provide_actionable_suggested_fixes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Missing spec
    rc = sim_cli_main(["predict"])
    assert rc == 2
    err_text = capsys.readouterr().err
    assert "SIM_CLI_MISSING_SPEC" in err_text
    assert "Suggested fix:" in err_text

    # 2. Retired historical field name redirects to canonical SimulationSpec path
    rc = sim_cli_main([
        "predict", "--model", "qwen3-32b", "--hardware", "a5",
        "--override", "enable_fused_mc2=2",
    ])
    assert rc == 2
    err_retired = capsys.readouterr().err
    assert "SIM_SPEC_RETIRED_FIELD_NAME" in err_retired
    assert "opt.fused_mc2" in err_retired

    # 3. Unknown field reports close-match / canonical suggestion in JSON format
    rc = sim_cli_main([
        "predict", "--model", "qwen3-32b", "--hardware", "a5",
        "--override", "opt.bogus_knob=1", "--format", "json",
    ])
    assert rc == 2
    err_json = json.loads(capsys.readouterr().out)
    assert err_json["error"] is True
    assert err_json["code"] == "SIM_SPEC_UNKNOWN_FIELD"
    assert err_json["suggested_fix"]

    # 4. Zero-execution shell guard rejects command substitution
    evil_sh = tmp_path / "evil.sh"
    evil_sh.write_text("vllm serve qwen3-32b --quantization $(id)\n", encoding="utf-8")
    rc = sim_cli_main(["explain", "--from-script", str(evil_sh)])
    assert rc == 2
    err_evil = capsys.readouterr().err
    assert "SIM_LAUNCH_DYNAMIC_SHELL_FORBIDDEN" in err_evil


def test_schema_and_module_entrypoint_cover_all_seven_subcommands(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = sim_module_main(["--schema"])
    assert rc == 0
    root_schema = json.loads(capsys.readouterr().out)
    assert root_schema["schema"] == "mindie-cli-schema/1"
    assert sorted(root_schema["subcommands"]) == sorted(SIM_SUBCOMMANDS)

    for sub in SIM_SUBCOMMANDS:
        rc = root_cli_main(["sim", sub, "--schema"])
        assert rc == 0
        leaf_schema = json.loads(capsys.readouterr().out)
        assert leaf_schema["schema"] == "mindie-cli-schema/1"
        assert leaf_schema["command"].endswith(sub)


def test_explain_opportunities_surfaces_op_physics_pipes_and_fusion_boundaries(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    rc = sim_cli_main([
        "explain", "--model", "qwen4-35b-a3b", "--hardware", "a5",
        "--tp", "1", "--dp", "1", "--ep", "1", "--quant", "w4a8_dynamic",
        "--layers", "2", "--bs", "56", "--ctx", "128000", "--phase", "decode",
        "--admission-tier", "structural_probe", "--opportunities", "--format", "json",
    ])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["schema"] == "mindie-sim.explain/2"

    op_physics = doc["op_physics"]
    assert len(op_physics) >= 5
    by_key = {(row["family"], row["symbol"]): row for row in op_physics}
    assert by_key[("grouped_gemm", "aclnnGroupedMatmulV4")]["diagnosis"] == "near_floor"
    assert by_key[("grouped_gemm", "aclnnGroupedMatmulV4")]["mbu"] >= 0.8
    assert by_key[("mhc", "aclnnTextGatedResidual")]["diagnosis"] == "underutilized_pipe"
    assert by_key[("mhc", "aclnnTextGatedResidual")]["critical_pipes_us"]
    assert by_key[("short_convolution", "aclnnCausalConv1d")]["diagnosis"] == "underutilized_pipe"

    boundaries = doc["fusion_boundaries"]
    assert len(boundaries) >= 3
    assert all(b["status"] == "unreplayed_gm_boundary" for b in boundaries)
    assert any(b["handoff_route"] == "l0c_to_ub_direct" and b["double_buffer_tile_fits"] for b in boundaries)
    assert any(
        b["handoff_route"] == "ub_tiled" and b["total_gm_bounce_mb"] > 0.0 and b["est_gm_floor_ms"] > 0.0
        for b in boundaries
    )
    tracks = doc["optimization_tracks"]
    assert tracks is not None
    assert tracks["fast_track"]
    assert tracks["deep_fusion_track"]
    assert any(item["basis"] == "heavy_write_op" for item in tracks["deep_fusion_track"])
    assert "hbm_write" in by_key[("grouped_gemm", "aclnnGroupedMatmulV4")]["action_hint"]

    mr = doc["modeling_report"]
    assert mr is not None
    assert mr["bounds"]["l_hw_global_ms"] > 0.0
    assert mr["bounds"]["t_sim_ms"] >= mr["bounds"]["l_hw_global_ms"]
    assert mr["pipe_attribution_ms"]
    assert mr["optimization_opportunities"]

    # Text rendering includes Bounds, Pipes, OpPhysics, and FusionBoundaries
    rc = sim_cli_main([
        "explain", "--model", "qwen4-35b-a3b", "--hardware", "a5",
        "--tp", "1", "--dp", "1", "--ep", "1", "--quant", "w4a8_dynamic",
        "--layers", "2", "--bs", "56", "--ctx", "128000", "--phase", "decode",
        "--admission-tier", "structural_probe", "--opportunities", "--format", "text",
    ])
    assert rc == 0
    text_out = capsys.readouterr().out
    assert "Bounds:" in text_out
    assert "Pipes:" in text_out
    assert "OpPhysics" in text_out
    assert "FusionBoundaries" in text_out
    assert "FastTrack:" in text_out
    assert "DeepFusionTrack:" in text_out
    assert "[near_floor]" in text_out
    assert "[underutilized_pipe]" in text_out

    # Reconcile CSV emits ObservedVsFloor diagnosis per matched op
    trace_csv = tmp_path / "qwen4_trace.csv"
    with trace_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Name", "Type", "Stream Id", "Duration(us)"])
        writer.writerow(["aclnnTextGatedResidual", "TextGatedResidual", "0", "95.0"])
        writer.writerow(["aclnnGroupedMatmulV4", "GroupedMatmulV4", "0", "90.0"])
    rc = sim_cli_main([
        "reconcile", "--model", "qwen4-35b-a3b", "--hardware", "a5",
        "--tp", "1", "--dp", "1", "--ep", "1", "--quant", "w4a8_dynamic",
        "--layers", "2", "--bs", "56", "--ctx", "128000", "--phase", "decode",
        "--admission-tier", "structural_probe", "--trace", str(trace_csv), "--format", "json",
    ])
    assert rc == 0
    rec_doc = json.loads(capsys.readouterr().out)
    obs_deltas = {row["symbol"]: row for row in rec_doc["observed_op_deltas"]}
    assert obs_deltas["TextGatedResidual"]["diagnosis"] == "underutilized_pipe"
    assert obs_deltas["TextGatedResidual"]["obs_vs_floor_ratio"] > 1.25
    assert obs_deltas["GroupedMatmulV4"]["diagnosis"] == "near_floor"

    # Guard invalid --max-trials
    rc = sim_cli_main([
        "explain", "--model", "qwen3-32b", "--hardware", "a5",
        "--layers", "2", "--bs", "1", "--ctx", "128", "--max-trials", "0",
    ])
    assert rc == 2
    assert "SIM_CLI_INVALID_MAX_TRIALS" in capsys.readouterr().err


@pytest.mark.parametrize("model", ("qwen4-35b-a3b", "qwen3.8-flash-next"))
@pytest.mark.parametrize("sku", ("Ascend950DT_9582", "Ascend910_9362"))
def test_qwen4_and_qwen38_prefill_step_and_service_on_a5_and_a3(
    model: str, sku: str, capsys: pytest.CaptureFixture[str],
) -> None:
    rc_step = sim_cli_main([
        "predict", "--model", model, "--hardware", sku,
        "--layers", "2", "--tp", "1", "--dp", "1", "--ep", "1",
        "--phase", "prefill", "--prompt-len", "128", "--bs", "1", "--step",
        "--admission-tier", "structural_probe", "--format", "json",
    ])
    assert rc_step == 0, capsys.readouterr()
    step_doc = json.loads(capsys.readouterr().out)
    assert step_doc["span_ns"] > 0

    rc_svc = sim_cli_main([
        "predict", "--model", model, "--hardware", sku,
        "--layers", "2", "--tp", "1", "--dp", "1", "--ep", "1",
        "--prompt-tokens", "128", "--output-tokens", "16", "--concurrency", "1", "--service",
        "--admission-tier", "structural_probe", "--format", "json",
    ])
    assert rc_svc == 0, capsys.readouterr()
    svc_doc = json.loads(capsys.readouterr().out)
    assert svc_doc["schema"] == "mindie-sim.predict-service/2"
    assert svc_doc["ttft_ms"] > 0.0
    assert svc_doc["tpot_ms"] > 0.0


def test_runner_error_envelopes_omit_input_file_remediation_for_non_payload_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from mindie_agent.core.cli_kit import InputPayloadError
    from mindie_agent.sim.cli.runner import _main as runner_main
    from mindie_agent.sim.schema.common import CapabilityGap

    # 1. InputPayloadError only defaults to --input-file remediation for INPUT_PAYLOAD* codes.
    payload_err = InputPayloadError("bad file")
    assert "--input-file" in payload_err.remediation
    arg_err = InputPayloadError("bad flag", error_code="INVALID_ARGUMENTS")
    assert "--input-file" not in arg_err.remediation
    assert arg_err.remediation == ""

    # 2. Invalid subcommand under --schema --json gives subcommand help remediation.
    rc_schema = sim_cli_main(["nonexistent-subcmd", "--schema", "--json"])
    assert rc_schema == 2
    env_schema = json.loads(capsys.readouterr().out)
    assert env_schema["error_code"] == "INVALID_ARGUMENTS"
    assert "--input-file" not in (env_schema["remediation"] or "")
    assert "mindie sim --help" in (env_schema["remediation"] or "")

    # 3. CliUsageError (missing JSON input file in compare --interventions) never mentions --input-file.
    rc_usage = sim_cli_main([
        "compare", "--model", "qwen3-8b", "--hardware", "a5",
        "--layers", "2", "--bs", "1", "--ctx", "128",
        "--interventions", str(tmp_path / "missing_interventions.json"),
        "--json",
    ])
    assert rc_usage == 2
    env_usage = json.loads(capsys.readouterr().out)
    assert env_usage["error_code"] == "INVALID_ARGUMENTS"
    assert "--input-file" not in (env_usage["remediation"] or "")
    assert "mindie sim compare --help" in (env_usage["remediation"] or "")

    # 4. ModelingError (real DCP constraint failure) emits SIM_MODELING_ERROR without --input-file.
    rc_model = sim_cli_main([
        "predict", "--model", "qwen3-8b", "--hardware", "a5",
        "--layers", "2", "--tp", "2", "--dcp", "2", "--num-devices", "2",
        "--bs", "1", "--ctx", "128", "--step",
        "--admission-tier", "structural_probe", "--json",
    ])
    assert rc_model == 2
    env_model = json.loads(capsys.readouterr().out)
    assert env_model["error_code"] == "SIM_MODELING_ERROR"
    assert "--input-file" not in (env_model["remediation"] or "")

    # 5. CapabilityGap emits SIM_CAPABILITY_GAP without --input-file.
    def _raise_gap(_args: object) -> None:
        raise CapabilityGap(
            capability="test_cap", entry="test_entry", kind="unmodeled_capability",
            code="executable_abi_unavailable", message="missing abi tuple",
        )

    rc_gap = runner_main(
        ["predict", "--model", "qwen3-8b", "--hardware", "a5", "--json"],
        execute=_raise_gap,
    )
    assert rc_gap == 2
    env_gap = json.loads(capsys.readouterr().out)
    assert env_gap["error_code"] == "SIM_CAPABILITY_GAP"
    assert "--input-file" not in (env_gap["remediation"] or "")
