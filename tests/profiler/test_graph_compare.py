# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise ACLGraph evidence and comparison axes through the profiler CLI."""

import json
import os
from pathlib import Path

import pytest
from mindie_agent.profiler.cli import main
from mindie_agent.profiler.compare.compare import compare_profiles

pytestmark = pytest.mark.tier1


def _summary(**overrides):
    scene = {
        "scene_source": "provided", "framework": "vllm-ascend", "phase": "decode", "tp": 1, "dp": 1,
        "graph_mode": "eager", "quantization": "BF16", "runtime": "9.3.0", "device": "Ascend950DT",
        "model": "Qwen3", "shape": {"concurrency": 1}, "dtype": "BF16",
        "input_signature": {"concurrency": 1}, "checkpoint_identity": "same_checkpoint",
    }
    return {
        "schema_version": "mindie-profile-summary/1", "scene": {**scene, **overrides},
        "step_accounting": {"rank_scope": ["rank_0"], "steady_steps": []},
        "window_accounting": [{"step": None, "rank_id": "rank_0", "observed_event_span_ms": 20.0}],
        "comparison_window_basis": "whole_capture",
    }


@pytest.mark.parametrize(("provenance", "basis", "status"), [
    ({"selection_basis": "measured_forward"}, "measured_forward", "comparable_with_limitations"),
    ({"selection_basis": "inferred_cadence"}, "inferred_cadence", "diagnostic_only"),
    ({"selection_basis": "full_range"}, "whole_capture", "comparable_with_limitations"),
])
def test_auto_window_basis_without_source_table(provenance, basis, status):
    report = _summary()
    del report["comparison_window_basis"]
    report["window_provenance"] = provenance
    result = compare_profiles(report, report, diff_mode="quick")
    assert result["matching"]["window_basis"] == {"baseline": basis, "candidate": basis}
    assert result["status"] == status


@pytest.mark.parametrize("mode", ["strict", "quick"])
def test_known_workload_mismatch_rejects_even_when_graph_mode_is_declared(mode):
    result = compare_profiles(_summary(batch_size=1), _summary(graph_mode="full", batch_size=64),
                              axes=["graph-mode"], diff_mode=mode)
    assert not result["comparable"]
    assert "scene_batch_size_mismatch" in {item["code"] for item in result["reasons"]}


@pytest.mark.parametrize(("axes", "status"), [
    (["graph-mode"], "not_comparable"),
    (["quantization"], "not_comparable"),
    (["graph-mode", "quantization"], "comparable_with_limitations"),
])
def test_compound_change_requires_both_axes(axes, status):
    result = compare_profiles(_summary(), _summary(graph_mode="piecewise", quantization="W8A8", dtype="W8A8"),
                              axes=axes, diff_mode="quick")
    assert result["status"] == status
    assert result["matching"]["scene"]["graph_mode"]["candidate"] == "piecewise"
    assert result["matching"]["scene"]["quantization"]["candidate"] == "W8A8"


def test_full_capture_keeps_elapsed_request_and_device_metrics_separate():
    reports = [_summary(), _summary(graph_mode="full")]
    for report, elapsed in zip(reports, (4.0, 3.0), strict=True):
        report["capture_evidence"] = {"elapsed_s": elapsed, "requests": [{"requests": [{"tpot_ms": 7.0}]}]}
    comparison = compare_profiles(*reports, axes=["graph-mode"], diff_mode="quick")
    assert comparison["comparable"]
    baseline = comparison["observed_quantities"]["baseline"]
    assert baseline["capture_elapsed_s"] == 4.0
    assert baseline["request_tpot_ms"] == {"p50": 7.0, "sample_count": 1}
    assert baseline["device_window_span_ms"] is None
    assert baseline["whole_capture_device_span_ms_by_rank"]["rank_0"]["p50"] == 20.0
    assert baseline["layer_attribution"] == "unmeasured"


def test_two_stream_interval_pair_and_exclusive_diagnose_forms(capsys):
    region = json.dumps({
        "name": "two_stream_pair", "nodes": [
            {"id": "long", "op": "matmul", "stream_id": 1, "start_us": 0, "end_us": 142.56,
             "aiv_blocks": 60},
            {"id": "short", "op": "allreduce", "stream_id": 2, "start_us": 142.24, "end_us": 143.54,
             "aiv_blocks": 8, "io_bytes": 64},
        ],
    })
    assert main(["aclgraph", "diagnose", "--region-json", region]) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["ov_us"], result["ov"], result["wall"]) == (0.32, 24.62, 143.54)
    assert main(["aclgraph", "diagnose", "--region-json", region, "--replay-ms", "8"]) == 2
    assert "choose a capture root" in capsys.readouterr().err
    assert main(["aclgraph", "diagnose", "--eager-ms", "10"]) == 2
    assert "supply both" in capsys.readouterr().err
    assert main(["aclgraph", "diagnose", "--eager-ms", "10", "--replay-ms", "8"]) == 0
    measured = json.loads(capsys.readouterr().out)
    assert measured["brk"] is None and measured["ops"] is None


def test_sq_budget_separates_eager_demand_limits_and_measurements(tmp_path, capsys):
    assert main(["aclgraph", "sq-budget", "--mode", "eager", "--op-count", "3200",
                 "--sku", "Ascend950DT"]) == 0
    eager = json.loads(capsys.readouterr().out)
    assert eager["need"] == 0 and eager["fits"] is True
    assert eager["documented_stream_limit"] == 1984
    output = tmp_path / "budget.json"
    assert main(["aclgraph", "sq-budget", "--mode", "piecewise", "--op-count", "100",
                 "--sku", "Atlas A3", "--sq-limit", "1800", "--allocated-streams", "32",
                 "--output", str(output)]) == 0
    raw = capsys.readouterr().out
    assert len(raw.encode("utf-8")) <= 250
    piecewise = json.loads(raw)
    assert piecewise["need"] == 100 and piecewise["fits"] is None
    assert piecewise["cap"] == 1984
    piecewise = json.loads(output.read_text(encoding="utf-8"))
    assert piecewise["total_limits"] == {"streams": 1984, "sq": 1800, "cq": None}
    assert piecewise["available_capacity"]["streams"] is None
    assert piecewise["allocated_streams"] == 32
    assert main(["aclgraph", "sq-budget", "--op-count", "100", "--captured-batch-sizes", "16"]) == 2


def test_confirmed_stream_exhaustion_survives_invalid_capture(tmp_path, capsys):
    (tmp_path / "capture_meta.json").write_text(json.dumps({
        "capture_id": "failed_capture", "status": "failed", "hardware_sku": "Ascend950DT",
        "error_lines": ["RuntimeError: aclrtCreateStream returned 207008"],
    }), encoding="utf-8")
    assert main(["aclgraph", "sq-budget", "--root", str(tmp_path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["err"] == "207008" and result["need"] is None


def test_launch_floor_uses_effective_cost_or_measured_host_submission(capsys):
    flags = ["aclgraph", "launch-floor", "--mode", "full_decode", "--op-count", "10",
             "--launch-us-per-op", "2.25", "--device-us", "20"]
    assert main(flags) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["us"], result["flr_us"], result["bnd"]) == (2.25, 22.5, "host")
    assert main([*flags, "--host-submit-us", "15"]) == 0
    assert json.loads(capsys.readouterr().out)["bnd"] == "device"
    assert main(["aclgraph", "launch-floor", "--device-us", "20"]) == 0
    assert "bnd" not in json.loads(capsys.readouterr().out)
    assert main(["aclgraph", "launch-floor", "--launch-us-per-op", "2"]) == 2


def _archive() -> Path:
    root = os.environ.get("PASS3_CORPUS")
    if not root:
        pytest.skip("PASS3_CORPUS is required for the archived capture test")
    return Path(root)


def test_archived_superkernel_reports_graph_and_request_metrics(capsys):
    wave = _archive() / "wave14"
    baseline = wave / "a5_w14_qwen3_4b_real_tp1_static_kernel_only"
    candidate = wave / "a5_w14_qwen3_4b_real_tp1_static_super_kernel"
    assert main(["aclgraph", "superkernel", "--baseline-root", str(baseline),
                 "--candidate-root", str(candidate)]) == 0
    result = json.loads(capsys.readouterr().out)
    for side, rows, span, tpot, enabled in (
        ("baseline", 327, 5068.896, 33.78225, False),
        ("candidate", 109, 4959.401, 52.59455, True),
    ):
        arm = result[side]
        rank = arm["ranks"]["rank_0"]
        assert (rank["graph_occurrence_count"], rank["graph_row_count_p50"]) == (13, rows)
        assert rank["device_graph_span_us_p50"] == pytest.approx(span)
        assert arm["request_tpot_ms_p50"] == pytest.approx(tpot)
        assert arm["superkernel"] is enabled
    assert result["fusion_density"] is None and result["dcci"] is None


def test_archived_graph_compare_uses_stage_a2_measured_forwards(tmp_path, capsys):
    wave = _archive() / "wave14"
    baseline = wave / "a5_w14_qwen3_4b_real_tp1_bs1_eager"
    candidate = wave / "a5_w14_qwen3_4b_real_tp1_bs1_full_decode"
    path = tmp_path / "graph.json"
    assert main(["compare", "--baseline-root", str(baseline), "--candidate-root", str(candidate),
                 "--axis", "graph-mode", "--source", "csv", "--auto-step", "--diff-mode", "quick",
                 "--output", str(path)]) == 0
    capsys.readouterr()
    result = json.loads(path.read_text(encoding="utf-8"))
    for side, expected in (("baseline", 30.867901), ("candidate", 4.588886)):
        measured = result["observed_quantities"][side]
        assert measured["device_window_basis"] == "measured_forward"
        assert measured["device_window_span_ms"]["p50"] == pytest.approx(expected, abs=0.000001)
    assert result["matching"]["clock_domain"]["timeline_alignment_available"] is False


def test_archived_tp_compare_discloses_replica_scope_and_request_tpot(tmp_path, capsys):
    wave = _archive() / "wave14"
    path = tmp_path / "tp.json"
    assert main([
        "compare", "--baseline-root", str(wave / "a2_w14_qwen3_8b_real_tp2_bs1_crossover"),
        "--candidate-root", str(wave / "a2_w14_qwen3_8b_real_tp4_bs1_crossover"),
        "--axis", "tp", "--auto-step", "--source", "csv", "--diff-mode", "quick", "--output", str(path),
    ]) == 0
    capsys.readouterr()
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["status"] == "diagnostic_only"
    scope = result["matching"]["replica_scope"]
    assert scope["status"] == "match"
    assert (scope["baseline"]["participant_count"], scope["candidate"]["participant_count"]) == (2, 4)
    baseline, candidate = (result["observed_quantities"][side] for side in ("baseline", "candidate"))
    assert baseline["request_tpot_ms"]["p50"] == pytest.approx(68.0083)
    assert candidate["request_tpot_ms"]["p50"] == pytest.approx(77.8927)
    assert baseline["device_window_span_ms_by_rank"]["rank_0"]["p50"] > (
        candidate["device_window_span_ms_by_rank"]["rank_0"]["p50"]
    )


def test_archived_compound_compare_accepts_the_two_axis_flags(tmp_path, capsys):
    archived = _archive() / "csvs"
    baseline, = archived.glob("*dynamic_dp4_tp1*checkpoint_retry")
    candidate, = archived.glob("*w8a8c8_dp4_tp1*c8_piecewise_retry")
    path = tmp_path / "compound.json"
    common = ["compare", "--baseline-root", str(baseline), "--candidate-root", str(candidate), "--full-range",
              "--source", "csv", "--rank", "0", "--diff-mode", "quick", "--output", str(path)]
    assert main([*common, "--axis", "graph-mode"]) == 3
    capsys.readouterr()
    rejected = json.loads(path.read_text(encoding="utf-8"))
    assert any(item["code"] == "scene_quantization_mismatch" for item in rejected["reasons"])
    assert main([*common, "--axis", "graph-mode", "--axis", "quantization"]) == 0
    capsys.readouterr()
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["status"] == "diagnostic_only"
    fields = result["matching"]["scene"]
    assert (fields["quantization"]["baseline"], fields["quantization"]["candidate"]) == ("W8A8", "W8A8C8")
    assert (fields["graph_mode"]["baseline"], fields["graph_mode"]["candidate"]) == ("full_decode", "piecewise")
    assert fields["quantization_initialization"]["candidate"] == "dummy_c8_scales"


def test_compare_uses_each_explicit_steps_file(tmp_path, capsys):
    common = ["compare", "--axis", "graph-mode", "--source", "csv", "--diff-mode", "quick"]
    for side, origin, graph_mode in (("baseline", 100, "EAGER"), ("candidate", 200, "FULL_DECODE_ONLY")):
        root = tmp_path / side
        root.mkdir()
        (root / "kernel_details_rank0.csv").write_text(
            "Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us)\n"
            + "".join(f"0,MatMul,MatMul,AI_CORE,{origin + i * 10},2\n" for i in range(3)),
            encoding="utf-8",
        )
        (root / "capture_meta.json").write_text(json.dumps({
            "capture_id": side, "model": "Qwen3", "model_path": "model/Qwen3", "devices": [0],
            "hardware_sku": "Ascend950DT", "cann_version": "9.3.0", "quant": "BF16",
            "parallel_strategy": {"tp": 1, "dp": 1},
            "features": {"aclgraph_mode": graph_mode, "phase": "decode"},
            "framework": "vllm-ascend",
            "profiled_requests": [{"usage": {"prompt_tokens": 120, "completion_tokens": 4}}],
        }), encoding="utf-8")
        steps = root / "steps.json"
        steps.write_text(json.dumps({"steps": [
            {"step": i, "start_us": origin + i * 10, "end_us": origin + i * 10 + 4} for i in range(3)
        ]}), encoding="utf-8")
        common.extend([f"--{side}-root", str(root), f"--{side}-steps-file", str(steps)])
    assert main(common) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["matching"]["window_basis"] == {"baseline": "explicit_steps", "candidate": "explicit_steps"}
    assert result["input_evidence"]["baseline"]["steps_file"]["sha256"] != (
        result["input_evidence"]["candidate"]["steps_file"]["sha256"]
    )
    for observed in result["observed_quantities"].values():
        assert observed["device_window_span_ms"] == {"p50": 0.002, "sample_count": 3}
