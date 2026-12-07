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
from copy import deepcopy
from io import StringIO

import pytest
from mindie_agent.profiler.analyze.analyze import analyze_profile
from mindie_agent.profiler.cli.main import run_cli
from mindie_agent.profiler.compare.compare import compare_profiles
from mindie_agent.profiler.sources.events import Window

SCENE = {
    "framework": "vllm-ascend", "phase": "decode", "runtime": "8.5", "device": "Atlas A3",
    "model": "Qwen3-8B", "shape": {"batch_size": 1}, "dtype": "BF16",
    "tp": 1, "dp": 1, "graph_mode": "eager",
    "input_signature": {"prompt_tokens": 128, "output_tokens": 2},
    "checkpoint_identity": "qwen3-8b-checkpoint",
}
KERNEL_HEADER = "Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us)\n"


def _write_forward_capture(path):
    header = KERNEL_HEADER.rstrip() + ",Input Shapes,Input Data Types,Output Shapes\n"
    rows = [header]
    layer = [
        ("MlaPreprocess", "AI_VECTOR_CORE"),
        ("MatMulV2", "AI_CORE"),
        ("_triton_rope_siso", "AI_VECTOR_CORE"),
        ("LightningIndexer", "AI_CORE"),
        ("SparseFlashAttention", "AI_CORE"),
        ("TransposeBatchMatMul", "AI_CORE"),
        ("AscendQuantV2", "AI_VECTOR_CORE"),
        ("QuantBatchMatmulV3", "AI_CORE"),
        ("hcom_alltoall_AicpuKernel_612_0_1", "COMMUNICATION"),
        ("GroupedMatmulV3", "MIX_AIC"),
        ("SwiGlu", "AI_VECTOR_CORE"),
        ("DynamicMxQuant", "AI_VECTOR_CORE"),
        ("Mm", "AI_CORE"),
        ("hcom_allReduce_AicpuKernel_909_0_1", "COMMUNICATION"),
    ]
    # Embedding and vocabulary projection bound each complete synthetic forward.
    for start_us in (100, 3000):
        rows.append(
            f"0,aclnnEmbedding,Embedding,AI_VECTOR_CORE,{start_us},2,"
            '"128,32;1",DT_BF16;DT_INT32,"1,32"\n',
        )
        for index, (op, core) in enumerate(layer * 6, 1):
            rows.append(f"0,{op},{op},{core},{start_us + 10 * index},5,,,\n")
        rows.append(
            f"0,LogitsProjection,MatMulV2,AI_CORE,{start_us + 850},2,"
            '"1,32;32,128",DT_BF16;DT_BF16,"1,128"\n',
        )
    path.write_text("".join(rows), encoding="utf-8")


def _make_report(tmp_path, basis):
    capture = tmp_path / "capture"
    capture.mkdir()
    kernel = capture / "kernel_details.csv"
    if basis == "measured_forward":
        _write_forward_capture(kernel)
        report = analyze_profile(capture, source="csv", auto_step=True, scene=SCENE)
        assert report["window_provenance"]["selection_basis"] == "measured_forward"
    else:
        kernel.write_text(
            KERNEL_HEADER + "0,MatMul,MatMul,AI_CORE,10,25\n0,RmsNorm,RmsNorm,AI_VECTOR_CORE,40,5\n",
            encoding="utf-8",
        )
        selection = {"windows": [Window(0, 50_000, step=1)]} if basis == "explicit_steps" else {"full_range": True}
        report = analyze_profile(capture, source="csv", scene=SCENE, **selection)
        assert report["comparison_window_basis"] == basis
    assert report["schema_version"] == "mindie-profile-summary/1"
    assert report["window_accounting"]
    return report


def _compare_cli(tmp_path, baseline, candidate, mode, expected_exit):
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    output = tmp_path / "comparison.json"
    for path, data in ((baseline_path, baseline), (candidate_path, candidate)):
        path.write_text(json.dumps(data), encoding="utf-8")
    stdout, stderr = StringIO(), StringIO()
    exit_code = run_cli(
        ["compare", str(baseline_path), str(candidate_path), "--diff-mode", mode, "--output", str(output)],
        stdout=stdout, stderr=stderr,
    )
    assert exit_code == expected_exit, stderr.getvalue() or stdout.getvalue()
    return json.loads(output.read_text(encoding="utf-8"))


def _assert_corrupt_result(result, scope, violation):
    assert result["comparable"] is False
    assert result["status"] == "not_comparable"
    assert result["applicability"]["report_integrity"] == "failed"
    assert any(
        reason["code"] == "accounting_invariant_violated"
        and reason["details"]["side"] == "candidate"
        and reason["details"]["scope"] == scope
        and reason["details"]["violation"] == violation
        for reason in result["reasons"]
    )


def _assert_rejected(tmp_path, baseline, candidate, mode, scope, violation):
    _assert_corrupt_result(compare_profiles(baseline, candidate, diff_mode=mode), scope, violation)
    _assert_corrupt_result(_compare_cli(tmp_path, baseline, candidate, mode, 4), scope, violation)


@pytest.mark.parametrize("mode", ["strict", "quick"])
def test_compare_rejects_corrupt_top_level_accounting(tmp_path, mode):
    baseline = _make_report(tmp_path, "explicit_steps")
    candidate = deepcopy(baseline)
    row = candidate["step_accounting"]
    row["device_busy_union_ms_p50"] = row["observed_event_span_ms_p50"] + 1.0
    _assert_rejected(tmp_path, baseline, candidate, mode, "step_accounting", "busy_exceeds_span")


@pytest.mark.parametrize("mapped", [False, True], ids=["rank-list", "rank-map"])
def test_compare_rejects_xray21_rank_accounting(tmp_path, mapped):
    baseline = _make_report(tmp_path, "explicit_steps")
    candidate = deepcopy(baseline)
    accounting = candidate["step_accounting"]
    row, = accounting["by_rank"]
    row.update(device_busy_union_ms_p50=999999.0, observed_event_span_ms_p50=100.0)
    if mapped:
        accounting["by_rank"] = {row["rank_id"]: row}
    _assert_rejected(tmp_path, baseline, candidate, "strict", "step_accounting.by_rank", "busy_exceeds_span")


@pytest.mark.parametrize("basis", ["explicit_steps", "whole_capture", "measured_forward"])
@pytest.mark.parametrize(("field", "value", "violation"), [
    ("device_busy_union_ms", 999999.0, "busy_exceeds_span"),
    ("exposed_comm_ms", 999999.0, "exposed_comm_exceeds_busy"),
    ("device_busy_union_ms", -1.0, "negative"),
])
def test_compare_rejects_corrupt_window_accounting(tmp_path, basis, field, value, violation):
    baseline = _make_report(tmp_path, basis)
    candidate = deepcopy(baseline)
    candidate["window_accounting"][0][field] = value
    _assert_rejected(tmp_path, baseline, candidate, "strict", "window_accounting", violation)


@pytest.mark.parametrize("mode", ["strict", "quick"])
@pytest.mark.parametrize("basis", ["explicit_steps", "whole_capture", "measured_forward"])
def test_clean_c7_reports_still_compare(tmp_path, mode, basis):
    report = _make_report(tmp_path, basis)
    result = compare_profiles(report, report, diff_mode=mode)
    assert result["comparable"] is True, result["reasons"]
    assert result["matching"]["window_basis"] == {"baseline": basis, "candidate": basis}
    assert _compare_cli(tmp_path, report, report, mode, 0)["comparable"] is True
