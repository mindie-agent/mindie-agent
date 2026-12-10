# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Trace structure through the public CLI on sanitized Ascend captures."""

from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path

import pytest
from mindie_agent.cli.main import main

FIXTURES = Path(__file__).parent / "fixtures" / "trace_structure"


def _raw_fixture(source, tmp_path):
    files = sorted((FIXTURES / source).glob("kernel_details*.csv"))
    if len(files) == 1:
        return files[0]
    assert files
    data = [file.read_bytes().splitlines() for file in files]
    assert all(rows[0] == data[0][0] for rows in data)
    path = tmp_path / "kernel_details.csv"
    path.write_bytes(b"\n".join([data[0][0], *(row for rows in data for row in rows[1:])]) + b"\n")
    return path


def _analyze(path, capsys, *flags):
    assert main(["profiler", "analyze", "--root", str(path), "--jobs", "1", *flags]) == 0
    return json.loads(capsys.readouterr().out)


def _component(depth, hidden, vocab, name="backbone"):
    return {
        "component": name, "layer_count": depth, "forward_count": 2, "is_primary": name == "backbone",
        "hidden_width": hidden, "vocab_width": vocab,
    }


def _assert_structure(report, depth, components, steps, source, forwards, reason):
    assert report["layer_count"] == depth
    assert report["components"] == components
    assert report["step_count"] == steps
    assert report["step_source"] == source
    assert report["complete_forward_count"] == forwards
    assert report["unsliceable_reason"] == reason
    assert report["degraded"] is False


@pytest.mark.parametrize(("source", "depth", "hidden", "vocab", "ends"), [
    ("mla", 3, 7168, 64640, (85, 161)),
    ("dense_gqa", 64, 5120, 75968, (194, 388)),
    ("gated_delta", 24, 1024, 124160, (50, 100)),
    ("kda", 45, 4096, 154880, (95, 190)),
    ("routed_experts", 16, 6144, 19360, (34, 68)),
    ("pipeline", 2, 7168, 32320, (65, 130)),
    ("speculative", 3, 7168, 32320, (4, 8, 16, 24)),
])
def test_ascend_real_silicon_structure(source, depth, hidden, vocab, ends, tmp_path, capsys):
    path = _raw_fixture(source, tmp_path)
    report = _analyze(path, capsys, "--full-range", "--full-report")
    components = [_component(depth, hidden, vocab)]
    if source == "speculative":
        components.append(_component(1, hidden, vocab, "draft"))
    _assert_structure(report, depth, components, 2, "inferred_forwards", len(ends), None)
    assert len(report["per_layer_breakdown"]) == depth

    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    forwards = report["model_structure"]["forwards"]
    assert len(forwards) == len(ends)
    endpoint = "pp_send" if source == "pipeline" else "lm_head"
    for forward, start, stop in zip(forwards, (0, *ends[:-1]), ends, strict=True):
        data = rows[start:stop]
        draft = source == "speculative" and stop <= 8
        assert forward["row_indices"] == list(range(start, stop))
        assert forward["complete"] is True
        assert forward["component"] == ("draft" if draft else "backbone")
        assert forward["layer_count"] == (1 if draft else depth)
        assert forward["endpoint"] == endpoint
        assert forward["graph_model_ids"] == sorted({row["Model ID"] for row in data} - {"4294967295"})
        times = [Decimal(row["Start Time(us)"]) for row in data]
        assert forward["start_ns"] == int(min(times) * 1000)
        assert forward["end_ns"] == int(max(
            start_us + Decimal(row["Duration(us)"]) for start_us, row in zip(times, data, strict=True)
        ) * 1000)


def test_ascend_speculative_auto_selects_backbone(capsys):
    path = FIXTURES / "speculative" / "kernel_details.csv"
    report = _analyze(path, capsys, "--auto-step", "--full-report")
    components = [_component(3, 7168, 32320), _component(1, 7168, 32320, "draft")]
    _assert_structure(report, 3, components, 2, "inferred_forwards", 4, None)
    assert len(report["window_accounting"]) == 1
    assert report["window_accounting"][0]["window_start_ns"] == report["model_structure"]["forwards"][-1]["start_ns"]
    assert report["window_accounting"][0]["window_end_ns"] == report["model_structure"]["forwards"][-1]["end_ns"]


def test_markerless_hybrid_detects_all_thirteen_layers(tmp_path, capsys):
    source = FIXTURES / "kda" / "kernel_details_45_1_1.csv"
    rows = source.read_bytes().splitlines()
    hybrid = [
        row.replace(b",RecurrentKda,static,", b",AI_VECTOR_CORE,static,")
        .replace(b"SparseFlashMla,SparseFlashMla,", b"SparseFlashMlaVllm,SparseFlashMlaVllm,")
        for row in rows[:31]
    ]
    path = tmp_path / "kernel_details.csv"
    path.write_bytes(b"\n".join([*hybrid, rows[-1]]) + b"\n")
    report = _analyze(path, capsys, "--full-range", "--full-report")
    assert report["layer_count"] == 13
    assert report["step_source"] == "inferred_forwards"
    assert report["complete_forward_count"] == 1
    assert len(report["per_layer_breakdown"]) == 13


def test_overlapping_real_windows_count_each_forward_once(capsys):
    path = FIXTURES / "pipeline" / "kernel_details.csv"
    full = _analyze(path, capsys, "--full-range", "--full-report")
    first, second = full["model_structure"]["forwards"]
    report = _analyze(
        path, capsys, "--full-report", "--unit", "ns",
        "--window", f"{first['start_ns']}:{second['end_ns']}",
        "--window", f"{second['start_ns']}:{second['end_ns']}",
    )
    _assert_structure(report, 2, [_component(2, 7168, 32320)], 2, "inferred_forwards", 2, None)
    assert report["model_structure"]["forwards"] == [first, second]


def test_real_single_operator_reports_reason(capsys):
    report = _analyze(FIXTURES / "single_operator" / "kernel_details.csv", capsys, "--full-range", "--rollup")
    _assert_structure(report, None, [], None, "none", 0, "single_operator_only")


@pytest.mark.parametrize("flags", [[], ["--auto-step"]], ids=["default", "auto-step"])
def test_real_cann_summary_without_prof_step(flags, capsys):
    root = FIXTURES / "cann" / "ASCEND_PROFILER_OUTPUT"
    components = [_component(4, 7168, 40960)]
    rollup = _analyze(root, capsys, *flags)
    _assert_structure(rollup, 4, components, 2, "inferred_forwards", 2, None)
    assert rollup["window_count"] == 1

    report = _analyze(root, capsys, "--full-report", *flags)
    _assert_structure(report, 4, components, 2, "inferred_forwards", 2, None)
    assert report["window_accounting"][0]["event_count"] > 0
    summaries = report["step_accounting"]["cann_summary_by_rank"]
    assert len(summaries) == 1
    summary, = next(iter(summaries.values()))
    assert summary["step_label"] is None
    with (root / "step_trace_time.csv").open(encoding="utf-8", newline="") as handle:
        row, = csv.DictReader(handle)
    assert summary["metrics_us"] == {
        name: float(value) for name, value in row.items() if name not in {"Device_id", "Step"}
    }
    assert any(item["code"] == "step_trace_summary_only" for item in report["limitations"])


def test_unresolved_mixer_withholds_partial_layer_count() -> None:
    from mindie_agent.core.trace_structure import StructureEvent, detect_structure
    from mindie_agent.profiler.analyze.analyze import analyze_profile

    events = [
        StructureEvent(0, 100, 150, "Embedding", "embedding", input_width=4096, output_width=4096, vocab_width=32000),
        StructureEvent(1, 150, 200, "FusedInferAttentionScore", "attention"),
        StructureEvent(2, 200, 250, "SwiGlu", "ffn"),
        StructureEvent(3, 250, 300, "FAInfer_mangled", "unresolved_mixer"),
        StructureEvent(4, 300, 350, "SwiGlu", "ffn"),
        StructureEvent(5, 350, 400, "MatMul", "matrix", input_width=4096, output_width=32000, weight=(4096, 32000)),
    ]
    result = detect_structure(events)
    assert result.layer_count is None
    assert result.step_count is None
    assert result.step_source == "none"
    assert result.reason == "incomplete_capture"

    fixture = Path(__file__).parent / "fixtures" / "trace_structure" / "unresolved_mixer" / "kernel_details.csv"
    report = analyze_profile(fixture, full_range=True)
    assert report["layer_count"] is None
    assert report["step_count"] is None
    assert report["step_source"] == "none"
    assert report["unsliceable_reason"] == "incomplete_capture"
