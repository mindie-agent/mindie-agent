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
from contextlib import closing
from decimal import Decimal
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.core.sqlite import open_database
from mindie_agent.profiler import inventory_phases
from mindie_agent.profiler.sources.sources_db_schema import _PMU_BUDGET_MIN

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


def test_markerless_db_uses_its_own_forward_geometry(tmp_path, capsys):
    path = FIXTURES / "speculative" / "kernel_details.csv"
    db = tmp_path / "msprof_rank0.db"
    with closing(open_database(db)) as con, path.open() as rows, con:
        con.executescript("""
            CREATE TABLE STRING_IDS(id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE TASK_PMU_INFO(globalTaskId INTEGER, name INTEGER, value REAL);
            CREATE TABLE TASK(globalTaskId, startNs, endNs, deviceId, streamId, taskId, modelId, contextId, taskType);
            CREATE TABLE COMPUTE_TASK_INFO(
                globalTaskId, name, opType, taskType, inputShapes, inputDataTypes, inputFormats,
                outputShapes, outputDataTypes, outputFormats, waitNs
            );
        """)
        fields = ("Name", "Type", "Accelerator Core", "Input Shapes", "Input Data Types", "Input Formats",
                  "Output Shapes", "Output Data Types", "Output Formats")
        for ordinal, row in enumerate(csv.DictReader(rows), 1):
            start = int(Decimal(row["Start Time(us)"]) * 1000)
            end = start + int(Decimal(row["Duration(us)"]) * 1000)
            ids = [ordinal * len(fields) + i for i in range(len(fields))]
            con.executemany("INSERT INTO STRING_IDS VALUES (?,?)",
                            [(key, row[field].strip('"')) for key, field in zip(ids, fields, strict=True)])
            con.execute("INSERT INTO TASK VALUES (?,?,?,?,?,?,?,?,?)",
                        (ordinal, start, end, 0, row["Stream ID"], row["Task ID"], row["Model ID"], 0, ids[2]))
            con.execute("INSERT INTO COMPUTE_TASK_INFO VALUES (?,?,?,?,?,?,?,?,?,?,?)", (ordinal, *ids, 0))
        # Counters on an unselected draft exceed the budget for a measured window.
        con.execute("INSERT INTO STRING_IDS VALUES (0, 'aic_total_cycles')")
        con.executemany("INSERT INTO TASK_PMU_INFO VALUES (1, 0, ?)",
                        ((idx,) for idx in range(_PMU_BUDGET_MIN + 1)))
    (tmp_path / "step_trace_time.csv").write_text("Step,Stage(us),start_us\n4,10,1000\n")
    # Discover workload phases without querying even an oversized PMU table.
    overview = inventory_phases(db)
    rank, = overview["ranks"]
    assert rank["count"] == 2 and rank["basis"] == "inferred_primary_forward"
    interval, = rank["intervals"]
    assert interval["lm_head_rows"] == [10] and interval["load"] == "stable"
    assert interval["workload"] == "unknown" and not interval["steady_decode_candidate"]
    c7 = tmp_path / "report.json"
    receipt = _analyze(db, capsys, "--target", "local", "--auto-step", "--max-rows", "256",
                       "--hash", "--output", str(c7))
    actual = json.loads(c7.read_bytes())
    expected = _analyze(path, capsys, "--auto-step", "--full-report")
    assert actual["components"] == expected["components"] == receipt["components"]
    assert actual["step_source"] == receipt["window"]["step_source"] == "inferred_forwards"
    assert receipt["window"]["selection_basis"] == "measured_forward"
    assert receipt["window"]["clipped_event_count"] == 0
    assert receipt["window"]["steady_reason"] == "no_explicit_step_samples"
    assert receipt["steady_steps"] == []
    preview = receipt["primary_forward_preview"]
    # Both draft projections in this capture precede the first backbone.
    assert [row["lm_head_rows"] for row in actual["model_structure"]["forwards"]] == [5, 5, 10, 10]
    assert [row["lm_head_rows"] for row in preview] == [10, 10]
    assert all(row["draft_lm_head_rows"] == [] for row in preview)
    assert [[row["start_ns"], row["end_ns"]] for row in preview] == [
        [row["start_ns"], row["end_ns"]] for row in expected["model_structure"]["forwards"]
        if row["component"] == "backbone"
    ]
    assert len(actual["window_accounting"]) == 1
    selected = actual["window_accounting"][0]
    assert [selected["window_start_ns"], selected["window_end_ns"]] == [preview[-1]["start_ns"], preview[-1]["end_ns"]]
    assert selected["source"]["kind"] == "db"
    assert main(["profiler", "analyze", "--root", str(db), "--full-range", "--max-rows", "256"]) != 0
    error = capsys.readouterr()
    assert "PMU" in error.out + error.err and "exceeded" in error.out + error.err


def test_unnamed_intervals_report_boundary_clipping(tmp_path, capsys):
    path = FIXTURES / "speculative" / "kernel_details.csv"
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    start = int(Decimal(rows[0]["Start Time(us)"]) * 1000)
    middle = start + int(Decimal(rows[0]["Duration(us)"]) * 500)
    end = int((Decimal(rows[-1]["Start Time(us)"]) + Decimal(rows[-1]["Duration(us)"])) * 1000)
    c7 = tmp_path / "split.json"
    receipt = _analyze(path, capsys, "--unit", "ns", "--window", f"{start}:{middle}",
                       "--window", f"{middle}:{end}", "--output", str(c7))
    report = json.loads(c7.read_bytes())
    assert [item["clipped_event_count"] for item in report["window_accounting"]] == [1, 1]
    assert receipt["steady_steps"] == []
    assert receipt["window"]["selection_basis"] == "explicit_time_window"
    assert receipt["window"]["clipped_event_count"] == 2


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
