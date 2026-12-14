# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Analyzer regressions for capture integrity and canonical accounting."""

import csv
import errno
import json
import os
import shutil
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.contracts.vocabulary import StructureTargetError, StructureTargets
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.sqlite import open_database
from mindie_agent.profiler.analyze import structure_subgraphs
from mindie_agent.profiler.analyze.accounting import account_window
from mindie_agent.profiler.analyze.aclgraph_schema import ACLGraphModelError, ParallelRegion
from mindie_agent.profiler.analyze.analyze import _auto_resolve_scene, analyze_profile
from mindie_agent.profiler.analyze.analyze_windows import (
    NoAutoStepWindows,
    _native_windows_for_source,
    resolve_auto_step_windows,
)
from mindie_agent.profiler.analyze.cross_rank import evaluate_ep_load_balance
from mindie_agent.profiler.analyze.cross_rank_clock import _local_moe_ms, aggregate_observations
from mindie_agent.profiler.analyze.enrichment_anomaly import _stream_id
from mindie_agent.profiler.analyze.inventory import _native_windows
from mindie_agent.profiler.analyze.measured_supply_rules import (
    ISSUE_LAWS,
    _source_certifies_law,
    deployment_source_identity,
)
from mindie_agent.profiler.analyze.report import _window_accounting
from mindie_agent.profiler.analyze.segment import (
    RankSource,
    chrome_event,
    chrome_step_windows,
    discover_rank_sources,
    iter_chrome_rows,
)
from mindie_agent.profiler.analyze.sim_structure_ingress import _parallel_dims
from mindie_agent.profiler.analyze.structure_native_calls import _seal_digest, verify_graph_id
from mindie_agent.profiler.sources.events import (
    Observation,
    ProfilerSchemaError,
    ProfilerUsageError,
    QueryStats,
    SourceRef,
    Window,
)


def _trace_source(path):
    return RankSource("rank_0", 0, str(path.parent), None, None, "trace", trace_path=str(path))


def test_csv_auto_step_counts_shared_scan_once_and_flags_rank_fallback(tmp_path):
    forward = [
        ("hcom_receive_", "", ""), ("FusedInferAttentionScore", "", ""),
        ("MatMulV2", "2,16;64,16", "2,64"), ("SwiGlu", "", ""),
        ("MatMulV2", "2,32;16,32", "2,16"), ("MatMulV2", "2,16;128,16", "2,128"),
    ]
    paths = [tmp_path / f"kernel_details_rank{rank}.csv" for rank in range(2)]
    for rank, (path, rows) in enumerate(zip(paths, (forward * 4, [("Add", "", ""), ("RmsNorm", "", "")]), strict=True)):
        with path.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("Device_id", "Name", "Type", "Accelerator Core", "Start Time(us)",
                             "Duration(us)", "Input Shapes", "Output Shapes"))
            for index, (op, inputs, outputs) in enumerate(rows):
                core = "COMMUNICATION" if op.startswith("hcom") else "AI_CORE"
                writer.writerow((rank, op, op, core, 10 + 3 * index, 2, inputs, outputs))

    report = analyze_profile(tmp_path, auto_step=True, source="csv")
    assert report["step_count"] == 4
    assert report["degraded"] is True
    unscoped, = report["degradation_reasons"]
    assert (unscoped["code"], unscoped["scope"]) == ("auto_step_unscoped_full_range", "rank_1")
    assert report["window_provenance"]["missing_forward_ranks"] == ["rank_1"]
    from mindie_agent.contracts.trace_structure import ProfileWindow
    assert ProfileWindow.from_summary(report).unscoped_rank_count == 1
    scan, = [source for source in report["source_identity"]["sources"] if source["rank_id"] == "rank_0"]
    reads = [row for row in report["source_identity"]["query_timings"]
             if row["rank_id"] == "rank_0" and row["phase"] == "read"]
    assert [(read["rows_read"], read["shared_scan"]) for read in reads] == [(24, True)] * 3
    assert scan["read_errors"]["rows_read"] == 24
    assert scan["read_errors"]["rows_selected"] == 18

    control = analyze_profile(paths[1], full_range=True)
    assert (control["step_count"], control["complete_forward_count"], control["unsliceable_reason"]) == (
        0, 0, "no_complete_layer",
    )
    assert control["source_identity"]["sources"][0]["read_errors"]["query_errors"] == []
    with pytest.raises(ProfilerUsageError, match="mutually exclusive"):
        analyze_profile(paths[1], full_range=True, auto_step=True)


@pytest.mark.parametrize("root_kind", ["array", "object"])
@pytest.mark.parametrize("timing", [{"ts": "bad", "dur": 1}, {"ts": 0}, {"ts": 0, "dur": 0}])
def test_chrome_selected_complete_event_reports_raw_index(tmp_path, root_kind, timing):
    path = tmp_path / "trace_view.json"
    events = [None, {"ph": "B", "cat": "kernel"}, {"ph": "X", "cat": "kernel", **timing}]
    path.write_text(json.dumps(events if root_kind == "array" else {"traceEvents": events}))
    source = _trace_source(path)
    with pytest.raises(ProfilerSchemaError, match=r"trace_view.json: traceEvents\[2\]"):
        [chrome_event(source, index, row)
         for index, row in iter_chrome_rows(path, timeout_s=2, max_rows=10)]


def test_chrome_step_marker_validates_complete_phase(tmp_path):
    path = tmp_path / "trace_view.json"
    path.write_text(json.dumps([
        {"ph": "B", "name": "ProfilerStep#2"},
        {"ph": "X", "name": "ProfilerStep#3", "ts": 0, "dur": 2},
        {"ph": "X", "name": "ProfilerStep#4", "ts": 3, "dur": -1},
    ]))
    with closing(chrome_step_windows(path, timeout_s=2, max_rows=10)) as windows:
        assert next(windows)["end_ns"] == 2000
        with pytest.raises(ProfilerSchemaError, match=r"traceEvents\[2\]"):
            next(windows)


def test_chrome_locator_keeps_process_and_thread_out_of_physical_identity(tmp_path):
    source = _trace_source(tmp_path / "trace_view.json")
    row = {"ph": "X", "name": "Kernel", "cat": "kernel", "pid": 3, "tid": 7, "ts": 0, "dur": 1}
    event = chrome_event(source, 11, row)
    assert (event.device_id, event.stream_id, event.task_id) == ("", "", "")
    assert (event.locator["pid"], event.locator["tid"], event.locator["row_index"]) == (3, 7, 11)
    assert account_window([event], Window(0, 1000)).stream_count == 0
    mapped = chrome_event(source, 11, {
        **row, "args": {"Device Id": 0, "stream_id": 12, "Task Id": 2},
    })
    assert (mapped.device_id, mapped.stream_id, mapped.task_id) == ("0", "12", "2")


def test_step_time_absence_and_malformed_schema_are_distinct(tmp_path):
    with closing(open_database(tmp_path / "capture.db")) as con:
        assert _native_windows(con, set()) == ([], [])
        con.execute("CREATE TABLE STEP_TIME(id INTEGER, startNs INTEGER)")
        with pytest.raises(ProfilerSchemaError, match="STEP_TIME missing columns: endNs"):
            _native_windows(con, {"STEP_TIME"})
        con.execute("ALTER TABLE STEP_TIME ADD COLUMN endNs INTEGER")
        assert _native_windows(con, {"STEP_TIME"}) == ([], [])


def test_native_duplicate_step_bounds_validate_before_source_precedence(tmp_path):
    with closing(open_database(tmp_path / "capture.db")) as con:
        con.executescript("""
            CREATE TABLE STEP_TIME(id INTEGER, startNs INTEGER, endNs INTEGER);
            CREATE TABLE MSTX_EVENTS(name TEXT, startNs INTEGER, endNs INTEGER);
            INSERT INTO STEP_TIME VALUES (4, 20, 30), (4, 20, 30);
            INSERT INTO MSTX_EVENTS VALUES ('ProfilerStep#4', 10, 40);
        """)
        tables = {"STEP_TIME", "MSTX_EVENTS"}
        rows, _ = _native_windows(con, tables)
        assert [(r["step"], r["source_table"], r["start_ns"], r["end_ns"]) for r in rows] == [
            (4, "STEP_TIME", 20, 30),
        ]
        con.execute("INSERT INTO MSTX_EVENTS VALUES ('ProfilerStep#4', 11, 39)")
        with pytest.raises(ProfilerSchemaError, match="MSTX_EVENTS: conflicting bounds for step 4"):
            _native_windows(con, tables)
        con.execute("INSERT INTO STEP_TIME VALUES (4, 100, 110)")
        with pytest.raises(ProfilerSchemaError, match="STEP_TIME: conflicting bounds for step 4"):
            _native_windows(con, tables, limit=1)


def test_db_auto_step_does_not_consult_companion_csv(tmp_path):
    db = tmp_path / "msprof_rank0.db"
    with closing(open_database(db)) as con:
        con.execute("CREATE TABLE unrelated(id INTEGER)")
    (tmp_path / "step_trace_time.csv").write_text("Step,Stage(us),start_us\n4,10,1000\n")
    source = RankSource("rank_0", 0, str(tmp_path), str(db), str(tmp_path / "missing.csv"), "db")
    assert _native_windows_for_source(source, timeout_s=2) == ([], "STEP_TIME")
    with pytest.raises(NoAutoStepWindows, match="--full-range"):
        resolve_auto_step_windows(tmp_path, [source])


@pytest.mark.parametrize(("contents", "line", "message"), [
    ("Step,Stage(us)\n1,2\n", 1, "header"),
    ("Step,Stage(us),start_us\n1.5,2,0\n", 2, "integer step ID"),
    ("Step,Stage(us),start_us\n,2,0\n", 2, "integer step ID"),
    ("Step,Stage(us),start_us\n1,2\n", 2, "positive span"),
    ("Step,Stage(us),start_us\n1,0,0\n", 2, "positive span"),
    ("Step,Stage(us),start_us\n", 1, "no data rows"),
])
def test_present_csv_step_marker_errors_include_file_and_row(tmp_path, contents, line, message):
    path = tmp_path / "step_trace_time.csv"
    path.write_text(contents)
    source = RankSource("rank_0", 0, str(tmp_path), None, None, "csv")
    with pytest.raises(ProfilerSchemaError, match=rf"step_trace_time.csv: row {line}: .*{message}"):
        _native_windows_for_source(source, timeout_s=2)


def test_csv_step_marker_keeps_integer_id_and_local_origin(tmp_path):
    (tmp_path / "step_trace_time.csv").write_text("Step,Stage(us),start_us\n9007199254740993,2,10.5\n")
    source = RankSource("rank_0", 0, str(tmp_path), None, None, "csv")
    rows, table = _native_windows_for_source(source, timeout_s=2)
    assert table == "step_trace_time.csv"
    assert (rows[0]["step"], rows[0]["start_ns"], rows[0]["end_ns"]) == (
        9007199254740993, 10_500, 12_500,
    )


@pytest.mark.parametrize("contents", [b"{", b"[]", b"\xff"])
def test_scene_inference_requires_absence(tmp_path, contents):
    scene = tmp_path / "scene.json"
    resolved, _ = _auto_resolve_scene(tmp_path, {"mode": "auto"}, [], [{"table": "PYTORCH_API"}])
    assert resolved["framework"] == "torch_npu"
    scene.write_bytes(contents)
    with pytest.raises(ProfilerSchemaError, match="scene.json: invalid scene document"):
        _auto_resolve_scene(tmp_path, {"mode": "auto"}, [], [{"table": "PYTORCH_API"}])
    scene.write_text("{}")
    resolved, _ = _auto_resolve_scene(tmp_path, {"mode": "auto"}, [], [{"table": "PYTORCH_API"}])
    assert "framework" not in resolved


_SETPRIV = shutil.which("setpriv")


@pytest.mark.skipif(
    os.name != "posix" or (os.geteuid() == 0 and (sys.platform != "linux" or _SETPRIV is None)),
    reason="root needs Linux setpriv to run the listing with ordinary file permissions",
)
@pytest.mark.parametrize("leaf", ["mindstudio_profiler_output", "ASCEND_PROFILER_OUTPUT"])
def test_rank_discovery_surfaces_directory_listing_errors(tmp_path, leaf):
    blocked = tmp_path / "rank_1" / leaf
    blocked.mkdir(parents=True)
    repo = Path(__file__).resolve().parents[2]
    code = f"""
import json
import sys
sys.path.insert(0, {str(repo)!r})
from mindie_agent.profiler.analyze.segment import discover_rank_sources
from mindie_agent.profiler.sources.events import ProfilerUsageError

try:
    discover_rank_sources({str(tmp_path)!r})
except ProfilerUsageError as error:
    print(json.dumps({{"message": str(error), "cause": type(error.__cause__).__name__}}))
else:
    raise AssertionError("discovery accepted an unreadable output directory")
"""
    argv = (sys.executable, "-I", "-c", code)
    if os.geteuid() == 0:
        argv = (_SETPRIV, "--bounding-set=-dac_override,-dac_read_search", *argv)
    blocked.chmod(0o000)
    try:
        child = run_owned(ProcessSpec(argv, Deadline.from_timeout(10)))
    finally:
        blocked.chmod(0o700)
    assert child.exit_code == 0, child.stderr
    result = json.loads(child.stdout)
    assert result["cause"] == "PermissionError"
    assert str(blocked) in result["message"]
    assert os.strerror(errno.EACCES) in result["message"]


def test_rank_discovery_surfaces_non_directory_mindstudio_output(tmp_path):
    rank = tmp_path / "rank_1"
    rank.mkdir()
    (rank / "op_summary_0.csv").write_text("Name\nMatMul\n", encoding="utf-8")
    (rank / "mindstudio_profiler_output").write_text("not a directory", encoding="utf-8")
    with pytest.raises(ProfilerUsageError, match="rank_1.*mindstudio_profiler_output") as error:
        discover_rank_sources(tmp_path)
    assert isinstance(error.value.__cause__, NotADirectoryError)


def _observation(events, window):
    source = SourceRef("rank_0", 0, "trace", "trace_view.json", "trace_view.json", None, 0, "trace", "trace")
    return Observation("rank_0", 0, window, account_window(events, window), events,
                       source, QueryStats("rank_0", "test", budget=10))


def test_cross_rank_uses_canonical_moe_union_and_withholds_unknown_masking(tmp_path):
    source = _trace_source(tmp_path / "trace_view.json")
    keyword = chrome_event(source, 0, {
        "ph": "X", "cat": "kernel", "name": "GroupedMatmul", "ts": 0, "dur": 2000,
        "args": {"Stream Id": 1},
    })
    comm = replace(keyword, name="Collective", block="Comm", is_comm=True, stream_id="2")
    obs = _observation([keyword, comm], Window(1_000_000, 2_000_000))
    obs.accounting.exposed_comm_ns = None
    assert _local_moe_ms(obs) == 0
    result = evaluate_ep_load_balance([obs])
    assert result["per_rank_moe_compute_ms_p50"] == {"rank_0": 0}
    assert result["per_rank_moe_keyword_candidate_union_ms_p50"] == {"rank_0": 1}
    assert result["comm_masking_ratio_p50"] is None
    assert result["per_rank_comm_masking_unavailable_reasons"] == {"rank_0": ["exposed_comm_unavailable"]}
    assert result["dual_stream_overlap_active"] is False
    obs.accounting.exposed_comm_ns = 0
    result = evaluate_ep_load_balance([obs])
    assert result["comm_masking_ratio_p50"] == 1
    assert result["dual_stream_overlap_active"] is True
    assert _local_moe_ms(replace(obs, accounting=replace(obs.accounting, available=False))) is None
    assert _local_moe_ms(_observation([replace(keyword, block="MoE")], obs.window)) == 1


@pytest.mark.parametrize(("raw", "expected"), [("", None), ("0", 0), ("9", 9), ("stream_9", None), ("9/1", None)])
def test_anomaly_stream_id_requires_full_numeric_identity(tmp_path, raw, expected):
    event = chrome_event(_trace_source(tmp_path / "trace_view.json"), 0, {
        "ph": "X", "cat": "kernel", "ts": 0, "dur": 1, "args": {"Stream Id": raw},
    })
    assert _stream_id(event) == expected


def test_case_parallel_axes_use_canonical_aliases_and_reject_unresolved_axes():
    axes = {"tensor_parallel_size": 2, "prefill_context_parallel_size": 1,
            "pipeline_parallel_size": 3, "data_parallel_size": 2}
    assert _parallel_dims({"runtime": {"parallel": {**axes, "dp": 2}}}) == (2, 1, 3, 2)
    assert _parallel_dims({"runtime": {"dp": 1, "parallel": {**axes, "dp": 2}}}) is None
    assert _parallel_dims({"runtime": {"parallel": {**axes, "tp": 1}}}) is None
    assert _parallel_dims({"runtime": {"parallel": {**axes, "data_parallel_size": True}}}) is None
    assert _parallel_dims({"runtime": {"parallel": {"tp": 2}}}) is None


def test_auto_step_requires_explicit_full_range_when_no_windows_are_found(tmp_path):
    path = tmp_path / "trace_view.json"
    path.write_text('{"traceEvents": []}')
    with pytest.raises(NoAutoStepWindows, match="--full-range"):
        analyze_profile(path, source="trace", auto_step=True)


@pytest.mark.parametrize("kind", ["db", "csv", "trace"])
def test_full_range_empty_capture_has_source_but_no_fabricated_window(tmp_path, kind):
    if kind == "trace":
        path = tmp_path / "trace_view.json"
        path.write_text('{"traceEvents": []}')
    elif kind == "csv":
        path = tmp_path / "kernel_details.csv"
        path.write_text("Name,Start Time(us),Duration(us),Accelerator Core\n")
    else:
        path = tmp_path / "ascend_pytorch_profiler_0.db"
        with closing(open_database(path)) as con:
            con.executescript("""
                CREATE TABLE TASK(globalTaskId, startNs, endNs, deviceId,
                                  streamId, taskId, modelId, contextId, taskType);
                CREATE TABLE COMPUTE_TASK_INFO(name, globalTaskId, opType, taskType);
                CREATE TABLE STRING_IDS(id, value);
            """)
    report = analyze_profile(path, source=kind, full_range=True)
    assert report["window_accounting"] == []
    assert report["source_identity"]["sources"][0]["kind"] == kind
    limitation, = [row for row in report["limitations"] if row["code"] == "empty_source"]
    assert "Window bounds are unavailable." in limitation["detail"]
    assert report["step_accounting"]["device_uncovered_ms_p50"] is None
    assert "host_gap_ms_p50" not in report["step_accounting"]


def test_aclgraph_ingress_requires_explicit_nodes():
    with pytest.raises(ACLGraphModelError, match="migration to explicit nodes"):
        ParallelRegion.from_mapping({"name": "pair", "branch_a": {}, "branch_b": {}})
    region = ParallelRegion.from_mapping({
        "name": "dag",
        "nodes": [{"id": "producer", "stream_id": 1, "duration_us": 4},
                  {"id": "consumer", "stream_id": 2, "duration_us": 2}],
        "dependencies": [["producer", "consumer"]],
    })
    assert region.dag.order == ("producer", "consumer")
    assert region.dag.critical_path_us == 6


def test_structure_seal_accepts_only_current_definition():
    body = {"schema_version": "mindie-model-structure/1", "nodes": []}
    metadata = {"native_calls": [], "native_call_coverage": {}}
    current = _seal_digest(body)
    assert verify_graph_id({**body, **metadata, "graph_id": current}) == current
    with pytest.raises(ProfilerUsageError, match="re-export"):
        verify_graph_id({**body, **metadata, "graph_id": _seal_digest({**body, **metadata})})


def test_digest_corroborates_but_cannot_certify_issue_law():
    law = ISSUE_LAWS[0]
    identity = deployment_source_identity(law["legacy_image_digests"][0])
    assert identity["source_scope"] == law["scope"]
    assert not _source_certifies_law(identity, law)
    verified = deployment_source_identity(implementation={
        "kernel_source": law["kernel_source"], "wrapper_source": law["wrapper_source"],
    })
    assert _source_certifies_law(verified, law)
    assert not _source_certifies_law({**verified, "wrapper_revision": "unknown"}, law)


def test_structure_targets_are_the_canonical_class():
    assert structure_subgraphs.StructureTargets is StructureTargets
    assert structure_subgraphs.StructureTargetError is StructureTargetError


def test_accounting_and_active_report_use_canonical_uncovered_time(tmp_path):
    source = _trace_source(tmp_path / "trace_view.json")
    event = chrome_event(source, 0, {"ph": "X", "cat": "kernel", "ts": 0, "dur": 2})
    obs = _observation([event, replace(event, start_ns=3_000, end_ns=4_000)], Window(0, 5_000))
    assert obs.accounting.device_uncovered_ns == 1_000
    assert not hasattr(obs.accounting, "host_gap_ns")
    row, = _window_accounting([obs])
    assert row["device_uncovered_ms"] == 0.001
    assert "host_gap_ms" not in row
    summary = aggregate_observations([obs])
    assert summary["device_uncovered_ms_p50"] == 0.001
    assert "host_gap_ms_p50" not in summary


def test_auto_step_without_any_window_marks_the_report_and_receipt_degraded(tmp_path, capsys):
    from mindie_agent.profiler.__main__ import main

    path = tmp_path / "kernel_details.csv"
    path.write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us)\n"
        "Add,Add,AI_CORE,10,2\n"
        "RmsNorm,RmsNorm,AI_CORE,13,2\n",
        encoding="utf-8",
    )
    args = ["analyze", "--root", str(path), "--source", "csv", "--auto-step"]
    assert main(args) == 0
    rollup = json.loads(capsys.readouterr().out)
    assert rollup["window_count"] == rollup["step_count"] == 0
    assert rollup["degraded"] is True
    assert [row["code"] for row in rollup["degraded_reasons"]] == ["no_complete_layer"]

    output = tmp_path / "report.json"
    assert main([*args, "--output", str(output)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["degraded"] is True
    assert receipt["unsliceable_reason"] == "no_complete_layer"
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["degraded"] is True
    assert [row["code"] for row in report["degradation_reasons"]] == ["no_complete_layer"]

    # The same events are valid when the caller explicitly asks for a whole capture.
    full = analyze_profile(path, full_range=True, source="csv")
    assert full["degraded"] is False
    assert full["window_accounting"][0]["event_count"] == 2
