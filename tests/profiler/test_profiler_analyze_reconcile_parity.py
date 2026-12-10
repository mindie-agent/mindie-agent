# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CE-E4 communication normalization parity across profiler entry points."""

import csv
import json
from dataclasses import replace

import pytest
from mindie_agent.contracts.reconciliation import (
    ExpectedHardwareProfile,
    ObservedKernelRecord,
    ObservedStepAccounting,
    ObservedStepBundle,
)
from mindie_agent.core.sqlite import open_database
from mindie_agent.profiler import Event, Window, analyze_profile
from mindie_agent.profiler.analyze.accounting import account_window
from mindie_agent.profiler.analyze.analyze import _observations_for_rank
from mindie_agent.profiler.analyze.classify import apply, classify_event
from mindie_agent.profiler.analyze.cross_rank import (
    attribute_cluster_stragglers_and_links,
    cross_rank_stats,
)
from mindie_agent.profiler.analyze.segment import discover_rank_sources
from mindie_agent.profiler.reconcile.comm_and_host import comm_diffs
from mindie_agent.profiler.reconcile.ingest import capture_device_rows, restrict_capture
from mindie_agent.profiler.sources.comm_normalize import (
    classify_comm_event_role,
    decompose_cross_rank_entry_skew,
)
from test_structure_mapping import structure

pytestmark = pytest.mark.tier0

_WRAPPER = "hcom_allReduce__503_0_1"
_HCCL_TYPE = "hcom_allReduce"
_SHADOW = "allreduceAicpuKernel"
_CSV_COLUMNS = (
    "Name", "Type", "Accelerator Core", "Start Time(us)", "Duration(us)",
    "Stream ID", "Task ID", "Device_id", "Wait Time(us)",
)


def _event(name, start_ns, end_ns, *, op_type=None, core="COMMUNICATION", task="1"):
    return Event(
        "rank_0", 0, name, op_type or name, core, core, task, task, "0",
        start_ns, end_ns, "test", "TASK",
    )


def _bundle(*rows):
    return ObservedStepBundle(
        "capture://step", "digest", "model", 0, "eager", rows, ObservedStepAccounting(0, 0, 0, 0, 0),
    )


@pytest.mark.parametrize(
    ("shadow_start", "physical"), [(None, True), (0, True), (1000, True), (5000, True), (1000, False)],
)
def test_scheduler_shadows_stay_out_of_the_device_timeline(shadow_start, physical):
    rows = [_event(_HCCL_TYPE, 0, 9000)] if physical else []
    if shadow_start is not None:
        rows.append(_event(_SHADOW, shadow_start, shadow_start + 7000, core="AI_CPU", task="2"))
    apply(rows)
    result = account_window(rows, Window(0, 12_000))
    expected = 9000 if physical else 0
    assert result.exposed_comm_ns == expected
    assert result.observed_event_span_ns == result.busy_union_ns == result.device_activity_sum_ns == expected
    assert result.device_uncovered_ns == result.block_union_ns["Host_Gap"] == 0
    assert result.block_union_ns["Unclassified"] == result.block_event_count["Unclassified"] == 0
    assert result.aicpu_event_count == result.exposed_aicpu_ns == 0
    assert result.aicpu_schedule_shadow_event_count == int(shadow_start is not None)
    assert result.aicpu_schedule_shadow_union_ns == (7000 if shadow_start is not None else 0)
    assert result.first_event_ns == (0 if physical else None)
    assert result.last_event_ns == (9000 if physical else None)


@pytest.mark.parametrize("name", ["hcom_receive_AicpuKernel_2", "hcom_allReduce_AicpuKernel_503_0_1"])
def test_numbered_aicpu_collectives_are_physical(name):
    assert classify_comm_event_role(name, core="AI_CPU") == "physical_comm"
    result = classify_event(name=name, core="AI_CPU")
    assert (result.is_comm, result.is_aicpu, result.is_hccl_aicpu_shadow, result.block) == (
        True, True, False, "Comm",
    )


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(_CSV_COLUMNS)
        for task, (name, op_type, core, left, right, wait) in enumerate(rows, 1):
            writer.writerow((name, op_type, core, left / 1000, (right - left) / 1000, task, task, 0, wait / 1000))


def _write_db(path):
    with open_database(path) as db:
        db.executescript("""
            CREATE TABLE STRING_IDS(id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE TASK(
                globalTaskId INTEGER, startNs INTEGER, endNs INTEGER, deviceId INTEGER,
                streamId INTEGER, taskId INTEGER, modelId INTEGER, contextId INTEGER, taskType INTEGER
            );
            CREATE TABLE COMPUTE_TASK_INFO(
                name INTEGER, globalTaskId INTEGER, opType INTEGER, taskType INTEGER, waitNs INTEGER
            );
            CREATE TABLE COMMUNICATION_OP(
                opName INTEGER, opType INTEGER, startNs INTEGER, endNs INTEGER, deviceId INTEGER, rankSize INTEGER,
                connectionId INTEGER
            );
            INSERT INTO STRING_IDS VALUES
                (1,'hcom_allReduce__503_0_1'), (2,'hcom_allReduce'), (3,'aivkernel'),
                (4,'AI_VECTOR_CORE'), (5,'allreduceAicpuKernel'), (6,'AI_CPU');
            INSERT INTO TASK VALUES (2,1500,10500,0,2,2,0,0,4), (3,6000,13000,0,3,3,0,0,6);
            INSERT INTO COMPUTE_TASK_INFO VALUES (3,2,2,4,0), (5,3,5,6,0);
            INSERT INTO COMMUNICATION_OP VALUES (1,2,1000,10000,0,2,1);
        """)


def _write_trace(path, rows):
    path.write_text(json.dumps({"traceEvents": [
        {"ph": "X", "cat": "kernel", "name": name, "ts": left / 1000, "dur": (right - left) / 1000,
         "args": {"op_type": op_type, "core": core, "stream_id": task, "task_id": task, "device_id": 0,
                  "wait_ns": wait}}
        for task, (name, op_type, core, left, right, wait) in enumerate(rows, 1)
    ]}), encoding="utf-8")


def _write_aggregate(path, rows, *, late_child=False, truncate=False):
    operators = []
    indices = {}
    samples = []
    for name, op_type, core, left, right, _ in rows:
        index = indices.setdefault((name, op_type, core), len(operators))
        if index == len(operators):
            operators.append({
                "name": name, "op_type": op_type, "kind": "hccl" if core == "COMMUNICATION" else "kernel",
                "total_ns": 0, "count": 0, "max_ns": 0,
            })
        operator = operators[index]
        duration = right - left
        operator["count"] += 1
        operator["total_ns"] += duration
        operator["max_ns"] = max(operator["max_ns"], duration)
        samples.append([index, left, duration])
    if late_child:
        # A real child beyond the retained aggregate prefix is still matched.
        shadow = samples[2]
        samples[1:1] = [shadow] * 512
        operators[2]["count"] += 512
        operators[2]["total_ns"] += 512 * shadow[2]
    path.write_text(json.dumps({
        "operators": operators, "sample_events": samples[:512] if truncate else samples, "interval_count": len(samples),
        "observed_event_span_ns": 12_000, "device_busy_union_ns": 12_000,
        "exposed_comm_ns": 5000, "device_uncovered_ns": 0,
    }), encoding="utf-8")


def _observe(path, kind, *, sample_limit=4096, window=None):
    item, = discover_rank_sources(path, source="auto" if kind == "aggregate" else kind)
    _, (observation,) = _observations_for_rank(
        item, [] if window is None else [window], full_range=window is None, hash_sources=False, max_rows=10_000,
        query_timeout_s=1, csv_timeout_s=1, sample_limit=sample_limit, group_limit=10,
        request_wall_ns=None, limitations=[], query_timings=[], schema_rows=[],
    )
    return observation


@pytest.mark.parametrize("kind", ["db", "csv", "trace"])
def test_wrapper_pair_crosses_window_boundary(tmp_path, kind):
    rows = [
        (_WRAPPER, _HCCL_TYPE, "COMMUNICATION", 1000, 10_000, 0),
        ("aivkernel", _HCCL_TYPE, "AI_VECTOR_CORE", 1500, 10_500, 0),
    ]
    if kind == "db":
        path = tmp_path / "ascend_pytorch_profiler.db"
        _write_db(path)
    elif kind == "csv":
        path = tmp_path / "kernel_details.csv"
        _write_csv(path, rows)
    else:
        path = tmp_path / "trace_view.json"
        _write_trace(path, rows)
    observation = _observe(path, kind, window=Window(1000, 1250))
    assert observation.events == []
    assert observation.stats.rows_selected == observation.accounting.comm_event_count == 0
    assert observation.accounting.available is False
    assert observation.accounting.exposed_comm_ns is None


@pytest.mark.parametrize("kind", ["db", "csv", "trace"])
def test_wrapper_pairing_keeps_out_of_window_competitor(tmp_path, kind):
    rows = [
        (_WRAPPER, _HCCL_TYPE, "COMMUNICATION", 1000, 10_000, 0),
        ("aivkernel", _HCCL_TYPE, "AI_VECTOR_CORE", 1500, 10_500, 0),
        (_WRAPPER, _HCCL_TYPE, "COMMUNICATION", 2000, 11_000, 0),
    ]
    if kind == "db":
        path = tmp_path / "ascend_pytorch_profiler.db"
        _write_db(path)
        with open_database(path) as db:
            db.execute("INSERT INTO COMMUNICATION_OP VALUES (1,2,2000,11000,0,2,2)")
    elif kind == "csv":
        path = tmp_path / "kernel_details.csv"
        _write_csv(path, rows)
    else:
        path = tmp_path / "trace_view.json"
        _write_trace(path, rows)
    observation = _observe(path, kind, window=Window(1000, 1250))
    wrapper, = observation.events
    assert wrapper.name == _WRAPPER
    assert observation.stats.rows_selected == observation.accounting.comm_event_count == 1
    assert observation.accounting.exposed_comm_ns == 250


@pytest.mark.parametrize(("has_pair", "has_shadow"), [(True, False), (False, True), (True, True)])
def test_native_aggregate_with_unsampled_normalization_withholds_accounting(tmp_path, has_pair, has_shadow):
    path = tmp_path / "worker_pid1_dev0_gen0.json"
    rows = [("RmsNorm", "RmsNorm", "AI_VECTOR_CORE", 0, 1000, 0)] * 512
    if has_pair:
        rows.extend([
            (_WRAPPER, _HCCL_TYPE, "COMMUNICATION", 1000, 10_000, 0),
            ("aivkernel", _HCCL_TYPE, "AI_VECTOR_CORE", 1500, 10_500, 0),
        ])
    if has_shadow:
        rows.append((_SHADOW, _SHADOW, "AI_CPU", 6000, 13_000, 0))
    _write_aggregate(path, rows)
    assert _observe(path, "aggregate").accounting.event_count == len(rows) - int(has_pair)
    _write_aggregate(path, rows, truncate=True)
    observation = _observe(path, "aggregate")
    totals = observation.accounting
    assert totals.event_count is None
    assert totals.aicpu_event_count == 0
    assert totals.aicpu_schedule_shadow_event_count == int(has_shadow)
    assert totals.comm_event_count == (None if has_pair else 0)
    assert totals.device_activity_sum_ns == (None if has_pair else 512_000)
    assert totals.busy_union_ns is totals.device_uncovered_ns is totals.exposed_comm_ns is None
    report = analyze_profile(path, full_range=True)
    assert report["degraded"] is True
    assert "aggregate_comm_normalization_incomplete" in {item["code"] for item in report["degradation_reasons"]}
    window, = report["window_accounting"]
    assert window["event_count"] is window["comparison_event_count"] is None
    rank, = report["step_accounting"]["by_rank"]
    assert rank["event_count"] is None
    assert window["comm_event_count"] == totals.comm_event_count
    assert window["device_busy_union_ms"] is window["exposed_comm_ms"] is None
    comm, = (row for row in report["semantic_block_breakdown"] if row["block"] == "Comm")
    assert comm["event_count"] == totals.comm_event_count


def test_csv_scheduler_shadow_does_not_trigger_aicpu_fallback(tmp_path):
    path = tmp_path / "kernel_details.csv"
    _write_csv(path, [
        (_HCCL_TYPE, _HCCL_TYPE, "COMMUNICATION", 1000, 2000, 0),
        (_SHADOW, _SHADOW, "AI_CPU", 1500, 8500, 0),
    ])
    totals = _observe(path, "csv").accounting
    assert totals.exposed_comm_ns == 1000
    assert totals.exposed_aicpu_ns == totals.aicpu_event_count == 0
    assert totals.aicpu_schedule_shadow_union_ns == 7000
    assert totals.aicpu_schedule_shadow_event_count == 1
    report = analyze_profile(path, full_range=True)
    window, = report["window_accounting"]
    assert window["exposed_comm_ms"] == 0.001
    assert window["exposed_aicpu_ms"] == 0
    assert "aicpu_fallback_exposed" not in {item["finding_type"] for item in report["findings"]}


@pytest.mark.parametrize("kind", ["db", "csv", "trace", "aggregate"])
def test_wrapper_uses_child_interval_and_keeps_both_source_bindings(tmp_path, kind):
    rows = [
        (_WRAPPER, _HCCL_TYPE, "COMMUNICATION", 1000, 10_000, 2000),
        ("aivkernel", _HCCL_TYPE, "AI_VECTOR_CORE", 1500, 10_500, 0),
        (_SHADOW, _SHADOW, "AI_CPU", 6000, 13_000, 0),
    ]
    if kind == "db":
        path = tmp_path / "ascend_pytorch_profiler.db"
        _write_db(path)
    elif kind == "csv":
        path = tmp_path / "kernel_details.csv"
        _write_csv(path, rows)
    elif kind == "trace":
        path = tmp_path / "trace_view.json"
        _write_trace(path, rows)
    else:
        path = tmp_path / "worker_pid1_dev0_gen0.json"
        _write_aggregate(path, rows, late_child=True)

    profile = _observe(path, kind)
    physical, = [event for event in profile.events if event.is_comm]
    shadows = [event for event in profile.events if event.is_hccl_aicpu_shadow]
    assert shadows and {event.name for event in shadows} == {_SHADOW}
    assert profile.accounting.aicpu_schedule_shadow_union_ns == 7000
    assert profile.accounting.exposed_comm_ns == profile.accounting.busy_union_ns == 9000
    assert profile.accounting.block_union_ns["Host_Gap"] == 0
    assert profile.accounting.comm_event_count == 1
    assert physical.name == "aivkernel"

    observed_rows = (
        ObservedKernelRecord(_WRAPPER, _HCCL_TYPE, "HCCL", 1000, 9, wait_us=2, device_id=0, stream_id=1),
        ObservedKernelRecord("aivkernel", _HCCL_TYPE, "AIV", 1500, 9, device_id=0, stream_id=2),
        ObservedKernelRecord(_SHADOW, _SHADOW, "AI_CPU", 6000, 7, family="hccl_aicpu_schedule"),
    )
    bundle = _bundle(*observed_rows)
    (reconciled,), _ = capture_device_rows(bundle)
    assert reconciled.interval_ns == (physical.start_ns, physical.end_ns) == (1500, 10_500)
    assert restrict_capture(bundle, bundle.kernels).accounting.exposed_comm_us == 9
    if kind in {"csv", "trace"}:
        assert physical.wait_ns == reconciled.wait_us * 1000 == 2000
        assert physical.wait_status == "bound"
        assert physical.wait_source and physical.wait_provenance
        sampled = _observe(path, kind, sample_limit=1)
        assert len(sampled.events) == 1
        assert sampled.events[0].locator == physical.locator
    if kind == "db":
        assert physical.locator["rank_size"] == 2

    report = analyze_profile(
        path, source="auto" if kind == "aggregate" else kind, full_range=True, structure=structure(), mapping_limit=1,
    )
    mapping, = report["structure_mapping"]["event_mappings"]
    assert (mapping["start_ns"], mapping["end_ns"]) == reconciled.interval_ns
    assert mapping["locator"] == physical.locator
    wrapper, child = (mapping["locator"][key] for key in ("hccl_wrapper", "hccl_aiv_child"))
    assert wrapper["event_id"] != child["event_id"]
    assert child["event_id"] == replace(physical, locator=child["locator"]).event_id
    assert wrapper["locator"] != child["locator"]
    assert wrapper["name"] == _WRAPPER
    if kind in {"csv", "trace"}:
        readiness, = report["collective_readiness"]["communication"]["ranks"].values()
        assert readiness["collective_counts"] == {"allreduce": 1}
        assert readiness["exposed_comm_union_ns"] == 9000


def test_cross_rank_skew_uses_each_calls_fastest_peer(tmp_path):
    observations = []
    for rank, durations in enumerate(((9000, 3000), (2000, 8000))):
        path = tmp_path / f"rank_{rank}" / "kernel_details.csv"
        path.parent.mkdir()
        rows = [
            (f"hcom_allReduce__503_{call}_1", _HCCL_TYPE, "COMMUNICATION", start, start + duration, 0)
            for call, (start, duration) in enumerate(zip((1000, 20_000), durations, strict=True))
        ]
        rows.append((_SHADOW, _SHADOW, "AI_CPU", 21_000, 28_000, 0))
        _write_csv(path, rows)
        observations.append(_observe(path, "csv"))
    cross = cross_rank_stats(observations)
    calls = cross["straggler_and_link_attribution"]["collectives"]
    assert len(calls) == 2
    for call, durations_us in zip(calls, ((9, 2), (3, 8)), strict=True):
        assert call["entry_skew_unavailable_reason"] is None
        for rank, duration in enumerate(durations_us):
            expected = decompose_cross_rank_entry_skew(duration, durations_us)
            (diff,) = comm_diffs(
                (), (ObservedKernelRecord(
                    _WRAPPER, _HCCL_TYPE, "HCCL", 0, duration, collective_kind="allreduce",
                    wire_bytes=4096, rank_durations_us=durations_us,
                ),), {}, ExpectedHardwareProfile("test-sku", "test", nominal_clock_mhz=1000), 0,
            )
            assert (diff.wire_est_us, diff.entry_skew_us) == expected
            assert (call["wire_est_us"], call["entry_skew_us_by_rank"][f"rank_{rank}"]) == expected


def test_rank_wall_time_skew_cannot_supply_missing_call_evidence(tmp_path):
    observations = []
    for rank, duration in enumerate((9_000, 13_000)):
        path = tmp_path / f"rank_{rank}" / "kernel_details.csv"
        path.parent.mkdir()
        name = f"hcom_allReduce__503_{rank}_1"
        _write_csv(path, [(name, _HCCL_TYPE, "COMMUNICATION", 0, duration, 0)])
        observations.append(_observe(path, "csv"))
    cross = cross_rank_stats(observations)
    assert cross["local_wall_skew_ms"] == pytest.approx(0.004)
    attribution = cross["straggler_and_link_attribution"]
    assert attribution["collectives"] == []
    assert attribution["entry_skew_unavailable_reason"] == "insufficient_per_call_peer_durations"


@pytest.mark.parametrize(("peer", "matched"), [
    ("tp-a_0_1", True), ("tp-b_0_1", False), ("tp-a_1_1", False), ("tp-b_1_1", False),
])
@pytest.mark.parametrize("paired", [False, True])
def test_cross_rank_and_readiness_require_the_same_numbered_collective(tmp_path, peer, matched, paired):
    for rank, (suffix, duration) in enumerate(zip(("tp-a_0_1", peer), (9000, 2000), strict=True)):
        path = tmp_path / f"rank_{rank}" / "kernel_details.csv"
        path.parent.mkdir()
        rows = [(f"hcom_allReduce__{suffix}", _HCCL_TYPE, "COMMUNICATION", 0, duration, 0)]
        if paired:
            rows.append(("aivkernel", _HCCL_TYPE, "AI_VECTOR_CORE", 0, duration, 0))
        _write_csv(path, rows)
    report = analyze_profile(tmp_path, full_range=True, source="csv")
    cross = report["step_accounting"]["cross_rank"]["straggler_and_link_attribution"]
    replica, = report["collective_readiness"]["communication"]["replicas"]
    spreads = replica["straggler"]["first_by_kind"]
    if matched:
        call, = cross["collectives"]
        assert replica["matched_collective_counts"] == {"allreduce": 1}
        spread = spreads["allreduce"]
        assert call["wire_est_us"] == spread["wire_est_us"] == 2
        assert call["entry_skew_us_by_rank"] == spread["entry_skew_us_by_rank"] == {"rank_0": 7, "rank_1": 0}
    else:
        assert cross["collectives"] == []
        assert cross["entry_skew_unavailable_reason"] == "insufficient_per_call_peer_durations"
        assert replica["matched_collective_counts"] == spreads == {}
        assert replica["straggler"]["unavailable_reason"] == "no_matched_positive_duration"


def test_cross_rank_and_readiness_use_normalized_db_peer_durations(tmp_path):
    for rank in range(2):
        path = tmp_path / f"rank_{rank}" / "ascend_pytorch_profiler.db"
        path.parent.mkdir()
        _write_db(path)
        if rank == 1:
            with open_database(path) as db:
                db.execute("UPDATE COMMUNICATION_OP SET endNs=3000")
                db.execute("UPDATE TASK SET startNs=1000, endNs=3500 WHERE globalTaskId=2")
    report = analyze_profile(tmp_path, full_range=True, source="db")
    assert len(report["collective_readiness"]["calls"]) == 2
    call, = report["step_accounting"]["cross_rank"]["straggler_and_link_attribution"]["collectives"]
    replica, = report["collective_readiness"]["communication"]["replicas"]
    assert replica["matched_collective_counts"] == {"allreduce": 1}
    spread = replica["straggler"]["first_by_kind"]["allreduce"]
    assert call["wire_est_us"] == spread["wire_est_us"] == 2.5
    assert call["entry_skew_us_by_rank"] == spread["entry_skew_us_by_rank"] == {"rank_0": 6.5, "rank_1": 0}


def test_cross_rank_and_readiness_exclude_csv_peers_crossing_window_end(tmp_path):
    for rank, end in enumerate((10_000, 3000)):
        path = tmp_path / f"rank_{rank}" / "kernel_details.csv"
        path.parent.mkdir()
        _write_csv(path, [(_WRAPPER, _HCCL_TYPE, "COMMUNICATION", 1000, end, 0)])
    report = analyze_profile(tmp_path, windows=[Window(0, 4000)], source="csv")
    attribution = report["step_accounting"]["cross_rank"]["straggler_and_link_attribution"]
    assert attribution["collectives"] == []
    assert attribution["entry_skew_unavailable_reason"] == "insufficient_per_call_peer_durations"
    replica, = report["collective_readiness"]["communication"]["replicas"]
    assert replica["matched_collective_counts"] == replica["straggler"]["first_by_kind"] == {}
    assert replica["straggler"]["unavailable_reason"] == "no_matched_positive_duration"


def test_partial_collective_with_declared_rank_size_has_unavailable_entry_skew():
    result = attribute_cluster_stragglers_and_links(collective_groups=[{
        "collective_op": "allreduce", "rank_size": 4,
        "ranks": [
            {"rank_id": "rank_0", "duration_us": 9},
            {"rank_id": "rank_1", "duration_us": 2},
        ],
    }])
    call, = result["collectives"]
    assert call["wire_est_us"] is None
    assert call["entry_skew_us_by_rank"] is None
    assert call["entry_skew_unavailable_reason"] == "insufficient_per_call_peer_durations"


@pytest.mark.parametrize(("delta", "expected_calls"), [(500, 1), (501, 2)])
def test_stream_matches_late_wrapper_only_inside_canonical_tolerance(tmp_path, delta, expected_calls):
    path = tmp_path / "kernel_details.csv"
    _write_csv(path, [
        ("aivkernel", _HCCL_TYPE, "AI_VECTOR_CORE", 1000 + delta, 10_000 + delta, 0),
        ("RmsNorm", "RmsNorm", "AI_VECTOR_CORE", 20_000, 21_000, 0),
        (_WRAPPER, _HCCL_TYPE, "COMMUNICATION", 1000, 10_000, 2000),
    ])
    profile = _observe(path, "csv", sample_limit=1)
    event, = profile.events
    assert event.name == "aivkernel"
    assert profile.accounting.comm_event_count == expected_calls
    assert ("hccl_wrapper" in event.locator) == (expected_calls == 1)
