# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Round-1 review regressions: CSV step origins, PMU cache/budget, interval lookup.

[Role] Pin the six P1 review fixes that are observable without a live NPU:
  explicit ``step_trace_time.csv`` start timestamps, indexed PMU measurement
  survival through ``iter_windows``, unindexed PMU cache batch scoping, PMU
  budget accounting limited to selected IDs, disjoint-window PMU priming that
  never absorbs gap tasks, and exact ``_IntervalLookup`` containment
  equivalence at 32k nested host spans.
[Invariants] Every DB is synthetic and only exercises in-memory arithmetic plus
  read-only SQLite; no fixture, capture, or holdout path is modified.
[Timeouts & Locks] All scans are bounded (``max_rows``/``timeout_s``); no sleeps.
[Side-Effect Policy] Writes only under pytest ``tmp_path``.
"""

from __future__ import annotations

import csv
import json
import random
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.core.sqlite import open_database
from mindie_agent.profiler.analyze.analyze_windows import (
    _native_windows_for_source,
    resolve_auto_step_windows,
)
from mindie_agent.profiler.analyze.correlate_index import _IntervalLookup
from mindie_agent.profiler.analyze.segment import RankSource
from mindie_agent.profiler.sources.events import ProfilerQueryError, ProfilerSchemaError, Window
from mindie_agent.profiler.sources.sources_db import DbSource, probe_db
from mindie_agent.profiler.sources.sources_db_schema import _PMU_BUDGET_MIN


# --------------------------------------------------------------------------- #
# 1. CSV --auto-step requires a real start timestamp
# --------------------------------------------------------------------------- #
def _step_source(rank_dir: Path) -> RankSource:
    return RankSource("rank_0", 0, str(rank_dir), None, None, "csv")


def _write_step_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def test_csv_auto_step_duration_only_rows_never_fabricate_origins(tmp_path: Path) -> None:
    rank_dir = tmp_path / "rank_0"
    path = rank_dir / "step_trace_time.csv"
    _write_step_csv(path, ["Step ID", "Stage(us)"], [["0", "12500"], ["1", "12500"]])
    source = _step_source(rank_dir)

    with pytest.raises(ProfilerSchemaError, match="invalid step marker header"):
        resolve_auto_step_windows(tmp_path, [source])

    _write_step_csv(
        path,
        ["Step ID", "Step Start Time(us)", "Stage(us)"],
        [["0", "1763456164.89", "12500"], ["1", "1763456177.39", "12500"]],
    )
    windows, table = _native_windows_for_source(source, timeout_s=1.0)
    assert table == "step_trace_time.csv"
    assert windows[0]["start_ns"] == 1_763_456_164_890
    assert windows[0]["end_ns"] == 1_763_456_164_890 + 12_500_000
    assert windows[0]["duration_ms"] == 12.5
    assert windows[0]["start_ns"] != 0  # not fabricated from the step ID

    windows_by_rank, provenance = resolve_auto_step_windows(tmp_path, [source])
    selected = windows_by_rank["rank_0"]
    assert [window.step for window in selected] == [1]
    assert selected[0].start_ns == 1_763_456_177_390
    assert selected[0].end_ns == 1_763_456_177_390 + 12_500_000
    assert provenance["selection_basis"] == "native_step_auto_post_warmup"
    assert provenance["warmup_excluded_steps"] == [0]


# --------------------------------------------------------------------------- #
# 2. Synthetic profiler DBs for PMU regressions
# --------------------------------------------------------------------------- #
def _create_db(path: Path, *, indexed: bool) -> None:
    con = sqlite3.connect(path)
    try:
        con.executescript(
            """
            CREATE TABLE STRING_IDS(id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE TASK(globalTaskId INTEGER, startNs INTEGER, endNs INTEGER,
                              deviceId INTEGER, streamId INTEGER, taskId INTEGER,
                              modelId INTEGER, contextId INTEGER, taskType INTEGER);
            CREATE TABLE COMPUTE_TASK_INFO(
                name INTEGER, globalTaskId INTEGER PRIMARY KEY, blockDim INTEGER,
                mixBlockDim INTEGER, taskType INTEGER, opType INTEGER,
                inputShapes INTEGER, inputDataTypes INTEGER, inputFormats INTEGER,
                outputShapes INTEGER, outputDataTypes INTEGER, outputFormats INTEGER,
                opState INTEGER, waitNs INTEGER);
            CREATE TABLE TASK_PMU_INFO(globalTaskId INTEGER, name INTEGER, value NUMERIC);
            CREATE TABLE META_DATA(name TEXT, value TEXT);
            """
        )
        con.execute("INSERT INTO META_DATA VALUES ('SCHEMA_VERSION', '1.2.0')")
        if indexed:
            con.execute(
                "CREATE INDEX idx_task_pmu_global ON TASK_PMU_INFO(globalTaskId)")
        con.commit()
    finally:
        con.close()


class _Ids:
    def __init__(self, con: sqlite3.Connection) -> None:
        self.con = con
        self.cache: dict[str, int] = {}

    def __call__(self, value: str) -> int:
        if value not in self.cache:
            self.cache[value] = len(self.cache) + 1
            self.con.execute(
                "INSERT INTO STRING_IDS VALUES (?,?)", (self.cache[value], value))
        return self.cache[value]


def _insert_task(con: sqlite3.Connection, ids: _Ids, gid: int, start: int,
                 end: int) -> None:
    con.execute(
        "INSERT INTO TASK VALUES (?,?,?,?,?,?,?,?,?)",
        (gid, start, end, 0, 1, gid, 0, 0, ids("AI_CORE")),
    )
    con.execute(
        "INSERT INTO COMPUTE_TASK_INFO VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (ids("MatMulV2"), gid, 20, 0, ids("AI_CORE"), ids("MatMulV2"),
         ids("[8, 16]"), ids("DT_BF16"), ids("ND"), ids("[8, 8]"),
         ids("DT_BF16"), ids("ND"), ids("dynamic"), 0),
    )


def _insert_pmu(con: sqlite3.Connection, gid: int, metric: int, value: float) -> None:
    con.execute("INSERT INTO TASK_PMU_INFO VALUES (?,?,?)", (gid, metric, value))


def _pmu_status(events, gid: int) -> tuple[str, dict[str, float]]:
    event = next(event for event in events
                 if event.locator.get("task_global_id") == gid)
    return event.pmu_status, dict(event.pmu or ())


@pytest.mark.parametrize("indexed", [False, True])
def test_replayed_id_keeps_pmu_evidence_at_group_scope(tmp_path: Path, indexed: bool) -> None:
    path = tmp_path / "replay.db"
    _create_db(path, indexed=indexed)
    con = open_database(path)
    assert con is not None
    with closing(con), con:
        ids = _Ids(con)
        _insert_task(con, ids, 1, 100, 200)
        con.execute("INSERT INTO TASK SELECT globalTaskId, 300, 400, deviceId, streamId, taskId, "
                    "modelId, contextId, taskType FROM TASK WHERE globalTaskId=1")
        _insert_task(con, ids, 2, 400, 500)
        _insert_task(con, ids, 3, 500, 600)
        for gid in (1, 2, 3):
            _insert_pmu(con, gid, ids("aic_mac_ratio"), 0.75)
            if gid != 3:
                _insert_pmu(con, gid, ids("aic_mac_ratio"), 0.25)

    events, stats = DbSource(probe_db(path)).iter_window(Window(0, 700))
    assert stats.pmu_rows == 5 and stats.pmu_bound_rows == 1 and stats.pmu_ambiguous_rows == 3
    assert _pmu_status(events, 1) == ("ambiguous_task_occurrence", {})
    assert _pmu_status(events, 2) == ("duplicate_metric_rows", {})
    assert _pmu_status(events, 3) == ("bound", {"aic_mac_ratio": 0.75})
    first, second = [e for e in events if e.locator["task_global_id"] == 1]
    assert first.pmu_provenance == second.pmu_provenance
    assert first.pmu_provenance["binding"] == "group_scoped_only"
    assert first.pmu_provenance["per_metric"]["aic_mac_ratio"]["distinct_values"] == 2


@pytest.mark.parametrize("indexed", [False, True])
def test_repeated_pmu_names_preserve_invalid_values_and_unresolved_ids(tmp_path: Path, indexed: bool) -> None:
    path = tmp_path / "metric_names.db"
    _create_db(path, indexed=indexed)
    con = open_database(path)
    assert con is not None
    with closing(con), con:
        ids = _Ids(con)
        for gid in (1, 2):
            _insert_task(con, ids, gid, gid * 100, gid * 100 + 50)
            _insert_pmu(con, gid, ids("aic_mac_ratio"), gid / 4)
            _insert_pmu(con, gid, 9999, 0.0)
        con.execute("INSERT INTO TASK_PMU_INFO VALUES (1, ?, 'invalid')", (ids("aic_mac_ratio"),))
        con.execute("INSERT INTO TASK_PMU_INFO VALUES (1, 'text_metric', 1.25)")
    source = DbSource(probe_db(path))
    window = Window(0, 400)
    for events, stats in (source.iter_window(window), source.iter_windows([window])[0]):
        assert stats.pmu_rows == 6 and stats.pmu_bad_values == 1 and stats.unresolved_string_ids == 1
        assert _pmu_status(events, 1) == ("duplicate_metric_rows", {})
        assert _pmu_status(events, 2) == ("bound", {"aic_mac_ratio": 0.5, "<unresolved:9999>": 0.0})
        summary = events[0].pmu_provenance["per_metric"]
        assert summary["text_metric"]["min"] == summary["text_metric"]["max"] == 1.25
        assert summary["aic_mac_ratio"] == {
            "rows": 2, "values": 1, "distinct_values": 1, "all_zero": False, "min": 0.25, "max": 0.25,
        }


# --------------------------------------------------------------------------- #
# 3. Indexed PMU measurements must survive iter_windows and later batches
# --------------------------------------------------------------------------- #
def test_indexed_pmu_measurements_survive_iter_windows(tmp_path: Path) -> None:
    db_path = tmp_path / "indexed_pmu.db"
    _create_db(db_path, indexed=True)
    con = sqlite3.connect(db_path)
    try:
        ids = _Ids(con)
        _insert_task(con, ids, 1, 1_000, 2_000)
        _insert_pmu(con, 1, ids("aic_mac_ratio"), 0.75)
        con.commit()
    finally:
        con.close()

    window = Window(0, 3_000, step=0, label="step=0")
    source = DbSource(probe_db(db_path))

    events, _stats = source.iter_window(window)
    assert _pmu_status(events, 1) == ("bound", {"aic_mac_ratio": 0.75})

    # The pre-fix cache published {} for indexed tables and dropped the metric.
    batched_events, batched_stats = source.iter_windows([window])[0]
    assert _pmu_status(batched_events, 1) == ("bound", {"aic_mac_ratio": 0.75})
    assert batched_stats.pmu_rows == 1
    assert batched_stats.pmu_bound_rows == 1

    # Cache lifetime is the batch: a later direct read must still query SQL.
    assert source._pmu_cache is None
    later_events, _later_stats = source.iter_window(window)
    assert _pmu_status(later_events, 1) == ("bound", {"aic_mac_ratio": 0.75})


def test_unindexed_pmu_cache_does_not_leak_into_next_batch(tmp_path: Path) -> None:
    db_path = tmp_path / "unindexed_cache.db"
    _create_db(db_path, indexed=False)
    con = sqlite3.connect(db_path)
    try:
        ids = _Ids(con)
        _insert_task(con, ids, 1, 1_000, 2_000)
        _insert_task(con, ids, 2, 101_000, 102_000)
        _insert_pmu(con, 1, ids("aic_mac_ratio"), 0.25)
        _insert_pmu(con, 2, ids("aic_mac_ratio"), 0.50)
        con.commit()
    finally:
        con.close()

    source = DbSource(probe_db(db_path))
    first = Window(0, 3_000, step=0, label="step=0")
    second = Window(100_000, 103_000, step=1, label="step=1")

    events, _stats = source.iter_windows([first])[0]
    assert _pmu_status(events, 1) == ("bound", {"aic_mac_ratio": 0.25})
    assert source._pmu_cache is None

    events, _stats = source.iter_window(second)
    assert _pmu_status(events, 2) == ("bound", {"aic_mac_ratio": 0.50})


# --------------------------------------------------------------------------- #
# 4. PMU budget counts only selected IDs, not unrelated range rows
# --------------------------------------------------------------------------- #
def test_pmu_budget_ignores_unrelated_rows_in_range_scan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "pmu_budget.db"
    _create_db(db_path, indexed=False)
    selected = [*range(1, 401), 100_002]
    con = sqlite3.connect(db_path)
    try:
        ids = _Ids(con)
        for gid in selected:
            _insert_task(con, ids, gid, 1_000, 2_000)
        metric = ids("aic_mac_ratio")
        con.executemany(
            "INSERT INTO TASK_PMU_INFO VALUES (?,?,?)",
            ((gid, metric, 1.0) for gid in range(1, 100_003)),
        )
        con.commit()
    finally:
        con.close()

    window = Window(0, 3_000, step=0, label="step=0")
    source = DbSource(probe_db(db_path))

    # Direct read > 400 IDs uses the unindexed range scan and its consume()
    # budget: only the 401 selected rows may be charged.
    events, stats = source.iter_window(window, max_rows=500)
    assert len(events) == len(selected)
    assert stats.pmu_rows == len(selected)
    assert all(event.pmu_status == "bound" for event in events)

    # iter_windows primes the cache through the other range scan; the same
    # selected-only accounting applies there.
    batch, batch_stats = source.iter_windows([window], max_rows=500)[0]
    assert len(batch) == len(selected)
    assert batch_stats.pmu_rows == len(selected)
    assert all(event.pmu_status == "bound" for event in batch)

    advice = tmp_path / "advisor.json"
    advisor = [
        "profiler", "advisor", "--root", str(db_path), "--window", "0:3000", "--unit", "ns",
        "--max-rows", "500", "--output", str(advice), "--json",
    ]
    assert main(advisor) == 0
    assert "db_pmu_skipped" not in json.loads(capsys.readouterr().out)
    assert "limitations" not in json.loads(advice.read_text())

    # Control: a genuinely oversized selected-row set still fails closed.
    with closing(sqlite3.connect(db_path)) as con, con:
        con.executemany(
            "INSERT INTO TASK_PMU_INFO VALUES (1, ?, 1.0)",
            ((metric,) for _ in range(_PMU_BUDGET_MIN - len(selected) + 1)),
        )
    with pytest.raises(ProfilerQueryError, match="PMU row budget.*analyze --skip-db-pmu.*advisor --skip-db-pmu"):
        source.iter_window(window, max_rows=500)
    with pytest.raises(ProfilerQueryError, match="PMU scan exceeded"):
        source.iter_windows([window], max_rows=500)

    # The opt-in timing path must preserve every selected task and mark the lost evidence.
    timed, timed_stats = source.iter_window(window, max_rows=500, include_pmu=False)
    assert len(timed) == len(selected) and timed_stats.pmu_rows == 0
    assert all(not event.pmu and event.pmu_source is None for event in timed)
    report = tmp_path / "timings.json"
    assert main([
        "profiler", "analyze", "--root", str(db_path), "--window", "0:3000", "--unit", "ns",
        "--max-rows", "500", "--skip-db-pmu", "--output", str(report), "--json",
    ]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["db_pmu_skipped"] is True
    result = json.loads(report.read_text())
    assert any(item["code"] == "db_pmu_skipped" for item in result["limitations"])
    assert result["window_accounting"][0]["event_count"] == len(selected)

    assert main([*advisor, "--skip-db-pmu"]) == 0
    assert json.loads(capsys.readouterr().out)["db_pmu_skipped"] is True
    assert json.loads(advice.read_text())["limitations"] == [
        item for item in result["limitations"] if item["code"] == "db_pmu_skipped"
    ]


# --------------------------------------------------------------------------- #
# 5. Disjoint windows must never pull gap tasks into the PMU cache
# --------------------------------------------------------------------------- #
def test_disjoint_windows_prime_cache_without_gap_tasks(tmp_path: Path) -> None:
    db_path = tmp_path / "disjoint_windows.db"
    _create_db(db_path, indexed=False)
    gap_tasks = 200_000
    con = sqlite3.connect(db_path)
    try:
        ids = _Ids(con)
        metric = ids("aic_mac_ratio")
        _insert_task(con, ids, 1, 1_000, 2_000)
        _insert_pmu(con, 1, metric, 0.25)
        _insert_task(con, ids, 2, 101_000, 102_000)
        _insert_pmu(con, 2, metric, 0.50)
        # 200k unselected tasks live strictly between the two windows. Before
        # the fix, the min/max span made them all "wanted" and the PMU scan
        # charged 200_002 rows against a 200_000 row budget.
        gap_ids = range(3, 3 + gap_tasks)
        con.executemany(
            "INSERT INTO TASK VALUES (?,?,?,?,?,?,?,?,?)",
            ((gid, 3_000 + (gid - 3) % 97_000, 3_001 + (gid - 3) % 97_000,
              0, 1, gid, 0, 0, ids("AI_CORE")) for gid in gap_ids),
        )
        con.executemany(
            "INSERT INTO TASK_PMU_INFO VALUES (?,?,?)",
            ((gid, metric, 1.0) for gid in gap_ids),
        )
        con.commit()
    finally:
        con.close()

    windows = [
        Window(0, 3_000, step=0, label="step=0"),
        Window(100_000, 103_000, step=1, label="step=1"),
    ]
    source = DbSource(probe_db(db_path))
    direct = [source.iter_window(window, max_rows=500) for window in windows]
    batched = source.iter_windows(windows, max_rows=500)

    assert [len(events) for events, _stats in direct] == [1, 1]
    assert [len(events) for events, _stats in batched] == [1, 1]
    assert _pmu_status(direct[0][0], 1) == ("bound", {"aic_mac_ratio": 0.25})
    assert _pmu_status(batched[0][0], 1) == ("bound", {"aic_mac_ratio": 0.25})
    assert _pmu_status(direct[1][0], 2) == ("bound", {"aic_mac_ratio": 0.50})
    assert _pmu_status(batched[1][0], 2) == ("bound", {"aic_mac_ratio": 0.50})
    assert [events for events, _stats in direct] == [events for events, _stats in batched]
    assert [stats.pmu_rows for _events, stats in batched] == [1, 1]
    assert source._pmu_cache is None


# --------------------------------------------------------------------------- #
# 6. _IntervalLookup exact input-order equivalence and non-quadratic nesting
# --------------------------------------------------------------------------- #
def _bruteforce(events, start_ns: int, end_ns: int):
    return [
        event for event in events
        if event["start_ns"] <= start_ns and event["end_ns"] >= end_ns
    ]


def test_interval_lookup_matches_bruteforce_with_nesting_and_ties() -> None:
    rng = random.Random(20261014)
    events = []
    for index in range(300):
        start = rng.randrange(0, 100_000)
        event = {
            "name": f"e{index}",
            "start_ns": start,
            "end_ns": start + rng.choice([0, 1, 10, 1_000, 20_000, 200_000]),
        }
        events.append(event)
    # Force equal starts and strict nesting so the tie-break/order rules run.
    events.extend([
        {"name": "outer", "start_ns": 50_000, "end_ns": 150_000},
        {"name": "inner", "start_ns": 50_000, "end_ns": 60_000},
        {"name": "same-start-short", "start_ns": 50_000, "end_ns": 55_000},
    ])
    rng.shuffle(events)

    lookup = _IntervalLookup(events)
    assert _IntervalLookup([]).containing(0, 0) == []
    for _ in range(500):
        start = rng.randrange(0, 120_000)
        end = start + rng.randrange(0, 60_000)
        assert lookup.containing(start, end) == _bruteforce(events, start, end)


def test_interval_lookup_nested_forward_is_not_quadratic() -> None:
    outer = {"name": "model.forward", "start_ns": 0, "end_ns": 32_001 * 100}
    atens = [
        {"name": f"aten::{index}", "start_ns": index * 100,
         "end_ns": index * 100 + 50}
        for index in range(1, 32_001)
    ]
    events = [outer, *atens]
    lookup = _IntervalLookup(events)

    # Every nested aten query is contained by exactly the outer span and itself.
    for index, aten in enumerate(atens):
        found = lookup.containing(aten["start_ns"], aten["end_ns"])
        assert found == [outer, aten], (index, [event["name"] for event in found])

    # Cross-span and unmatchable queries agree with the brute-force definition.
    for start, end in ((100, 3_200_000), (100, 3_200_001), (3_200_050, 3_200_060)):
        assert lookup.containing(start, end) == _bruteforce(events, start, end)

    started = time.perf_counter()
    for aten in atens:
        lookup.containing(aten["start_ns"], aten["end_ns"])
    elapsed = time.perf_counter() - started
    # The reviewed backward scan took 19.7s here; the tree takes ~0.2s.
    assert elapsed < 5.0, elapsed


def test_iter_windows_binds_distinct_deadline_per_progress_handler_and_reexports(tmp_path: Path) -> None:
    from mindie_agent.profiler.sources.sources_db import load_mapping, sha256_file

    db_path = tmp_path / "analysis.db"
    _create_db(db_path, indexed=False)
    with closing(sqlite3.connect(db_path)) as con, con:
        ids = _Ids(con)
        _insert_task(con, ids, 1, 1_000, 2_000)
        _insert_task(con, ids, 2, 11_000, 12_000)
        metric = ids("aic_mac_ratio")
        _insert_pmu(con, 1, metric, 0.25)
        _insert_pmu(con, 2, metric, 0.75)
        # Out-of-window rows make both real PMU range scans invoke SQLite's progress handler.
        con.executemany(
            "INSERT INTO TASK_PMU_INFO VALUES (?, ?, 0.5)",
            ((gid, metric) for gid in range(3, 20_003)),
        )

    source = DbSource(probe_db(db_path))
    assert load_mapping()["db_columns"]["task_required"]
    assert len(sha256_file(db_path)) == 64
    deadlines = {}

    def observe_progress(frame, event, decision):
        if event == "return" and frame.f_code.co_qualname == "DbSource.iter_windows.<locals>.timed_out":
            label = frame.f_back.f_back.f_locals["window"].label
            deadlines.setdefault(label, set()).add((frame.f_locals["_deadline"], decision))

    previous = sys.getprofile()
    sys.setprofile(observe_progress)
    try:
        first, second = source.iter_windows(
            [Window(0, 10_000, label="w1"), Window(10_000, 20_000, label="w2")],
            timeout_s=2.0,
        )
    finally:
        sys.setprofile(previous)

    assert _pmu_status(first[0], 1) == ("bound", {"aic_mac_ratio": 0.25})
    assert _pmu_status(second[0], 2) == ("bound", {"aic_mac_ratio": 0.75})
    assert tuple(deadlines) == ("w1", "w2")
    (first_deadline, first_decision), = deadlines["w1"]
    (second_deadline, second_decision), = deadlines["w2"]
    assert first_decision == second_decision == 0
    assert first_deadline < second_deadline
