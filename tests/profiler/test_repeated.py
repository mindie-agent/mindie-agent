# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise same-stream sequence evidence without a device or a model."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from mindie_agent.core.sqlite import open_database
from mindie_agent.profiler import inventory_phases
from mindie_agent.profiler.analyze.repeated import RepeatedCalls

_CYCLES = [(0, 1000), (1000, 2000)]


def test_sequences_count_disjoint_hits_and_rank_by_device_sum() -> None:
    calls = RepeatedCalls()
    for start, _ in _CYCLES:
        # The second stream overlaps the first. Only measured calls contribute to each sum.
        for i in range(20):
            lo = start + i * 12
            calls.add(lo, lo + 10, 0, "pack" if i % 2 else "cast")
            calls.add(lo + 1, lo + 11, "other", "idx")
        calls.add(start + 250, start + 450, 0, "matrix")
        for i in range(20):
            lo = start + 450 + i * 10
            calls.add(lo, lo + 10, 0, "pack" if i % 2 else "cast")

    first, second = calls.preview(_CYCLES)
    assert first == {
        "calls_per_occurrence": 20, "occurrences": 4, "cycle_count": 2,
        "distinct_names": 2, "total_ms": 800 / 1e6, "first_stream_id": "0",
        "first_start_ns": 0, "first_end_ns": 238,
        "head_names": ["cast", "pack"], "last_name": "pack",
    }
    assert second["total_ms"] == 400 / 1e6
    assert second["occurrences"] == second["cycle_count"] == 2
    assert second["first_stream_id"] == "other"
    assert calls.preview(_CYCLES[:1]) == []


def test_preview_is_bounded_and_counts_cycles_once_across_streams() -> None:
    calls = RepeatedCalls()
    for start, _ in _CYCLES:
        calls.add(start, start + 200, 7, "matrix")
        for i in range(20):
            lo = start + i * 10
            for stream in range(5):
                if i < 16 + stream:
                    calls.add(lo, lo + 10, stream, f"pack_{stream}")
            if i < 16:
                calls.add(lo + 1, lo + 11, 8, "pack_0")
    rows = calls.preview(_CYCLES)
    assert [row["calls_per_occurrence"] for row in rows] == [16, 20, 19, 18]
    assert rows[0]["occurrences"] == 4 and rows[0]["cycle_count"] == 2
    assert rows[0]["first_stream_id"] == "0"


@pytest.mark.parametrize("case", [
    "unknown_stream", "two_streams", "gap", "overlap", "missing_name", "long_name",
    "different_order", "uniform_work", "one_cycle", "partial_stream", "oversized_stream",
])
def test_no_join_across_boundaries_or_unsupported_repetitions(case: str) -> None:
    calls = RepeatedCalls()
    for start, _ in _CYCLES:
        calls.add(start, start + (10 if case == "uniform_work" else 100), 0, "matrix")
        if case == "one_cycle" and start:
            continue
        for i in range(20):
            lo = start + 100 + i * 10
            if i >= 10:
                lo += {"gap": 100, "overlap": -1}.get(case, 0)
            name = "unpack" if i % 2 else "select"
            if i == 10:
                name = {"missing_name": "", "long_name": "x" * 1024}.get(case, name)
            if case == "different_order" and start and i in (10, 11):
                name = "select" if i % 2 else "unpack"
            stream: int | str | None = int(case == "two_streams" and i >= 10)
            if case == "unknown_stream" or (case == "partial_stream" and i == 10):
                stream = None
            if case == "oversized_stream":
                stream = "y" * 1024
            calls.add(lo, lo + 10, stream, name)
            if case == "one_cycle":
                calls.add(lo, lo + 10, 1, name)
    assert calls.preview(_CYCLES) == []


def test_clipped_window_alone_sets_cutoff_and_never_joins_cycles() -> None:
    calls = RepeatedCalls()
    calls.add(-200, -100, None, "unscoped_outside")
    for i in range(100):
        calls.add(i - 100, i - 99, 0, "fast_outside")
    for start, end in _CYCLES:
        calls.add(start, start + 100, 0, "matrix")
        for i in range(16):
            lo = start + 100 + i * 10
            calls.add(lo, lo + 10, 0, "pack")
        # Even a very long call of the same name crossing a boundary must not bias classification.
        calls.add(end - 1, end + 10_000, 1, "pack")
    hit, = calls.preview(_CYCLES)
    assert hit["total_ms"] == 320 / 1e6 and hit["calls_per_occurrence"] == 16
    assert calls.preview([(0, 180), (180, 1000), (1000, 1180), (1180, 2000)]) == []


def test_scheduler_batches_have_no_device_sequence_preview(tmp_path: Path) -> None:
    path = tmp_path / "msprof_rank0.db"
    connection = open_database(path)
    assert connection is not None
    with closing(connection) as con, con:
        con.execute("CREATE TABLE MSTX_EVENTS(startNs, endNs, name)")
        con.executemany(
            "INSERT INTO MSTX_EVENTS VALUES (?, ?, 'execute_context_0(0)_generation_2(2)')", _CYCLES,
        )
    report = inventory_phases(path)
    assert report["ranks"][0]["intervals"][0]["steady_decode_candidate"]
    assert "repeated_sequences" not in report
