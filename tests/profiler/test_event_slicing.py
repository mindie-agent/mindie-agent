# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Chrome trace fixtures exercise host flow selection and device-only boundaries."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest
from mindie_agent.profiler import (
    ABBAArm,
    ABBAWorst,
    CallerRun,
    EventSliceError,
    EventSliceSpec,
    KernelExpectation,
    confirm_abba,
    max_rank_samples,
    slice_event_records,
)

_EXPECTED = (
    KernelExpectation("zero_", 1),
    KernelExpectation("GMM1", 32),
    KernelExpectation("GMM2", 32),
)
_SPEC = EventSliceSpec("iter.start", "iter.end", _EXPECTED, flush_marker="flush.L2")
_DEVICE_ORIGIN = Decimal("1792685755113172.1741")


def _rows(
    count: int = 4, *, flush_link: bool = True, enclosing: bool = False
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for i in range(count):
        # The CPU has enqueued *every* iteration before the first device task begins.
        host = i * 100
        device = _DEVICE_ORIGIN + i * 20
        if enclosing:
            rows.append(
                dict(
                    ph="X", pid=1, tid=10, cat="user_annotation", name="iteration", ts=host, dur=35
                )
            )
        else:
            for marker, start in (("iter.start", host), ("iter.end", host + 30)):
                rows.append(
                    dict(ph="X", pid=1, tid=10, cat="user_annotation", name=marker, ts=start, dur=4)
                )
        rows.append(
            dict(ph="X", pid=1, tid=10, cat="user_annotation", name="flush.L2", ts=host + 8, dur=4)
        )
        for j, (cpu, offset) in enumerate(((1, 0), (9, 1), (14, 2), (31, 10))):
            if j == 1 and not flush_link:
                continue
            flow = f"{i}-{j}"
            rows.append(
                dict(
                    ph="s",
                    cat="async_npu",
                    name="torch_to_npu",
                    id=flow,
                    pid=1,
                    tid=10,
                    ts=host + cpu,
                )
            )
            rows.append(
                dict(
                    ph="f",
                    cat="async_npu",
                    name="torch_to_npu",
                    id=flow,
                    pid=8,
                    tid=17,
                    ts=str(device + offset),
                )
            )
        for offset in (0, 10):
            rows.append(
                dict(
                    ph="X",
                    cat="runtime",
                    pid=8,
                    tid=17,
                    ts=str(device + offset),
                    dur="0.007",
                    name="EVENT RECORD",
                )
            )
        for name, offset, duration, blocks in (
            ("zero_", 1, "0.100", 1),
            ("zero_", 2, "0.125", 1),
            ("GMM1", 4, "1.500", 32),
            ("GMM2", 7, "2.0001", 32),
        ):
            rows.append(
                dict(
                    ph="X",
                    cat="kernel",
                    pid=8,
                    tid=17,
                    ts=str(device + offset),
                    dur=duration,
                    name=name,
                    args={"Block Num": str(blocks)},
                )
            )
        # Other devices and host threads at identical times must not contaminate this slice.
        rows.append(
            dict(
                ph="X",
                pid=99,
                tid=17,
                cat="kernel",
                ts=str(device + 3),
                dur=1,
                name="other_rank",
                args={"Block Num": 1},
            )
        )
        rows.append(dict(ph="s", pid=1, tid=11, cat="torch_to_npu", id=f"other-{i}", ts=host + 1))
    return rows


def test_device_clock_precision_flush_attribution_and_separate_caller(tmp_path: Path) -> None:
    path = tmp_path / "trace_view.json"
    # Encode unquoted fractional JSON numbers to exercise the streaming Decimal adapter.
    raw = json.dumps({"traceEvents": list(reversed(_rows()))})
    path.write_text(re.sub(r'("(?:ts|dur)": )"(\d+\.\d+)"', r"\1\2", raw))
    samples = slice_event_records(
        path, _SPEC, run_id="profile", caller=CallerRun("wall", 0, (Decimal("8.4"), Decimal("9.1")))
    )
    assert [sample.sample_index for sample in samples] == [0, 1]
    assert [sample.caller_us for sample in samples] == [Decimal("8.4"), Decimal("9.1")]
    for sample in samples:
        assert sample.device_sum_us == Decimal("3.6251")
        assert sample.device_span_us == Decimal("7.0001")
        assert sample.kernels == _EXPECTED and sample.excluded_flushes == 1
        assert sample.caller_run_id == "wall"


def test_enclosing_record_function_and_task_type_marker() -> None:
    rows = _rows(3, enclosing=True)
    for row in rows:
        if row.get("name") == "EVENT RECORD":
            row["name"] = "N/A"
            row["args"] = {"Task Type": "EVENT RECORD"}
    (sample,) = slice_event_records(
        rows, replace(_SPEC, start_marker="iteration", end_marker="iteration"), run_id="enclosed"
    )
    assert sample.device_sum_us == Decimal("3.6251")
    assert sample.caller_us is None and sample.caller_run_id is None


def test_no_zero_exclusion_without_matching_flow_and_designated_marker() -> None:
    expected = (KernelExpectation("zero_", 1), *_EXPECTED)
    for rows, spec in (
        (_rows(3, flush_link=False), _SPEC),
        (_rows(3), replace(_SPEC, flush_marker=None)),
    ):
        with pytest.raises(EventSliceError, match="kernel sequence"):
            slice_event_records(rows, spec, run_id="profile")
        (sample,) = slice_event_records(
            rows, replace(spec, expected_kernels=expected), run_id="profile"
        )
        assert sample.excluded_flushes == 0
        assert sample.device_sum_us == Decimal("3.7251")
        assert sample.device_span_us == Decimal("8.0001")


def test_guard_iterations_on_both_sides_and_kernel_signature() -> None:
    with pytest.raises(EventSliceError, match="guard"):
        replace(_SPEC, guard_iterations=0)
    for n in (0, 1, 2):
        with pytest.raises(EventSliceError, match="guard"):
            slice_event_records(_rows(n), _SPEC, run_id="profile")
    with pytest.raises(EventSliceError, match="guard"):
        slice_event_records(_rows(), replace(_SPEC, guard_iterations=2), run_id="profile")
    for signature in (
        _EXPECTED[::-1],
        _EXPECTED[:-1],
        (*_EXPECTED[:2], KernelExpectation("GMM2", 31)),
    ):
        with pytest.raises(EventSliceError, match="kernel sequence or Block Num"):
            slice_event_records(
                _rows(), replace(_SPEC, expected_kernels=signature), run_id="profile"
            )


@pytest.mark.parametrize(
    "corruption", ["missing", "duplicate", "wrong_track", "off_by_tick", "wrong_cat"]
)
def test_reject_missing_or_ambiguous_flow_instead_of_host_boundaries(corruption: str) -> None:
    rows = _rows(3)
    end = next(row for row in rows if row.get("id") == "1-0" and row["ph"] == "f")
    if corruption == "missing":
        rows.remove(end)
    elif corruption == "duplicate":
        rows.append(dict(end))
    elif corruption == "wrong_track":
        end["tid"] = 12
    elif corruption == "off_by_tick":
        end["ts"] = str(_DEVICE_ORIGIN + Decimal("20.0001"))
    else:
        end["name"] = "other_flow"
    with pytest.raises(EventSliceError, match="flow"):
        slice_event_records(rows, _SPEC, run_id="profile")


def test_reject_float_clipped_extra_and_blockless_kernel() -> None:
    for change, message in (
        ({"ts": float(_DEVICE_ORIGIN)}, "exact Decimal"),
        ({"dur": 20}, "crosses"),
        ({"args": {}}, "Block Num"),
        ({"args": [32]}, "arguments"),
        ({"name": None}, "name"),
    ):
        rows = _rows(3)
        task = next(row for row in rows if row.get("name") == "GMM1")
        task.update(change)
        with pytest.raises(EventSliceError, match=message):
            slice_event_records(rows, _SPEC, run_id="profile")
    rows = _rows(3)
    rows.append(
        dict(
            ph="X",
            cat="kernel",
            pid=8,
            tid=42,
            ts=str(_DEVICE_ORIGIN + 24),
            dur=1,
            name="pack",
            args={"Block Num": 1},
        )
    )
    with pytest.raises(EventSliceError, match="kernel sequence"):
        slice_event_records(rows, _SPEC, run_id="profile")


@pytest.mark.parametrize(
    "caller",
    [
        CallerRun("profile", 0, (Decimal(3), Decimal(2))),
        CallerRun("caller", 1, (Decimal(3), Decimal(2))),
        CallerRun("caller", 0, (Decimal(3),)),
        CallerRun("caller", 0, (Decimal(3), Decimal(2)), profiled=True),
    ],
)
def test_never_substitute_profiled_caller(caller: CallerRun) -> None:
    with pytest.raises(EventSliceError, match="unprofiled"):
        slice_event_records(_rows(), _SPEC, run_id="profile", caller=caller)


def test_lockstep_maxima_are_per_sample_and_per_metric() -> None:
    a, b = slice_event_records(
        _rows(), _SPEC, run_id="p", caller=CallerRun("c", 0, (Decimal(9), Decimal(12)))
    )
    c, d = slice_event_records(
        _rows(), _SPEC, run_id="p", rank=1, caller=CallerRun("c", 1, (Decimal(10), Decimal(9)))
    )
    a = replace(a, device_sum_us=Decimal(6))
    c = replace(c, device_span_us=Decimal(10))
    d = replace(d, device_sum_us=Decimal(7))
    first, second = max_rank_samples([d, a, b, c], world_size=2)
    assert (first.sum_rank, first.span_rank, first.caller_rank) == (0, 1, 1)
    assert (first.device_sum_us, first.device_span_us, first.caller_us) == (6, 10, 10)
    assert (second.sum_rank, second.span_rank, second.caller_rank) == (1, 0, 0)
    assert (second.device_sum_us, second.caller_us) == (7, 12)
    for samples in ([a, b, c], [a, a, c], [b, d], [a, replace(c, run_id="other")]):
        with pytest.raises(EventSliceError):
            max_rank_samples(samples, world_size=2)


def test_rank_reduction_rejects_shifted_guards_and_truncated_tail() -> None:
    left = slice_event_records(_rows(4), _SPEC, run_id="p")
    right = slice_event_records(_rows(4), _SPEC, run_id="p", rank=1)
    shifted = slice_event_records(_rows(6), replace(_SPEC, guard_iterations=2), run_id="p", rank=1)
    assert len(left) == len(right) == len(shifted) == 2
    for samples in ((*left, *shifted), (left[0], right[0])):
        with pytest.raises(EventSliceError, match="lockstep"):
            max_rank_samples(samples, world_size=2)


def test_unrelated_host_threads_cannot_pair_brackets_on_the_same_stream() -> None:
    rows = _rows(3)
    for row in rows:
        if row.get("name") == "iter.end" or (row["ph"] == "s" and row.get("id") == "0-3"):
            row["tid"] = 42
    with pytest.raises(EventSliceError, match="host brackets"):
        slice_event_records(rows, _SPEC, run_id="p")


def test_abba_worst_case_is_not_an_average_or_best_arm() -> None:
    arms = [
        ABBAArm(v, str(i), Decimal(bw), Decimal(us))
        for i, (v, bw, us) in enumerate(
            [("old", 128, 40), ("new", 169, 33), ("new", 159, 32), ("old", 131, 41)]
        )
    ]
    assert confirm_abba(arms) == (
        ABBAWorst("old", Decimal(128), Decimal(41)),
        ABBAWorst("new", Decimal(159), Decimal(33)),
    )
    for bad in (arms[:-1], [arms[0], arms[1], arms[3], arms[2]], [*arms[:3], arms[0]]):
        with pytest.raises(EventSliceError, match="ABBA"):
            confirm_abba(bad)


def test_boundary_crossing_on_other_stream_cannot_hide_behind_shorter_task() -> None:
    rows = _rows(3)
    rows.extend(
        [
            dict(
                ph="X",
                cat="kernel",
                name="long",
                pid=8,
                tid=30,
                ts=str(_DEVICE_ORIGIN - 5),
                dur=8,
                args={"Block Num": 1},
            ),
            dict(
                ph="X",
                cat="kernel",
                name="short",
                pid=8,
                tid=31,
                ts=str(_DEVICE_ORIGIN - 3),
                dur=1,
                args={"Block Num": 1},
            ),
        ]
    )
    with pytest.raises(EventSliceError, match="crosses"):
        slice_event_records(rows, _SPEC, run_id="p")


def test_overlapping_tasks_keep_sum_and_gap_inclusive_span_distinct() -> None:
    rows = _rows(3)
    for row in rows:
        if row.get("name") == "GMM1":
            row.update(tid=18, dur=5)
        if row.get("name") == "other_rank":
            row["args"] = {"Block Num": "N/A"}
    (sample,) = slice_event_records(rows, _SPEC, run_id="p")
    assert sample.device_sum_us == Decimal("7.1251")
    assert sample.device_span_us == Decimal("7.0001")


def test_ambiguous_zero_flow_and_host_only_event_records_are_rejected() -> None:
    rows = _rows(3)
    flush_end = next(r for r in rows if r.get("id") == "1-1" and r["ph"] == "f")
    rows.append(dict(flush_end, id="op_flow"))
    with pytest.raises(EventSliceError, match="ambiguous"):
        slice_event_records(rows, _SPEC, run_id="p")
    same_host = _rows(3)
    for row in same_host:
        if row["pid"] == 8:
            row["pid"] = 1
    with pytest.raises(EventSliceError, match="host"):
        slice_event_records(same_host, _SPEC, run_id="p")


def test_inexact_timing_and_nonfinite_rank_samples_are_invalid() -> None:
    rows = _rows(3)
    next(r for r in rows if r.get("name") == "GMM1")["dur"] = "1e-80"
    with pytest.raises(EventSliceError, match="precision"):
        slice_event_records(rows, _SPEC, run_id="p")
    (clean,) = slice_event_records(_rows(3), _SPEC, run_id="p")
    with pytest.raises(EventSliceError, match="duration"):
        max_rank_samples([replace(clean, device_sum_us=Decimal("NaN"))], world_size=1)
    with pytest.raises(EventSliceError, match="caller"):
        max_rank_samples([replace(clean, caller_run_id="p", caller_us=Decimal(5))], world_size=1)
