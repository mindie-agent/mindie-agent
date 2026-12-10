# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Interval accounting for one explicit rank/window observation.

[Role]
  Compute the request wall time (when supplied), query-window duration,
  observed device-event span, busy union, device activity sum, exposed
  communication, uncovered device time, and per-block attributed busy time
  from classified events.  All arithmetic is integer-nanosecond interval math.

[Invariants]
  * Overlapping device events are counted once in ``busy_union_ns`` and once
    per event in ``device_activity_sum_ns``; the two are deliberately not
    additive.
  * ``observed_event_span_ns`` is ``max(end) - min(start)`` of clipped events,
    not the caller's wider query window.  ``window_duration_ns`` is the query
    window and ``request_wall_ns`` is an externally measured value only.
  * ``device_uncovered_ns = observed_event_span_ns - busy_union_ns`` is device
    idle time, never a host-dispatch measurement.  ``host_dispatch_gap_ns`` is
    populated only from an explicit Host/Runtime correlation argument.
  * Clipped events stay in busy union and activity sum but are excluded from
    per-call P50/P90/Max distributions and counted in ``clipped_event_count``.
  * Exposed communication is physical comm union minus non-comm union.
    HCCL scheduler shadows contribute only to the AICPU diagnostics.
  * Empty windows return ``available=False`` and None metrics, never zeros.

[Timeouts & Locks]
  O(n log n) sort over the bounded event list; no locks or I/O.

[Side-Effect Policy]
  Pure computation over immutable inputs.  No filesystem or global state.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from heapq import merge
from io import BufferedRandom
from itertools import pairwise
from struct import Struct
from tempfile import TemporaryFile

from mindie_agent.profiler.sources.events import Event, Window

from .classify import ALL_BLOCKS, EVENT_BLOCKS

Interval = tuple[int, int]
_VARIANT_UNKNOWN = ""


def merge_intervals(intervals: Sequence[Interval]) -> list[Interval]:
    ordered = sorted((left, right) for left, right in intervals if right > left)
    if not ordered:
        return []
    merged: list[Interval] = [ordered[0]]
    for left, right in ordered[1:]:
        last_left, last_right = merged[-1]
        if left <= last_right:
            if right > last_right:
                merged[-1] = (last_left, right)
        else:
            merged.append((left, right))
    return merged


def union_length(intervals: Sequence[Interval]) -> int:
    return sum(right - left for left, right in merge_intervals(intervals))


def subtract_length(intervals: Sequence[Interval], cover: Sequence[Interval]) -> int:
    """Length of ``intervals`` not covered by ``cover`` (both merged here)."""

    uncovered = merge_intervals(intervals)
    covered = merge_intervals(cover)
    if not uncovered or not covered:
        return union_length(uncovered)
    total = 0
    cover_idx = 0
    for left, right in uncovered:
        cursor = left
        while cover_idx < len(covered) and covered[cover_idx][1] <= cursor:
            cover_idx += 1
        probe = cover_idx
        while probe < len(covered) and cursor < right:
            cover_left, cover_right = covered[probe]
            if cover_right <= cursor:
                probe += 1
                continue
            if cover_left >= right:
                break
            if cover_left > cursor:
                total += min(cover_left, right) - cursor
            cursor = max(cursor, cover_right)
            if cursor >= right:
                break
            probe += 1
        if cursor < right:
            total += right - cursor
        cover_idx = probe
    return max(0, total)


def _gaps(merged: Sequence[Interval]) -> list[int]:
    return [
        right[0] - left[1]
        for left, right in pairwise(merged)
        if right[0] > left[1]
    ]


def percentile(values: Sequence[int | float | None], fraction: float) -> float | None:
    """Nearest-rank percentile over non-None values; None when empty."""

    clean = sorted(float(value) for value in values if value is not None)
    if not clean:
        return None
    if fraction <= 0:
        return clean[0]
    index = max(0, min(len(clean) - 1, int(round(fraction * (len(clean) - 1)))))
    return clean[index]


@dataclass(slots=True)
class Accounting:
    available: bool
    event_count: int | None
    comm_event_count: int | None
    aicpu_event_count: int
    stream_count: int
    window_span_ns: int
    complete_event_count: int = 0
    clipped_event_count: int = 0
    request_wall_ns: int | None = None
    observed_event_span_ns: int | None = None
    busy_union_ns: int | None = None
    device_activity_sum_ns: int | None = None
    exposed_comm_ns: int | None = None
    device_uncovered_ns: int | None = None
    host_dispatch_gap_ns: int | None = None
    total_cost_ns: int | None = None
    exposed_aicpu_ns: int | None = None
    underfeed_ratio: float | None = None
    aicpu_exposed_ratio: float | None = None
    coverage_ratio: float | None = None
    largest_internal_bubble_ns: int | None = None
    internal_bubble_total_ns: int | None = None
    block_union_ns: dict[str, int] = field(default_factory=dict)
    block_duration_ns: dict[str, int] = field(default_factory=dict)
    block_event_count: dict[str, int] = field(default_factory=dict)
    block_share_pct: dict[str, float | None] = field(default_factory=dict)
    first_event_ns: int | None = None
    last_event_ns: int | None = None
    model_ffn_pattern_ns: int = 0
    aicpu_schedule_shadow_event_count: int = 0
    aicpu_schedule_shadow_union_ns: int | None = None

    def metric_ms(self, name: str) -> float | None:
        value = getattr(self, f"{name}_ns")
        return None if value is None else round(value / 1_000_000.0, 6)


def account_window(
    events: Sequence[Event],
    window: Window,
    *,
    request_wall_ns: int | None = None,
    host_dispatch_gap_ns: int | None = None,
) -> Accounting:
    """Account one explicit window over already-classified events.

    ``request_wall_ns`` must come from an external client/server measurement.
    ``host_dispatch_gap_ns`` must come from an actual Host/Runtime correlation;
    neither is inferred from device gaps here.
    """

    with ExitStack() as resources:
        accumulator = WindowAccounting(window, resources)
        for event in events:
            accumulator.add(event)
        return accumulator.finish(request_wall_ns=request_wall_ns, host_dispatch_gap_ns=host_dispatch_gap_ns)


_INTERVAL = Struct("<qq")
_RUN_SIZE = 4096


class _IntervalUnion:
    """Merge local runs in memory and spill fragmented runs to an anonymous file."""

    def __init__(self, resources: ExitStack) -> None:
        self.resources = resources
        self.pending: list[Interval] = []
        self.runs: list[tuple[int, int]] = []
        self.file: BufferedRandom | None = None
        self.pos = 0

    def add(self, left: int, right: int) -> None:
        if self.pending:
            previous_left, previous_right = self.pending[-1]
            if previous_left <= left <= previous_right:
                if right > previous_right:
                    self.pending[-1] = previous_left, right
                return
        self.pending.append((left, right))
        if len(self.pending) >= _RUN_SIZE:
            self.pending = merge_intervals(self.pending)
            if len(self.pending) >= _RUN_SIZE // 2:
                if self.file is None:
                    self.file = self.resources.enter_context(TemporaryFile())  # noqa: SIM115 - owned by the window's ExitStack
                data = b"".join(_INTERVAL.pack(*interval) for interval in self.pending)
                self.file.write(data)
                self.runs.append((self.pos, len(data)))
                self.pos += len(data)
                self.pending.clear()

    def _read_run(self, offset: int, remaining: int):
        assert self.file is not None
        while remaining:
            self.file.seek(offset)
            data = self.file.read(min(1024, remaining))
            offset += len(data)
            remaining -= len(data)
            yield from _INTERVAL.iter_unpack(data)

    def intervals(self):
        pending = merge_intervals(self.pending)
        if not self.runs:
            yield from pending
            return
        ordered = merge(pending, *(self._read_run(*run) for run in self.runs))
        left, right = next(ordered)
        for start, end in ordered:
            if start > right:
                yield left, right
                left, right = start, end
            else:
                right = max(right, end)
        yield left, right

    def length(self) -> int:
        return sum(right - left for left, right in self.intervals())

    def exposed(self, other: _IntervalUnion) -> int:
        cover = iter(other.intervals())
        current = next(cover, None)
        total = 0
        for left, right in self.intervals():
            while current is not None and current[0] < right:
                start, end = current
                if end > left:
                    total += max(0, start - left)
                    left = end
                if end > right:
                    break
                current = next(cover, None)
            total += max(0, right - left)
        return total


class WindowAccounting:
    """Incremental exact accounting over the clipped interval unions of a window."""

    def __init__(self, window: Window, resources: ExitStack) -> None:
        self.window = window
        self.comm = _IntervalUnion(resources)
        self.noncomm = _IntervalUnion(resources)
        self.aicpu = _IntervalUnion(resources)
        self.aicpu_schedule_shadow = _IntervalUnion(resources)
        self.non_aicpu = _IntervalUnion(resources)
        self.block_intervals = {block: _IntervalUnion(resources) for block in EVENT_BLOCKS}
        self.block_duration = dict.fromkeys(EVENT_BLOCKS, 0)
        self.block_events = dict.fromkeys(EVENT_BLOCKS, 0)
        self.event_count = self.complete_count = self.clipped_count = 0
        self.comm_events = self.aicpu_events = self.activity_sum_ns = 0
        self.aicpu_schedule_shadow_events = 0
        self.model_ffn_pattern_ns = 0
        self.streams: set[str] = set()
        self.first_ns: int | None = None
        self.last_ns: int | None = None

    def add(self, event: Event) -> tuple[int, bool] | None:
        clipped = event.clipped(self.window.start_ns, self.window.end_ns)
        if clipped is None:
            return None
        left, right = clipped
        duration = right - left
        self.event_count += 1
        complete = left == event.start_ns and right == event.end_ns
        if complete:
            self.complete_count += 1
        else:
            self.clipped_count += 1
        if event.is_hccl_aicpu_shadow:
            self.aicpu_schedule_shadow_events += 1
            self.aicpu_schedule_shadow.add(left, right)
            return duration, complete
        self.activity_sum_ns += duration
        if event.stream_id:
            self.streams.add(str(event.stream_id))
        if self.first_ns is None or left < self.first_ns:
            self.first_ns = left
        if self.last_ns is None or right > self.last_ns:
            self.last_ns = right
        block = event.block if event.block in self.block_intervals else "Unclassified"
        self.block_intervals[block].add(left, right)
        self.block_duration[block] += duration
        self.block_events[block] += 1
        if event.in_ffn_pattern:
            self.model_ffn_pattern_ns += duration
        self.comm_events += event.is_comm
        (self.comm if event.is_comm else self.noncomm).add(left, right)
        self.aicpu_events += event.is_aicpu
        (self.aicpu if event.is_aicpu else self.non_aicpu).add(left, right)
        return duration, complete

    def finish(
        self, *, request_wall_ns: int | None = None, host_dispatch_gap_ns: int | None = None,
    ) -> Accounting:
        base = Accounting(
            available=bool(self.event_count),
            event_count=self.event_count,
            complete_event_count=self.complete_count,
            clipped_event_count=self.clipped_count,
            comm_event_count=self.comm_events,
            aicpu_event_count=self.aicpu_events,
            stream_count=len(self.streams),
            window_span_ns=self.window.span_ns,
            request_wall_ns=request_wall_ns,
            host_dispatch_gap_ns=host_dispatch_gap_ns,
            block_union_ns={block: 0 for block in ALL_BLOCKS},
            block_duration_ns={block: 0 for block in ALL_BLOCKS},
            block_event_count={block: 0 for block in EVENT_BLOCKS},
            block_share_pct={block: None for block in ALL_BLOCKS},
            model_ffn_pattern_ns=self.model_ffn_pattern_ns,
            aicpu_schedule_shadow_event_count=self.aicpu_schedule_shadow_events,
            aicpu_schedule_shadow_union_ns=self.aicpu_schedule_shadow.length() if self.event_count else None,
        )
        if not self.event_count:
            return base

        ordered = merge(self.comm.intervals(), self.noncomm.intervals())
        left, right = next(ordered, (0, 0))
        busy_union_ns = largest_bubble_ns = 0
        for start, end in ordered:
            if start > right:
                busy_union_ns += right - left
                largest_bubble_ns = max(largest_bubble_ns, start - right)
                left, right = start, end
            elif end > right:
                right = end
        busy_union_ns += right - left
        observed_span_ns = (
            self.last_ns - self.first_ns if self.first_ns is not None and self.last_ns is not None else 0
        )
        uncovered_ns = max(0, observed_span_ns - busy_union_ns)
        exposed_comm_ns = self.comm.exposed(self.noncomm)
        exposed_aicpu_ns = self.aicpu.exposed(self.non_aicpu)
        attributed = 0
        for block in EVENT_BLOCKS:
            block_union = self.block_intervals[block].length()
            base.block_union_ns[block] = block_union
            base.block_duration_ns[block] = self.block_duration[block]
            base.block_event_count[block] = self.block_events[block]
            attributed += block_union
        for block in EVENT_BLOCKS:
            value = base.block_union_ns[block]
            base.block_share_pct[block] = (
                round(100.0 * value / attributed, 6) if attributed > 0 else None
            )
        base.block_union_ns["Host_Gap"] = uncovered_ns
        base.block_duration_ns["Host_Gap"] = uncovered_ns
        base.block_share_pct["Host_Gap"] = None
        base.observed_event_span_ns = observed_span_ns
        base.busy_union_ns = busy_union_ns
        base.device_activity_sum_ns = self.activity_sum_ns
        base.exposed_comm_ns = exposed_comm_ns
        base.device_uncovered_ns = uncovered_ns
        base.total_cost_ns = self.activity_sum_ns + uncovered_ns
        base.exposed_aicpu_ns = exposed_aicpu_ns
        base.underfeed_ratio = (
            round(uncovered_ns / observed_span_ns, 6) if observed_span_ns > 0 else None
        )
        base.aicpu_exposed_ratio = (
            round(exposed_aicpu_ns / observed_span_ns, 6) if observed_span_ns > 0 else None
        )
        base.coverage_ratio = (
            round(observed_span_ns / self.window.span_ns, 6) if self.window.span_ns > 0 else None
        )
        base.largest_internal_bubble_ns = largest_bubble_ns
        base.internal_bubble_total_ns = uncovered_ns
        base.first_event_ns = self.first_ns
        base.last_event_ns = self.last_ns
        return base


def variant_key(event, *, semantic_block: str | None = None) -> tuple[str, str, str, str, str, str]:
    """Default hotspot identity: rank, block, kernel name, and input variant."""

    return (
        str(event.rank_id),
        str(event.block if semantic_block is None else semantic_block),
        str(event.name or "<missing>"),
        str(event.input_shapes or _VARIANT_UNKNOWN),
        str(event.input_dtypes or _VARIANT_UNKNOWN),
        str(event.input_formats or _VARIANT_UNKNOWN),
    )


def hotspot_aggregates(events, window=None) -> list[dict]:
    """Group classified events by the six-field variant key.

    Clipped occurrences contribute their clipped duration to ``duration_ns``
    and ``call_count`` but never enter ``durations`` (the per-call P50/P90/Max
    population); they are counted separately in ``clipped_event_count``.
    """

    accumulator = HotspotAccounting(window)
    for event in events:
        accumulator.add(event)
    return list(accumulator.groups.values())


class HotspotAccounting:
    def __init__(self, window, *, group_limit=None) -> None:
        self.window = window
        self.group_limit = group_limit
        self.groups: dict[tuple, dict] = {}
        self.omitted_count = 0
        self.omitted_duration_ns = 0

    def add(self, event) -> None:
        window = self.window
        if window is not None:
            clipped = event.clipped(window.start_ns, window.end_ns)
            if clipped is None:
                return
            duration = clipped[1] - clipped[0]
            complete = event.complete_in(window.start_ns, window.end_ns)
        else:
            duration = event.duration_ns
            complete = True
        self.add_occurrence(event, duration, complete)

    def add_occurrence(self, event: Event, duration: int, complete: bool) -> None:
        """Accumulate an occurrence already clipped by the window accounting."""
        if event.is_hccl_aicpu_shadow:
            return
        semantic_block = "FFN" if event.in_ffn_pattern else event.block
        key = variant_key(event, semantic_block=semantic_block)
        row = self.groups.get(key)
        if row is None:
            if self.group_limit is not None and (
                len(self.groups) >= self.group_limit or any(len(field) > 1024 for field in key)
            ):
                self.omitted_count += 1
                self.omitted_duration_ns += duration
                return
            row = {
                "rank_id": event.rank_id,
                "semantic_block": semantic_block,
                "kernel_name": event.name or "<missing>",
                "input_shapes": event.input_shapes,
                "input_dtypes": event.input_dtypes,
                "input_formats": event.input_formats,
                "duration_ns": 0,
                "count": 0,
                "durations": [],
                "duration_max": None,
                "complete_count": 0,
                "clipped_event_count": 0,
                "execution_engines": set(),
                "bound_families": set(),
                "op_type": event.op_type,
                "locators": [],
            }
            self.groups[key] = row
        row["duration_ns"] += duration
        row["count"] += 1
        if complete:
            row["complete_count"] += 1
            if row["duration_max"] is None or duration > row["duration_max"]:
                row["duration_max"] = duration
            if self.group_limit is None or len(row["durations"]) < 128:
                row["durations"].append(duration)
        else:
            row["clipped_event_count"] += 1
        row["execution_engines"].add(event.execution_engine or "unknown")
        row["bound_families"].add(event.bound_family or "unknown")
        locator_limit = 2 if self.group_limit is not None else 16
        if len(row["locators"]) < locator_limit:
            row["locators"].append({**event.locator, "event_id": event.event_id})
