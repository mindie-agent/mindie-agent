# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Flow-anchored slicing of rank-local Ascend Chrome traces.

Two named record_function ranges enclose the start and stop marker submissions.
A single enclosing range is also supported when the names coincide. Only the
corresponding device EVENT RECORD tasks define boundaries. All device kernels on
that device within them must match the requested launch sequence. Times are in
microseconds and remain Decimal through rank reduction and ABBA confirmation.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, DecimalException, Inexact, InvalidOperation, localcontext
from itertools import accumulate, pairwise
from pathlib import Path

from mindie_agent.profiler.sources.errors import ProfilerSchemaError
from mindie_agent.profiler.sources.sources_trace_stream import iter_trace_events

_TRACE_ROWS = 8_000_000
_MAX_INDEX_ENTRIES = 1_000_000
_TIME_PRECISION = 50
_EVENT_RECORD = "EVENT RECORD"
_KERNEL_CATEGORIES = frozenset(("kernel", "kernels", "npu_kernel", "ascend_hardware"))
_Track = tuple[str, str]
_TraceRow = Mapping[str, object]


class EventSliceError(ProfilerSchemaError, ValueError):
    """The capture or pairing cannot establish a comparable sample."""


@dataclass(frozen=True, slots=True)
class KernelExpectation:
    name: str
    block_num: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or not self.name.strip()
            or type(self.block_num) is not int
            or self.block_num < 1
        ):
            raise EventSliceError("expected kernel name and positive Block Num")


@dataclass(frozen=True, slots=True)
class EventSliceSpec:
    start_marker: str
    end_marker: str
    expected_kernels: tuple[KernelExpectation, ...]
    guard_iterations: int = 1
    flush_marker: str | None = None

    def __post_init__(self) -> None:
        if (
            not all(isinstance(s, str) and s.strip() for s in (self.start_marker, self.end_marker))
            or not self.expected_kernels
            or not all(isinstance(k, KernelExpectation) for k in self.expected_kernels)
        ):
            raise EventSliceError("markers and expected kernel sequence are required")
        if type(self.guard_iterations) is not int or self.guard_iterations < 1:
            raise EventSliceError("at least one guard iteration per side is required")
        if self.flush_marker is not None and (
            not isinstance(self.flush_marker, str)
            or not self.flush_marker.strip()
            or self.flush_marker in (self.start_marker, self.end_marker)
        ):
            raise EventSliceError("flush attribution requires a distinct marker")


@dataclass(frozen=True, slots=True)
class CallerRun:
    """Already-trimmed lockstep samples from a separate run with profiling disabled."""

    run_id: str
    rank: int
    samples_us: tuple[Decimal, ...]
    profiled: bool = False


@dataclass(frozen=True, slots=True)
class DeviceSample:
    """One retained iteration, including the capture shape needed to verify rank alignment."""

    run_id: str
    rank: int
    sample_index: int
    sample_count: int
    guard_iterations: int
    kernels: tuple[KernelExpectation, ...]
    device_sum_us: Decimal
    device_span_us: Decimal
    excluded_flushes: int
    caller_run_id: str | None
    caller_us: Decimal | None


@dataclass(frozen=True, slots=True)
class MaxRankSample:
    sample_index: int
    device_sum_us: Decimal
    device_span_us: Decimal
    caller_us: Decimal | None
    sum_rank: int
    span_rank: int
    caller_rank: int | None


@dataclass(frozen=True, slots=True)
class _Task:
    track: _Track
    start: Decimal
    end: Decimal
    name: str
    blocks: int | str | None


def _time(value: object) -> Decimal:
    # Floats have already lost sub-microsecond detail on epoch-scale traces.
    if not isinstance(value, str | int | Decimal) or isinstance(value, bool):
        raise EventSliceError("need exact Decimal, text or integer microseconds")
    try:
        stamp = Decimal(value)
    except InvalidOperation as exc:
        raise EventSliceError("invalid decimal timestamp") from exc
    if not stamp.is_finite() or stamp < 0:
        raise EventSliceError("invalid timestamp or duration")
    return stamp


def _identifier(value: object) -> str:
    if not isinstance(value, int | str) or isinstance(value, bool) or value == "":
        raise EventSliceError("invalid trace identifier")
    return str(value)


def _track(row: _TraceRow) -> _Track:
    return _identifier(row["pid"]), _identifier(row["tid"])


def _block_num(value: object) -> int:
    if isinstance(value, str) and value.strip().isdecimal():
        value = int(value)
    if type(value) is not int or value < 1:
        raise EventSliceError("missing or invalid Block Num")
    return value


class _Index:
    """Index only flow endpoints, marker ranges and device tasks, never full trace rows."""

    def __init__(self, rows: Iterable[_TraceRow], spec: EventSliceSpec) -> None:
        self.markers: list[_Task] = []
        self.tasks: list[_Task] = []
        self.starts: dict[_Track, list[tuple[Decimal, str]]] = defaultdict(list)
        self.ends: dict[str, tuple[_Track, Decimal]] = {}
        self.targets: dict[tuple[_Track, Decimal], list[_Task]] = defaultdict(list)
        seen: set[str] = set()
        entries = 0
        for index, row in enumerate(rows):
            if index >= _TRACE_ROWS or entries >= _MAX_INDEX_ENTRIES:
                raise EventSliceError("trace index budget exceeded")
            phase, category, name = row.get("ph"), row.get("cat"), row.get("name")
            if phase in ("s", "f") and (name == "torch_to_npu" or category == "torch_to_npu"):
                entries += 1
                flow = _identifier(row["id"])
                track, stamp = _track(row), _time(row["ts"])
                if phase == "s":
                    if flow in seen:
                        raise EventSliceError("duplicate torch_to_npu flow start")
                    seen.add(flow)
                    self.starts[track].append((stamp, flow))
                else:
                    if flow in self.ends:
                        raise EventSliceError("duplicate torch_to_npu flow finish")
                    self.ends[flow] = track, stamp
                continue
            if phase != "X":
                continue
            if not isinstance(name, str):
                raise EventSliceError("invalid complete event name")
            record = name == _EVENT_RECORD
            kernel = isinstance(category, str) and category.casefold() in _KERNEL_CATEGORIES
            blocks: int | str | None = None
            # Chrome ranges and EVENT RECORD markers need no argument object.
            # Validate the block count only for launches inside a measured bracket.
            if "args" in row:
                args = row["args"]
                if not isinstance(args, Mapping):
                    raise EventSliceError("invalid complete event arguments")
                record = record or args.get("Task Type") == _EVENT_RECORD
                if "Block Num" in args:
                    kernel = True
                    block_value = args["Block Num"]
                    if isinstance(block_value, int | str):
                        blocks = block_value
            marker = not (kernel or record) and name in (
                spec.start_marker,
                spec.end_marker,
                spec.flush_marker,
            )
            if not (marker or record or kernel):
                continue
            entries += 1
            start, duration = _time(row["ts"]), _time(row["dur"])
            if marker:
                self.markers.append(_Task(_track(row), start, start + duration, name, None))
                continue
            task = _Task(
                _track(row), start, start + duration, _EVENT_RECORD if record else name, blocks
            )
            self.targets[task.track, task.start].append(task)
            if not record:
                self.tasks.append(task)
        self.markers.sort(key=lambda marker: marker.start)
        self.tasks.sort(key=lambda task: task.start)
        self.incoming = Counter(self.ends.values())
        for points in self.starts.values():
            points.sort()

    def linked(self, marker: _Task) -> Iterable[_Task]:
        points = self.starts[marker.track]
        first = bisect_left(points, (marker.start, ""))
        last = bisect_left(points, (marker.end, ""))
        for _, flow in points[first:last]:
            if flow not in self.ends:
                raise EventSliceError("missing torch_to_npu flow finish")
            point = self.ends[flow]
            dest = self.targets[point]
            if len(dest) != 1 or self.incoming[point] != 1:
                raise EventSliceError("unresolved or ambiguous device flow endpoint")
            if dest[0].track[0] == marker.track[0]:
                raise EventSliceError("flow ends on the host, not on the device")
            yield dest[0]


def _anchors(index: _Index, spec: EventSliceSpec) -> tuple[list[tuple[_Task, _Task]], set[_Task]]:
    brackets: list[tuple[_Task, _Task]] = []
    flushes: set[_Task] = set()
    pending: tuple[_Task, _Task] | None = None
    for marker in index.markers:
        if marker.name == spec.flush_marker:
            flushes.update(t for t in index.linked(marker) if t.name in ("zero_", "aten::zero_"))
            continue
        anchors = [t for t in index.linked(marker) if t.name == _EVENT_RECORD]
        if spec.start_marker == spec.end_marker:
            if len(anchors) != 2:
                raise EventSliceError("expected two flow-linked EVENT RECORD anchors")
            brackets.append((anchors[0], anchors[1]))
        elif len(anchors) != 1:
            raise EventSliceError("expected exactly one flow-linked EVENT RECORD per marker")
        elif marker.name == spec.start_marker and pending is None:
            pending = marker, anchors[0]
        elif marker.name == spec.end_marker and pending is not None:
            start_marker, start_anchor = pending
            if start_marker.track != marker.track or start_marker.end > marker.start:
                raise EventSliceError("unmatched record_function host brackets")
            brackets.append((start_anchor, anchors[0]))
            pending = None
        else:
            raise EventSliceError("out-of-order record_function brackets")
    if pending is not None:
        raise EventSliceError("unclosed record_function bracket")
    if len(brackets) <= 2 * spec.guard_iterations:
        raise EventSliceError("insufficient guard iterations on both sides")
    return brackets, flushes


def _slice(
    index: _Index,
    spec: EventSliceSpec,
    rank: int,
    run_id: str,
    caller: CallerRun | None,
) -> tuple[DeviceSample, ...]:
    brackets, flushes = _anchors(index, spec)
    guard = spec.guard_iterations
    measured = len(brackets) - 2 * guard
    if caller is not None and (
        type(caller.rank) is not int
        or caller.rank != rank
        or caller.profiled is not False
        or not isinstance(caller.run_id, str)
        or not caller.run_id.strip()
        or caller.run_id == run_id
        or len(caller.samples_us) != measured
    ):
        raise EventSliceError("caller_us requires a separate, unprofiled, matching run")
    anchor_track = brackets[0][0].track
    tasks = [t for t in index.tasks if t.track[0] == anchor_track[0]]
    timestamps = [t.start for t in tasks]
    # An earlier task on another stream can outlive the immediately preceding task.
    latest_end = list(accumulate((t.end for t in tasks), max))
    signature = tuple((k.name, k.block_num) for k in spec.expected_kernels)
    previous_stop: Decimal | None = None
    samples = []
    for iteration, (begin, end) in enumerate(brackets):
        if (
            begin.track != anchor_track
            or end.track != anchor_track
            or begin.end > end.start
            or (previous_stop is not None and begin.start < previous_stop)
        ):
            raise EventSliceError("inconsistent or overlapping device anchors")
        previous_stop = end.end
        left, right = bisect_left(timestamps, begin.end), bisect_left(timestamps, end.start)
        window = tasks[left:right]
        if (left and latest_end[left - 1] > begin.end) or any(t.end > end.start for t in window):
            raise EventSliceError("kernel crosses a device anchor")
        kept = [task for task in window if task not in flushes]
        actual = tuple((task.name, _block_num(task.blocks)) for task in kept)
        if actual != signature or any(a.start == b.start for a, b in pairwise(kept)):
            raise EventSliceError(f"iteration {iteration}: kernel sequence or Block Num mismatch")
        if iteration < guard or iteration >= len(brackets) - guard:
            continue
        sample = iteration - guard
        samples.append(
            DeviceSample(
                run_id,
                rank,
                sample,
                measured,
                guard,
                spec.expected_kernels,
                sum((t.end - t.start for t in kept), Decimal(0)),
                max(t.end for t in kept) - kept[0].start,
                len(window) - len(kept),
                caller.run_id if caller is not None else None,
                _time(caller.samples_us[sample]) if caller is not None else None,
            )
        )
    return tuple(samples)


def slice_event_records(
    trace: str | Path | Iterable[_TraceRow],
    spec: EventSliceSpec,
    *,
    run_id: str,
    rank: int = 0,
    caller: CallerRun | None = None,
) -> tuple[DeviceSample, ...]:
    """Stream a trace file or consume raw rows parsed with parse_float=Decimal."""
    if not isinstance(run_id, str) or not run_id.strip() or type(rank) is not int or rank < 0:
        raise EventSliceError("expected run ID and non-negative rank")
    rows = (
        iter_trace_events(trace, max_rows=_TRACE_ROWS) if isinstance(trace, str | Path) else trace
    )
    with localcontext() as context:
        context.prec = _TIME_PRECISION
        context.traps[Inexact] = True
        try:
            return _slice(_Index(rows, spec), spec, rank, run_id, caller)
        except KeyError as exc:
            raise EventSliceError(f"missing trace field {exc}") from exc
        except DecimalException as exc:
            raise EventSliceError("device timestamp arithmetic lost precision") from exc


def max_rank_samples(
    samples: Iterable[DeviceSample], *, world_size: int
) -> tuple[MaxRankSample, ...]:
    """Take each metric's maximum within a lockstep iteration, before any statistics."""
    if type(world_size) is not int or world_size < 1:
        raise EventSliceError("world_size must be positive")
    groups: dict[int, dict[int, DeviceSample]] = defaultdict(dict)
    reference: DeviceSample | None = None
    for sample in samples:
        if (
            type(sample.rank) is not int
            or not 0 <= sample.rank < world_size
            or type(sample.sample_index) is not int
            or type(sample.sample_count) is not int
            or not 0 <= sample.sample_index < sample.sample_count
            or type(sample.guard_iterations) is not int
            or sample.guard_iterations < 1
            or not sample.run_id
            or not sample.kernels
        ):
            raise EventSliceError("invalid sample or rank")
        if sample.rank in groups[sample.sample_index]:
            raise EventSliceError("duplicate rank sample")
        if reference is None:
            reference = sample
        elif (
            sample.run_id != reference.run_id
            or sample.caller_run_id != reference.caller_run_id
            or sample.kernels != reference.kernels
            or sample.guard_iterations != reference.guard_iterations
            or sample.sample_count != reference.sample_count
        ):
            raise EventSliceError("unmatched lockstep capture or caller run")
        if (sample.caller_us is None) != (
            sample.caller_run_id is None
        ) or sample.caller_run_id == sample.run_id:
            raise EventSliceError("incomplete caller sample")
        for duration in (sample.device_sum_us, sample.device_span_us, sample.caller_us):
            if duration is not None and (
                not isinstance(duration, Decimal) or not duration.is_finite() or duration < 0
            ):
                raise EventSliceError("invalid lockstep duration")
        groups[sample.sample_index][sample.rank] = sample
    if (
        reference is None
        or len(groups) != reference.sample_count
        or set(groups) != set(range(len(groups)))
        or any(len(group) != world_size for group in groups.values())
    ):
        raise EventSliceError("incomplete or unmatched lockstep samples")
    result = []
    for index in range(len(groups)):
        ranks = groups[index].values()
        total = max(ranks, key=lambda s: (s.device_sum_us, -s.rank))
        span = max(ranks, key=lambda s: (s.device_span_us, -s.rank))
        callers = [(s.caller_us, -s.rank) for s in ranks if s.caller_us is not None]
        result.append(
            MaxRankSample(
                index,
                total.device_sum_us,
                span.device_span_us,
                max(callers)[0] if callers else None,
                total.rank,
                span.rank,
                -max(callers)[1] if callers else None,
            )
        )
    return tuple(result)


@dataclass(frozen=True, slots=True)
class ABBAArm:
    variant: str
    run_id: str
    gbps: Decimal
    elapsed_us: Decimal


@dataclass(frozen=True, slots=True)
class ABBAWorst:
    variant: str
    min_gbps: Decimal
    max_us: Decimal


def confirm_abba(arms: Sequence[ABBAArm]) -> tuple[ABBAWorst, ABBAWorst]:
    """Report the two adverse extrema per variant, even when they come from different arms."""
    if len(arms) != len("ABBA") or len({arm.run_id for arm in arms}) != len(arms):
        raise EventSliceError("ABBA requires four independent runs")
    first, second, third, fourth = arms
    if (
        first.variant != fourth.variant
        or second.variant != third.variant
        or first.variant == second.variant
    ):
        raise EventSliceError("expected ABBA variant order")
    for arm in arms:
        if (
            not arm.run_id
            or not arm.variant
            or not isinstance(arm.elapsed_us, Decimal)
            or not isinstance(arm.gbps, Decimal)
            or _time(arm.elapsed_us) == 0
            or _time(arm.gbps) == 0
        ):
            raise EventSliceError("ABBA requires named arms and positive measurements")

    def worst(left: ABBAArm, right: ABBAArm) -> ABBAWorst:
        return ABBAWorst(
            left.variant, min(left.gbps, right.gbps), max(left.elapsed_us, right.elapsed_us)
        )

    return worst(first, fourth), worst(second, third)
