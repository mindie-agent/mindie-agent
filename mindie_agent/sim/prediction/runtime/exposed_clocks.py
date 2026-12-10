# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure four-clock max-plus exposed-time attribution.

[Role]
  Represent the same realized causal graph under four ordered service-class
  eliminations and reduce terminal clocks into a conserving four-bucket
  breakdown: computation first, then memory residual, then communication
  residual.  This is a schedule attribution, not a counterfactual speedup.

[Invariants]
  * A clock is ``(all, without_communication, compute, cube)``; joins are
    componentwise maxima and advances add one node's four nonnegative times.
  * ``all >= without_communication >= compute >= cube >= 0`` for every clock.
  * Terminal buckets are ``cube=D3, vector=D2-D3, memory=D1-D2,
    communication=D0-D1`` and telescope to the executed boundary.
  * Percentages are computed once with ``math.fsum``; only the final residual is
    assigned to one deterministic bucket.  Zero-time results are all zeros and
    available, never NaN.

[Timeouts & Locks]
  Pure arithmetic; no I/O or locks.

[Side-Effect Policy]
  Returns plain dictionaries; no global state.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from heapq import heappop, heappush
from typing import TypedDict

from mindie_agent.sim.ir.total_values import JsonNull, JsonObject
from mindie_agent.sim.schema.common import ModelingError

FULL_PERCENT: float = 100.0
ATTRIBUTION_PERCENT_TOLERANCE: float = 1e-9
CLOCK_ULP_MULTIPLIER: int = 32
CLOCK_ABS_TOLERANCE_MS: float = 1e-12
#: Executed spans are split into attributed causal wait plus service, so the
#: realized clock telescopes to the reported boundary.  Any gap above this
#: share (the same 1e-3 used for stage-DAG boundary reconciliation) is a real
#: accounting defect and makes the breakdown unavailable; it is never stuffed
#: into a bucket.  Only float summation residue below it is disclosed.
CLOCK_GAP_LIMIT_FRACTION: float = 1e-3
CLOCK_GAP_ABS_FLOOR_MS: float = 0.001
METHOD = "ordered_critical_span_v1"
OVERLAP_PRIORITY = ("cube", "vector", "memory", "communication")
BUCKETS = OVERLAP_PRIORITY


@dataclass(frozen=True, slots=True)
class ExposedClocks:
    all_ms: float
    without_communication_ms: float
    compute_ms: float
    cube_ms: float

    def __post_init__(self) -> None:
        values = (self.all_ms, self.without_communication_ms,
                  self.compute_ms, self.cube_ms)
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ModelingError(f"exposed_clock_invalid:{values}")
        if not (self.all_ms >= self.without_communication_ms
                >= self.compute_ms >= self.cube_ms):
            raise ModelingError(f"exposed_clock_order_invalid:{values}")

    @staticmethod
    def attribute(
        occurrences: Sequence[ClockInterval], *, start_ns: int, terminal_ns: int,
    ) -> AdditiveClocks:
        """Partition lane unions and the terminal wall using rounded endpoints."""
        return attribute_occurrences(occurrences, start_ns=start_ns, terminal_ns=terminal_ns)


@dataclass(frozen=True, slots=True)
class ClockInterval:
    occurrence: str
    lane: str
    category: str
    start_ns: int
    end_ns: int


def kernel_clock_occurrence(replica: int, stage: int, die: int, op_id: str) -> str:
    return f"kernel:{replica}:{stage}:{die}:{op_id}"


@dataclass(frozen=True, slots=True)
class ClockAttribution:
    interval: ClockInterval
    exclusive_ns: int
    exposed_ns: int


@dataclass(frozen=True, slots=True)
class LaneBusyTime:
    lane: str
    busy_ns: int


@dataclass(frozen=True, slots=True)
class CategoryTime:
    category: str
    duration_ns: int


@dataclass(frozen=True, slots=True)
class AdditiveClocks:
    start_ns: int
    terminal_ns: int
    occurrences: tuple[ClockAttribution, ...]
    lane_busy_ns: tuple[LaneBusyTime, ...]
    exclusive_ns_by_category: tuple[CategoryTime, ...]
    exposed_ns_by_category: tuple[CategoryTime, ...]

    @property
    def wall_ns(self) -> int:
        return self.terminal_ns - self.start_ns

    def to_dict(self) -> JsonObject:
        return {
            "start_ns": self.start_ns,
            "terminal_ns": self.terminal_ns,
            "wall_ns": self.wall_ns,
            "lane_busy_ns": {item.lane: item.busy_ns for item in self.lane_busy_ns},
            "exclusive_ns_by_category": {item.category: item.duration_ns for item in self.exclusive_ns_by_category},
            "exposed_ns_by_category": {item.category: item.duration_ns for item in self.exposed_ns_by_category},
            "occurrences": [{
                "occurrence": row.interval.occurrence, "lane": row.interval.lane,
                "category": row.interval.category, "start_ns": row.interval.start_ns, "end_ns": row.interval.end_ns,
                "exclusive_ns": row.exclusive_ns, "exposed_ns": row.exposed_ns,
            } for row in self.occurrences],
        }


@dataclass(frozen=True, slots=True)
class OriginReplayClocks:
    receipt_sha256: str
    physical_plan_sha256: str
    scenario_sha256: str
    clocks: AdditiveClocks
    kv_cache_dtypes: tuple[str, ...]
    kv_cache_bytes: int
    kv_allocation_sha256: str
    kv_block_tokens: tuple[int, ...]
    index_cache_dtypes: tuple[str, ...]

    @property
    def exposed_ns_by_occurrence(self) -> Mapping[str, int]:
        return {row.interval.occurrence: row.exposed_ns for row in self.clocks.occurrences}

    @property
    def exposed_ns_by_category(self) -> Mapping[str, int]:
        return {item.category: item.duration_ns for item in self.clocks.exposed_ns_by_category}

    def to_dict(self) -> JsonObject:
        return {
            "receipt_sha256": self.receipt_sha256,
            "physical_plan_sha256": self.physical_plan_sha256,
            "scenario_sha256": self.scenario_sha256,
            "clocks": self.clocks.to_dict(),
            "kv_cache_dtypes": list(self.kv_cache_dtypes),
            "kv_cache_bytes": self.kv_cache_bytes,
            "kv_allocation_sha256": self.kv_allocation_sha256,
            "kv_block_tokens": list(self.kv_block_tokens),
            "index_cache_dtypes": list(self.index_cache_dtypes),
        }


@dataclass(frozen=True, slots=True)
class CrossStepWait:
    """One recorded prior-step event consumed by the next host submission."""

    producer: str
    event_generation: int
    producer_end_ns: int
    event_ready_ns: int
    host_arrival_ns: int
    host_submit_ns: int
    device_issue_ns: int

    def __post_init__(self) -> None:
        if (not self.producer or self.event_generation < 0
                or not 0 <= self.producer_end_ns <= self.event_ready_ns
                or self.host_arrival_ns < 0
                or not self.release_ns <= self.host_submit_ns <= self.device_issue_ns):
            raise ModelingError("cross_step_dispatch_order_invalid")

    @property
    def release_ns(self) -> int:
        return max(self.host_arrival_ns, self.event_ready_ns)

    def interval(self) -> ClockInterval:
        return ClockInterval(
            f"cross-step:{self.producer}:{self.event_generation}", "", "cross_step_wait",
            self.host_arrival_ns, self.release_ns,
        )


@dataclass(frozen=True, slots=True)
class CrossStepClocks:
    wait: CrossStepWait
    clocks: AdditiveClocks


def _clock_owners(
    intervals: Sequence[ClockInterval], start_ns: int, terminal_ns: int,
    *, enclose: bool,
) -> tuple[dict[str, int], tuple[ClockInterval, ...]]:
    """Choose the innermost active lane interval or the latest wall completion."""
    events: dict[int, list[ClockInterval]] = defaultdict(list)
    events[start_ns]
    events[terminal_ns]
    bounds = {interval.occurrence: interval.end_ns for interval in intervals}
    for interval in intervals:
        if interval.start_ns < interval.end_ns:
            events[interval.start_ns].append(interval)
            events.setdefault(interval.end_ns, [])
    active: list[tuple[int, int, str]] = []
    totals: dict[str, int] = defaultdict(int)
    idle: list[ClockInterval] = []
    points = sorted(events)
    for start, stop in zip(points[:-1], points[1:], strict=True):
        for interval in events[start]:
            priority = -interval.start_ns if enclose else -interval.end_ns
            tie = interval.end_ns if enclose else -interval.start_ns
            heappush(active, (priority, tie, interval.occurrence))
        while active and bounds[active[0][2]] <= start:
            heappop(active)
        if active:
            totals[active[0][2]] += stop - start
        elif not enclose:
            idle.append(ClockInterval(f"wall-gap:{start}", "", "idle_or_wait", start, stop))
    return totals, tuple(idle)


def attribute_occurrences(
    intervals: Sequence[ClockInterval], *, start_ns: int, terminal_ns: int,
) -> AdditiveClocks:
    """Sweep integer endpoint slabs, assigning each slab to exactly one owner."""
    if (type(start_ns) is not int or type(terminal_ns) is not int
            or not 0 <= start_ns <= terminal_ns
            or len({item.occurrence for item in intervals}) != len(intervals)):
        raise ModelingError("additive_clock_boundary_or_identity_invalid")
    lanes: dict[str, list[ClockInterval]] = defaultdict(list)
    for item in intervals:
        if (type(item.start_ns) is not int or type(item.end_ns) is not int
                or not start_ns <= item.start_ns <= item.end_ns <= terminal_ns
                or not item.occurrence or item.occurrence.startswith("wall-gap:")
                or not item.category):
            raise ModelingError(f"additive_clock_interval_invalid:{item.occurrence}")
        if item.lane:
            lanes[item.lane].append(item)
    lane_busy: dict[str, int] = {}
    exclusive = dict.fromkeys((item.occurrence for item in intervals), 0)
    for lane, items in sorted(lanes.items()):
        owned, _ = _clock_owners(items, start_ns, terminal_ns, enclose=True)
        lane_busy[lane] = sum(owned.values())
        exclusive.update(owned)
    exposed, idle = _clock_owners(intervals, start_ns, terminal_ns, enclose=False)
    exposed = dict.fromkeys(exclusive, 0) | exposed
    rows = tuple(
        ClockAttribution(item, exclusive[item.occurrence], exposed[item.occurrence])
        for item in intervals
    ) + tuple(ClockAttribution(item, 0, item.end_ns - item.start_ns) for item in idle)
    exclusive_category: dict[str, int] = defaultdict(int)
    exposed_category: dict[str, int] = defaultdict(int)
    for row in rows:
        exclusive_category[row.interval.category] += row.exclusive_ns
        exposed_category[row.interval.category] += row.exposed_ns
    return AdditiveClocks(
        start_ns, terminal_ns, rows, tuple(LaneBusyTime(lane, busy) for lane, busy in lane_busy.items()),
        tuple(CategoryTime(category, exclusive_category[category]) for category in sorted(exclusive_category)),
        tuple(CategoryTime(category, exposed_category[category]) for category in sorted(exposed_category)),
    )


def join_clocks(predecessors: Sequence[ExposedClocks]) -> ExposedClocks:
    """Componentwise maximum of every predecessor clock."""
    if not predecessors:
        return ExposedClocks(0.0, 0.0, 0.0, 0.0)
    return ExposedClocks(
        max(item.all_ms for item in predecessors),
        max(item.without_communication_ms for item in predecessors),
        max(item.compute_ms for item in predecessors),
        max(item.cube_ms for item in predecessors),
    )


def advance_clocks(
    predecessors: Sequence[ExposedClocks], duration: ExposedClocks,
) -> ExposedClocks:
    """Series composition: join predecessor clocks, then add this node."""
    joined = join_clocks(predecessors)
    return ExposedClocks(
        joined.all_ms + duration.all_ms,
        joined.without_communication_ms + duration.without_communication_ms,
        joined.compute_ms + duration.compute_ms,
        joined.cube_ms + duration.cube_ms,
    )


def roofline_clocks(
    *, cube_ms: float, vector_ms: float, memory_ms: float,
    communication_ms: float,
) -> ExposedClocks:
    """Independent concurrent Roofline service node with ordered elimination."""
    values = (cube_ms, vector_ms, memory_ms, communication_ms)
    if any(not math.isfinite(float(value)) or float(value) < 0.0 for value in values):
        raise ModelingError(f"roofline_clock_invalid:{values}")
    cube, vector, memory, communication = (float(value) for value in values)
    return ExposedClocks(
        max(cube, vector, memory, communication),
        max(cube, vector, memory),
        max(cube, vector),
        cube,
    )


def cube_clocks(duration_ms: float) -> ExposedClocks:
    return ExposedClocks(duration_ms, duration_ms, duration_ms, duration_ms)


def vector_clocks(duration_ms: float) -> ExposedClocks:
    return ExposedClocks(duration_ms, duration_ms, duration_ms, 0.0)


def memory_clocks(duration_ms: float) -> ExposedClocks:
    return ExposedClocks(duration_ms, duration_ms, 0.0, 0.0)


def communication_clocks(duration_ms: float) -> ExposedClocks:
    return ExposedClocks(duration_ms, 0.0, 0.0, 0.0)


def control_clocks(duration_ms: float) -> ExposedClocks:
    """Host launch/control is a vector/control service node."""
    return vector_clocks(duration_ms)


def clock_reconciliation_tolerance(duration_ms: float) -> float:
    if duration_ms <= 0.0:
        return CLOCK_ABS_TOLERANCE_MS
    return max(CLOCK_ULP_MULTIPLIER * math.ulp(float(duration_ms)),
               CLOCK_ABS_TOLERANCE_MS)


def _clip(value: float, tolerance: float) -> float:
    if value < 0.0:
        if value < -tolerance:
            raise ModelingError(f"exposed_attribution_negative:{value}")
        return 0.0
    return value


def _residual_bucket(values: Mapping[str, float]) -> str:
    for name in BUCKETS:
        if values[name] > 0.0:
            return name
    return BUCKETS[0]


class ExposedBreakdown(TypedDict):
    exposed_breakdown_ms: dict[str, float]
    exposed_breakdown_pct: dict[str, float]
    exposed_breakdown_basis: JsonObject


def finish_breakdown(
    clocks: ExposedClocks, *, duration_ms: float, boundary: str,
    control_ms: float = 0.0, opaque_control_ms: float = 0.0,
) -> ExposedBreakdown:
    """Reduce terminal clocks to the public conserving breakdown."""
    duration = float(duration_ms)
    if not math.isfinite(duration) or duration < 0.0:
        raise ModelingError(f"exposed_attribution_duration_invalid:{duration_ms}")
    tolerance = clock_reconciliation_tolerance(duration)
    if duration <= 0.0:
        milliseconds = dict.fromkeys(BUCKETS, 0.0)
        return {
            "exposed_breakdown_ms": milliseconds,
            "exposed_breakdown_pct": dict.fromkeys(BUCKETS, 0.0),
            "exposed_breakdown_basis": {
                "method": METHOD,
                "available": True,
                "boundary": str(boundary),
                "duration_ms": 0.0,
                "overlap_priority": list(OVERLAP_PRIORITY),
                "vector_control_ms": 0.0,
                "opaque_control_ms": 0.0,
                "counterfactual_speedup": False,
            },
        }
    terminal = _clip(clocks.all_ms, tolerance)
    # Ordered clocks are accumulated from real stage service, so a summed clock
    # can differ from the reported span by float service residuals.  The
    # residual is disclosed and reconciled into the dominant bucket; a gap that
    # is too large to be service rounding is still an error.
    gap_limit = max(duration * CLOCK_GAP_LIMIT_FRACTION, CLOCK_GAP_ABS_FLOOR_MS)
    gap = duration - terminal
    if abs(gap) > gap_limit:
        raise ModelingError(
            f"exposed_attribution_clock_mismatch:{terminal}!={duration}")
    without_communication = _clip(clocks.without_communication_ms, tolerance)
    compute = _clip(clocks.compute_ms, tolerance)
    cube = _clip(clocks.cube_ms, tolerance)
    # Nested spans are accumulated from overlapping stage service, so a nested
    # clock can marginally exceed its enclosing span.  Clamp to the enclosing
    # span and disclose it; a clamp larger than the gap limit is a real defect.
    order_clamped = 0.0

    def _nested(value: float, ceiling: float) -> float:
        nonlocal order_clamped
        if value <= ceiling:
            return value
        excess = value - ceiling
        if excess > max(duration * CLOCK_GAP_LIMIT_FRACTION,
                        CLOCK_GAP_ABS_FLOOR_MS):
            raise ModelingError("exposed_attribution_clock_order_invalid")
        order_clamped = max(order_clamped, excess)
        return ceiling

    without_communication = _nested(without_communication, terminal)
    compute = _nested(compute, without_communication)
    cube = _nested(cube, compute)
    values = {
        "cube": cube,
        "vector": max(0.0, compute - cube),
        "memory": max(0.0, without_communication - compute),
        "communication": max(0.0, terminal - without_communication),
    }
    total = math.fsum(values.values())
    residual_gap = duration - total
    if abs(residual_gap) > gap_limit:
        raise ModelingError(
            f"exposed_attribution_clock_mismatch:{total}!={duration}")
    if residual_gap:
        dominant = max(BUCKETS, key=values.__getitem__)
        values[dominant] = max(0.0, values[dominant] + residual_gap)
    vector = values["vector"]
    control = min(max(0.0, float(control_ms)), vector)
    opaque = min(max(0.0, float(opaque_control_ms)), vector)
    percentages = {
        name: values[name] / duration * FULL_PERCENT for name in BUCKETS
    }
    residual = FULL_PERCENT - math.fsum(percentages.values())
    percentages[_residual_bucket(values)] += residual
    if abs(math.fsum(percentages.values()) - FULL_PERCENT) > ATTRIBUTION_PERCENT_TOLERANCE:
        raise ModelingError("exposed_attribution_percentage_mismatch")
    return {
        "exposed_breakdown_ms": {name: float(values[name]) for name in BUCKETS},
        "exposed_breakdown_pct": {
            name: float(percentages[name]) for name in BUCKETS},
        "exposed_breakdown_basis": {
            "method": METHOD,
            "available": True,
            "boundary": str(boundary),
            "duration_ms": duration,
            "overlap_priority": list(OVERLAP_PRIORITY),
            "vector_control_ms": control,
            "opaque_control_ms": opaque,
            "clock_reconciliation_residual_ms": float(gap + residual_gap),
            "clock_order_clamped_ms": float(order_clamped),
            "counterfactual_speedup": False,
        },
    }


def unavailable_breakdown(reason: str, *, boundary: str) -> JsonObject:
    """Operator-only report without an executed positive device-step boundary."""
    return {
        "exposed_breakdown_ms": JsonNull.NULL,
        "exposed_breakdown_pct": JsonNull.NULL,
        "exposed_breakdown_basis": {
            "method": METHOD,
            "available": False,
            "reason": str(reason),
            "boundary": str(boundary),
            "duration_ms": JsonNull.NULL,
            "overlap_priority": list(OVERLAP_PRIORITY),
            "vector_control_ms": JsonNull.NULL,
            "opaque_control_ms": JsonNull.NULL,
            "counterfactual_speedup": False,
        },
    }


ROLE_CUBE = "cube"
ROLE_VECTOR = "vector"
ROLE_MEMORY = "memory"
ROLE_COMMUNICATION = "communication"
ROLE_CONTROL = "control"
ROLE_COUPLED = "coupled"
ROLES = frozenset({
    ROLE_CUBE, ROLE_VECTOR, ROLE_MEMORY, ROLE_COMMUNICATION, ROLE_CONTROL,
    ROLE_COUPLED,
})

@dataclass(frozen=True, slots=True)
class StageDescriptor:
    """Declared service-class durations for one executable stage."""

    role: str
    cube_ms: float = 0.0
    vector_ms: float = 0.0
    memory_ms: float = 0.0
    communication_ms: float = 0.0
    control_ms: float = 0.0
    opaque_control_ms: float = 0.0
    serial_after: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ModelingError(f"exposed_stage_role_unsupported:{self.role}")
        for name, value in (
            ("cube_ms", self.cube_ms), ("vector_ms", self.vector_ms),
            ("memory_ms", self.memory_ms), ("communication_ms", self.communication_ms),
            ("control_ms", self.control_ms), ("opaque_control_ms", self.opaque_control_ms),
        ):
            if value < 0.0:
                raise ModelingError(f"exposed_stage_duration_negative:{name}")
