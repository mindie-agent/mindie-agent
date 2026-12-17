# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Decode mindie-cycle-ring/1 from a completed, rank-local MIX_AIC_1_2 launch.

Binary layout (little endian) is 96 consecutive 128-byte aligned lane regions.
Each starts with MCR1, eleven uint32 fields (version, rank, group, role, lane,
mode, capacity, count, dropped, Hz, launch), two uint64 ticks and 64 reserved
bytes. Each slot is two uint64 ticks then four uint32 values (phase, kind,
token, sequence). Slots beyond count are unspecified. JSON uses the exact
dataclass field names and symbolic mode, role and kind. No wall clock epoch
or clock synchronization between devices is implied.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from struct import Struct
from typing import Literal, TypeVar

from mindie_agent.contracts.codec import load_json
from mindie_agent.contracts.errors import CodecError
from mindie_agent.profiler.analyze.accounting import Interval, subtract_length, union_length
from mindie_agent.profiler.sources.errors import ProfilerSchemaError

CYCLE_RING_SCHEMA = "mindie-cycle-ring/1"
MIX_LAYOUT = "MIX_AIC_1_2"
GROUP_COUNT = 32
SYSTEM_CYCLE_HZ = 1_000_000_000
_MAX_WIRE_BYTES = 128 * 1024 * 1024
_MAX_RECORDS = 1_000_000
_UINT32_LIMIT = 1 << 32
_UINT64_LIMIT = 1 << 64
_HEADER = Struct("<4s11I2Q64x")
_SLOT = Struct("<QQ4I")

EngineRole = Literal["AIC", "AIV0", "AIV1"]
CycleMode = Literal["coarse", "fine"]
RecordKind = Literal["work", "wait", "submit", "drain"]
CoverageScope = Literal["full_kernel_engines", "observed_biu_subset_only"]
_ROLES: tuple[EngineRole, ...] = ("AIC", "AIV0", "AIV1")
_KINDS: tuple[RecordKind, ...] = ("work", "wait", "submit", "drain")
_MODES: tuple[CycleMode, ...] = ("coarse", "fine")
_SCOPES: tuple[CoverageScope, ...] = ("full_kernel_engines", "observed_biu_subset_only")
_PHASES = ("head", "launch", "gmm_window", "tail")
_ENGINE_COUNT = GROUP_COUNT * len(_ROLES)
_T = TypeVar("_T")


class CycleRingError(ProfilerSchemaError, ValueError):
    """The payload cannot establish a complete, unambiguous timeline."""


class TraceOverflowError(CycleRingError):
    """Some records were overwritten. No timeline may be inferred."""


def _uint(value: object, limit: int = _UINT32_LIMIT) -> int:
    if type(value) is not int or not 0 <= value < limit:
        raise CycleRingError(f"expected unsigned integer below {limit}")
    return value


def lane_id(group_id: int, engine_role: EngineRole) -> int:
    """The role offset is independent of the per-engine task ratio."""
    if engine_role not in _ROLES:
        raise CycleRingError("unknown MIX engine role")
    return _uint(group_id, GROUP_COUNT) * len(_ROLES) + _ROLES.index(engine_role)


def cycle_delta(start_tick: int, end_tick: int, *, start_rank: int, end_rank: int) -> int:
    """Compute a duration only inside a single device clock domain."""
    if _uint(start_rank) != _uint(end_rank):
        raise CycleRingError("cross-rank raw tick subtraction is forbidden")
    delta = _uint(end_tick, _UINT64_LIMIT) - _uint(start_tick, _UINT64_LIMIT)
    if delta < 0:
        raise CycleRingError("backwards or wrapped cycle counter")
    return delta


@dataclass(frozen=True, slots=True)
class CycleRecord:
    start_tick: int
    end_tick: int
    phase_id: int
    kind: RecordKind
    token: int
    sequence: int


@dataclass(frozen=True, slots=True)
class CycleLane:
    group_id: int
    engine_role: EngineRole
    lane_id: int
    begin_tick: int
    end_tick: int
    dropped_events: int
    records: tuple[CycleRecord, ...]


@dataclass(frozen=True, slots=True)
class CycleRing:
    rank: int
    launch_id: int
    mode: CycleMode
    capacity: int
    lanes: tuple[CycleLane, ...]
    coverage_scope: CoverageScope = "full_kernel_engines"
    cycle_hz: int = SYSTEM_CYCLE_HZ
    layout: str = MIX_LAYOUT
    schema: str = CYCLE_RING_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != CYCLE_RING_SCHEMA or self.layout != MIX_LAYOUT or self.mode not in _MODES:
            raise CycleRingError("unsupported cycle schema, layout or mode")
        _uint(self.rank)
        _uint(self.launch_id)
        if _uint(self.cycle_hz) != SYSTEM_CYCLE_HZ:
            raise CycleRingError("unexpected GetSystemCycle frequency")
        if not _uint(self.capacity) or self.capacity * _SLOT.size % _HEADER.size:
            raise CycleRingError("lane capacity must preserve 128-byte alignment")
        if self.mode == "coarse" and self.capacity < len(_PHASES) * 2:
            raise CycleRingError("coarse capacity must hold work and wait for every phase")
        if self.coverage_scope not in _SCOPES:
            raise CycleRingError("unknown coverage scope")
        if not isinstance(self.lanes, tuple) or not self.lanes or len(self.lanes) > _ENGINE_COUNT:
            raise CycleRingError("invalid number of lanes")
        if self.coverage_scope == "full_kernel_engines" and len(self.lanes) != _ENGINE_COUNT:
            raise CycleRingError("full coverage requires all 96 engines")
        total = 0
        for lane in self.lanes:
            if not isinstance(lane, CycleLane) or not isinstance(lane.records, tuple):
                raise CycleRingError("expected immutable lanes and record tuples")
            total += len(lane.records)
            if total > _MAX_RECORDS:
                raise CycleRingError("record budget exceeded")
            _check_lane(lane, self.mode, self.capacity, self.rank)
        if len({lane.lane_id for lane in self.lanes}) != len(self.lanes):
            raise CycleRingError("duplicate lane_id")

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))


def _check_overflow(lane: int, dropped: int, count: int, capacity: int) -> None:
    if _uint(dropped) or count > capacity:
        raise TraceOverflowError(
            f"overflow_invalid: lane {lane} dropped_events={dropped}, count={count}, capacity={capacity}"
        )


def _check_lane(lane: CycleLane, mode: CycleMode, capacity: int, rank: int) -> None:
    if _uint(lane.lane_id) != lane_id(lane.group_id, lane.engine_role):
        raise CycleRingError("lane_id must equal group_id * 3 + role offset")
    _check_overflow(lane.lane_id, lane.dropped_events, len(lane.records), capacity)
    cycle_delta(lane.begin_tick, lane.end_tick, start_rank=rank, end_rank=rank)
    coarse: set[tuple[int, RecordKind]] = set()
    pending: dict[tuple[int, int], int] = {}
    previous = lane.begin_tick
    for index, record in enumerate(lane.records):
        if (
            not isinstance(record, CycleRecord)
            or _uint(record.sequence) != index
            or record.kind not in _KINDS
        ):
            raise CycleRingError("invalid sequence or record kind")
        cycle_delta(record.start_tick, record.end_tick, start_rank=rank, end_rank=rank)
        if record.start_tick < lane.begin_tick or record.end_tick > lane.end_tick:
            raise CycleRingError("record outside its lane interval")
        phase, token = _uint(record.phase_id), _uint(record.token)
        if record.kind in ("work", "wait") and token:
            raise CycleRingError("only async pairs may carry a token")
        if mode == "coarse":
            if (
                phase >= len(_PHASES)
                or record.kind not in ("work", "wait")
                or (phase, record.kind) in coarse
            ):
                raise CycleRingError("expected one coarse range per phase and kind")
            coarse.add((phase, record.kind))
            continue
        if record.end_tick < previous:
            raise CycleRingError("fine records out of emission order")
        previous = record.end_tick
        key = phase, token
        if record.kind == "submit":
            if key in pending:
                raise CycleRingError("duplicate outstanding async submit")
            pending[key] = record.end_tick
        elif record.kind == "drain" and (
            key not in pending or pending.pop(key) > record.start_tick
        ):
            raise CycleRingError("async drain without a preceding submit")
    if pending:
        raise CycleRingError("undrained async submit")


def _indexed(values: tuple[_T, ...], index: int) -> _T:
    if index >= len(values):
        raise CycleRingError("unrecognized binary enum")
    return values[index]


def _binary_ring(raw: bytes) -> CycleRing:
    if len(raw) < _HEADER.size or len(raw) > _MAX_WIRE_BYTES:
        raise CycleRingError("invalid cycle buffer size")
    _, _, rank, _, _, _, mode, capacity, _, _, hz, launch, _, _ = _HEADER.unpack_from(raw)
    stride = _HEADER.size + capacity * _SLOT.size
    if stride % _HEADER.size or len(raw) != _ENGINE_COUNT * stride:
        raise CycleRingError("invalid or truncated 128-byte lane regions")
    lanes: list[CycleLane] = []
    total = 0
    for index in range(_ENGINE_COUNT):
        pos = index * stride
        (
            magic,
            version,
            local_rank,
            group,
            role,
            lane,
            local_mode,
            slots,
            count,
            dropped,
            local_hz,
            local_launch,
            begin,
            end,
        ) = _HEADER.unpack_from(raw, pos)
        if local_rank != rank:
            raise CycleRingError("cross-rank cycle buffer")
        if (magic, version, lane, local_mode, slots, local_hz, local_launch) != (
            b"MCR1",
            1,
            index,
            mode,
            capacity,
            hz,
            launch,
        ):
            raise CycleRingError("invalid lane header or mixed launch")
        _check_overflow(index, dropped, count, capacity)
        total += count
        if total > _MAX_RECORDS:
            raise CycleRingError("record budget exceeded")
        records: list[CycleRecord] = []
        for slot in range(count):
            start, stop, phase, kind, token, seq = _SLOT.unpack_from(
                raw, pos + _HEADER.size + slot * _SLOT.size
            )
            records.append(CycleRecord(start, stop, phase, _indexed(_KINDS, kind), token, seq))
        lanes.append(
            CycleLane(group, _indexed(_ROLES, role), lane, begin, end, dropped, tuple(records))
        )
    return CycleRing(rank, launch, _indexed(_MODES, mode), capacity, tuple(lanes), cycle_hz=hz)


def _fields(value: object, cls: type[CycleRing | CycleLane | CycleRecord]) -> dict[str, object]:
    if not isinstance(value, Mapping) or set(value) != {f.name for f in fields(cls)}:
        raise CycleRingError(f"expected exact {cls.__name__} fields")
    return dict(value)


def _array(value: object) -> list[object]:
    if not isinstance(value, list):
        raise CycleRingError("expected JSON array")
    return value


def _choice(value: object, options: tuple[_T, ...]) -> _T:
    for option in options:
        if value == option:
            return option
    raise CycleRingError(f"expected one of {options}")


def _json_record(value: object) -> CycleRecord:
    event = _fields(value, CycleRecord)
    return CycleRecord(
        _uint(event["start_tick"], _UINT64_LIMIT),
        _uint(event["end_tick"], _UINT64_LIMIT),
        _uint(event["phase_id"]),
        _choice(event["kind"], _KINDS),
        _uint(event["token"]),
        _uint(event["sequence"]),
    )


def decode_cycle_ring(source: bytes | str | Mapping[str, object]) -> CycleRing:
    """Decode a complete GM buffer, UTF-8 JSON document or parsed JSON object."""
    if isinstance(source, Mapping):
        data: object = source
    else:
        if len(source) > _MAX_WIRE_BYTES:
            raise CycleRingError("cycle buffer exceeds wire limit")
        if isinstance(source, bytes) and not source.lstrip().startswith(b"{"):
            return _binary_ring(source)
        try:
            data = load_json(source, max_bytes=_MAX_WIRE_BYTES)
        except CodecError as exc:
            raise CycleRingError(f"invalid cycle ring JSON: {exc.code}") from exc
    doc = _fields(data, CycleRing)
    if doc["schema"] != CYCLE_RING_SCHEMA or doc["layout"] != MIX_LAYOUT:
        raise CycleRingError("unsupported cycle schema or layout")
    capacity = _uint(doc["capacity"])
    lanes: list[CycleLane] = []
    total = 0
    for item in _array(doc["lanes"]):
        row = _fields(item, CycleLane)
        events = _array(row["records"])
        lane, dropped = _uint(row["lane_id"]), _uint(row["dropped_events"])
        _check_overflow(lane, dropped, len(events), capacity)
        total += len(events)
        if len(lanes) >= _ENGINE_COUNT or total > _MAX_RECORDS:
            raise CycleRingError("cycle ring budget exceeded")
        lanes.append(
            CycleLane(
                _uint(row["group_id"]),
                _choice(row["engine_role"], _ROLES),
                lane,
                _uint(row["begin_tick"], _UINT64_LIMIT),
                _uint(row["end_tick"], _UINT64_LIMIT),
                dropped,
                tuple(_json_record(event) for event in events),
            )
        )
    return CycleRing(
        _uint(doc["rank"]),
        _uint(doc["launch_id"]),
        _choice(doc["mode"], _MODES),
        capacity,
        tuple(lanes),
        _choice(doc["coverage_scope"], _SCOPES),
        _uint(doc["cycle_hz"]),
    )


@dataclass(frozen=True, slots=True)
class CycleSpan:
    phase_id: int
    kind: Literal["work", "wait", "async"]
    start_tick: int
    end_tick: int
    token: int

    @property
    def phase(self) -> str:
        return _PHASES[self.phase_id] if self.phase_id < len(_PHASES) else f"phase_{self.phase_id}"


@dataclass(frozen=True, slots=True)
class LaneTiming:
    """Disjoint attribution. In coarse mode each work/wait range is an envelope.

    Work includes submit overhead. Wait counts exposed waits and drains. The
    remainder of a paired envelope is in-flight time, not proof of execution.
    Exclusive phase durations, overlap and unattributed time partition the lane.
    """

    lane_id: int
    engine_role: EngineRole
    begin_tick: int
    end_tick: int
    work_only_ticks: int
    wait_ticks: int
    in_flight_ticks: int
    with_wait_ticks: int
    exclusive_phase_ticks: tuple[tuple[str, int], ...]
    phase_overlap_ticks: int
    unattributed_ticks: int
    spans: tuple[CycleSpan, ...]


@dataclass(frozen=True, slots=True)
class CycleAnalysis:
    rank: int
    launch_id: int
    mode: CycleMode
    coverage_scope: CoverageScope
    lanes: tuple[LaneTiming, ...]
    critical_path: LaneTiming | None
    aic_aiv_work_overlap_ticks: int


def _coalesced(lane: CycleLane) -> tuple[CycleSpan, ...]:
    pending: dict[tuple[int, int], int] = {}
    spans: list[CycleSpan] = []
    for event in lane.records:
        phase, token = event.phase_id, event.token
        if event.kind == "submit":
            pending[phase, token] = event.start_tick
        elif event.kind == "drain":
            spans.append(
                CycleSpan(phase, "async", pending.pop((phase, token)), event.end_tick, token)
            )
        else:
            spans.append(CycleSpan(phase, event.kind, event.start_tick, event.end_tick, token))
    return tuple(sorted(spans, key=lambda s: (s.start_tick, s.end_tick)))


def _phase_partition(spans: tuple[CycleSpan, ...]) -> tuple[tuple[tuple[str, int], ...], int]:
    """Sweep half-open intervals. Overlapping tokens of one phase count once."""
    edges: list[tuple[int, int, int]] = []
    names: dict[int, str] = {}
    for s in spans:
        names[s.phase_id] = s.phase
        if s.start_tick < s.end_tick:
            edges.extend(((s.start_tick, s.phase_id, 1), (s.end_tick, s.phase_id, -1)))
    active: Counter[int] = Counter()
    exclusive: Counter[int] = Counter()
    overlap = previous = 0
    for tick, phase, delta in sorted(edges):
        if len(active) > 1:
            overlap += tick - previous
        elif active:
            exclusive[next(iter(active))] += tick - previous
        active[phase] += delta
        if active[phase] == 0:
            del active[phase]
        previous = tick
    return tuple((names[p], exclusive[p]) for p in sorted(names)), overlap


def analyze_cycle_ring(ring: CycleRing) -> CycleAnalysis:
    """Union simultaneous work across lanes. Decompose only the last-finishing AIC."""
    timings: list[LaneTiming] = []
    aic: list[Interval] = []
    aiv: list[Interval] = []
    for lane in ring.lanes:
        spans = _coalesced(lane)
        work = [(r.start_tick, r.end_tick) for r in lane.records if r.kind in ("work", "submit")]
        (aic if lane.engine_role == "AIC" else aiv).extend(work)
        busy = union_length(work)
        waiting = union_length([(r.start_tick, r.end_tick) for r in lane.records]) - busy
        covered = union_length([(s.start_tick, s.end_tick) for s in spans])
        phases, overlap = _phase_partition(spans)
        timings.append(
            LaneTiming(
                lane.lane_id,
                lane.engine_role,
                lane.begin_tick,
                lane.end_tick,
                busy,
                waiting,
                covered - busy - waiting,
                covered,
                phases,
                overlap,
                lane.end_tick - lane.begin_tick - covered,
                spans,
            )
        )
    critical = None
    if ring.coverage_scope == "full_kernel_engines":
        critical = max(
            (t for t in timings if t.engine_role == "AIC"), key=lambda t: (t.end_tick, -t.lane_id)
        )
    return CycleAnalysis(
        ring.rank,
        ring.launch_id,
        ring.mode,
        ring.coverage_scope,
        tuple(timings),
        critical,
        union_length(aic) - subtract_length(aic, aiv),
    )


def export_cycle_trace(ring: CycleRing) -> str:
    """Chrome/Perfetto JSON. Only rank-local offsets are converted to microseconds."""
    origin = min(lane.begin_tick for lane in ring.lanes)
    ticks_per_us = ring.cycle_hz // 1_000_000
    events: list[dict[str, object]] = []
    for lane in ring.lanes:
        track = {"pid": ring.rank, "tid": lane.lane_id}
        events.append(
            {
                **track,
                "ph": "M",
                "name": "thread_name",
                "args": {"name": f"group {lane.group_id} {lane.engine_role}"},
            }
        )
        for span in _coalesced(lane):
            events.append(
                {
                    **track,
                    "ph": "X",
                    "cat": span.kind,
                    "name": span.phase,
                    "ts": (span.start_tick - origin) / ticks_per_us,
                    "dur": (span.end_tick - span.start_tick) / ticks_per_us,
                    "args": {
                        "token": span.token,
                        "phase_id": span.phase_id,
                        "start_tick": str(span.start_tick),
                        "end_tick": str(span.end_tick),
                    },
                }
            )
    return json.dumps(
        {
            "traceEvents": events,
            "displayTimeUnit": "ns",
            "schema": ring.schema,
            "coverage_scope": ring.coverage_scope,
            "rank": ring.rank,
            "mode": ring.mode,
            "launch_id": ring.launch_id,
            "clock_domain": "rank_local",
        },
        separators=(",", ":"),
    )
