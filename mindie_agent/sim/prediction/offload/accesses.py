# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""State access records and DDR/SSD tier projections.

[Role] Normalize state access identities and project tier traffic.
[Invariants] Accesses retain their physical producers, storage and ranges.
[Timeouts & Locks] Bounded by selected operators and active accesses. No waits or locks.
[Side-Effect Policy] Builds records from declared state and operator metadata.
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, TypeAlias

from mindie_agent.sim.ir.bindings import HBM, HOST_DRAM, SSD_NVME, StoragePoolId, domain_id_text
from mindie_agent.sim.ir.op_semantics import AttentionSemantics
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_wire import JsonNull
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.structure_native import WireValue

from .policy import OffloadPolicy


def _metadata_float(value: WireValue | None) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    raise ModelingError(f"operator_metadata_float_expected:{value!r}")


def _metadata_int(value: WireValue | None) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise ModelingError(f"operator_metadata_int_expected:{value!r}")



def _metadata_array(value: WireValue | None) -> Sequence[WireValue]:
    if value is None or value is JsonNull.NULL:
        return ()
    if isinstance(value, (list, tuple)):
        return value
    raise ModelingError("offload_metadata_array_expected")


def _access_text(value: WireValue | None) -> str:
    if isinstance(value, str):
        return value
    raise ModelingError(f"state_access_text_expected:{value!r}")


def _access_version(value: WireValue | None) -> int | None:
    return None if value is None or value is JsonNull.NULL else _metadata_int(value)


def _span_rows(value: WireValue | None) -> tuple[tuple[int, ...], ...]:
    rows = []
    for item in _metadata_array(value):
        row = _metadata_array(item)
        if any(isinstance(part, bool) for part in row):
            raise ValueError("state_access_span_range_invalid")
        rows.append(tuple(_metadata_int(part) for part in row))
    return tuple(rows)


if TYPE_CHECKING:
    from mindie_agent.sim.schema.operators import IterationWork
    from mindie_agent.sim.schema.workload import RequestView

_AccessField: TypeAlias = str | float | bool | tuple[tuple[int, ...], ...] | None
AccessRows: TypeAlias = Iterable["StateAccess | Mapping[str, WireValue | None]"]

_BYTE_PAGE_SIZE = 4096
_PAGE_SCALE = 1 << 64
# Odd Weyl increment produces a deterministic, evenly spread page order.
_PAGE_STRIDE = 0x9E3779B97F4A7C15
_STRIDED_SPAN_ARITY = 4
_CANONICAL_SPAN_EXPAND_LIMIT = 65536
_PERIODIC_MIN_FULL_PERIODS = 3
_SPAN_FORMATS = frozenset({"half_open", "start_count", "start_width_stride_count"})
_PERSISTENT_STATE_POSITIONS = frozenset({"cache", "state", "tail", "layout"})
_TRANSIENT_STORAGE_PREFIXES = (
    "moe.act:", "moe.rx:", "act:", "activation:", "scratch:", "workspace:",
    "tmp:", "temp:", "caller:",
)
_TRANSIENT_STORAGE_SUFFIXES = (":staging", "@candidate", ":tmp", ":temp")


def is_persistent_offload_access(access: StateAccess) -> bool:
    """True strictly for persistent cache/state storage eligible for DDR/SSD offload."""
    if access.temporary or not access.persistent:
        return False
    if str(access.position) not in _PERSISTENT_STATE_POSITIONS:
        return False
    storage = str(access.storage or "").strip().lower()
    if any(storage.startswith(prefix) for prefix in _TRANSIENT_STORAGE_PREFIXES):
        return False
    return not any(storage.endswith(suffix) for suffix in _TRANSIENT_STORAGE_SUFFIXES)


def _canonical_span_format(normalized: tuple[tuple[int, ...], ...], fmt: str) -> str:
    """Canonical span format after normalizing contiguous spans to ``half_open``."""
    if fmt == "start_width_stride_count" and any(
        len(item) == _STRIDED_SPAN_ARITY for item in normalized
    ):
        return "start_width_stride_count"
    return "half_open"


def _normalize_span(
    value: Iterable[Iterable[int | float | str]] | None, *, span_format: str = "half_open",
) -> tuple[tuple[int, ...], ...]:
    """Stable hashable span identity across half_open, start_count, and strided forms.

    - ``"half_open"``: ``(start, end)`` pairs with ``0 <= start <= end``.
    - ``"start_count"``: ``(start, count)`` pairs with ``start >= 0, count >= 0``,
      converted once at the boundary to canonical half-open ``(start, start + count)``.
    - ``"start_width_stride_count"``: symbolic ``(start, width, stride, count)``
      descriptors with ``start >= 0, width > 0, count > 0, stride >= width``;
      when every descriptor is contiguous (``count == 1`` or ``stride == width``),
      canonicalizes directly to ``half_open`` ``(start, start + width * count)``.
    """
    fmt = str(span_format or "half_open")
    if fmt not in _SPAN_FORMATS:
        raise ValueError(f"state_access_span_format_invalid:{fmt}")
    if not value:
        return ()
    if fmt == "start_width_stride_count":
        quads: list[tuple[int, int, int, int]] = []
        for item in value:
            if isinstance(item, (str, bytes)):
                raise ValueError("state_access_span_range_invalid")
            raw = tuple(item)
            if any(isinstance(part, bool) for part in raw):
                raise ValueError("state_access_span_range_invalid")
            if len(raw) != _STRIDED_SPAN_ARITY:
                raise ValueError("state_access_span_strided_requires_quad")
            start, width, stride, count = (
                int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]),
            )
            if start < 0 or width <= 0 or count <= 0 or stride < width:
                raise ValueError("state_access_span_range_invalid")
            quads.append((start, width, width if count == 1 else stride, count))
        if all(count == 1 or stride == width for _, width, stride, count in quads):
            return tuple((start, start + width * count) for start, width, _, count in quads)
        return tuple(quads)
    normalized: list[tuple[int, ...]] = []
    for item in value:
        if isinstance(item, (str, bytes)):
            raise ValueError("state_access_span_range_invalid")
        raw = tuple(item)
        if any(isinstance(part, bool) for part in raw):
            raise ValueError("state_access_span_range_invalid")
        if len(raw) != 2:
            raise ValueError("state_access_span_range_requires_pair")
        first, second = int(raw[0]), int(raw[1])
        if fmt == "start_count":
            if first < 0 or second < 0:
                raise ValueError("state_access_span_range_invalid")
            normalized.append((first, first + second))
        else:
            if first < 0 or second < first:
                raise ValueError("state_access_span_range_invalid")
            normalized.append((first, second))
    return tuple(normalized)


def _run_end(run: tuple[int, int, int, int]) -> int:
    start, width, stride, count = run
    return start + (count - 1) * stride + width


def _pop_first_interval(
    run: tuple[int, int, int, int],
) -> tuple[int, int, int, int] | None:
    start, width, stride, count = run
    if count <= 1:
        return None
    rem_count = count - 1
    return (start + stride, width, width if rem_count == 1 else stride, rem_count)


def _merge_boundary_touching(
    cluster: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    merged: list[tuple[int, int, int, int]] = []
    for run in cluster:
        start, width, stride, count = run
        if merged and _run_end(merged[-1]) == start:
            ps, pw, pd, pc = merged.pop()
            if pc > 1:
                prefix_count = pc - 1
                merged.append((ps, pw, pw if prefix_count == 1 else pd, prefix_count))
                tail_start = ps + prefix_count * pd
            else:
                tail_start = ps
            combined_width = pw + width
            merged.append((tail_start, combined_width, combined_width, 1))
            rest = _pop_first_interval((start, width, stride, count))
            if rest is not None:
                merged.append(rest)
        else:
            merged.append(run)
    return merged


def _coalesce_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    intervals.sort()
    coalesced: list[tuple[int, int]] = []
    cur_start, cur_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            coalesced.append((cur_start, cur_end))
            cur_start, cur_end = start, end
    coalesced.append((cur_start, cur_end))
    return coalesced


def _intervals_to_runs(
    intervals: list[tuple[int, int]],
) -> list[tuple[int, int, int, int]]:
    return [(start, end - start, end - start, 1) for start, end in intervals]


def _zone_intervals(
    runs: list[tuple[int, int, int, int]], lo: int, hi: int,
) -> list[tuple[int, int]]:
    raw: list[tuple[int, int]] = []
    for start, width, stride, count in runs:
        if start >= hi or _run_end((start, width, stride, count)) <= lo:
            continue
        if count == 1:
            raw.append((max(start, lo), min(start + width, hi)))
            continue
        k_lo = max(0, (lo - start - width) // stride + 1)
        k_hi = min(count - 1, (hi - 1 - start) // stride)
        for idx in range(k_lo, k_hi + 1):
            a = start + idx * stride
            raw.append((max(a, lo), min(a + width, hi)))
    return _coalesce_intervals(raw)


def _uniform_periodic_runs(
    tile: list[tuple[int, int]], period: int, repeat_count: int,
) -> list[tuple[int, int, int, int]]:
    if not tile or repeat_count <= 0:
        return []
    if len(tile) == 1:
        a, b = tile[0]
        width = b - a
        return [(a, width, period if repeat_count > 1 else width, repeat_count)]
    first_width = tile[0][1] - tile[0][0]
    sub_stride = tile[1][0] - tile[0][0]
    uniform = (
        len(tile) * sub_stride == period
        and all(end - start == first_width for start, end in tile)
        and all(
            tile[i + 1][0] - tile[i][0] == sub_stride
            for i in range(len(tile) - 1)
        )
    )
    if uniform:
        return [(tile[0][0], first_width, sub_stride, len(tile) * repeat_count)]
    return [
        (start, end - start, period if repeat_count > 1 else end - start, repeat_count)
        for start, end in tile
    ]


def _merge_periodic_zone_runs(
    runs: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Merge same-track continuations and adjacent touching runs after periodic zoning."""
    merged: list[tuple[int, int, int, int]] = []
    track_index: dict[tuple[int, int, int], int] = {}
    for run in _merge_boundary_touching(runs):
        start, width, stride, count = run
        if count >= 2:
            track = (width, stride, start % stride)
            prev_idx = track_index.get(track)
            if prev_idx is not None:
                ps, pw, pd, pc = merged[prev_idx]
                if start == ps + pc * pd:
                    merged[prev_idx] = (ps, pw, pd, pc + count)
                    continue
            track_index[track] = len(merged)
        merged.append(run)
    return merged


def _coalesce_periodic_cluster(
    cluster: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]] | None:
    """Coalesce arbitrarily large periodic/interleaved strided clusters in O(zones * period_work)."""
    strides = sorted({stride for _, width, stride, count in cluster if count >= 2 and stride > width})
    if not strides:
        return None
    period = math.lcm(*strides)
    work_per_period = sum(
        period // stride for _, width, stride, count in cluster if count >= 2 and stride > width
    )
    if period <= 0 or work_per_period > _CANONICAL_SPAN_EXPAND_LIMIT:
        return None
    points = sorted({pt for run in cluster for pt in (run[0], _run_end(run))})
    emitted: list[tuple[int, int, int, int]] = []
    for lo, hi in zip(points, points[1:], strict=False):
        active = [run for run in cluster if run[0] < hi and _run_end(run) > lo]
        if not active:
            continue
        if any(run[3] == 1 for run in active):
            emitted.append((lo, hi - lo, hi - lo, 1))
            continue
        full_periods = (hi - lo) // period
        if full_periods < _PERIODIC_MIN_FULL_PERIODS:
            emitted.extend(_intervals_to_runs(_zone_intervals(active, lo, hi)))
            continue
        mid_lo = lo + period
        two_p = _zone_intervals(active, mid_lo, mid_lo + 2 * period)
        if not two_p:
            emitted.extend(_intervals_to_runs(_zone_intervals(active, lo, mid_lo)))
            emitted.extend(_intervals_to_runs(_zone_intervals(active, lo + (full_periods - 1) * period, hi)))
            continue
        if len(two_p) == 1 and two_p[0] == (mid_lo, mid_lo + 2 * period):
            mid_hi = lo + (full_periods - 1) * period
            emitted.extend(_intervals_to_runs(_zone_intervals(active, lo, mid_lo)))
            emitted.append((mid_lo, mid_hi - mid_lo, mid_hi - mid_lo, 1))
            emitted.extend(_intervals_to_runs(_zone_intervals(active, mid_hi, hi)))
            continue
        gap = mid_lo if two_p[0][0] > mid_lo else two_p[0][1]
        mid_periods = (hi - gap) // period - 1
        if mid_periods <= 0:
            emitted.extend(_intervals_to_runs(_zone_intervals(active, lo, hi)))
            continue
        mid_hi = gap + mid_periods * period
        emitted.extend(_intervals_to_runs(_zone_intervals(active, lo, gap)))
        emitted.extend(_uniform_periodic_runs(_zone_intervals(active, gap, gap + period), period, mid_periods))
        emitted.extend(_intervals_to_runs(_zone_intervals(active, mid_hi, hi)))
    return _merge_periodic_zone_runs(emitted)


def _coalesce_run_cluster(
    cluster: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    if len(cluster) <= 1:
        return cluster
    if sum(run[3] for run in cluster) <= _CANONICAL_SPAN_EXPAND_LIMIT:
        intervals = [
            (start + idx * stride, start + idx * stride + width)
            for start, width, stride, count in cluster
            for idx in range(count)
        ]
        return _intervals_to_runs(_coalesce_intervals(intervals))
    if all(_run_end(left) == right[0] for left, right in zip(cluster, cluster[1:], strict=False)):
        return _merge_boundary_touching(cluster)
    periodic = _coalesce_periodic_cluster(cluster)
    if periodic is not None:
        return periodic
    return sorted(set(cluster))


def _canonical_span_key(
    descriptors: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, int, int, int], ...]:
    """Canonical representation invariant to half_open vs strided descriptor encoding."""
    if not descriptors:
        return ()
    runs: list[tuple[int, int, int, int]] = []
    for item in descriptors:
        if len(item) == 2:
            start, end = int(item[0]), int(item[1])
            if end > start:
                width = end - start
                runs.append((start, width, width, 1))
        else:
            start, width, stride, count = (
                int(item[0]), int(item[1]), int(item[2]), int(item[3]),
            )
            if count == 1 or stride == width:
                span_width = width * count
                runs.append((start, span_width, span_width, 1))
            else:
                runs.append((start, width, stride, count))
    if not runs:
        return ()
    runs.sort()
    separated: list[tuple[int, int, int, int]] = []
    cluster = [runs[0]]
    cluster_end = _run_end(runs[0])
    for run in runs[1:]:
        if run[0] <= cluster_end:
            cluster.append(run)
            cluster_end = max(cluster_end, _run_end(run))
        else:
            separated.extend(_coalesce_run_cluster(cluster))
            cluster = [run]
            cluster_end = _run_end(run)
    separated.extend(_coalesce_run_cluster(cluster))
    queue = deque(separated)
    canonical: list[tuple[int, int, int, int]] = []
    while queue:
        start, width, stride, count = queue.popleft()
        while queue:
            ns, nw, nd, nc = queue[0]
            if nw != width:
                break
            if count == 1:
                new_stride = ns - start
                if nc >= 2 and nd == new_stride:
                    queue.popleft()
                    stride, count = new_stride, 1 + nc
                else:
                    rest = _pop_first_interval(queue.popleft())
                    if rest is not None:
                        queue.appendleft(rest)
                    stride, count = new_stride, 2
            elif ns != start + count * stride:
                break
            elif nc >= 2 and nd == stride:
                queue.popleft()
                count += nc
            else:
                rest = _pop_first_interval(queue.popleft())
                if rest is not None:
                    queue.appendleft(rest)
                count += 1
        canonical.append((start, width, stride, count))
    return tuple(canonical)


@dataclass(frozen=True, slots=True)
class _StateAccessFields:
    occurrence: str
    producer: str
    request: str
    stage: int
    layer: int
    direction: str
    position: str = "cache"
    output: str = ""
    storage: str = ""
    state_version: int | None = None
    span: tuple[tuple[int, ...], ...] = ()
    rank: int | None = None
    scope: str = "target"
    bytes: float = 0.0
    source: str = ""
    reader: str = ""
    grant: str = ""
    decision: str = ""
    last_use: str = ""
    span_format: str = "half_open"
    byte_span: tuple[tuple[int, ...], ...] = ()
    byte_span_format: str = "half_open"
    span_unit: str = ""
    persistent: bool = True
    temporary: bool = False


@dataclass(frozen=True, slots=True, init=False)
class StateAccess(_StateAccessFields):
    """Instance binding of one real state read/write/alias to an occurrence.

    This is a private projection over existing OpSpec/TensorValue/StateEffect
    data, not a new public IR.  ``bytes`` is the actual issued transfer volume
    for this direction/span; ``read_bytes``/``write_bytes`` are retained for
    callers that carry one record per direction.
    """

    def __init__(
        self, occurrence: str, producer: str, request: str, stage: int, layer: int, direction: str,
        position: str = "cache", output: str = "", storage: str = "", state_version: int | None = None,
        span: tuple[tuple[int, ...], ...] = (), rank: int | None = None, scope: str = "target",
        bytes: float = 0.0, source: str = "", reader: str = "", grant: str = "", decision: str = "",
        last_use: str = "", span_format: str = "half_open", byte_span: tuple[tuple[int, ...], ...] = (),
        byte_span_format: str = "half_open", span_unit: str = "", persistent: bool = True, temporary: bool = False,
    ) -> None:
        if direction not in {"read", "write", "alias"}:
            raise ValueError(f"state_access_direction_invalid:{direction}")
        if not occurrence or not producer:
            raise ValueError("state_access_requires_occurrence_and_producer")
        if isinstance(bytes, bool) or not math.isfinite(float(bytes)) or float(bytes) < 0:
            raise ValueError("state_access_bytes_invalid")
        fmt = str(span_format or "half_open")
        bfmt = str(byte_span_format or "half_open")
        span = _normalize_span(span, span_format=fmt)
        byte_span = _normalize_span(byte_span, span_format=bfmt) if byte_span else ()
        _StateAccessFields.__init__(
            self, occurrence, producer, request, stage, layer, direction, position, output, storage,
            state_version, span, rank, scope, float(bytes), source, reader, grant, decision, last_use,
            _canonical_span_format(span, fmt), byte_span, _canonical_span_format(byte_span, bfmt),
            str(span_unit or ""), bool(persistent), bool(temporary),
        )

    @property
    def key(
        self,
    ) -> tuple[
        str,
        str,
        int,
        str,
        str,
        int | None,
        tuple[tuple[int, int, int, int], ...],
        tuple[tuple[int, int, int, int], ...],
        str,
        str,
        int | None,
        str,
        str,
    ]:
        # One outer occurrence can carry several physical writers.  The
        # producer, stage, and exact byte coverage are part of the physical
        # access identity so disjoint slices within one cache line are never
        # collapsed while equivalent span encodings deduplicate identically.
        return (self.occurrence, self.producer, self.stage, self.output,
                self.storage, self.state_version,
                _canonical_span_key(self.span),
                _canonical_span_key(self.byte_span),
                self.span_unit, self.direction, self.rank, self.request,
                self.scope)

    def to_dict(self) -> dict[str, _AccessField]:
        return {
            "occurrence": self.occurrence, "producer": self.producer,
            "request": self.request, "stage": self.stage, "layer": self.layer,
            "direction": self.direction, "position": self.position,
            "output": self.output, "storage": self.storage,
            "state_version": self.state_version, "span": self.span,
            "span_format": self.span_format,
            "byte_span": self.byte_span,
            "byte_span_format": self.byte_span_format,
            "span_unit": self.span_unit,
            "persistent": self.persistent,
            "temporary": self.temporary,
            "rank": self.rank, "scope": self.scope, "bytes": self.bytes,
            "source": self.source, "reader": self.reader, "grant": self.grant,
            "decision": self.decision, "last_use": self.last_use,
        }


_ACCESS_KEYS = frozenset((
    "occurrence", "producer", "request", "stage", "layer", "direction", "position", "output",
    "storage", "state_version", "span", "rank", "scope", "bytes", "read_bytes", "write_bytes",
    "source", "reader", "grant", "decision", "last_use", "span_format", "byte_span",
    "byte_span_format", "span_unit", "persistent", "temporary", "unit",
))

def _as_access(value: StateAccess | Mapping[str, WireValue | None]) -> StateAccess:
    if isinstance(value, StateAccess):
        return value
    data = dict(value)
    extra = data.keys() - _ACCESS_KEYS
    if extra:
        raise TypeError(f"state_access_unexpected_fields:{sorted(extra)}")
    size = data.get("bytes", data.get("write_bytes", data.get("read_bytes", 0.0)))
    if isinstance(size, bool):
        raise ValueError("state_access_bytes_invalid")
    fmt = str(data.get("span_format") or "half_open")
    bfmt = str(data.get("byte_span_format") or fmt)
    temporary = bool(data.get("temporary", False))
    persistent = data.get("persistent")
    return StateAccess(
        occurrence=_access_text(data["occurrence"]),
        producer=_access_text(data["producer"]),
        request=_access_text(data["request"]),
        stage=_metadata_int(data["stage"]),
        layer=_metadata_int(data["layer"]),
        direction=_access_text(data["direction"]),
        position=_access_text(data.get("position", "cache")),
        output=_access_text(data.get("output", "")),
        storage=_access_text(data.get("storage", "")),
        state_version=_access_version(data.get("state_version")),
        span=_span_rows(data.get("span")),
        rank=_access_version(data.get("rank")),
        scope=_access_text(data.get("scope", "target")),
        bytes=_metadata_float(size),
        source=_access_text(data.get("source", "")),
        reader=_access_text(data.get("reader", "")),
        grant=_access_text(data.get("grant", "")),
        decision=_access_text(data.get("decision", "")),
        last_use=_access_text(data.get("last_use", "")),
        span_format=fmt,
        byte_span=_span_rows(data.get("byte_span")),
        byte_span_format=bfmt,
        span_unit=str(data.get("span_unit") or data.get("unit") or ""),
        persistent=not temporary if persistent is None else bool(persistent),
        temporary=temporary,
    )


def _as_accesses(
    values: AccessRows | None,
) -> tuple[StateAccess, ...]:
    return tuple(_as_access(value) for value in (values or ()))


def _unique_accesses(accesses: Iterable[StateAccess]) -> tuple[StateAccess, ...]:
    seen = set()
    result = []
    for access in accesses:
        if access.key in seen:
            continue
        seen.add(access.key)
        result.append(access)
    return tuple(result)


def _access_bytes(accesses: Iterable[StateAccess], direction: str) -> float:
    return float(sum(access.bytes for access in _unique_accesses(accesses)
                     if access.direction == direction))


def _physical_producer_output(op: OpSpec, default_output: str) -> tuple[str, str]:
    """Read the producer-owned output identity carried by this occurrence."""
    link = op.ports.producer_link
    if link.present:
        return link.value.producer.value, link.value.port.value
    primary = op.ports.primary_output
    return (domain_id_text(op.execution.attention.cache_producer, op.op_id),
            primary.value.value if primary.present else default_output)


def _declared_memory_accesses(work: IterationWork, op: OpSpec) -> tuple[StateAccess, ...]:
    """Attach an occurrence and a request owner to typed physical memory traffic."""
    valid = tuple(view.request_id for view in work.plan.requests if not view.padding)
    requests = op.requests
    request = valid[0] if len(valid) == 1 else next(
        (item for item in requests if item in valid), requests[0] if requests else "*",
    )
    scope = "draft" if op.capture_replay.producer_scope == "draft" else "target"
    return tuple(
        StateAccess(
            occurrence=op.op_id, producer=op.op_id, request=request, stage=op.stage, layer=op.layer,
            direction=direction, position=access.residency.value_or("local"), output=access.buffer,
            storage=access.buffer, bytes=access.bytes, scope=scope,
        )
        for access in op.execution.memory.memory_accesses
        for direction in (("read", "write") if access.direction == "readwrite" else (access.direction,))
    )


def _accesses_from_ops(
    work: IterationWork, physical_ops: Iterable[OpSpec] | None = None
) -> tuple[StateAccess, ...]:
    """Bind persistent accesses from selected typed operator declarations."""
    ops = tuple(physical_ops) if physical_ops is not None else work.ops
    views_by_id = {view.request_id: view for view in work.plan.requests}
    padding_ids = {key for key, view in views_by_id.items() if view.padding}
    result: list[StateAccess] = []
    for op in ops:
        raw_requests = op.requests or ("*",)
        requests = tuple(request for request in raw_requests if request not in padding_ids)
        if not requests or op.execution.moe.shared_owner.value_or(False):
            continue
        scope = "draft" if op.capture_replay.producer_scope == "draft" else "target"
        kind = op.execution.attention.cache_kind.text_or("")
        producer, bound_output = _physical_producer_output(op, kind)
        if op.execution.memory.memory_accesses:
            result.extend(_declared_memory_accesses(work, op))
        elif kind == "index_pool_tail":
            rows = op.execution.attention.tail_rows.value_or(0)
            if op.mte3_bytes > 0:
                result.append(StateAccess(
                    occurrence=op.op_id, producer=producer, request=requests[0], stage=op.stage,
                    layer=op.layer, direction="write", position="tail", output=bound_output,
                    storage=kind, bytes=op.mte3_bytes, span=((0, rows),) if rows else (),
                    scope=scope, source=producer,
                ))
        elif kind and op.family == "cache_store":
            _append_cache_store_accesses(
                result, op, raw_requests, requests, views_by_id,
                bound_output, kind, op.op_id, producer, op.stage, op.layer, scope,
            )
        elif op.semantics.present and isinstance(op.semantics.value, AttentionSemantics):
            _append_gqa_history_accesses(result, op, raw_requests, padding_ids, bound_output, producer, scope)
        else:
            recurrent = op.execution.recurrent
            write = recurrent.state_write_bytes.value_or(0.0)
            if write <= 0:
                continue
            for request in requests:
                result.append(StateAccess(
                    occurrence=op.op_id, producer=producer, request=request, stage=op.stage,
                    layer=op.layer, direction="write", position="state", output=bound_output,
                    storage=recurrent.state_layout.text_or("state"), bytes=write / len(requests),
                    scope=scope, source=producer,
                ))
    return tuple(result)


def _request_cache_store_rows(view: RequestView, *, scope: str) -> int:
    """Logical rows written to KV cache by one request view (0 for padding)."""
    if view.padding:
        return 0
    logical = view.logical_q_len
    if scope == "target" and view.draft_verify:
        proposal = view.draft_proposal_tokens
        if proposal > 0:
            if view.phase == "decode":
                return max(logical, 1 + proposal)
            return logical + proposal
    return max(0, logical)


def _append_cache_store_accesses(
    result: list[StateAccess],
    op: OpSpec,
    raw_requests: tuple[str, ...],
    requests: tuple[str, ...],
    views_by_id: Mapping[str, RequestView],
    bound_output: str,
    kind: str,
    occurrence: str,
    producer: str,
    stage: int,
    layer: int,
    scope: str,
) -> None:
    write = op.mte3_bytes if op.mte3_bytes > 0 else op.hbm_bytes / 2.0
    row_bytes = op.execution.memory.cache_row_bytes.value_or(
        float(sum(plane.row_bytes.value_or(0) for plane in op.ports.kv_ports)),
    )
    if scope == "draft":
        draft_rows = {row.request_id: row.tokens for row in op.execution.token_work.selected_tokens_by_request}
        if draft_rows:
            if row_bytes > 0.0:
                for req in requests:
                    req_bytes = float(draft_rows.get(str(req), 0)) * row_bytes
                    if req_bytes > 0.0:
                        result.append(StateAccess(
                            occurrence=occurrence, producer=producer,
                            request=req, stage=stage, layer=layer,
                            direction="write", position="cache",
                            output=bound_output or kind, storage=kind,
                            bytes=req_bytes, scope=scope, source=producer,
                        ))
                return
            if write > 0.0:
                total_draft = 0
                for req in raw_requests:
                    key = str(req)
                    if key in draft_rows:
                        total_draft += draft_rows[key]
                    elif key in views_by_id and views_by_id[key].padding:
                        total_draft += max(0, views_by_id[key].q_len)
                if total_draft > 0:
                    for req in requests:
                        req_bytes = write * (float(draft_rows.get(str(req), 0)) / float(total_draft))
                        if req_bytes > 0.0:
                            result.append(StateAccess(
                                occurrence=occurrence, producer=producer,
                                request=req, stage=stage, layer=layer,
                                direction="write", position="cache",
                                output=bound_output or kind, storage=kind,
                                bytes=req_bytes, scope=scope, source=producer,
                            ))
                    return

    all_active_known = all(str(req) in views_by_id for req in requests)
    all_raw_known = all(str(req) in views_by_id for req in raw_requests)

    if row_bytes > 0.0 and scope == "target" and all_active_known:
        for req in requests:
            rows = _request_cache_store_rows(views_by_id[str(req)], scope=scope)
            req_bytes = float(rows) * row_bytes
            if req_bytes <= 0.0:
                continue
            result.append(StateAccess(
                occurrence=occurrence, producer=producer,
                request=req, stage=stage, layer=layer,
                direction="write", position="cache",
                output=bound_output or kind, storage=kind,
                bytes=req_bytes, scope=scope, source=producer,
            ))
        return

    if all_raw_known and write > 0.0:
        total_phys = 0
        for req in raw_requests:
            view = views_by_id[str(req)]
            if view.padding:
                total_phys += max(0, view.q_len)
            else:
                total_phys += _request_cache_store_rows(view, scope=scope)
        if total_phys > 0:
            for req in requests:
                rows = _request_cache_store_rows(views_by_id[str(req)], scope=scope)
                req_bytes = write * (float(rows) / float(total_phys))
                if req_bytes <= 0.0:
                    continue
                result.append(StateAccess(
                    occurrence=occurrence, producer=producer,
                    request=req, stage=stage, layer=layer,
                    direction="write", position="cache",
                    output=bound_output or kind, storage=kind,
                    bytes=req_bytes, scope=scope, source=producer,
                ))
            return

    if write <= 0.0:
        return
    for req in requests:
        result.append(StateAccess(
            occurrence=occurrence, producer=producer,
            request=req, stage=stage, layer=layer,
            direction="write", position="cache",
            output=bound_output or kind, storage=kind,
            bytes=write / max(1, len(requests)), scope=scope,
            source=producer,
        ))


def _append_gqa_history_accesses(
    result: list[StateAccess],
    op: OpSpec,
    raw_requests: tuple[str, ...],
    padding_ids: set[str],
    bound_output: str,
    producer: str,
    scope: str,
) -> None:
    """Bind dense, unquantized GQA history from its local sequence geometry."""
    semantics = op.semantics.value
    attention = op.execution.attention
    if (not isinstance(semantics, AttentionSemantics) or semantics.variant != "mha_gqa"
            or semantics.sliding_window.value_or(0) > 0 or semantics.cp_semantics.present
            or op.sharding.cp.value_or(1) > 1 or op.sharding.dcp_degree.value_or(1) > 1
            or semantics.mask_kind == "prefix_lm"):
        return
    key, value = semantics.k_cache_plane, semantics.v_cache_plane
    if any(plane.scheme != "unquantized" or plane.storage_dtype.value == "fp4_e2m1"
           for plane in (key, value)):
        return
    row_bytes = semantics.kv_heads_local * (
        (semantics.qk_nope_dim + semantics.qk_rope_dim) * dtype_bytes(key.storage_dtype.value)
        + semantics.v_head_dim * dtype_bytes(value.storage_dtype.value)
    )
    sequences = attention.sequences
    if not sequences and attention.attention_traffic_plan.present:
        sequences = attention.attention_traffic_plan.value.sequences
    external = attention.cert_kv_hbm_read_bytes
    if external.present and external.value < sum(shape.context for shape in sequences) * row_bytes:
        return
    if not sequences:
        return
    if len(raw_requests) != len(sequences):
        raise ModelingError(f"gqa_history_sequence_count_mismatch:{op.op_id}")
    for request, shape in zip(raw_requests, sequences, strict=True):
        if request in padding_ids or shape.context <= 0 or row_bytes <= 0:
            continue
        result.append(StateAccess(
            occurrence=op.op_id, producer=producer, request=request, stage=op.stage, layer=op.layer,
            direction="read", position="cache", output=bound_output or "gqa_kv", storage="gqa_kv",
            span=((0, shape.context),), scope=scope, bytes=float(shape.context) * row_bytes, source=producer,
        ))


def _tier_bytes(access: StateAccess, policy: OffloadPolicy, *, discount_hit: bool) -> dict[StoragePoolId, int]:
    """Assign every touched page to one tier using its stable storage coordinates."""
    payload = round(access.bytes)
    if payload <= 0 or access.direction == "alias":
        return {}
    if not discount_hit or not policy.mtp_kvc_hit_rate:
        if policy.kvc_ssd_ratio == 1:
            return {SSD_NVME: payload}
        if policy.kvc_ddr_ratio == 1:
            return {HOST_DRAM: payload}
    spans = _canonical_span_key(access.span or access.byte_span) or ((0, 1, 1, 1),)
    block_size = policy.kv_block_size if access.span or not access.byte_span else _BYTE_PAGE_SIZE
    total = sum(width * count for _, width, _, count in spans)
    identity = (access.request, access.scope, access.stage, access.layer, access.rank)
    seed = sha256(str(identity).encode()).digest()
    phase = int.from_bytes(seed[:8], "big")
    hit_phase = int.from_bytes(seed[8:16], "big")
    by_tier: dict[StoragePoolId, int] = {}
    covered = billed = 0
    for start, width, stride, count in spans:
        for index in range(count):
            lo = start + index * stride
            end = lo + width
            while lo < end:
                page = lo // block_size
                hi = min(end, (page + 1) * block_size)
                covered += hi - lo
                next_byte = (payload * covered) // total
                draw = ((phase + page * _PAGE_STRIDE) % _PAGE_SCALE) / _PAGE_SCALE
                hit = ((hit_phase + page * _PAGE_STRIDE) % _PAGE_SCALE) / _PAGE_SCALE
                tier = HBM
                if not discount_hit or hit >= policy.mtp_kvc_hit_rate:
                    if draw < policy.kvc_ssd_ratio:
                        tier = SSD_NVME
                    elif draw < policy.kvc_ssd_ratio + policy.kvc_ddr_ratio:
                        tier = HOST_DRAM
                if next_byte > billed:
                    by_tier[tier] = by_tier.get(tier, 0) + next_byte - billed
                billed = next_byte
                lo = hi
    return by_tier


def project_state_tiers(
    accesses: AccessRows | None, policy: OffloadPolicy, *, expected_bytes: float | None = None,
) -> tuple[dict[str, _AccessField], ...]:
    """Project persistent state accesses with the same page placement as scheduling."""
    bound = tuple(
        access for access in _unique_accesses(_as_accesses(accesses))
        if is_persistent_offload_access(access)
    )
    if expected_bytes is not None:
        if (isinstance(expected_bytes, bool)
                or not math.isfinite(expected_bytes)
                or expected_bytes < 0.0):
            raise ValueError("state_access_total_bytes_invalid")
        if abs(expected_bytes - sum(access.bytes for access in bound)) > 1e-9:
            raise ValueError("state_access_total_bytes_mismatch")
    records: list[dict[str, _AccessField]] = []
    for access in bound:
        tiers = _tier_bytes(access, policy, discount_hit=access.direction == "read")
        ddr = tiers.get(HOST_DRAM, 0)
        ssd = tiers.get(SSD_NVME, 0)
        records.append({
            **access.to_dict(),
            "ddr_bytes": ddr, "ssd_bytes": ssd, "hbm_bytes": ddr + ssd,
        })
    return tuple(records)
