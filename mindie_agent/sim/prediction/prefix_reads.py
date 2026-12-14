# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical prefix read reuse for batch index and attention access.

[Role]
  Separate logical per-query key traffic from unique physical HBM fills.  Shared
  storage alone does not imply a source kernel reads a prefix once, so reuse is
  applied only by a declared batch-reuse mechanism; a source program keeps its
  own per-sequence semantics.

[Invariants]
  * HBM fill bytes deduplicate identical immutable physical ranges within the
    declared reuse scope; MTE2/core bytes are reported separately because a
    resident tile can feed several core transfers.
  * Score FLOPs, query reads, writes, TopK work and output bytes never shrink.
  * Prefix ownership and compression determine the prefix extent in index-row
    space; speculative/private rows remain request-specific.
  * ``per_sequence`` preserves the old read traffic even with pooled capacity.

[Timeouts & Locks]
  Bounded by accesses x ranges; no I/O or locks.

[Side-Effect Policy]
  Pure immutable records.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, TypeAlias, runtime_checkable

from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import AttentionTrafficPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.ir.workload_distribution import PrefixLineage
from mindie_agent.sim.schema.common import ModelingError

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.mechanism import Geometry

_MaterializedEntry: TypeAlias = (
    int | float | str | bytes | Sequence[Sequence[int]] | Mapping[str, "_MaterializedEntry"] | None
)


@runtime_checkable
class _EffectiveL2Capacity(Protocol):
    @property
    def effective_l2_bytes(self) -> int | float | None: ...


@runtime_checkable
class _L2Capacity(Protocol):
    @property
    def l2_capacity_bytes(self) -> int | float | None: ...


if TYPE_CHECKING:
    _PrefixGeometry = Geometry | _EffectiveL2Capacity | _L2Capacity | Mapping[str, int | float]


ZERO_FLOAT = 0.0
ONE_FLOAT = 1.0
SAVINGS_EPS = 1e-9
PAIR = 2
MODE_AUTO = "auto"
MODE_PER_SEQUENCE = "per_sequence"
MODE_BATCH_SHARED = "batch_shared"
MODES = frozenset({MODE_AUTO, MODE_PER_SEQUENCE, MODE_BATCH_SHARED})
REUSE_TILE = "tile"
REUSE_PAGED_L2 = "paged_l2"
REUSE_PER_SEQUENCE = "per_sequence"
SUPPORTED_BATCH_SHARED_REUSE = frozenset({REUSE_TILE, "batch_tile"})
SUPPORTED_AUTO_REUSE = frozenset({REUSE_TILE, "batch_tile", REUSE_PAGED_L2})
NO_REUSE_REASONS = MappingProxyType({
    "mode_not_shared": "prefix_read_mode_not_batch_shared",
    "single_access": "prefix_read_single_access",
    "empty_prefix": "prefix_read_empty_shared_prefix",
    "unsupported_kernel": "prefix_read_kernel_reuse_unsupported",
    "no_savings": "prefix_read_no_shared_savings",
})


PrefixPageKey = tuple[str, int, int, str, int]
_ReadKey = tuple[int, str, PrefixPageKey, float, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class CacheAccess:
    """One query's declared key-cache access geometry."""

    request_id: str
    context_tokens: int
    q_len: int = 1
    prefix_tokens: int = 0
    prefix_key: str = ""
    row_bytes: float = ONE_FLOAT
    scale_bytes: float = ZERO_FLOAT
    layer: int = 0
    component: str = "index_k"
    selected_tokens: tuple[tuple[int, int], ...] = ()
    logical_rows: int = 0
    unique_rows: int = 0
    window_tokens: int | None = None
    shared_intervals: tuple[tuple[int, int], ...] = ()
    pool_id: str = "colocated"
    instance_id: int = 0
    dp_replica: int = 0
    generation: int = 0
    block_hash: str = ""
    lineage: PrefixLineage | None = None

    def __post_init__(self) -> None:
        lineage = self.lineage
        if lineage is not None and (
            self.block_hash or lineage.page_size_tokens <= 0
            or lineage.page_aligned_tokens != len(lineage.block_hashes) * lineage.page_size_tokens
        ):
            raise ModelingError("prefix_read_invalid_lineage")
        if min(self.instance_id, self.dp_replica, self.generation,
               lineage.generation if lineage is not None else 0) < 0:
            raise ModelingError("prefix_read_invalid_custody")

    def page_key(self, block_hash: str) -> PrefixPageKey:
        generation = self.lineage.generation if self.lineage is not None else self.generation
        return self.pool_id, self.instance_id, self.dp_replica, block_hash, generation


@dataclass(frozen=True)
class PrefixReadPlan:
    """Logical versus unique-physical prefix read accounting."""

    logical_query_bytes: float
    unique_hbm_bytes: float
    l2_to_core_bytes: float
    query_read_bytes: float
    scale_read_bytes: float
    write_bytes: float
    workspace_bytes: float
    reuse_mechanism: str
    read_reuse_applied: bool
    reason: str = ""

    def to_dict(self) -> dict[str, bool | float | str]:
        return {
            "logical_query_bytes": float(self.logical_query_bytes),
            "unique_hbm_bytes": float(self.unique_hbm_bytes),
            "l2_to_core_bytes": float(self.l2_to_core_bytes),
            "query_read_bytes": float(self.query_read_bytes),
            "scale_read_bytes": float(self.scale_read_bytes),
            "write_bytes": float(self.write_bytes),
            "workspace_bytes": float(self.workspace_bytes),
            "reuse_mechanism": self.reuse_mechanism,
            "read_reuse_applied": bool(self.read_reuse_applied),
            "reason": self.reason,
        }



def _logical_rows(access: CacheAccess) -> float:
    q = int(access.q_len)
    if q <= 0:
        return ZERO_FLOAT
    if int(access.logical_rows) > 0:
        return float(int(access.logical_rows))
    context = max(0, int(access.context_tokens))
    win = (
        max(0, int(access.window_tokens))
        if access.window_tokens is not None and int(access.window_tokens) > 0
        else 0
    )
    if access.selected_tokens:
        selected = _merged_intervals(access.selected_tokens)
        total = 0
        for index in range(q):
            hi = context + index + 1
            lo = max(0, hi - win) if win > 0 else 0
            total += _merged_interval_rows(_intersect_intervals(selected, lo, hi))
        return float(total)
    total = 0
    for index in range(q):
        horizon = context + index + 1
        if win > 0:
            horizon = min(horizon, win)
        total += horizon
    return float(total)


def _merged_intervals(intervals: Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Canonical disjoint half-open intervals sorted by start."""
    ordered = sorted((int(start), int(end)) for start, end in intervals
                     if int(end) > int(start))
    merged: list[tuple[int, int]] = []
    for first, last in ordered:
        if not merged or first > merged[-1][1]:
            merged.append((first, last))
        elif last > merged[-1][1]:
            merged[-1] = (merged[-1][0], last)
    return tuple(merged)


def _merged_interval_rows(intervals: Iterable[tuple[int, int]]) -> int:
    """Union length of absolute half-open row intervals."""
    return sum(end - start for start, end in _merged_intervals(intervals))


def owned_window_intervals(
    intervals: Iterable[tuple[int, int]], cp: int, interleave: int, rank: int,
) -> tuple[tuple[int, int], ...]:
    """Rank-owned sub-intervals under interleaved DCP token ownership."""
    merged = _merged_intervals(intervals)
    if cp <= 1 or not merged:
        return merged
    step = max(1, int(interleave))
    owned: list[tuple[int, int]] = []
    for lo, hi in merged:
        first_block = lo // step
        block = first_block + ((int(rank) - (first_block % cp)) % cp)
        while block * step < hi:
            seg_lo = max(lo, block * step)
            seg_hi = min(hi, (block + 1) * step)
            if seg_hi > seg_lo:
                owned.append((seg_lo, seg_hi))
            block += cp
    return _merged_intervals(owned)


def _intersect_intervals(
    intervals: Sequence[tuple[int, int]], lo: int, hi: int
) -> tuple[tuple[int, int], ...]:
    if hi <= lo:
        return ()
    clipped = [
        (max(lo, int(start)), min(hi, int(end)))
        for start, end in intervals
        if min(hi, int(end)) > max(lo, int(start))
    ]
    return _merged_intervals(clipped)


def _intersect_interval_sets(
    left: Sequence[tuple[int, int]], right: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    a, b = _merged_intervals(left), _merged_intervals(right)
    i = j = 0
    out: list[tuple[int, int]] = []
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tuple(out)


def _subtract_interval_sets(
    left: Sequence[tuple[int, int]], right: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    a, b = _merged_intervals(left), _merged_intervals(right)
    if not a or not b:
        return a
    out: list[tuple[int, int]] = []
    j = 0
    for lo, hi in a:
        cur = lo
        while j < len(b) and b[j][1] <= cur:
            j += 1
        k = j
        while k < len(b) and b[k][0] < hi:
            if b[k][0] > cur:
                out.append((cur, b[k][0]))
            cur = max(cur, b[k][1])
            if cur >= hi:
                break
            k += 1
        if cur < hi:
            out.append((cur, hi))
    return tuple(out)


def _take_interval_rows(
    intervals: Sequence[tuple[int, int]], limit: int,
) -> tuple[tuple[int, int], ...]:
    remaining = max(0, int(limit))
    if remaining <= 0:
        return ()
    out: list[tuple[int, int]] = []
    for lo, hi in _merged_intervals(intervals):
        if remaining <= 0:
            break
        take = min(hi - lo, remaining)
        if take > 0:
            out.append((lo, lo + take))
            remaining -= take
    return tuple(out)


def _parse_materialized_entry(entry: _MaterializedEntry, upper: int) -> tuple[tuple[int, int], ...]:
    if entry is None or upper <= 0:
        return ()
    if isinstance(entry, Mapping):
        if "materialized_intervals" in entry:
            return _parse_materialized_entry(entry["materialized_intervals"], upper)
        if "intervals" in entry:
            return _parse_materialized_entry(entry["intervals"], upper)
        if "materialized_tokens" in entry:
            limit = entry["materialized_tokens"]
        else:
            limit = entry.get("valid_tokens")
        if limit is None:
            return ((0, upper),)
        return _parse_materialized_entry(limit, upper)
    if isinstance(entry, (int, float)) and not isinstance(entry, bool):
        bound = max(0, min(upper, int(entry)))
        return ((0, bound),) if bound > 0 else ()
    if isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
        spans = tuple(entry)
        if not spans:
            return ()
        if all(isinstance(item, Sequence) and not isinstance(item, (str, bytes))
               and len(item) == PAIR for item in spans):
            return _intersect_intervals(tuple((start, end) for start, end in spans), 0, upper)
    return ((0, upper),)


def _materialized_prefix_intervals(
    access: CacheAccess, cache_state: Mapping[PrefixPageKey | str, _MaterializedEntry] | None,
) -> tuple[tuple[int, int], ...]:
    declared = max(0, int(access.prefix_tokens))
    if declared <= 0:
        return ()
    if cache_state is None:
        return ((0, declared),)
    if access.prefix_key in cache_state:
        return _parse_materialized_entry(cache_state[access.prefix_key], declared)
    return _parse_materialized_entry(cache_state.get("*"), declared)


def _resolve_shared_intervals(
    access: CacheAccess, cache_state: Mapping[PrefixPageKey | str, _MaterializedEntry] | None,
) -> tuple[tuple[int, int], ...]:
    if not access.shared_intervals:
        return _materialized_prefix_intervals(access, cache_state)
    raw_shared = _merged_intervals(access.shared_intervals)
    if cache_state is None:
        return raw_shared
    upper = max(
        (hi for _lo, hi in raw_shared),
        default=max(0, int(access.prefix_tokens)),
    )
    if access.prefix_key in cache_state:
        materialized = _parse_materialized_entry(cache_state[access.prefix_key], upper)
    else:
        materialized = _parse_materialized_entry(cache_state.get("*"), upper)
    return _intersect_interval_sets(raw_shared, materialized)


def _resolve_access_partition(
    access: CacheAccess, rows: float, cache_state: Mapping[PrefixPageKey | str, _MaterializedEntry] | None,
) -> tuple[int, int, tuple[tuple[int, int], ...]]:
    """Partition one query's unique row span into shared intervals and private rows."""
    q_len = int(access.q_len)
    if q_len <= 0 or rows <= ZERO_FLOAT:
        return 0, 0, ()
    context = max(0, int(access.context_tokens))
    end = context + q_len
    if access.window_tokens is not None:
        win = max(0, int(access.window_tokens))
        windowed = win > 0
        start = max(0, context + 1 - win) if windowed else 0
    else:
        declared_prefix = min(max(0, int(access.prefix_tokens)), context)
        windowed = (
            not access.selected_tokens
            and not access.shared_intervals
            and rows < end
            and declared_prefix < int(rows)
        )
        start = max(0, end - int(rows)) if windowed else 0
    visible_span = max(0, end - start)
    if int(access.unique_rows) > 0:
        span = int(access.unique_rows)
    elif int(access.logical_rows) > 0:
        span = min(int(rows), visible_span)
    else:
        span = visible_span
    raw_shared = _resolve_shared_intervals(access, cache_state)
    if access.selected_tokens:
        visible_sel = _intersect_intervals(access.selected_tokens, start, end)
        shared_iv = _intersect_interval_sets(visible_sel, raw_shared)
        priv_iv = _subtract_interval_sets(visible_sel, shared_iv)
        return (
            _merged_interval_rows(shared_iv),
            _merged_interval_rows(priv_iv),
            shared_iv,
        )
    if access.shared_intervals:
        scoped = _intersect_intervals(raw_shared, start, end) if windowed else raw_shared
        intervals = _take_interval_rows(scoped, span)
        shared = _merged_interval_rows(intervals)
        return shared, max(0, span - shared), intervals
    if windowed:
        shared_iv = _intersect_intervals(raw_shared, start, end)
        intervals = _take_interval_rows(shared_iv, span)
        shared = _merged_interval_rows(intervals)
        return shared, max(0, span - shared), intervals
    limit = int(access.logical_rows) if int(access.logical_rows) > 0 else context
    shared_iv = _intersect_intervals(raw_shared, 0, max(0, limit))
    intervals = _take_interval_rows(shared_iv, span)
    shared = _merged_interval_rows(intervals)
    return shared, max(0, span - shared), intervals


def _physical_prefix_ranges(
    access: CacheAccess, intervals: Sequence[tuple[int, int]],
    cache_state: Mapping[PrefixPageKey | str, _MaterializedEntry] | None,
    *, versioned: bool,
) -> Iterator[tuple[PrefixPageKey, tuple[str, ...], Sequence[tuple[int, int]]]]:
    """Yield block-relative row intervals for the selected materialized version."""
    if not intervals:
        return
    lineage = access.lineage
    if lineage is None:
        block_hash = access.block_hash or access.prefix_key
        if not block_hash:
            return
        key = access.page_key(block_hash)
        if cache_state is not None and versioned:
            available = _parse_materialized_entry(cache_state.get(key), max(hi for _, hi in intervals))
            intervals = _intersect_interval_sets(intervals, available)
        if intervals:
            yield key, (), intervals
        return

    signatures = lineage.model_adapter_signature, lineage.position_encoding_signature
    size = lineage.page_size_tokens
    pages: dict[int, list[tuple[int, int]]] = {}
    for lo, hi in _intersect_intervals(intervals, 0, lineage.page_aligned_tokens):
        for page in range(lo // size, (hi - 1) // size + 1):
            offset = page * size
            pages.setdefault(page, []).append((max(0, lo - offset), min(size, hi - offset)))
    for page, page_spans in pages.items():
        spans: Sequence[tuple[int, int]] = page_spans
        key = access.page_key(lineage.block_hashes[page])
        if cache_state is not None:
            spans = _intersect_interval_sets(spans, _parse_materialized_entry(cache_state.get(key), size))
        if spans:
            yield key, signatures, spans


def _l2_capacity_bytes(geometry: _PrefixGeometry | None) -> float | None:
    match geometry:
        case Mapping():
            raw = geometry.get("effective_l2_bytes", geometry.get("l2_capacity_bytes"))
        case _EffectiveL2Capacity(effective_l2_bytes=raw):
            pass
        case _L2Capacity(l2_capacity_bytes=raw):
            pass
        case _:
            return None
    if (isinstance(raw, (int, float)) and not isinstance(raw, bool)
            and math.isfinite(float(raw)) and float(raw) >= ZERO_FLOAT):
        return float(raw)
    return None


def plan_prefix_reads(
    accesses: Sequence[CacheAccess], *, mode: str, kernel_reuse: str,
    geometry: _PrefixGeometry | None = None, cache_state: Mapping[PrefixPageKey | str, _MaterializedEntry] | None = None,
) -> PrefixReadPlan:
    """Project logical key reads onto unique physical ranges."""
    if mode not in MODES:
        raise ModelingError(f"prefix_read_mode_unsupported:{mode}")
    accesses = tuple(accesses)
    logical = math.fsum(
        float(_logical_rows(access)) * float(access.row_bytes)
        + float(access.scale_bytes) * float(max(0, int(access.q_len)))
        for access in accesses)
    query_reads = math.fsum(
        float(max(0, int(access.q_len))) * float(access.row_bytes)
        for access in accesses)
    scale_total = math.fsum(
        float(access.scale_bytes) * float(max(0, int(access.q_len)))
        for access in accesses)
    def _no_reuse(reason_key: str) -> PrefixReadPlan:
        return PrefixReadPlan(
            logical, logical, logical, query_reads, scale_total, 0, 0,
            REUSE_PER_SEQUENCE, False, NO_REUSE_REASONS[reason_key],
        )

    if not accesses or mode == MODE_PER_SEQUENCE:
        return _no_reuse("mode_not_shared")
    shared_candidates = [
        access for access in accesses
        if int(access.prefix_tokens) > 0 and int(access.q_len) > 0
    ]
    if len(accesses) <= 1:
        return _no_reuse("single_access")
    if mode == MODE_BATCH_SHARED and kernel_reuse not in SUPPORTED_BATCH_SHARED_REUSE:
        raise ModelingError("shared_prefix_kernel_reuse_unsupported")
    if mode == MODE_AUTO and kernel_reuse not in SUPPORTED_AUTO_REUSE:
        return _no_reuse("unsupported_kernel")
    if not shared_candidates:
        return _no_reuse("empty_prefix")
    unique_payload = ZERO_FLOAT
    unique_scale = ZERO_FLOAT
    core = ZERO_FLOAT
    groups: dict[_ReadKey, list[tuple[int, int]]] = {}
    scale_groups: dict[_ReadKey, tuple[list[tuple[int, int]], float, float]] = {}
    versioned_state = cache_state is not None and any(isinstance(key, tuple) for key in cache_state)
    for access in accesses:
        q = max(0, int(access.q_len))
        rows = _logical_rows(access)
        acc_scale = float(access.scale_bytes) * float(q)
        versioned = versioned_state or bool(access.lineage or access.block_hash or access.generation)
        shared, private, intervals = _resolve_access_partition(
            access, rows, None if versioned else cache_state,
        )
        core += rows * float(access.row_bytes) + acc_scale
        scale_per_row = (acc_scale / rows) if rows > ZERO_FLOAT else ZERO_FLOAT
        materialized = 0
        for page_key, signatures, page_intervals in _physical_prefix_ranges(
            access, intervals, cache_state, versioned=versioned,
        ):
            page_rows = _merged_interval_rows(page_intervals)
            materialized += page_rows
            key = (access.layer, access.component, page_key, float(access.row_bytes), signatures)
            groups.setdefault(key, []).extend(page_intervals)
            if scale_per_row > ZERO_FLOAT:
                entry_iv, entry_rows, entry_scale = scale_groups.get(key, ([], 0, 0))
                entry_iv.extend(page_intervals)
                scale_groups[key] = (entry_iv, entry_rows + page_rows, entry_scale + page_rows * scale_per_row)
        unshared = private + shared - materialized
        unique_payload += unshared * float(access.row_bytes)
        unique_scale += unshared * scale_per_row
    for key, shared_intervals in groups.items():
        shared_rows = _merged_interval_rows(shared_intervals)
        unique_payload += float(shared_rows) * float(key[3])
    for _key, (s_intervals, s_rows, s_scale) in scale_groups.items():
        if s_rows > ZERO_FLOAT:
            merged_s = _merged_interval_rows(s_intervals)
            unique_scale += s_scale * (float(merged_s) / s_rows)
    working_set = unique_payload + unique_scale
    l2_cap = _l2_capacity_bytes(geometry)
    if kernel_reuse == REUSE_PAGED_L2 and l2_cap is not None:
        if working_set > ZERO_FLOAT:
            retained = min(working_set, l2_cap)
            spill_ratio = max(ZERO_FLOAT, ONE_FLOAT - retained / working_set)
            unique = working_set + max(ZERO_FLOAT, logical - working_set) * spill_ratio
        elif l2_cap == ZERO_FLOAT:
            unique = logical
        else:
            unique = working_set
    else:
        unique = working_set
    unique = min(logical, unique)
    applied = bool((logical - unique) > SAVINGS_EPS)
    return PrefixReadPlan(
        logical, unique, core, query_reads, scale_total, 0, 0,
        kernel_reuse if applied else REUSE_PER_SEQUENCE, applied,
        "" if applied else NO_REUSE_REASONS["no_savings"])


def _resolve_prefix_read_budget(
    plan: PrefixReadPlan,
    *,
    base_hbm: float,
    base_mte2: float,
    hbm_component: float | None = None,
    mte2_component: float | None = None,
) -> tuple[float, float]:
    """Validate and adjust ``(hbm_bytes, mte2_bytes)`` for one applied prefix-read plan."""
    if not plan.read_reuse_applied:
        return base_hbm, base_mte2
    hp = float(plan.logical_query_bytes if hbm_component is None else hbm_component)
    mp = float(plan.logical_query_bytes if mte2_component is None else mte2_component)
    if ((hbm_component is not None and not ZERO_FLOAT <= hp <= base_hbm + SAVINGS_EPS)
            or (mte2_component is not None and not ZERO_FLOAT <= mp <= base_mte2 + SAVINGS_EPS)):
        raise ModelingError("prefix_read_component_exceeds_declared_work")
    hbm = base_hbm - hp + float(plan.unique_hbm_bytes)
    mte2 = base_mte2 - mp + float(plan.l2_to_core_bytes)
    if hbm < -SAVINGS_EPS or mte2 < -SAVINGS_EPS:
        raise ModelingError(f"prefix_read_component_underflow:{hp:.3f}>{base_hbm:.3f}:{mp:.3f}>{base_mte2:.3f}")
    return max(ZERO_FLOAT, hbm), max(ZERO_FLOAT, mte2)


def _apply_prefix_read_plan_logical(
    node: LogicalOpNode, plan: PrefixReadPlan, *,
    hbm_component: float | None = None, mte2_component: float | None = None,
    hbm_budget: float | None = None, mte2_budget: float | None = None,
) -> tuple[LogicalOpNode, float, float]:
    """Apply a physical prefix-read union directly onto a pure SSA ``LogicalOpNode``."""
    attention = node.execution.attention
    traffic = attention.attention_traffic_plan.value_or(AttentionTrafficPlan())
    rw = node.execution.lowering.resource_work
    base_hbm = (
        float(hbm_budget) if hbm_budget is not None
        else float(rw.value.total_hbm_bytes) if rw.present
        else float(node.execution.memory.cert_hbm_bytes.value_or(plan.logical_query_bytes))
    )
    base_mte2 = (
        float(mte2_budget) if mte2_budget is not None
        else float(rw.value.mte2_aiv_bytes + rw.value.mte2_aic_bytes) if rw.present
        else float(traffic.cache_read_bytes.value_or(plan.logical_query_bytes))
    )
    hbm, mte2 = _resolve_prefix_read_budget(
        plan, base_hbm=base_hbm, base_mte2=base_mte2,
        hbm_component=hbm_component, mte2_component=mte2_component,
    )
    lowering = node.execution.lowering
    if plan.read_reuse_applied and rw.present:
        t = rw.value
        lowering = replace(lowering, resource_work=Slot.of(replace(
            t,
            hbm_read_bytes=max(ZERO_FLOAT, hbm - t.hbm_write_bytes),
            mte2_aiv_bytes=max(ZERO_FLOAT, mte2 - t.mte2_aic_bytes),
        )))
    execution = replace(
        node.execution, lowering=lowering,
        attention=replace(
            attention,
            cert_kv_hbm_read_bytes=Slot.of(plan.unique_hbm_bytes) if plan.read_reuse_applied else attention.cert_kv_hbm_read_bytes,
            attention_traffic_plan=Slot.of(replace(traffic, cache_read_bytes=Slot.of(plan.l2_to_core_bytes))),
        ),
        memory=replace(
            node.execution.memory,
            cert_hbm_bytes=Slot.of(min(node.execution.memory.cert_hbm_bytes.value, hbm))
            if node.execution.memory.cert_hbm_bytes.present else node.execution.memory.cert_hbm_bytes,
        ),
    )
    status = "applied" if plan.read_reuse_applied else "not_applied"
    return replace(node, execution=execution, provenance=node.provenance.with_entry("prefix_read_plan", status)), hbm, mte2


def apply_prefix_read_plan(
    op: LogicalOpNode, plan: PrefixReadPlan, *,
    hbm_component: float | None = None, mte2_component: float | None = None,
) -> LogicalOpNode:
    """Replace one precharged key-read component with its physical union on pure SSA ``LogicalOpNode``."""
    return _apply_prefix_read_plan_logical(op, plan, hbm_component=hbm_component, mte2_component=mte2_component)[0]
