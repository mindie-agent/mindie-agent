# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Memory policy and physical backing records.

[Role] Define the memory policy and the immutable facts used by the ledger.
[Invariants] Physical identity includes rank, stage, storage, tier, key and generation.
  Token ownership and backing ranges are expressed as half-open spans.
[Timeouts & Locks] Validation is local and bounded by supplied ranges and rank counts.
[Side-Effect Policy] No I/O or mutation of caller-owned records.
"""
from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field
from typing import TypeAlias, TypedDict, TypeGuard, TypeVar

from mindie_agent.sim.ir.bindings import HBM as HBM
from mindie_agent.sim.ir.bindings import HOST_DRAM as HOST_DRAM
from mindie_agent.sim.ir.bindings import SSD_NVME as SSD_NVME
from mindie_agent.sim.ir.bindings import StoragePoolId as StoragePoolId
from mindie_agent.sim.ir.window_lag import BounceBufferLease as BounceBufferLease

from ..runtime.contracts import Event, LocalBoundaryToken


@dataclass(frozen=True, slots=True)
class _LedgerBoundary(LocalBoundaryToken):
    """A real completed boundary token for legacy name-based grant/reader calls."""


_HoldBindingValue: TypeAlias = str | int | Event | LocalBoundaryToken | tuple[float | tuple[float, ...], ...] | None


@dataclass(frozen=True, slots=True)
class _HoldBinding:
    name: str
    value: _HoldBindingValue


@dataclass(frozen=True, slots=True)
class _HoldSnapshotFields:
    stages: tuple[float, ...]
    host_dram: float
    version: int
    staging: tuple[float, ...] = field(default_factory=tuple)
    binding_fields: tuple[_HoldBinding, ...] = ()
    #: The same backing split by physical rank.  Empty keeps the legacy
    #: stage-level call shape; a placement-aware caller fills one row per rank.
    rank_stages: tuple[tuple[float, ...], ...] = ()
    rank_staging: tuple[tuple[float, ...], ...] = ()


class _HoldSnapshot(_HoldSnapshotFields):
    """One consumer's registered backing range, version and binding facts."""

    __slots__ = ()

    def __init__(
        self,
        stages: tuple[float, ...],
        host_dram: float,
        version: int,
        staging: Sequence[float] = (),
        binding: tuple[tuple[str, _HoldBindingValue], ...] | None = None,
        rank_stages: tuple[tuple[float, ...], ...] = (),
        rank_staging: tuple[tuple[float, ...], ...] = (),
        *,
        binding_fields: tuple[_HoldBinding, ...] = (),
    ) -> None:
        if binding is not None:
            binding_fields = tuple(_HoldBinding(name, value) for name, value in binding)
        _HoldSnapshotFields.__init__(
            self, stages, host_dram, version, tuple(staging), binding_fields, rank_stages, rank_staging,
        )

    @property
    def binding(self) -> tuple[tuple[str, _HoldBindingValue], ...]:
        return tuple((row.name, row.value) for row in self.binding_fields)


@dataclass(frozen=True, slots=True)
class _PhysicalRef:
    """One holder's reference to an explicit physical allocation.

    Backing identity is ``(replica, rank, stage, storage, tier, key,
    generation)``.  Two holders with the same identity share one physical
    allocation and their half-open ranges are unioned.  A different live
    generation, or a different key on the same rank/stage, is a second
    allocation and is charged separately.
    """

    rank: int
    stage: int
    storage: str
    tier: str
    physical_key: str
    generation: Hashable
    ranges: tuple[tuple[float, float], ...]
    host_ranges: tuple[tuple[float, float], ...] = ()


def _finite_number(value: float | Iterable[float], name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}_invalid")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name}_invalid")
    return number


_GenerationInput: TypeAlias = Hashable | Sequence[Hashable] | Mapping[Hashable, Hashable] | Set[Hashable]


def _hashable_generation(value: _GenerationInput) -> Hashable:
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


_RangeBound = TypeVar("_RangeBound")


def _range_pair(item: float | Iterable[_RangeBound], error: str) -> tuple[_RangeBound, _RangeBound]:
    if isinstance(item, (int, float)):
        raise ValueError(error)
    try:
        lo, hi = item
    except (TypeError, ValueError) as exc:
        raise ValueError(error) from exc
    return lo, hi


def _half_open_ranges(value: float | Iterable[float | Iterable[float]] | None, size: float = 0.0) -> tuple[tuple[float, float], ...]:
    """Normalise explicit half-open byte ranges.

    Accepts ``None`` (meaning ``[0, size)``), a single number, a flat even
    sequence such as ``(0, 4096)``, a flat odd sequence of legacy extents, or a
    sequence of ``(start, end)`` pairs.  Zero-width intervals are dropped.
    """
    size = max(0.0, _finite_number(size, "range_size"))
    if value is None:
        return ((0.0, size),) if size > 0.0 else ()
    if type(value) is bool:
        raise ValueError("range_sequence_invalid")
    if isinstance(value, (int, float)):
        value = (value,)
    try:
        items = tuple(value)
    except TypeError as exc:
        raise ValueError("range_sequence_invalid") from exc
    if not items:
        return ((0.0, size),) if size > 0.0 else ()
    if all(isinstance(item, (int, float)) and not isinstance(item, bool)
           for item in items):
        numbers = [_finite_number(item, "range_bound") for item in items]
        if any(number < 0.0 for number in numbers):
            raise ValueError("range_bound_negative")
        if len(numbers) == 1:
            return ((0.0, numbers[0]),) if numbers[0] > 0.0 else ()
        if len(numbers) % 2:
            return tuple((0.0, number) for number in numbers if number > 0.0)
        pairs = [(numbers[index], numbers[index + 1])
                 for index in range(0, len(numbers), 2)]
    else:
        pairs = []
        for item in items:
            lo, hi = _range_pair(item, "range_pair_invalid")
            pairs.append((_finite_number(lo, "range_bound"),
                          _finite_number(hi, "range_bound")))
    result = []
    for lo, hi in pairs:
        if lo < 0.0:
            raise ValueError("range_start_negative")
        if hi < lo:
            raise ValueError("range_end_before_start")
        if hi > lo:
            result.append((lo, hi))
    return tuple(result)


def _merge_ranges(ranges: Iterable[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    ordered = sorted((float(lo), float(hi)) for lo, hi in ranges if hi > lo)
    merged: list[tuple[float, float]] = []
    for lo, hi in ordered:
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return tuple(merged)


def _union_bytes(ranges: Iterable[tuple[float, float]]) -> float:
    return float(sum(hi - lo for lo, hi in _merge_ranges(ranges)))


_OwnerSpanInput: TypeAlias = Iterable[int | Iterable[int | float | str]]


def _is_owner_mapping(raw: _OwnerSpanInput | Mapping[str, _OwnerSpanInput | None]) -> TypeGuard[Mapping[str, _OwnerSpanInput | None]]:
    return isinstance(raw, Mapping)


def _normalise_owner_spans(
    raw: _OwnerSpanInput | Mapping[str, _OwnerSpanInput | None] | None, width: int,
) -> tuple[tuple[int, int], ...] | None:
    """Normalise the T05 token-owner partition for ``width`` physical ranks.

    ``raw`` may be per-rank row counts (implicitly cumulative token spans) or
    explicit half-open ``(start, end)`` token intervals.  ``None`` keeps the
    legacy stage-level behaviour; an explicit partition is never replaced by
    a stage average.
    """
    if raw is None:
        return None
    if _is_owner_mapping(raw):
        raw = raw.get("token_spans") or raw.get("spans") or raw.get("rows")
    if raw is None:
        return None
    items = tuple(raw)
    if len(items) != int(width):
        raise ValueError("memory_token_owner_partition_width_mismatch")
    counts = tuple(item for item in items if isinstance(item, int) and type(item) is not bool)
    spans: list[tuple[int, int]] = []
    if len(counts) == len(items):
        start = 0
        for count in counts:
            if count < 0:
                raise ValueError("memory_token_owner_partition_negative")
            spans.append((start, start + int(count)))
            start += int(count)
        return tuple(spans)
    for item in items:
        lo, hi = _range_pair(item, "memory_token_owner_partition_invalid")
        lo, hi = int(lo), int(hi)
        if lo < 0 or hi < lo:
            raise ValueError("memory_token_owner_partition_invalid")
        spans.append((lo, hi))
    return tuple(spans)


class CachePageMemberInput(TypedDict):
    layer: int
    component: str


class CachePageGroupInput(TypedDict, total=False):
    """Legacy keyword shape consumed by the cache page allocator."""

    layers: Sequence[int]
    components: Sequence[str]
    members: Sequence[CachePageMemberInput]
    tokens_per_page: int
    bytes_per_layer_page: int
    bytes_per_group_page: int
    resident_tokens: int | None
    max_in_flight_tokens: int
    recycling_pages: int
    fixed_pages: int
    allocation: str
    metadata_bytes_per_page: int
    metadata_scan: str
    auxiliary: bool


RankTokenOwners: TypeAlias = tuple[int, ...] | tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class MemoryPolicy:
    workspace_bytes: float = 0
    graph_pool_bytes: float = 0
    communication_buffer_bytes: float = 0
    runtime_bytes: float = 0
    derive_workspace: bool = True
    cache_page_groups: tuple[CachePageGroupInput, ...] = ()
    async_delayed_release_steps: int | None = None
    async_in_flight_lookahead_steps: int | None = None
    async_workspace_buffer_multiplier: float | None = None
    expert_ddr_ratio: float | None = None
    kvc_ddr_ratio: float | None = None
    kvc_ssd_ratio: float | None = None
    #: Number of implementation workspaces that are simultaneously live
    #: (for example independent streams).  The base workspace is multiplied by
    #: this count; async/expert staging reserves remain their own components.
    concurrent_workspace_copies: int = 1
    #: Explicit transient representation bytes (for example a selected
    #: dequantisation tile).  Zero means "not selected"; it is never inferred
    #: from a dtype or a row size.
    temporary_dequant_bytes: float = 0.0
    #: T05 placement fact: token rows owned by each physical rank, either as
    #: per-rank counts or explicit half-open token spans.  ``None`` keeps the
    #: legacy stage-level split; an explicit uneven partition is never
    #: replaced by a stage average or a group minimum.
    rank_token_owners: RankTokenOwners | None = None
    storage_pools: tuple[StoragePoolId, ...] = (HBM, HOST_DRAM, SSD_NVME)
    bounce_buffer_leases: tuple[BounceBufferLease, ...] = ()

    def __post_init__(self) -> None:
        if len(set(self.storage_pools)) != len(self.storage_pools):
            raise ValueError("memory_policy_duplicate_storage_pool")
        for lease in self.bounce_buffer_leases:
            pool = lease.storage_pool_id.value_or(StoragePoolId(lease.pool.value))
            if pool not in self.storage_pools:
                raise ValueError(f"memory_policy_bounce_pool_not_declared:{pool.value}")

    @property
    def reserved(self) -> float:
        return sum((self.workspace_bytes, self.graph_pool_bytes,
                    self.communication_buffer_bytes, self.runtime_bytes))
