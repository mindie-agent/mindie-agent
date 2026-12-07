# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fragment allocation planning.

[Role] Resolve allocation scopes, bindings, holds and releases before admission.
[Invariants] Concurrent stage and program allocations must fit each physical unit.
[Timeouts & Locks] Finite scan of fragment allocation declarations. No waits or locks.
[Side-Effect Policy] Builds an allocation plan in memory before submission.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from mindie_agent.sim.ir.total_values import JsonNull, JsonValue
from mindie_agent.sim.schema.operators import AllocationEffect, ProgramFragment

from ..engine import Allocation, Engine, Event
from ..runtime.engine_types import (
    _MemoryBindingField,
    _MemoryField,
    _MemoryTracker,
    _project_memory_value,
    _snapshot_memory_value,
)
from .state import FragmentContractError

_CAPACITY_ROUNDING_ULPS = 4
_MemoryRanges = float | Sequence[float | Sequence[float]]
_BackingKey = tuple[int, int, str, str, str]
_TierBackingKey = tuple[int, int, str, str, str, str]


class _AllocationContext(Protocol):
    @property
    def engine(self) -> Engine: ...
    @property
    def memory(self) -> _MemoryTracker | None: ...
    @property
    def memory_replica(self) -> int: ...
    @property
    def memory_stage(self) -> int: ...
    @property
    def memory_pools(self) -> frozenset[str]: ...
    @property
    def prefix(self) -> str: ...
    def _active(self, condition: str, conditions: Mapping[str, bool], owner: str) -> bool: ...
    def _pool(self, declared: str) -> str: ...
    def _allocation_binding(self, name: str) -> dict[str, _MemoryField]: ...


def _wire_ranges(ranges: _MemoryRanges | None) -> JsonValue:
    if ranges is None or isinstance(ranges, (int, float)):
        from mindie_agent.sim.ir.total_values import JsonNull
        return JsonNull.NULL if ranges is None else ranges
    return [value if isinstance(value, (int, float)) else list(value) for value in ranges]


@runtime_checkable
class _GrantDecision(_MemoryTracker, Protocol):
    def grant_decision(
        self, replica: int, grants: Sequence[Mapping[str, _MemoryField]], *, stage: int,
    ) -> Mapping[str, _MemoryField]: ...


@runtime_checkable
class _RankCapacity(_MemoryTracker, Protocol):
    @property
    def rank_capacity(self) -> Sequence[Sequence[Sequence[float]]]: ...


@runtime_checkable
class _HostCapacity(_MemoryTracker, Protocol):
    @property
    def host_dram_capacity(self) -> Sequence[float]: ...



@dataclass(frozen=True, slots=True)
class _PlannedAllocation:
    """One acquire/release lifetime; release boundaries stay per allocation."""

    name: str
    allocation: Allocation
    lifetime: str
    external_hold: Event | None = None
    local_release: bool = False
    #: Original producer-owned buffer identity/binding (owner, storage,
    #: ranges, generation, event, rank, stage, host_bytes, unit). It stays on
    #: this allocation until its real free; it is never applied globally to a
    #: different K/V entry.
    memory: tuple[_MemoryBindingField, ...] = ()

    def memory_binding(self) -> dict[str, _MemoryField]:
        return {field.name: _project_memory_value(field.value) for field in self.memory}


@dataclass(frozen=True, slots=True)
class _AllocationPlan:
    stage: tuple[_PlannedAllocation, ...] = ()
    program: tuple[_PlannedAllocation, ...] = ()


def _binding_int(value: _MemoryField) -> int:
    if not isinstance(value, (int, float, str)):
        raise FragmentContractError("fragment_allocation_memory_binding_invalid")
    return int(value)


def _normalize_half_open_ranges(
    raw_ranges: _MemoryField | None, size: float,
) -> tuple[tuple[float, float], ...]:
    """Normalize explicit half-open byte intervals using the Memory ledger convention."""
    match raw_ranges:
        case None | JsonNull.NULL:
            return ((0.0, size),) if size > 0.0 else ()
        case int() | float() if not isinstance(raw_ranges, bool):
            return ((0.0, float(raw_ranges)),) if raw_ranges > 0.0 else ()
        case list() | tuple():
            items = tuple(raw_ranges)
        case _:
            raise FragmentContractError("fragment_allocation_memory_binding_invalid")
    if not items:
        return ((0.0, size),) if size > 0.0 else ()
    nums = [float(item) for item in items if isinstance(item, (int, float)) and not isinstance(item, bool)]
    if len(nums) == len(items):
        if len(nums) == 1:
            return ((0.0, nums[0]),) if nums[0] > 0.0 else ()
        if len(nums) % 2:
            return tuple((0.0, n) for n in nums if n > 0.0)
        return tuple(
            (nums[i], nums[i + 1])
            for i in range(0, len(nums), 2)
            if nums[i + 1] > nums[i]
        )
    pairs: list[tuple[float, float]] = []
    for row in items:
        match row:
            case [(int() | float() | str()) as lo, (int() | float() | str()) as hi]:
                if float(hi) > float(lo):
                    pairs.append((float(lo), float(hi)))
            case _:
                raise FragmentContractError("fragment_allocation_memory_binding_invalid")
    return tuple(pairs)


def _union_interval_bytes(intervals: list[tuple[float, float]]) -> float:
    ordered = sorted((lo, hi) for lo, hi in intervals if hi > lo)
    merged: list[tuple[float, float]] = []
    for lo, hi in ordered:
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return float(sum(hi - lo for lo, hi in merged))


def _memory_grant_spec(self: _AllocationContext, planned: _PlannedAllocation) -> dict[str, _MemoryField]:
    allocation = planned.allocation
    spec: dict[str, _MemoryField] = {
        "name": allocation.name,
        "bytes": float(allocation.size),
    }
    if planned.memory:
        spec.update(planned.memory_binding())
    spec["stage"] = _binding_int(spec.get("stage", self.memory_stage))
    spec.setdefault("replica", self.memory_replica)
    return spec


def _check_memory_backed_capacity(
    self: _AllocationContext, memory_planned: list[_PlannedAllocation],
) -> None:
    """Validate concurrent memory-backed allocations by physical-range union."""
    grants = [_memory_grant_spec(self, item) for item in memory_planned]
    memory = self.memory
    if isinstance(memory, _GrantDecision):
        decision = memory.grant_decision(
            self.memory_replica, grants, stage=self.memory_stage)
        if decision.get("ok"):
            return
        if decision.get("reason") == "invalid_or_duplicate":
            raise FragmentContractError(
                "fragment_allocation_memory_binding_invalid")
        if decision.get("permanent"):
            pool_name = memory_planned[0].allocation.pool
            shortfall = decision.get("shortfall_bytes_per_stage_rank") or ()
            raise FragmentContractError(
                f"fragment_allocation_concurrent_exceeds_capacity:"
                f"{pool_name}:memory:{shortfall}")
    _check_range_capacity(self, memory_planned, grants)


def _check_range_capacity(
    self: _AllocationContext, memory_planned: Sequence[_PlannedAllocation],
    grants: Sequence[Mapping[str, _MemoryField]],
) -> None:
    memory = self.memory
    # Standalone physical-range union catches permanent overflows even when
    # existing live holders alias one of the candidate's backings (or when a
    # custom routing ledger does not expose grant_decision).
    hbm_ranges: dict[_TierBackingKey, list[tuple[float, float]]] = {}
    host_ranges: dict[_BackingKey, list[tuple[float, float]]] = {}
    pool_by_stage_rank: dict[tuple[int, int], str] = {}
    for planned, spec in zip(memory_planned, grants, strict=True):
        stage_idx = _binding_int(spec["stage"])
        rank_raw = spec.get("rank")
        rank_idx = 0 if rank_raw is None else _binding_int(rank_raw)
        storage = str(spec.get("storage") or "")
        tier = str(spec.get("tier") or "hbm").lower()
        backing_key = str(
            spec.get("alias_of")
            or spec.get("physical_backing_id")
            or spec.get("physical_key")
            or spec["name"]
        )
        generation = repr(spec.get("generation"))
        raw_size = spec["bytes"]
        if not isinstance(raw_size, (int, float, str)):
            raise FragmentContractError("fragment_allocation_memory_binding_invalid")
        size = float(raw_size)
        ranges = _normalize_half_open_ranges(spec.get("ranges"), size)
        raw_host = spec.get("host_bytes", 0.0)
        host_bytes = float(raw_host) if isinstance(raw_host, (int, float, str)) else 0.0
        host_key = (stage_idx, rank_idx, storage, backing_key, generation)
        if tier == "host":
            host_iv = ranges or (((0.0, host_bytes),) if host_bytes > 0.0 else ())
            if host_iv:
                host_ranges.setdefault(host_key, []).extend(host_iv)
            continue
        if tier not in {"hbm", ""}:
            continue
        hbm_key = (stage_idx, rank_idx, storage, tier, backing_key, generation)
        pool_by_stage_rank[(stage_idx, rank_idx)] = planned.allocation.pool
        if ranges:
            hbm_ranges.setdefault(hbm_key, []).extend(ranges)
        if host_bytes > 0.0:
            host_ranges.setdefault(host_key, []).append((0.0, host_bytes))

    hbm_by_stage_rank: dict[tuple[int, int], float] = {}
    for (stage_idx, rank_idx, _storage, _tier, _backing, _generation), intervals in hbm_ranges.items():
        sr = (stage_idx, rank_idx)
        hbm_by_stage_rank[sr] = hbm_by_stage_rank.get(sr, 0.0) + _union_interval_bytes(intervals)

    rank_caps = memory.rank_capacity if isinstance(memory, _RankCapacity) else None
    for (stage_idx, rank_idx), amount in hbm_by_stage_rank.items():
        pool_name = pool_by_stage_rank[(stage_idx, rank_idx)]
        if (rank_caps is not None
                and 0 <= self.memory_replica < len(rank_caps)
                and 0 <= stage_idx < len(rank_caps[self.memory_replica])
                and 0 <= rank_idx < len(rank_caps[self.memory_replica][stage_idx])):
            cap = float(rank_caps[self.memory_replica][stage_idx][rank_idx])
        else:
            cap = float(self.engine.pools[pool_name])
        if math.isfinite(cap) and amount > cap + _CAPACITY_ROUNDING_ULPS * math.ulp(cap):
            raise FragmentContractError(
                f"fragment_allocation_concurrent_exceeds_capacity:"
                f"{pool_name}:rank{rank_idx}:{amount}:{cap}")

    host_caps = memory.host_dram_capacity if isinstance(memory, _HostCapacity) else None
    if host_ranges and host_caps is not None and 0 <= self.memory_replica < len(host_caps):
        host_cap = float(host_caps[self.memory_replica])
        host_total = sum(_union_interval_bytes(ivs) for ivs in host_ranges.values())
        if math.isfinite(host_cap) and host_total > host_cap + _CAPACITY_ROUNDING_ULPS * math.ulp(host_cap):
            raise FragmentContractError(
                f"fragment_allocation_concurrent_exceeds_capacity:"
                f"host:replica{self.memory_replica}:{host_total}:{host_cap}")


def _plan_allocations(
    self: _AllocationContext, fragment: ProgramFragment, conditions: Mapping[str, bool],
    holds: Mapping[str, Event], sequence: int,
) -> _AllocationPlan:
    acquires: dict[str, tuple[AllocationEffect, Allocation]] = {}
    releases: dict[str, tuple[AllocationEffect, Allocation]] = {}

    for effect in fragment.allocations:
        if not self._active(effect.condition, conditions, effect.name):
            continue
        pool = self._pool(effect.pool)
        if effect.size > self.engine.pools[pool]:
            raise FragmentContractError(
                f"fragment_allocation_exceeds_capacity:"
                f"{effect.name}:{effect.size}:{pool}")
        if any(unit >= self.engine.pool_units[pool] for unit in effect.units):
            raise FragmentContractError(
                f"fragment_allocation_unit_out_of_range:"
                f"{effect.name}:{pool}")
        allocation = Allocation(
            f"{self.prefix}{fragment.name}#{sequence}:{effect.name}", pool,
            effect.size, effect.units)
        target = acquires if effect.action == "acquire" else releases
        if effect.name in target:
            raise FragmentContractError(
                f"fragment_allocation_duplicate:{effect.name}")
        target[effect.name] = effect, allocation
    unknown_holds = set(holds) - set(acquires)
    if unknown_holds:
        raise FragmentContractError(
            f"fragment_hold_unknown:{sorted(unknown_holds)[0]}")
    stage: list[_PlannedAllocation] = []
    program: list[_PlannedAllocation] = []
    for name, (effect, allocation) in acquires.items():
        release = releases.get(name)
        if release is not None:
            other = release[0]
            if (other.size != effect.size or other.units != effect.units
                    or other.pool != effect.pool
                    or other.lifetime != effect.lifetime):
                raise FragmentContractError(
                    f"fragment_allocation_release_mismatch:{name}")
            if name in holds:
                raise FragmentContractError(
                    f"fragment_allocation_hold_conflict:{name}")
        elif name not in holds:
            raise FragmentContractError(
                f"fragment_allocation_release_missing:{name}")
        planned = _PlannedAllocation(
            name=name, allocation=allocation, lifetime=effect.lifetime,
            external_hold=holds.get(name),
            local_release=release is not None,
            memory=tuple(
                _MemoryBindingField(field, _snapshot_memory_value(value))
                for field, value in self._allocation_binding(name).items()
            ))
        if effect.lifetime in {"stage", "slot"}:
            stage.append(planned)
        elif effect.lifetime == "program":
            program.append(planned)
    missing_grant = set(releases) - set(acquires)
    if missing_grant:
        raise FragmentContractError(
            f"fragment_allocation_grant_missing:{sorted(missing_grant)[0]}")
    # Program allocations stay live across repeats while the current repeat
    # also holds its stage/slot allocations. If that concurrent set cannot
    # fit, the fragment can never be admitted; reject instead of stalling.
    concurrent: dict[tuple[str, int], float] = {}
    memory_planned: list[_PlannedAllocation] = []
    for planned in tuple(program) + tuple(stage):
        allocation = planned.allocation
        if self.memory is not None and allocation.pool in self.memory_pools:
            memory_planned.append(planned)
            continue
        for unit in allocation.units:
            key = allocation.pool, unit
            concurrent[key] = concurrent.get(key, 0.0) + allocation.size
    for (pool, unit), amount in concurrent.items():
        if amount > self.engine.pools[pool] + _CAPACITY_ROUNDING_ULPS * math.ulp(
                float(self.engine.pools[pool])):
            raise FragmentContractError(
                f"fragment_allocation_concurrent_exceeds_capacity:"
                f"{pool}:unit{unit}:{amount}:{self.engine.pools[pool]}")
    if memory_planned:
        _check_memory_backed_capacity(self, memory_planned)
    return _AllocationPlan(tuple(stage), tuple(program))
