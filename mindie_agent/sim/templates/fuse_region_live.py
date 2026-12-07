# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Replay template memory accesses against a live admission view.

[Role] Bind template transfers, track reuse lifetimes and record deliveries.
[Invariants] An L2 fill becomes readable at its transfer completion.
[Timeouts & Locks] Engine events sequence dependencies without waits or locks.
[Side-Effect Policy] Execution updates only the supplied engine and admission view.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Literal, Protocol

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.program.stages import KernelProgram, Stage, scope_allocations
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.engine_types import Event
from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView, _dram_segments
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun,
    AddressRunPlan,
    BoundAccess,
    BurstTurnRule,
    ByteLedger,
    HbmBusSpec,
    MemoryAccessPattern,
    ReuseKey,
    SectorCoverage,
)
from mindie_agent.sim.prediction.runtime.stage import ProgramRuntime
from mindie_agent.sim.schema.common import ModelingError

from .contracts import (
    FusedRegionSummary,
    FuseRegionSpec,
    TensorRangeObligation,
    _entry_with_runs,
    _logical_obligation,
    _obligation_runs,
    _partition_runs,
    _split_entry_residency,
    _union_obligations,
)


class _ReuseLifetimes:
    """Pin each allocation to its producer key through its final access."""

    def __init__(self, state: AdmissionMemoryView, patterns: Iterable[MemoryAccessPattern]) -> None:
        self.state = state
        self.pending = Counter(p.reuse_key.value for p in patterns if p.reuse_key.present)
        self.keys: dict[ReuseKey, tuple[ReuseKey, bool]] = {}

    def resolve(self, pattern: MemoryAccessPattern) -> MemoryAccessPattern:
        if not pattern.reuse_key.present:
            return pattern
        key = pattern.reuse_key.value
        if key not in self.keys:
            resolved = self.state.resolve_reuse_key(key)
            self.keys[key] = resolved, self.state.retain_template_key(resolved)
        return replace(pattern, reuse_key=Slot.of(self.keys[key][0]))

    def complete(self, key: ReuseKey) -> None:
        self.pending[key] -= 1
        if not self.pending[key]:
            resolved, owned = self.keys.pop(key)
            if owned:
                self.state.release_template_key(resolved)

    def close(self) -> None:
        for resolved, owned in self.keys.values():
            if owned:
                self.state.release_template_key(resolved)
        self.keys.clear()


@dataclass(frozen=True, kw_only=True)
class _BoundTemplateProgram(KernelProgram):
    """Declare directional admission rows before submitting the bound DAG."""

    hbm_bus: HbmBusSpec
    live_state: Slot[AdmissionMemoryView] = EMPTY_SLOT
    l2_reservation: Slot[tuple[int, int, int]] = EMPTY_SLOT
    summary: FusedRegionSummary

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        bus = self.hbm_bus
        present = (bus.row_r in engine.resources, bus.row_w in engine.resources)
        if not any(present):
            engine.add_hbm_bus(bus)
        elif all(present):
            engine.bind_hbm_bus(bus)
        else:
            raise ModelingError("template_directional_hbm_rows_incomplete")
        if not self.live_state.present:
            return super().start(engine, name, ready, owner=owner)
        state = self.live_state.value
        delivered: Counter[str] = Counter()
        lifetimes = _ReuseLifetimes(state, (
            stage.program.value.pattern for stage in self.stages if stage.program.present and isinstance(stage.program.value, _LiveAccess)
        ))
        obligations: _LiveObligations = {"read": [], "write": []}
        spec = self.summary.spec.value if self.summary.spec.present else None
        explicit = spec if isinstance(spec, FuseRegionSpec) else None
        tracking = _LiveTracking(delivered, lifetimes, obligations, explicit is not None)
        stages = []
        for stage in self.stages:
            if stage.program.present and isinstance(stage.program.value, _LiveAccess):
                stage = replace(stage, program=Slot.of(replace(stage.program.value, tracking=Slot.of(tracking))))
            elif (engine._accel.present and (stage.acquire or stage.free)
                    and not (stage.program.present or stage.work or stage.latency or stage.fragment.present or stage.deliveries)):
                scoped = replace(stage, acquire=scope_allocations(name, stage.acquire),
                                 free=scope_allocations(name, stage.free))
                stage = Stage(stage.name, after=stage.after, program=Slot.of(_LiveAllocation(f"{name}:{stage.name}", scoped)))
            stages.append(stage)
        key = name + ":l2_reservation"
        reservation = self.l2_reservation
        if reservation.present:
            die, reserved, capacity = reservation.value

            def grant(_event: Event) -> None:
                if state.reserved_bytes(die) + reserved > capacity:
                    raise ModelingError("fuse_region_live_l2_reservation_overflow")
                state.grant_reservation(die, key, reserved)

            ready = engine.submit(key, after=(ready,), owner=owner, on_complete=grant, native_hook=True)
        invocation = KernelProgram(tuple(stages))
        done = invocation.start(engine, name, ready, owner=owner)
        # Scoped observers are unique to this invocation and cannot reuse a compiled plan.
        engine._compiled_programs.pop(id(invocation), None)

        def finalize(_event: Event) -> None:
            lifetimes.close()
            if reservation.present:
                state.release_reservation(reservation.value[0], key)
            reads: Iterable[TensorRangeObligation] = obligations["read"]
            writes: Iterable[TensorRangeObligation] = obligations["write"]
            if explicit is not None:
                reads = _observed_obligations(explicit.live_in_obligations, reads)
                writes = _observed_obligations(explicit.live_out_obligations, writes)
            self.summary._record_delivery(delivered, _union_obligations(reads), _union_obligations(writes))

        return engine.submit(name + ":delivery", after=(done,), owner=owner,
                             on_complete=finalize, native_hook=True)


@dataclass(frozen=True, slots=True)
class _LiveAllocation:
    name: str
    stage: Stage

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        return engine._submit_allocation_boundary(self.name, self.stage, (ready,), owner=owner)


_LiveObligations = dict[Literal["read", "write"], list[TensorRangeObligation]]


class _AccessLifetime(Protocol):
    def resolve(self, pattern: MemoryAccessPattern) -> MemoryAccessPattern: ...

    def complete(self, key: ReuseKey) -> None: ...


@dataclass(frozen=True, slots=True)
class _LiveTracking:
    delivered: Counter[str]
    lifetimes: _AccessLifetime
    obligations: _LiveObligations
    explicit: bool = False


@dataclass(frozen=True, slots=True)
class _LiveAccess:
    bound: BoundAccess
    state: AdmissionMemoryView
    pattern: MemoryAccessPattern
    obligation: Slot[TensorRangeObligation]
    burst_rules: tuple[BurstTurnRule, ...]
    tracking: Slot[_LiveTracking] = EMPTY_SLOT

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        tracking = self.tracking.value

        def record_writeback(dirty_payload: int, actual_service: float) -> None:
            tracking.delivered.update({
                "dram_sector_bytes": dirty_payload,
                "turnaround_service_bytes": Fraction(actual_service),
                "realized_hbm_delivered_bytes": dirty_payload,
                "dram_bus_service_bytes": actual_service,
            })

        def record(ledger: ByteLedger, resident: SectorCoverage, _dirty: int) -> None:
            pattern = self.pattern
            turnaround: Fraction | int
            if ledger.dram_sector_bytes:
                rules = self.burst_rules
                has_knee = bool(self.state._knee_curves_by_die.get(pattern.die))
                if ledger.dram_bus_transaction_bytes == ledger.dram_sector_bytes:
                    turnaround = Fraction(ledger.dram_sector_bytes)
                elif rules and not has_knee:
                    cov = resident if ledger.l2_hit_bytes else SectorCoverage()
                    turnaround = _rational_service(pattern.runs, cov, rules)
                else:
                    turnaround = Fraction(ledger.dram_bus_transaction_bytes)
            else:
                turnaround = 0
            tracking.delivered.update({
                "logical_transfer_bytes": ledger.logical_tensor_bytes,
                "issued_copy_bytes": ledger.aligned_transfer_bytes,
                "dram_sector_bytes": ledger.dram_sector_bytes,
                "turnaround_service_bytes": turnaround,
                "realized_l2_hit_bytes": ledger.l2_hit_bytes,
                "realized_l2_miss_bytes": ledger.dram_miss_copy_bytes,
                "realized_hbm_delivered_bytes": ledger.dram_sector_bytes,
                "dram_bus_service_bytes": ledger.dram_bus_transaction_bytes,
            })
            if tracking.explicit and not pattern.visibility.private_workspace:
                entry = _logical_obligation(pattern)
                if entry.found:
                    tracking.obligations[pattern.direction].extend(_split_entry_residency(entry.value, resident))
            elif self.obligation.present:
                tracking.obligations[pattern.direction].extend(_split_entry_residency(self.obligation.value, resident))
            if pattern.reuse_key.present:
                tracking.lifetimes.complete(pattern.reuse_key.value)

        return engine.submit_bound_access(
            name, self.bound, after=(ready,), owner=owner, memory_state=self.state,
            pattern=lambda: tracking.lifetimes.resolve(self.pattern), on_delivery=record,
            on_writeback_service=record_writeback,
        )


_ResidencyLabel = Literal["hbm_cold", "l2_warm", "onchip_resident"]


def _observed_obligations(
    declared: Iterable[TensorRangeObligation], observed: Iterable[TensorRangeObligation],
) -> Iterator[TensorRangeObligation]:
    """Use observed residency for the covered parts of explicit region obligations."""
    by_tensor: defaultdict[tuple[int, str, int], list[TensorRangeObligation]] = defaultdict(list)
    for entry in observed:
        by_tensor[entry.die, entry.allocation_id, entry.tensor_version].append(entry)
    for entry in declared:
        matching = by_tensor[entry.die, entry.allocation_id, entry.tensor_version]
        if not matching or entry.initial_residency == "onchip_resident":
            yield entry
            continue
        tagged: list[tuple[AddressRun, Slot[_ResidencyLabel]]] = [(run, EMPTY_SLOT) for run in _obligation_runs(entry)]
        tagged.extend((run, Slot.of(item.initial_residency)) for item in matching for run in _obligation_runs(item))
        split: defaultdict[_ResidencyLabel, list[AddressRun]] = defaultdict(list)

        def classify(labels: Collection[Slot[_ResidencyLabel]], original: _ResidencyLabel = entry.initial_residency) -> Slot[_ResidencyLabel]:
            if EMPTY_SLOT not in labels:
                return EMPTY_SLOT
            if Slot.of("hbm_cold") in labels:
                return Slot.of("hbm_cold")
            if Slot.of("l2_warm") in labels:
                return Slot.of("l2_warm")
            return Slot.of(original)

        for residency, run in _partition_runs(tagged, classify):
            split[residency].append(run)
        for residency, runs in split.items():
            yield _entry_with_runs(entry, runs, initial_residency=residency)


def _rational_service(
    plan: AddressRunPlan, resident: SectorCoverage, rules: tuple[BurstTurnRule, ...],
) -> Fraction:
    service = Fraction()
    for sectors, width, stride, address_run in _dram_segments(plan, resident, burst_rules=rules):
        if not width or not address_run.present:
            service += sectors
            continue
        run = address_run.value
        granule = Fraction(0)
        if run.layout in {"scatter", "scattered", "gather", "indexed"}:
            granule = Fraction(plan.hbm_scatter_row_open_bytes)
        if run.stride_bytes > run.row_bytes:
            granule = max(granule, Fraction(plan.hbm_burst_granule_bytes))
        if rules:
            penalty = sum((Fraction(str(rule.penalty_bytes)) for rule in rules
                           if rule.matches(width, stride)), Fraction())
            if penalty > 0:
                if granule <= 0:
                    service += sectors + sectors * penalty / width
                    continue
                granule = max(granule, Fraction(width) + penalty)
        if granule <= run.row_bytes:
            service += sectors
        else:
            wire = run.sector_union_bytes(plan._resolved_sector_bytes())
            rows = run.rows if run.stride_bytes else 1
            service += sectors * max(Fraction(1), Fraction(rows) * granule / wire)
    return service
