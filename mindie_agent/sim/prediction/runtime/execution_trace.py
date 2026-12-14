# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Opt-in event and physical grant ledger for one complete Engine run.

[Role] Preserve explicit dependencies, callback publications and timed service.
[Invariants] Only event identities make edges. A promise is a zero-work marker
  even when it forwards the original producer's start timestamp.
[Timeouts & Locks] Linear space in recorded dependencies and grant intervals.
[Side-Effect Policy] No mutation of tasks, rates or device state.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from typing import NamedTuple

from mindie_agent.sim.ir.bindings import OccurrenceKey, ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, LeafStageSpec, StageRole
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.step import NS_PER_MS

from .contracts import EngineObserver, Event, EventCallback
from .engine_types import ExecutionError, Resource, _Task
from .exposed_observer import ServiceGrantObserver
from .memory_physics import HbmBusSpec


@dataclass(frozen=True, slots=True)
class ServiceInterval:
    resource: str
    start_ns: int
    end_ns: int
    delivered: float


@dataclass(frozen=True, slots=True)
class RecordedHbm:
    row_r: str
    row_w: str
    read_bytes: float
    write_bytes: float


class RecordedDemand(NamedTuple):
    resource: str
    amount: float


class RecordedCap(NamedTuple):
    resource: str
    rate_per_ms: float


class RecordedPlacement(NamedTuple):
    resource: str
    units: tuple[int, ...]


class RecordedDelivery(NamedTuple):
    counter: str
    amount: float


@dataclass(frozen=True, slots=True)
class RecordedTask:
    sequence: int
    predecessors: tuple[int, ...]
    start_ns: int
    end_ns: int
    latency_ms: float
    from_first_service: bool
    origin: LeafStageSpec | StageRole
    demand: tuple[RecordedDemand, ...]
    caps: tuple[RecordedCap, ...]
    placement: tuple[RecordedPlacement, ...]
    deliveries: tuple[RecordedDelivery, ...]
    grants: tuple[ServiceInterval, ...]
    hbm: tuple[RecordedHbm, ...]
    occurrence: Slot[OccurrenceKey] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class RecordedLeaf:
    program: LeafExecutionProgram
    dram_read_bytes: int
    dram_write_bytes: int
    start_ns: int
    end_ns: int

    def __post_init__(self) -> None:
        if not 0 <= self.start_ns <= self.end_ns or min(self.dram_read_bytes, self.dram_write_bytes) < 0:
            raise ExecutionError("execution_trace_invalid_leaf_span")


@dataclass(frozen=True, slots=True)
class ExecutionTrace:
    tasks: tuple[RecordedTask, ...]
    resources: tuple[Resource, ...]
    buses: tuple[HbmBusSpec, ...]
    terminal_ids: tuple[int, ...]
    span_ns: int
    primitive_table_sha256: str
    physical_plan_sha256: str = ""
    leaves: tuple[RecordedLeaf, ...] = ()
    origin_receipt_sha256: str = ""
    hardware_env: Slot[ResolvedHardwareEnv] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class _Binding:
    event: Event
    predecessors: tuple[int, ...]
    latency_ms: float
    from_first_service: bool = False
    origin: LeafStageSpec | StageRole = StageRole.WORK
    demand: tuple[RecordedDemand, ...] = ()
    caps: tuple[RecordedCap, ...] = ()
    placement: tuple[RecordedPlacement, ...] = ()
    deliveries: tuple[RecordedDelivery, ...] = ()
    hbm: tuple[RecordedHbm, ...] = ()
    marker: bool = True
    occurrence: Slot[OccurrenceKey] = EMPTY_SLOT


class ExecutionRecorder(ServiceGrantObserver):
    """Collect full-precision clock observations, folding only coincident owners."""

    on_obs_batch = EngineObserver.on_obs_batch  # Request native scalar clocks before ns rounding.

    def __init__(self, primitive_table_sha256: str) -> None:
        super().__init__()
        self._primitive_table_sha256 = primitive_table_sha256
        self._physical_plan_sha256 = ""
        self._origin_receipt_sha256 = ""
        self._hardware_env: Slot[ResolvedHardwareEnv] = EMPTY_SLOT
        self._leaves: tuple[RecordedLeaf, ...] = ()
        self._bindings: dict[int, _Binding] = {}
        self._callers: tuple[int, ...] = ()
        self._service: defaultdict[int, dict[tuple[str, float, float], float]] = defaultdict(dict)
        self._terminal_ids: tuple[int, ...] = ()
        self._overflow = 0
        self._owners: dict[str, OccurrenceKey] = {}

    def register_owners(self, owners: Iterable[tuple[str, OccurrenceKey]]) -> None:
        """Bind opaque scheduler owner tokens directly, without parsing event labels."""
        for owner, occurrence in owners:
            if not owner or owner in self._owners:
                raise ExecutionError("execution_trace_duplicate_owner")
            self._owners[owner] = occurrence

    def on_submit(
        self, task_id: int, name: str = "", *, parent_task_id: Hashable = (), **_fields: Hashable,
    ) -> None:
        # A directional HBM split has one public event and disjoint child grants.
        self.task_to_node[task_id] = parent_task_id if isinstance(parent_task_id, int) else task_id

    def bind(self, task: _Task, after: Iterable[Event] | Event, origin: LeafStageSpec | StageRole) -> None:
        deps = (after,) if isinstance(after, Event) else after
        predecessors = dict.fromkeys((*self._callers, *(dep.sequence for dep in deps)), False)
        self._bindings[task.event.sequence] = _Binding(
            task.event, tuple(predecessors), task.latency, task.latency_from_first_service, origin,
            tuple(RecordedDemand(row, amount) for row, amount in task.demand.items()),
            tuple(RecordedCap(row, rate) for row, rate in task.caps.items()),
            tuple(RecordedPlacement(row, units) for row, units in task.placement.items()),
            tuple(RecordedDelivery(counter, amount) for counter, amount in task.deliveries),
            tuple(RecordedHbm(entry[5], entry[7], entry[2], entry[3]) for entry in task.hbm_accounting),
            marker=False, occurrence=Slot.of(self._owners[task.owner]) if task.owner in self._owners else EMPTY_SLOT,
        )

    def publish(self, event: Event) -> None:
        self._bindings.setdefault(event.sequence, _Binding(event, self._callers, 0.0))

    def start_boundary(self, parent: Event, boundary: Event) -> None:
        # The parent's own work is not a predecessor of its start boundary.
        self._bindings[boundary.sequence] = _Binding(boundary, self._bindings[parent.sequence].predecessors, 0.0)

    def invoke(self, callback: EventCallback, event: Event) -> None:
        previous = self._callers
        self._callers = (event.sequence,)
        try:
            callback(event)
        finally:
            self._callers = previous

    def on_service(
        self, task_id: int, physical_row: str, owner: int,
        t0_ms: float, t1_ms: float, delivered: float,
    ) -> None:
        if delivered <= 0:
            return
        key = physical_row, t0_ms, t1_ms
        records = self._service[self.task_to_node[task_id]]
        if key in records:
            records[key] += delivered
        else:
            records[key] = delivered

    def record_overflow(self, count: int) -> None:
        self._overflow += count

    def set_terminals(
        self, events: Iterable[Event], physical_plan_sha256: str, leaves: tuple[RecordedLeaf, ...],
    ) -> None:
        if self._origin_receipt_sha256:
            raise ExecutionError("execution_trace_already_bound")
        self._physical_plan_sha256 = physical_plan_sha256
        self._leaves = leaves
        self._terminal_ids = tuple(dict.fromkeys((event.sequence for event in events), False))

    def bind_origin(
        self, physical_plan_sha256: str, receipt_sha256: str, hardware_env: Slot[ResolvedHardwareEnv],
    ) -> None:
        if (not physical_plan_sha256 or self._physical_plan_sha256 != physical_plan_sha256
                or not receipt_sha256 or self._origin_receipt_sha256):
            raise ExecutionError("execution_trace_origin_mismatch")
        self._origin_receipt_sha256 = receipt_sha256
        self._hardware_env = hardware_env

    def _freeze(self, binding: _Binding) -> RecordedTask:
        event = binding.event
        start = event.time if binding.marker else event.started
        if start is None or event.time is None:
            raise ExecutionError(f"execution_trace_unsettled:{event.sequence}")
        grants = tuple(
            ServiceInterval(row, round(lo * NS_PER_MS), round(hi * NS_PER_MS), amount)
            for (row, lo, hi), amount in self._service[event.sequence].items()
        )
        return RecordedTask(
            event.sequence, binding.predecessors, round(start * NS_PER_MS), round(event.time * NS_PER_MS),
            binding.latency_ms, binding.from_first_service, binding.origin, binding.demand, binding.caps,
            binding.placement, binding.deliveries, grants, binding.hbm, binding.occurrence,
        )

    def freeze(
        self, resources: Iterable[Resource], buses: Iterable[HbmBusSpec], now_ms: float, completed: int,
    ) -> ExecutionTrace:
        if self._overflow:
            raise ExecutionError(f"execution_trace_grants_truncated:{self._overflow}")
        if sum(not item.marker for item in self._bindings.values()) != completed:
            raise ExecutionError("execution_trace_incomplete")
        # Callback promises may be published before their producer completes.
        # Persist causal order once so every reader sees the same schedule.
        edges = {key: row.predecessors for key, row in self._bindings.items()}
        if any(src not in edges for parents in edges.values() for src in parents):
            raise ExecutionError("execution_trace_unknown_predecessor")
        try:
            tasks = tuple(self._freeze(self._bindings[key]) for key in TopologicalSorter(edges).static_order())
        except CycleError as exc:
            raise ExecutionError("execution_trace_cyclic_dependency") from exc
        terminals = frozenset(self._terminal_ids)
        if terminals:
            ends = {task.sequence: task.end_ns for task in tasks if task.sequence in terminals}
            if len(ends) != len(terminals):
                raise ExecutionError("execution_trace_terminal_missing")
            span = max(ends.values())
        else:
            span = round(now_ms * NS_PER_MS)
        return ExecutionTrace(
            tasks, tuple(resources), tuple(buses), self._terminal_ids, span, self._primitive_table_sha256,
            self._physical_plan_sha256, self._leaves, self._origin_receipt_sha256, self._hardware_env,
        )
