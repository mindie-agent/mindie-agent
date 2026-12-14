# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared physical invocation boundaries for a resource-phase graph.

[Role] Bind one native kernel's phase DAG to one startup and completion floor.
[Invariants] Phases keep their work and dependencies. The floor is concurrent
  with startup plus the DAG, never a delay before useful service. Native kernel
  identity is separate from each phase recipe. Declared group buffers stay live
  from invocation admission through every phase and the completion floor.
  State belongs to one add call.
[Timeouts & Locks] Finite active graph state and engine events; no I/O or locks.
[Side-Effect Policy] Submits only to the owning Execution engine.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Protocol, TypeAlias

from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_domain_contracts import KernelGroupBuffer, KernelGroupDeclaration
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import project_json, wire_mapping

_GroupOp: TypeAlias = LogicalOpNode | PhysicalKernelOp

if TYPE_CHECKING:
    from mindie_agent.sim.schema.hardware import Device
    from mindie_agent.sim.schema.invocation import InvocationTiming

    from ..engine import Engine, Event
    from .binding import Recipe, RecipeContext
    from .invocation import InvocationRecord


class _InvocationSelector(Protocol):
    def select(
        self, context: RecipeContext, recipe: Recipe, /, *, devices: Sequence[Device],
    ) -> tuple[InvocationTiming, InvocationRecord] | None: ...


class _InvocationLedger(Protocol):
    def record_invocation(self, record: InvocationRecord, /) -> None: ...


class _GroupExecution(Protocol):
    @property
    def engine(self) -> Engine: ...

    @property
    def streams(self) -> dict[tuple[int, int, str], Event]: ...

    @property
    def stage_dies(self) -> Mapping[tuple[int, int], Sequence[Device]]: ...

    @property
    def invocations(self) -> _InvocationSelector: ...

    @property
    def cost(self) -> _InvocationLedger: ...


def _op_id(op: _GroupOp) -> str:
    return op.occurrence_key[3] if isinstance(op, PhysicalKernelOp) else op.op_id


def _op_stage(op: _GroupOp) -> int:
    return op.occurrence_key[1] if isinstance(op, PhysicalKernelOp) else op.stage


def _op_stream(op: _GroupOp) -> str:
    return (f"s{op.stream_id}" if op.stream_id else "main") if isinstance(op, PhysicalKernelOp) else (op.stream or "main")


def _op_deps(op: _GroupOp) -> tuple[str, ...]:
    return tuple(dict.fromkeys((*op.data_deps, *op.control_deps), False)) if op.control_deps else op.data_deps


def declaration(op: _GroupOp) -> KernelGroupDeclaration | None:
    if isinstance(op, PhysicalKernelOp):
        return None
    group = op.execution.lowering.kernel_group
    return group.value if group.present else None


@dataclass
class KernelGroup:
    members: list[_GroupOp]
    startup: Event
    completion: Event
    buffers: tuple[KernelGroupBuffer, ...]
    ready: Event | None = None
    entry_context: RecipeContext | None = None
    entry_recipe: Recipe | None = None
    contexts: list[RecipeContext] = field(default_factory=list)
    finishes: list[Event] = field(default_factory=list)
    streams: dict[tuple[int, int, str], Event | None] = field(default_factory=dict)


class KernelGroups:
    """Compile groups without putting iteration history on Execution."""

    def __init__(
        self, execution: _GroupExecution, ops: Sequence[_GroupOp], replica: int, prefix: str
    ) -> None:
        self.execution, self.replica, self.prefix = execution, replica, prefix
        self.groups: dict[str, KernelGroup] = {}
        self.owner = f"replica:{replica}"
        declarations: dict[str, list[tuple[_GroupOp, KernelGroupDeclaration]]] = {}
        by_declaration: dict[str, KernelGroupDeclaration] = {}
        for op in ops:
            info = declaration(op)
            if not info:
                continue
            by_declaration[_op_id(op)] = info
            declarations.setdefault(info.group_id, []).append((op, info))
        for group_id, rows in declarations.items():
            members = [op for op, _ in rows]
            entries = [op for op, info in rows if info.entry]
            exits = [op for op, info in rows if info.exit]
            if (len(entries) != 1 or entries[0] is not members[0]
                    or len(exits) != 1 or exits[0] is not members[-1]):
                raise ModelingError(f"device_kernel_group_requires_ordered_entry_and_exit:{group_id}")
            if len({(_op_stage(op), info.kernel) for op, info in rows}) != 1:
                raise ModelingError(f"device_kernel_group_identity_or_stage_mismatch:{group_id}")
            buffers = rows[0][1].buffers
            if any(info.buffers for _, info in rows[1:]):
                raise ModelingError("device_kernel_group_buffers_belong_to_entry")
            if len({buffer.buffer_id for buffer in buffers}) != len(buffers):
                raise ModelingError("device_kernel_group_buffer_ids_must_be_unique")
            stem = f"{prefix}:kernel:{group_id}"
            self.groups[group_id] = KernelGroup(
                members, execution.engine.future(stem + ":started"),
                execution.engine.future(stem + ":complete"), buffers,
            )
        for op in ops:
            info = by_declaration.get(_op_id(op))
            for dependency in _op_deps(op):
                parent_info = by_declaration.get(dependency)
                if (parent_info is not None and not parent_info.exit
                        and (info is None or info.group_id != parent_info.group_id)):
                    raise ModelingError(f"device_kernel_group_external_dependency_requires_exit:{dependency}")
        self.declarations = by_declaration

    def group(self, op: _GroupOp) -> KernelGroup | None:
        info = self.declarations.get(_op_id(op))
        return self.groups[info.group_id] if info else None

    def buffer_scope(self, op: _GroupOp) -> tuple[str, ...]:
        """Only a real grouped execution supplies this lifetime to its phases."""
        group = self.group(op)
        return tuple(buffer.buffer_id for buffer in group.buffers) if group else ()

    def entry_dependencies(self, op: _GroupOp, ids: Mapping[str, Event]) -> tuple[Event, ...]:
        info = self.declarations.get(_op_id(op))
        if not info or not info.entry:
            return ()
        group = self.groups[info.group_id]
        members = {_op_id(member) for member in group.members}
        dependencies = {dep for member in group.members for dep in _op_deps(member) if dep not in members}
        unavailable = dependencies - ids.keys()
        if unavailable:
            raise ModelingError("device_kernel_group_inputs_must_precede_entry:" + ",".join(sorted(unavailable)))
        streams = {(self.replica, _op_stage(member), _op_stream(member)) for member in group.members}
        tails = tuple(self.execution.streams[key] for key in sorted(streams)
                      if key in self.execution.streams)
        return (*tuple(ids[key] for key in sorted(dependencies)), *tails)

    def stream_tail(self, op: _GroupOp, key: tuple[int, int, str]) -> Event | None:
        group = self.group(op)
        if group is None:
            return self.execution.streams.get(key)
        if not group.streams:
            for member in group.members:
                stream = self.replica, _op_stage(member), _op_stream(member)
                if stream not in group.streams:
                    group.streams[stream] = self.execution.streams.get(stream)
                    self.execution.streams[stream] = group.completion
        return group.streams[key]

    def phase_ready(self, op: _GroupOp, ready: Event, name: str) -> Event:
        group = self.group(op)
        if group is None:
            return ready
        if self.declarations[_op_id(op)].entry:
            group.ready = ready
        return self.execution.engine.submit(name + ":phase_ready", after=(ready, group.startup),
                                            owner=self.owner)

    def finish(
        self,
        op: _GroupOp,
        context: RecipeContext,
        recipe: Recipe,
        complete: Event,
        key: tuple[int, int, str],
    ) -> Event:
        group = self.group(op)
        if group is None:
            self.execution.streams[key] = complete
            return complete
        info = self.declarations[_op_id(op)]
        group.streams[key] = complete
        group.contexts.append(context)
        group.finishes.append(complete)
        if info.entry:
            group.entry_context, group.entry_recipe = context, recipe
        if not info.exit:
            return complete
        native: dict[str, float] = {}
        work: dict[str, float] = {}
        for phase in group.contexts:
            for source, target in ((phase.native_work, native), (phase.work, work)):
                for resource, value in source.items():
                    target[resource] = target.get(resource, 0) + value
        entry, entry_recipe, ready = group.entry_context, group.entry_recipe, group.ready
        if entry is None or entry_recipe is None or ready is None:
            raise ModelingError(f"device_kernel_group_entry_not_submitted:{info.group_id}")
        kernel = info.kernel.value
        entry_op = entry.op
        if not isinstance(entry_op, LogicalOpNode):
            raise ModelingError("device_kernel_group_entry_requires_operator")
        lowering = replace(entry_op.execution.lowering, kernel=Slot.of(SymbolName(kernel)))
        updated_op = replace(entry_op, execution=replace(entry_op.execution, lowering=lowering))
        identity = wire_mapping(project_json(entry.service_identity), "invalid_invocation_identity")
        identity["kernel"] = kernel
        execution_classes = {k: value for k, value in native.items() if k != "link"}
        invocation = replace(
            entry, op=updated_op,
            native_work=execution_classes, work=work, service_boundary="device_kernel", minimum_ms=0,
            service_identity=identity)
        selected = self.execution.invocations.select(
            invocation, entry_recipe,
            devices=self.execution.stage_dies[self.replica, _op_stage(op)])
        startup_ms = minimum_ms = 0.0
        if selected is not None:
            timing, record = selected
            self.execution.cost.record_invocation(record)
            startup_ms, minimum_ms = timing.startup_ms, timing.minimum_ms
        engine = self.execution.engine
        stem = f"{self.prefix}:kernel:{info.group_id}"
        allocations = tuple(
            entry.allocate(f"{stem}:buffer:{buf.buffer_id}", buf.pool, buf.bytes, buf.units)
            for buf in group.buffers
        )
        def _resolve_startup(_: Event) -> None:
            engine.resolve(group.startup)

        def _resolve_complete(_: Event) -> None:
            engine.resolve(group.completion)

        admitted = (engine.submit(stem + ":buffers_acquire", after=(ready,), acquire=allocations, owner=self.owner)
                    if allocations else ready)
        engine.submit(stem + ":startup", after=(admitted,), latency=startup_ms, owner=self.owner,
                      on_complete=_resolve_startup, native_hook=True)
        dependencies = list(group.finishes)
        if minimum_ms:
            dependencies.append(engine.submit(stem + ":minimum", after=(admitted,), latency=minimum_ms, owner=self.owner))
        engine.submit(stem + ":retire", after=tuple(dependencies), free=allocations, owner=self.owner,
                      on_complete=_resolve_complete, native_hook=True)
        return group.completion
