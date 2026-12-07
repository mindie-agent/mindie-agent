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
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.op_domain_contracts import KernelGroupBuffer, KernelGroupDeclaration
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    project_json,
    wire_mapping,
)
from mindie_agent.sim.schema.operators import OpSpec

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


def declaration(op: OpSpec) -> KernelGroupDeclaration | None:
    group = op.execution.lowering.kernel_group
    return group.value if group.present else None


@dataclass
class KernelGroup:
    members: list[OpSpec]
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
        self, execution: _GroupExecution, ops: Sequence[OpSpec], replica: int, prefix: str
    ) -> None:
        self.execution, self.replica, self.prefix = execution, replica, prefix
        self.groups: dict[str, KernelGroup] = {}
        self.owner = f"replica:{replica}"
        declarations: dict[str, list[tuple[OpSpec, KernelGroupDeclaration]]] = {}
        by_declaration: dict[str, KernelGroupDeclaration] = {}
        for op in ops:
            info = declaration(op)
            if not info:
                continue
            by_declaration[op.op_id] = info
            declarations.setdefault(info.group_id, []).append((op, info))
        for group_id, rows in declarations.items():
            members = [op for op, _ in rows]
            entries = [op for op, info in rows if info.entry]
            exits = [op for op, info in rows if info.exit]
            if (len(entries) != 1 or entries[0] is not members[0]
                    or len(exits) != 1 or exits[0] is not members[-1]):
                raise ModelingError(f"device_kernel_group_requires_ordered_entry_and_exit:{group_id}")
            if len({(op.stage, info.kernel) for op, info in rows}) != 1:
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
            info = by_declaration.get(op.op_id)
            for dependency in op.deps:
                parent_info = by_declaration.get(dependency)
                if (parent_info is not None and not parent_info.exit
                        and (info is None or info.group_id != parent_info.group_id)):
                    raise ModelingError(f"device_kernel_group_external_dependency_requires_exit:{dependency}")

        self.declarations = by_declaration

    def group(self, op: OpSpec) -> KernelGroup | None:
        info = self.declarations.get(op.op_id)
        return self.groups[info.group_id] if info else None

    def buffer_scope(self, op: OpSpec) -> tuple[str, ...]:
        """Only a real grouped execution supplies this lifetime to its phases."""
        group = self.group(op)
        return tuple(buffer.buffer_id for buffer in group.buffers) if group else ()

    def entry_dependencies(self, op: OpSpec, ids: Mapping[str, Event]) -> tuple[Event, ...]:
        info = self.declarations.get(op.op_id)
        if not info or not info.entry:
            return ()
        group = self.groups[info.group_id]
        members = {member.op_id for member in group.members}
        dependencies = {dep for member in group.members for dep in member.deps if dep not in members}
        unavailable = dependencies - ids.keys()
        if unavailable:
            raise ModelingError("device_kernel_group_inputs_must_precede_entry:" + ",".join(sorted(unavailable)))
        # Every branch reserves its external stream until whole-kernel exit.
        # Its prior tail therefore belongs to invocation readiness, not just
        # to a later phase: startup/minimum must not elapse while a required
        # branch stream is still occupied by a preceding producer.
        streams = {(self.replica, member.stage, member.stream or "main")
                   for member in group.members}
        tails = tuple(self.execution.streams[key] for key in sorted(streams)
                      if key in self.execution.streams)
        return (*tuple(ids[key] for key in sorted(dependencies)), *tails)

    def stream_tail(self, op: OpSpec, key: tuple[int, int, str]) -> Event | None:
        group = self.group(op)
        if group is None:
            return self.execution.streams.get(key)
        if not group.streams:
            # Reserve the external stream until the whole kernel completes;
            # phase-local tails still allow its different streams to overlap.
            # Reserve all branches at entry: interleaved compilation of two
            # kernels must not reverse their order on a later branch stream.
            for member in group.members:
                stream = self.replica, member.stage, member.stream or "main"
                if stream not in group.streams:
                    group.streams[stream] = self.execution.streams.get(stream)
                    self.execution.streams[stream] = group.completion
        return group.streams[key]

    def phase_ready(self, op: OpSpec, ready: Event, name: str) -> Event:
        group = self.group(op)
        if group is None:
            return ready
        if self.declarations[op.op_id].entry:
            group.ready = ready
        return self.execution.engine.submit(name + ":phase_ready", after=(ready, group.startup),
                                            owner=self.owner)

    def finish(
        self,
        op: OpSpec,
        context: RecipeContext,
        recipe: Recipe,
        complete: Event,
        key: tuple[int, int, str],
    ) -> Event:
        group = self.group(op)
        if group is None:
            self.execution.streams[key] = complete
            return complete
        info = self.declarations[op.op_id]
        group.streams[key] = complete
        group.contexts.append(context)
        group.finishes.append(complete)
        if info.entry:
            group.entry_context, group.entry_recipe = context, recipe
        if not info.exit:
            return complete
        # Selection sees the actual prepared resource work from every phase,
        # including zero-work entry kernels with a nonempty later body.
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
        if not isinstance(entry_op, OpSpec):
            raise ModelingError("device_kernel_group_entry_requires_operator")
        lowering = replace(entry_op.execution.lowering, kernel=Slot.of(SymbolName(kernel)))
        identity = wire_mapping(project_json(entry.service_identity), "invalid_invocation_identity")
        identity["kernel"] = kernel
        # Link work belongs to the transport phases and does not erase a fused
        # native kernel's real AIC/AIV execution class. This copy is used only
        # for invocation-class selection; no executed demand is removed.
        execution_classes = {key: value for key, value in native.items() if key != "link"}
        invocation = replace(
            entry, op=entry_op.with_execution(replace(entry_op.execution, lowering=lowering)),
            native_work=execution_classes, work=work, service_boundary="device_kernel", minimum_ms=0,
            service_identity=identity)
        selected = self.execution.invocations.select(
            invocation, entry_recipe,
            devices=self.execution.stage_dies[self.replica, op.stage])
        startup_ms = minimum_ms = 0.0
        if selected is not None:
            timing, record = selected
            self.execution.cost.record_invocation(record)
            startup_ms, minimum_ms = timing.startup_ms, timing.minimum_ms
        # A measured native response owns the whole call, including internal
        # source phases. It never becomes another per-phase startup or delay.
        # The declared group response is an inclusive completion floor for the
        # whole native call. Invocation timing contributes the same kind of
        # fixed constraint, so both raise ``minimum_ms`` once; neither replaces
        # the other's physical program.
        engine = self.execution.engine
        stem = f"{self.prefix}:kernel:{info.group_id}"
        allocations = tuple(
            entry.allocate(f"{stem}:buffer:{buffer.buffer_id}", buffer.pool, buffer.bytes, buffer.units)
            for buffer in group.buffers
        )
        # A blocked UB reservation is not useful kernel execution. Start both
        # timing constraints only after the complete declared buffer set fits.
        admitted = (engine.submit(stem + ":buffers_acquire", after=(ready,),
                                  acquire=allocations, owner=self.owner)
                    if allocations else ready)
        def started(_: Event) -> None:
            engine.resolve(group.startup)

        def retired(_: Event) -> None:
            engine.resolve(group.completion)

        engine.submit(stem + ":startup", after=(admitted,), latency=startup_ms,
                      owner=self.owner,
                      on_complete=started,
                      native_hook=True)
        dependencies = list(group.finishes)
        if minimum_ms:
            dependencies.append(engine.submit(stem + ":minimum", after=(admitted,),
                                               latency=minimum_ms, owner=self.owner))
        engine.submit(stem + ":retire", after=tuple(dependencies), free=allocations, owner=self.owner,
                      on_complete=retired,
                      native_hook=True)
        return group.completion
