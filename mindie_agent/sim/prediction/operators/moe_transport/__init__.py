# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed MoE transport physics and its registry descriptor."""

from collections import Counter
from collections.abc import Callable, ItemsView, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_program import (
    LeafExecutionProgram,
    NativePeerProtocolSpec,
    PipeWorkTerm,
)
from mindie_agent.sim.prediction.program.stages import (
    KernelProgram,
    NativeProgram,
    Stage,
    _NativeHandles,
    _NativePeers,
    _NativeTransport,
)
from mindie_agent.sim.prediction.runtime.engine import Event, Resource
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.prediction.runtime.memory_physics import HbmBusSpec
from mindie_agent.sim.prediction.runtime.stage import ProgramRuntime

from .leaf import (
    MOE_TRANSPORT_DESCRIPTOR as MOE_TRANSPORT_DESCRIPTOR,
)
from .leaf import (
    MoeTransportLeaf as MoeTransportLeaf,
)
from .leaf import (
    project_native_dispatch_ports as project_native_dispatch_ports,
)


@dataclass(frozen=True, slots=True)
class _PeerPhase:
    name: str


class _PeerLaunch(Protocol):
    @property
    def resource_names(self) -> Sequence[tuple[str, str]]: ...


@runtime_checkable
class _PeerRuntime(ProgramRuntime, Protocol):
    @property
    def resources(self) -> Mapping[str, Resource]: ...

    def add_hbm_bus(self, bus: HbmBusSpec) -> tuple[Resource, Resource]: ...

    def extend(self, resources: Sequence[Resource]) -> None: ...

    def on_complete(
        self, event: Event, callback: Callable[[Event], None], *, native_hook: bool = False,
    ) -> None: ...

    def resolve(self, event: Event) -> None: ...


class _NativePeerExecution:
    """Launch the queue's ordered phases and gate the drain on directed peer arrivals."""

    def __init__(
        self, protocol: NativePeerProtocolSpec, stages: tuple[Stage, ...],
        buses: tuple[HbmBusSpec, ...], ports: tuple[PipeWorkTerm, ...],
    ) -> None:
        self.protocol = protocol
        self.stages = stages
        self.buses = buses
        self.ports = ports
        self.names: dict[str, str] = {}
        self.peer_count = len(protocol.peer_ranks)
        self.frames: Counter[int] = Counter()
        for entry in protocol.queue_trace.value.submissions:
            peer = protocol.peer_ranks.index(entry.peer_rank)
            self.frames[peer] += entry.payload_bytes // protocol.chunk_bytes
        port_work = {term.fabric.value.port.engine_resource_name: term.amount for term in ports}
        self.link_by_phase = {"payload_exchange": port_work} if self.frames else {}
        self.phases = (_PeerPhase("payload_exchange"),)

    def frames_for(self, rank: int) -> ItemsView[int, int]:
        return self.frames.items()

    def payload_basis_for(self, rank: int) -> Literal["ordered_route_witness", "zero_outbound"]:
        return "ordered_route_witness" if self.frames else "zero_outbound"

    def start(
        self, engine: ProgramRuntime, name: str, ready: Event, *,
        launch: _PeerLaunch | None = None, send_placeholders: Mapping[tuple[int, int, str], Event] | None = None,
        **options: _NativePeers | _NativeTransport | str | None,
    ) -> Event:
        return self.start_with_handles(
            engine, name, ready, launch=launch, send_placeholders=send_placeholders, **options,
        )[0]

    def start_with_handles(
        self, engine: ProgramRuntime, name: str, ready: Event, *,
        launch: _PeerLaunch | None = None, send_placeholders: Mapping[tuple[int, int, str], Event] | None = None,
        **_: _NativePeers | _NativeTransport | str | None,
    ) -> tuple[Event, _NativeHandles]:
        if TYPE_CHECKING:
            assert isinstance(engine, _PeerRuntime)
        protocol = self.protocol
        for bus in self.buses:
            engine.add_hbm_bus(bus)
        placeholders = send_placeholders if send_placeholders is not None else {}
        rank = protocol.peer_ranks.index(protocol.local_rank)
        prologue, issue, transfer, drain, consumer = self.stages
        names = dict(launch.resource_names) if launch is not None else self.names
        link_cap = transfer.caps["link"]
        port_work = {term.fabric.value.port.engine_resource_name: term.amount for term in self.ports}
        missing = tuple(
            Resource(row, term.fabric.value.port_rate or link_cap) for term in self.ports
            if (row := term.fabric.value.port.engine_resource_name) not in engine.resources
        )
        if missing:
            engine.extend(missing)

        def submit(stage: Stage, after: tuple[Event, ...]) -> Event:
            if stage is transfer:
                return engine.submit(
                    f"{name}:{stage.name}", port_work, after=after, latency=stage.latency,
                    owner=name, caps={row: link_cap for row in port_work},
                )
            return engine.submit(
                f"{name}:{stage.name}", {names.get(pipe, pipe): work for pipe, work in stage.work.items()},
                after=after, latency=stage.latency, owner=name, deliveries=stage.deliveries,
                caps={names.get(pipe, pipe): cap for pipe, cap in stage.caps.items()},
            )

        routes_ready = submit(prologue, (ready,))
        issued = submit(issue, (routes_ready,))
        arrival = submit(transfer, (issued,))
        for peer in self.frames:
            key = (rank, peer, "payload_exchange")
            if key in placeholders:
                target_event = placeholders[key]

                def resolve_peer(_arrival: Event, target: Event = target_event) -> None:
                    engine.resolve(target)

                engine.on_complete(arrival, resolve_peer, native_hook=True)
        incoming = tuple(
            placeholders[key] for peer in protocol.incoming_peer_ranks
            if (key := (protocol.peer_ranks.index(peer), rank, "payload_exchange")) in placeholders
        )
        drained = submit(drain, (arrival, *incoming))
        done = submit(consumer, (drained,))
        return done, {"start": ready, "phase_complete": {"payload_exchange": arrival}}


def bind_native_peer(program: LeafExecutionProgram, hw: ResolvedHardwareEnv) -> NativeProgram:
    if not program.native_peer.present:
        raise ValueError("moe_transport_requires_peer_queue")
    protocol = program.native_peer.value
    if not protocol.queue_trace.present or protocol.protocol_kind not in {"urma_peer", "ubmem_peer"}:
        raise ValueError("moe_transport_requires_peer_queue")
    lowered = lower_leaf_program(replace(program, execution_kind="dag"), hw)
    ports = tuple(term for stage in program.stages for term in stage.work.extended if term.fabric.present)
    if not isinstance(lowered.program, KernelProgram):
        raise ValueError("moe_transport_requires_peer_stage_dag")
    execution = _NativePeerExecution(protocol, lowered.program.stages, lowered.buses, ports)
    work: dict[str, Fraction] = {}
    for stage in execution.stages:
        for resource, amount in stage.work.items():
            if resource != "link":
                work[resource] = work.get(resource, Fraction(0)) + Fraction(str(amount))
    work.update({term.fabric.value.port.engine_resource_name: Fraction(str(term.amount)) for term in ports})
    return NativeProgram(execution, tuple(work.items()))


__all__ = ["MOE_TRANSPORT_DESCRIPTOR", "MoeTransportLeaf", "bind_native_peer", "project_native_dispatch_ports"]
