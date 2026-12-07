# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Native participant launch views, resource bindings, and evidence summaries.

[Role]
  Bind native pipe names to physical stage/topology ports, construct immutable
  per-launch ``Mc2LaunchView`` snapshots, start native peer participants on
  the shared ``Engine``, and record bounded launch summaries.

[Invariants]
  * Cached native programs are never mutated; per-launch views are freshly
    constructed immutable snapshots.
  * Summary output is bounded by ``NATIVE_GROUP_SUMMARY_LIMIT``.

[Timeouts & Locks]
  Bounded in-memory resource lookups and dict reductions; no I/O or locks.

[Side-Effect Policy]
  Submits tasks only to ``self.engine`` and records bounded launch dictionaries.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from fractions import Fraction
from typing import (
    TYPE_CHECKING,
    Protocol,
    TypeAlias,
    TypedDict,
    runtime_checkable,
)

from mindie_agent.sim.ir.total_values import EMPTY_SLOT
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import (
    OpSpec,
)

from ..runtime.contracts import Event

if TYPE_CHECKING:
    from typing_extensions import TypeIs

    from mindie_agent.sim.schema.hardware_links import Link

    from ..collectives.launch import Mc2LaunchView
    from ..collectives.topology import Topology
    from ..frontend.ports import DirectedTransportProjection
    from ..program.binding import RecipeContext
    from ..program.stages import (
        NativeProgram,
        _NativeHandles,
        _NativePeers,
        _NativePlaceholders,
        _NativeSignal,
    )
    from ..runtime.engine import Engine
    from ..runtime.stage import Program
    from .context import _NativeTransport as _NativeTransport


NATIVE_GROUP_SUMMARY_LIMIT = 64

_WorkAmount = float | Fraction
_Work: TypeAlias = Mapping[str, _WorkAmount]
_PhaseWork: TypeAlias = Mapping[str, _Work]
_Frames: TypeAlias = tuple[tuple[int, int], ...]


_Transport: TypeAlias = "_NativeTransport | DirectedTransportProjection"


class _TransportAccount(TypedDict, total=False):
    frames: int
    edges: int
    tx_bytes: float
    rx_bytes: float
    group: Iterable[int]
    sources: Iterable[int]
    work: _Work


class _TransportDetails(TypedDict):
    frames: int
    edges: int
    tx_bytes: float
    rx_bytes: float
    basis: str
    group: list[int]
    sources: list[int]
    count: bool


class _Phase(Protocol):
    @property
    def name(self) -> str: ...


@runtime_checkable
class _HasProgram(Protocol):
    @property
    def program(self) -> Program: ...


@runtime_checkable
class _ResourceNames(Protocol):
    @property
    def names(self) -> Mapping[str, str]: ...


@runtime_checkable
class _ResourceContext(Protocol):
    @property
    def resource_names(self) -> Mapping[str, str]: ...


@runtime_checkable
class _PhasedProgram(Protocol):
    @property
    def phases(self) -> tuple[_Phase, ...]: ...


@runtime_checkable
class _PhaseLinks(Protocol):
    @property
    def link_by_phase(self) -> _PhaseWork: ...


@runtime_checkable
class _PeerCount(Protocol):
    @property
    def peer_count(self) -> int: ...


@runtime_checkable
class _LaunchViewSource(Protocol):
    @property
    def view(self) -> Mc2LaunchView | None: ...


@runtime_checkable
class _LaunchHandles(Protocol):
    @property
    def start_with_handles(self) -> Callable[[Engine, str, Event], tuple[Event, _NativeHandles]]: ...


@runtime_checkable
class _RankFrames(Protocol):
    def frames_for(self, rank: int) -> Iterable[tuple[int, int]]: ...


@runtime_checkable
class _RankPayloadBasis(Protocol):
    def payload_basis_for(self, rank: int) -> str: ...


@runtime_checkable
class _RankPhaseLinks(Protocol):
    def link_by_phase_for(self, rank: int) -> _PhaseWork: ...


@runtime_checkable
class _RankWork(Protocol):
    def work_for_rank(self, rank: int) -> Iterable[tuple[str, _WorkAmount]] | _Work: ...


@runtime_checkable
class _TransportAccounting(Protocol):
    @property
    def transport_account(self) -> Callable[[_Transport], tuple[_TransportAccount, _TransportAccount]]: ...


@runtime_checkable
class _TransportBasis(Protocol):
    @property
    def transport_basis(self) -> str: ...


class _BuildLaunchView(Protocol):
    def __call__(
        self, view: Mc2LaunchView | None, rank: int, labels: tuple[int, ...], /, *,
        node_ranks: int | None, peer_classes: Iterable[tuple[int, str]] | None,
        peer_weights: Iterable[Fraction] | None, intra_latency_ms: _WorkAmount | None,
        inter_latency_ms: _WorkAmount | None, resource_names: Mapping[str, str] | None,
    ) -> Mc2LaunchView: ...


@runtime_checkable
class _TopologyLinks(Protocol):
    @property
    def links(self) -> Mapping[str, Link]: ...

    def resource(self, link: Link, source: int, destination: int, /) -> str: ...


_PhaseTransportDetails = _TransportDetails | dict[str, float | int | bool]
_PartialTransport = str | tuple[str, int, int]


class _LaunchIdentity(TypedDict):
    op_id: str
    kind: str
    launch_mode: str
    payload_basis: dict[str, str]
    payload_packet_bytes: dict[str, int]
    payload_frames: dict[str, dict[int, int]]
    link_by_phase_by_rank: dict[str, dict[str, dict[str, float]]]
    transport_by_rank: Mapping[str, Mapping[str, _PhaseTransportDetails]]
    transport_tx_bytes: float
    transport_rx_bytes: float
    transport_frames: int
    transport_edges: int
    total_edges: int
    payload_edges: int
    count_edges: int
    directed_edges: int
    directed_frames: int
    protocol_edges: int
    unresolved_edges: int


class _NativeGroupLaunch(_LaunchIdentity):
    ranks: tuple[int, ...]
    work_by_rank: dict[str, tuple[tuple[str, _WorkAmount], ...]]
    transport_work_by_rank: dict[str, dict[str, float]]
    partial: tuple[_PartialTransport, ...]


class _NativeGroupSummary(_LaunchIdentity):
    ranks: list[int]
    work_by_rank: dict[str, list[list[str | float]]]
    transport_work_by_rank: dict[str, list[list[str | float]]]
    partial: list[_PartialTransport]


def _source_stage(op: OpSpec) -> int:
    return op.sharding.source_stage.value_or(op.stage)

def _is_native(program: Program | NativeProgram) -> TypeIs[NativeProgram]:
    from ..program.stages import NativeProgram

    native_class: type[_HasProgram] = NativeProgram
    return isinstance(program, native_class)


def _unwrap_program(program: Program | NativeProgram) -> Program:
    if isinstance(program, _HasProgram):
        inner: Program = program.program
        return inner
    return program


def _source_view(inner: Program) -> Mc2LaunchView | None:
    return inner.view if isinstance(inner, _LaunchViewSource) else None


def _payload_frames(inner: Program) -> _Frames:
    view = _source_view(inner)
    return tuple((view.payload_frames if view is not None else ()) or ())


def _payload_basis(inner: Program) -> str:
    view = _source_view(inner)
    return str(view.payload_basis if view is not None else "unknown")


def _native_rank_payload(inner: Program, rank: int) -> tuple[_Frames, str, int]:
    frames_for = inner.frames_for if isinstance(inner, _RankFrames) else None
    frames = tuple(frames_for(rank)) if callable(frames_for) else _payload_frames(inner)
    basis_for = inner.payload_basis_for if isinstance(inner, _RankPayloadBasis) else None
    basis = basis_for(rank) if callable(basis_for) else _payload_basis(inner)
    view = _source_view(inner)
    packet = int((view.payload_packet_bytes if view is not None else 0) or 0)
    return frames, basis, packet


def _native_rank_links(inner: Program, rank: int) -> _PhaseWork:
    links_for = inner.link_by_phase_for if isinstance(inner, _RankPhaseLinks) else None
    if callable(links_for):
        return links_for(rank)
    return dict(inner.link_by_phase or {}) if isinstance(inner, _PhaseLinks) else {}


def _native_rank_work(
    inner: Program, rank: int, default_work: Iterable[tuple[str, _WorkAmount]],
) -> dict[str, _WorkAmount]:
    work_for = inner.work_for_rank if isinstance(inner, _RankWork) else None
    return dict(work_for(rank) if callable(work_for) else default_work)


def _resolved_transport_basis(inner: Program, basis: str) -> str:
    return str(inner.transport_basis if isinstance(inner, _TransportBasis) else basis)


def _has_count_exchange(inner: Program) -> bool:
    phases = inner.phases if isinstance(inner, _PhasedProgram) else ()
    return any(item.name == "count_status_exchange" for item in phases)


class _CohortNativeMixin:
    """Native participant launching, port binding, and bounded launch records."""

    topology: Topology
    engine: Engine
    native_group_launches: dict[str, _NativeGroupLaunch]

    def participant_peer_ready(
        self, replica: int, source_stage: int, ready_by_rank: Mapping[int, Event],
    ) -> dict[int, Event]:
        """Actual peer ready Events for one participant, keyed by EP rank."""
        local_ranks = set(self.topology.ranks(replica, source_stage))
        for group in self.topology.groups("ep", replica, source_stage):
            if local_ranks & set(group):
                return {index: ready_by_rank[rank]
                        for index, rank in enumerate(group)
                        if rank not in local_ranks}
        return {rank: event for rank, event in ready_by_rank.items()
                if rank not in local_ranks}

    def participant_rank_index(self, replica: int, source_stage: int) -> int | None:
        """Local EP rank index for one participant (TP1/MC2 ingress)."""
        local_ranks = tuple(self.topology.ranks(replica, source_stage))
        for group in self.topology.groups("ep", replica, source_stage):
            for rank in local_ranks:
                if rank in group:
                    return group.index(rank)
        return None

    def _topology_class_resource(self, rank: int, pipe: str) -> str | None:
        """Actual TX port for this rank/class, or None when not port-scoped."""
        rank = int(rank)
        kind = "roce" if pipe == "link_roce" else "hccs"
        topology: _TopologyLinks = self.topology
        links = list(topology.links.values()) if isinstance(topology, _TopologyLinks) else []
        preferred = [link for link in links
                     if (kind == "roce") == ("roce" in link.name.lower()
                                             or "inter" in link.name.lower())]
        for link in preferred or links:
            if rank not in link.members:
                continue
            if link.semantics == "per_pair":
                peer = next((member for member in link.members
                             if member != rank), None)
                if peer is None:
                    continue
                return topology.resource(link, rank, peer)
            if link.semantics in {"per_port", "fully_connected", "mesh"}:
                return f"{self.topology.namespace}link:{link.name}:tx:port{rank}"
        return None

    if TYPE_CHECKING:
        def destination_window_resource(self, destination_rank: int, stage: int) -> str | None: ...

    def native_transport(self, op: OpSpec, replica: int) -> _NativeTransport:
        """Whole actual EP membership and source cells for this launch."""
        source_stage = _source_stage(op)
        local_ranks = tuple(self.topology.ranks(replica, source_stage))
        groups = tuple(self.topology.groups("ep", replica, source_stage))
        group = next(
            (members for members in groups
             if set(members) & set(local_ranks)), ())
        if not group:
            group = local_ranks
        sources = tuple(index for index, rank in enumerate(group)
                        if rank in local_ranks)
        destination_memory = {
            int(rank): self.destination_window_resource(int(rank), source_stage)
            for rank in group}
        return {"group": tuple(group), "sources": sources,
                "route": self.topology.route_message,
                "destination_memory": destination_memory}

    def native_resource_names(
        self, context: RecipeContext | None, program: Program | NativeProgram, *,
        rank: int | None = None, replica: int | None = None,
    ) -> dict[str, str]:
        """Public launch-resource binding for canonical cohort drivers."""
        return self._native_resource_names(
            context, program, rank=rank, replica=replica)

    def _native_resource_names(
        self, context: RecipeContext | None, program: Program | NativeProgram, *,
        rank: int | None = None, replica: int | None = None,
    ) -> dict[str, str]:
        """Bind native pipe names to this rank's physical stage resources."""
        inner = _unwrap_program(program)
        native_names = (inner.names or {}) if isinstance(inner, _ResourceNames) else {}
        available = dict(context.resource_names or {}) if isinstance(context, _ResourceContext) else {}
        bound = {str(role): str(physical)
                 for role, physical in available.items()}
        for pipe, native_name in native_names.items():
            physical = available.get(pipe) or available.get(native_name)
            if rank is not None and pipe in {"link", "link_hccs", "link_roce"}:
                route = self._topology_class_resource(rank, str(pipe))
                if route is not None:
                    physical = route
            if physical is not None:
                bound[str(pipe)] = str(physical)
        if rank is not None:
            for pipe in ("link", "link_hccs", "link_roce"):
                if pipe in bound:
                    continue
                route = self._topology_class_resource(rank, pipe)
                if route is not None:
                    bound[pipe] = route
        return bound

    @staticmethod
    def _build_launch_view(
        inner: Program, rank_index: int | None, *, node_ranks: int | None = None,
        peer_classes: Iterable[tuple[int, str]] | None = None, peer_weights: Iterable[Fraction] | None = None,
        intra_latency_ms: _WorkAmount | None = None, inter_latency_ms: _WorkAmount | None = None,
        resource_names: Mapping[str, str] | None = None,
    ) -> Mc2LaunchView | None:
        """Immutable per-launch rank/topology view; cached program untouched."""
        from ..collectives.launch import build_launch_view
        peer_count = int(inner.peer_count or 0) if isinstance(inner, _PeerCount) else 0
        if peer_count <= 0 or rank_index is None:
            return None
        rank = int(rank_index)
        if not 0 <= rank < peer_count:
            raise ModelingError(f"native_launch_rank_out_of_range:{rank}")
        labels = tuple(item for item in range(peer_count) if item != rank)
        make_view: _BuildLaunchView = build_launch_view
        return make_view(
            _source_view(inner), rank, labels,
            node_ranks=node_ranks, peer_classes=peer_classes,
            peer_weights=peer_weights, intra_latency_ms=intra_latency_ms,
            inter_latency_ms=inter_latency_ms, resource_names=resource_names,
        )

    @staticmethod
    def _phase_scope(program: Program | NativeProgram, mapping: _NativePeers | None) -> _NativePeers | None:
        """Normalise a flat peer map to MOE10's named-phase mapping."""
        if mapping is None:
            return None
        inner = _unwrap_program(program)
        phases = inner.phases if isinstance(inner, _PhasedProgram) else ()
        link_by_phase = inner.link_by_phase if isinstance(inner, _PhaseLinks) else {}
        if not phases or not link_by_phase:
            return dict(mapping.items())
        names = {phase.name for phase in phases}
        if mapping and all(isinstance(key, str) and key in names
                           for key in mapping):
            return dict(mapping.items())
        peers: dict[int | str, _NativeSignal] = dict(mapping.items())
        by_phase: dict[int | str, _NativeSignal] = {
            phase.name: dict(peers) for phase in phases if phase.name in link_by_phase
        }
        return by_phase

    def start_native_participant_with_handles(
        self, program: Program | NativeProgram, name: str, ready: Event, *,
        owner: str = "", local_ready: Event | None = None,
        peer_ready: _NativePeers | None = None, peer_send: _NativePeers | None = None,
        rank_index: int | None = None, launch: Mc2LaunchView | None = None,
        source_send: Mapping[str, Event] | None = None, send_placeholders: _NativePlaceholders | None = None,
        resource_names: Mapping[str, str] | None = None, transport: _Transport | None = None,
    ) -> tuple[Event, _NativeHandles]:
        """Start a native peer program and return its actual phase handles."""
        phase_ready = self._phase_scope(program, peer_ready)
        phase_send = self._phase_scope(program, peer_send)
        start = local_ready if local_ready is not None else ready
        if _is_native(program):
            inner: Program = program.program
            if launch is None and rank_index is not None:
                launch = self._build_launch_view(
                    inner, rank_index, resource_names=resource_names)
            if isinstance(inner, _LaunchHandles):
                return program.start_with_handles(
                    self.engine, name, start, peer_ready=phase_ready,
                    peer_send=phase_send, launch=launch,
                    source_send=source_send,
                    send_placeholders=send_placeholders,
                    transport=transport)
            if peer_send is not None:
                raise ModelingError(
                    "native_peer_send_requires_start_with_handles")
            return program.start(self.engine, name, start, peer_ready=phase_ready), {}
        event = self._start_engine_program(
            program, self.engine, name, ready, owner,
            local_ready=local_ready, peer_ready=peer_ready,
            peer_send=peer_send)
        return event, {}

    @staticmethod
    def _start_engine_program(
        program: Program | NativeProgram, engine: Engine, name: str, ready: Event, owner: str,
        local_ready: Event | None = None, peer_ready: _NativePeers | None = None,
        peer_send: _NativePeers | None = None, rank_index: int | None = None, launch: Mc2LaunchView | None = None,
        source_send: Mapping[str, Event] | None = None, send_placeholders: _NativePlaceholders | None = None,
        resource_names: Mapping[str, str] | None = None, transport: _Transport | None = None,
    ) -> Event:
        """Start one lowered program on the caller's shared Engine."""
        if _is_native(program) and (
                peer_ready is not None or peer_send is not None):
            start = local_ready if local_ready is not None else ready
            inner: Program = program.program
            if launch is None and rank_index is not None:
                launch = _CohortNativeMixin._build_launch_view(
                    inner, rank_index, resource_names=resource_names)
            phase_ready = _CohortNativeMixin._phase_scope(program, peer_ready)
            phase_send = _CohortNativeMixin._phase_scope(program, peer_send)
            if peer_send is not None:
                if not isinstance(inner, _LaunchHandles):
                    raise ModelingError(
                        "native_peer_send_requires_start_with_handles")
                event, _handles = program.start_with_handles(
                    engine, name, start, peer_ready=phase_ready,
                    peer_send=phase_send, launch=launch,
                    source_send=source_send,
                    send_placeholders=send_placeholders,
                    transport=transport)
                return event
            return program.start(engine, name, start, peer_ready=phase_ready,
                                launch=launch, source_send=source_send, transport=transport)
        start = ready
        if local_ready is not None and local_ready is not ready:
            start = engine.submit(name + ":cohort_gate", after=(ready,))
        if _is_native(program):
            return program.start(engine, name, start, transport=transport)
        return program.start(engine, name, start, owner=owner)

    def _record_single_native(
        self, context: RecipeContext, program: Program | NativeProgram, replica: int | None, name: str,
        transport: _Transport | None = None,
    ) -> None:
        """Retain an actual non-cohort native launch as public evidence."""
        if not _is_native(program):
            return
        inner: Program = program.program
        if not isinstance(inner, _LaunchHandles):
            return
        op = context.op
        if not isinstance(op, OpSpec):
            raise TypeError("native_launch_context_requires_operator_declaration")
        key = op.op_id
        if key in self.native_group_launches:
            return
        transport_declaration = op.execution.transport
        phase = transport_declaration.value.mc2_phase if transport_declaration.present else EMPTY_SLOT
        source_stage = _source_stage(op)
        rank = (self.participant_rank_index(replica, source_stage)
                if replica is not None else None)
        if rank is None:
            rank = 0
        frames, basis, packet = _native_rank_payload(inner, rank)
        links = _native_rank_links(inner, rank)
        work = _native_rank_work(inner, rank, tuple(program.work or ()))
        transport_details: dict[str, _TransportDetails] = {}
        transport_work: dict[str, float] = {}
        if transport is not None and isinstance(inner, _TransportAccounting):
            payload_account, count_account = inner.transport_account(transport)
            has_count = _has_count_exchange(inner)
            for phase_name, account in (("payload_exchange", payload_account),
                                        ("count_status_exchange", count_account)):
                if phase_name == "count_status_exchange" and not has_count:
                    continue
                if not account.get("edges"):
                    continue
                transport_details[phase_name] = {
                    "frames": int(account.get("frames", 0)),
                    "edges": int(account.get("edges", 0)),
                    "tx_bytes": float(account.get("tx_bytes", 0.0)),
                    "rx_bytes": float(account.get("rx_bytes", 0.0)),
                    "basis": _resolved_transport_basis(inner, basis),
                    "group": list(account.get("group") or ()),
                    "sources": list(account.get("sources") or ()),
                    "count": phase_name == "count_status_exchange",
                }
                for pipe, amount in account.get("work", {}).items():
                    transport_work[pipe] = (
                        transport_work.get(pipe, 0.0) + float(amount))
        if transport_work:
            work = {pipe: amount for pipe, amount in work.items()
                    if "link" not in str(pipe).lower()}
            for pipe, amount in transport_work.items():
                work[pipe] = work.get(pipe, 0.0) + amount
        total_edges = sum(item["edges"] for item in transport_details.values())
        transport_frames = sum(item["frames"] for item in transport_details.values())
        payload_details = transport_details.get("payload_exchange")
        count_details = transport_details.get("count_status_exchange")
        payload_edges = int(payload_details["edges"]) if payload_details is not None else 0
        count_edges = int(count_details["edges"]) if count_details is not None else 0
        self.native_group_launches[key] = {
            "op_id": key, "kind": phase.value.kind.value if phase.present and phase.value.kind.present else "",
            "launch_mode": "single_program",
            "ranks": (rank,),
            "payload_basis": {name: str(basis)},
            "payload_packet_bytes": {name: packet},
            "payload_frames": {name: dict(frames)},
            "link_by_phase_by_rank": {
                name: {phase: {str(pipe): float(amount)
                               for pipe, amount in values.items()}
                       for phase, values in links.items()}},
            "work_by_rank": {name: tuple(sorted(work.items()))},
            "transport_by_rank": {name: transport_details},
            "transport_work_by_rank": {name: transport_work},
            "transport_tx_bytes": sum(
                item["tx_bytes"] for item in transport_details.values()),
            "transport_rx_bytes": sum(
                item["rx_bytes"] for item in transport_details.values()),
            "transport_frames": transport_frames,
            "transport_edges": payload_edges,
            "total_edges": total_edges,
            "payload_edges": payload_edges,
            "count_edges": count_edges,
            "directed_edges": (payload_edges or len(frames)),
            "directed_frames": ((payload_details["frames"] if payload_details is not None else 0)
                                or sum(int(count) for _peer, count in frames)),
            "protocol_edges": 0,
            "unresolved_edges": 0,
            "partial": (),
        }

    def native_group_summary(self) -> list[_NativeGroupSummary]:
        """Bounded actual launch evidence from the shared native cohorts."""
        groups: list[_NativeGroupSummary] = []
        for key in sorted(self.native_group_launches):
            item = self.native_group_launches[key]
            groups.append({
                "op_id": item["op_id"], "kind": item["kind"],
                "launch_mode": item.get("launch_mode", ""),
                "ranks": list(item["ranks"]),
                "payload_basis": dict(sorted(item["payload_basis"].items())),
                "payload_packet_bytes": dict(sorted(
                    item["payload_packet_bytes"].items())),
                "payload_frames": {
                    name: dict(sorted(frames.items()))
                    for name, frames in sorted(item["payload_frames"].items())},
                "link_by_phase_by_rank": {
                    name: {phase: {pipe: float(amount)
                                   for pipe, amount in values.items()}
                           for phase, values in sorted(phases.items())}
                    for name, phases in sorted(
                        item["link_by_phase_by_rank"].items())},
                "work_by_rank": {
                    name: [[str(pipe), float(amount)] for pipe, amount in work]
                    for name, work in sorted(item["work_by_rank"].items())},
                "transport_by_rank": {
                    name: {phase: details.copy()
                           for phase, details in sorted(phases.items())}
                    for name, phases in sorted(
                        item.get("transport_by_rank", {}).items())},
                "transport_work_by_rank": {
                    name: [[str(pipe), float(amount)]
                           for pipe, amount in sorted(work.items())]
                    for name, work in sorted(
                        item.get("transport_work_by_rank", {}).items())},
                "transport_tx_bytes": float(item.get("transport_tx_bytes", 0.0)),
                "transport_rx_bytes": float(item.get("transport_rx_bytes", 0.0)),
                "transport_frames": int(item.get("transport_frames", 0)),
                "transport_edges": int(item.get("transport_edges", 0)),
                "total_edges": int(item.get("total_edges", 0)),
                "payload_edges": int(item.get("payload_edges", 0)),
                "count_edges": int(item.get("count_edges", 0)),
                "directed_edges": item["directed_edges"],
                "directed_frames": item["directed_frames"],
                "protocol_edges": item["protocol_edges"],
                "unresolved_edges": item["unresolved_edges"],
                "partial": list(item["partial"]),
            })
            if len(groups) >= NATIVE_GROUP_SUMMARY_LIMIT:
                break
        return groups
