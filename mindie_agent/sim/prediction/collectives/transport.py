# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Chunked flow framing, receive-credit pools and directed transport execution.

[Role]
  Frame logical point-to-point flows into bounded physical chunks, track
  receiver-credit residency on the shared Engine, and compute shared vs
  isolated transport lower bounds without mutating topology declarations.

[Invariants]
  * Chunk framing never enlarges a declared chunk to fit a task cap; exceeding
    ``max_physical_chunks`` raises ``transport_chunk_expansion_unbounded``.
  * Receive slots are real Engine pools acquired only after both endpoints are
    ready.

[Timeouts & Locks]
  Bounded chunk count and lazy ``ChunkSequence`` indexing; no threads, sleeps,
  locks or I/O.

[Side-Effect Policy]
  Submits tasks and pools only to the caller-supplied Engine.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NotRequired, Protocol, TypedDict, overload, runtime_checkable

from mindie_agent.core.memo_scope import _bounded_lru_cache
from mindie_agent.sim.prediction.runtime.contracts import EventCallback
from mindie_agent.sim.prediction.runtime.engine_types import (
    Allocation,
    Resource,
    TaskSubmissionFields,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.hardware_links import (
    DEFAULT_MAX_PHYSICAL_CHUNKS as DEFAULT_MAX_PHYSICAL_CHUNKS,
)
from mindie_agent.sim.schema.hardware_links import Link, MessageFlow
from mindie_agent.sim.schema.hardware_links import TransportOptions as TransportOptions
from mindie_agent.sim.schema.parallel import ParallelSpec

from ..communication import CommunicationWork, RoutedMessage

if TYPE_CHECKING:
    from ..engine import Engine, Event


class _OnCompletion(TypedDict, total=False):
    on_complete: EventCallback


MS_PER_S = 1000.0
BOTTLENECK_ABS_TOL = 1e-15


class TopologySource(Protocol):
    """Build and query physical routes from frozen machine and placement inputs."""

    machine: Hardware
    parallel: ParallelSpec
    namespace: str

    def __init__(self, machine: Hardware, parallel: ParallelSpec, namespace: str = "") -> None: ...

    def route(self, source: int, destination: int, *, rail_id: int | str | None = None) -> tuple[tuple[str, int, int], ...]: ...

    def route_message(self, flow: MessageFlow) -> RoutedMessage: ...

    def transport_plan(
        self, flows: Sequence[MessageFlow], *, chunk_bytes: float | None,
        hop_startup_us: float, receive_capacity_bytes: Mapping[int, float] | None,
        receive_buffer_id: Mapping[int, str] | None, max_physical_chunks: int | None,
    ) -> TransportPlan: ...

    def resources(self) -> Sequence[Resource]: ...

    def _work_with_capacity(
        self, work: CommunicationWork, *, extra_rates: Mapping[str, float] | None = None,
    ) -> CommunicationWork: ...


@runtime_checkable
class FabricTopologySource(Protocol):
    """Route connector traffic over explicitly placed cluster endpoints."""

    @property
    def namespace(self) -> str: ...

    @property
    def link(self) -> Link: ...

    @property
    def nodes(self) -> Mapping[int, int]: ...

    @property
    def legacy_link_name(self) -> str | None: ...

    @property
    def rank_endpoints(self) -> Mapping[int, tuple[float | None, str | None]]: ...

    def __init__(
        self, link: Link, nodes: Mapping[int, int], *, legacy_link_name: str | None = None,
        rank_endpoints: tuple[tuple[int, float | None, str | None], ...] = (),
    ) -> None: ...

    def route_message(self, flow: MessageFlow) -> RoutedMessage: ...

    def cuts(
        self, source: int, destination: int, rail: int | str | None = None,
    ) -> Mapping[str, float]: ...


@dataclass(frozen=True, slots=True)
class CollectiveTopologySpec:
    """Physical inputs needed to route and account for an already lowered collective."""

    machine: Hardware
    parallel: ParallelSpec
    namespace: str
    topology_type: type[TopologySource] = field(repr=False)

    @classmethod
    def snapshot(cls, topology: TopologySource | CollectiveTopologySpec) -> CollectiveTopologySpec:
        if isinstance(topology, CollectiveTopologySpec):
            return topology
        return cls(topology.machine, topology.parallel, topology.namespace, type(topology))

    def route(self, source: int, destination: int, *, rail_id: int | str | None = None) -> tuple[tuple[str, int, int], ...]:
        return _routing_topology(self).route(source, destination, rail_id=rail_id)

    def route_message(self, flow: MessageFlow) -> RoutedMessage:
        return _routing_topology(self).route_message(flow)

    def transport_plan(
        self, flows: Sequence[MessageFlow], *, chunk_bytes: float | None,
        hop_startup_us: float, receive_capacity_bytes: Mapping[int, float] | None,
        receive_buffer_id: Mapping[int, str] | None, max_physical_chunks: int | None,
    ) -> TransportPlan:
        return _routing_topology(self).transport_plan(
            flows, chunk_bytes=chunk_bytes, hop_startup_us=hop_startup_us,
            receive_capacity_bytes=receive_capacity_bytes, receive_buffer_id=receive_buffer_id,
            max_physical_chunks=max_physical_chunks,
        )

    def resources(self) -> Sequence[Resource]:
        return _routing_topology(self).resources()

    def _work_with_capacity(
        self, work: CommunicationWork, *, extra_rates: Mapping[str, float] | None = None,
    ) -> CommunicationWork:
        return _routing_topology(self)._work_with_capacity(work, extra_rates=extra_rates)


_ROUTING_TOPOLOGY_CACHE_SIZE = 8


@_bounded_lru_cache(maxsize=_ROUTING_TOPOLOGY_CACHE_SIZE)
def _routing_topology(spec: CollectiveTopologySpec) -> TopologySource:
    return spec.topology_type(spec.machine, spec.parallel, spec.namespace)


@dataclass(frozen=True, slots=True)
class FabricTopologySpec:
    """Frozen connector routing inputs, including endpoint and link capacities."""

    link: Link
    nodes: tuple[tuple[int, int], ...]
    legacy_link_name: str | None
    rank_endpoints: tuple[tuple[int, float | None, str | None], ...]
    namespace: str
    topology_type: type[FabricTopologySource] = field(repr=False)

    @classmethod
    def snapshot(cls, topology: FabricTopologySource) -> FabricTopologySpec:
        return cls(
            topology.link,
            tuple(sorted(topology.nodes.items())),
            topology.legacy_link_name,
            tuple((rank, rate, endpoint) for rank, (rate, endpoint) in sorted(topology.rank_endpoints.items())),
            topology.namespace,
            type(topology),
        )

    def route_message(self, flow: MessageFlow) -> RoutedMessage:
        return _fabric_routing_topology(self).route_message(flow)

    def cuts(
        self, source: int, destination: int, rail: int | str | None = None,
    ) -> Mapping[str, float]:
        return _fabric_routing_topology(self).cuts(source, destination, rail)


@_bounded_lru_cache(maxsize=_ROUTING_TOPOLOGY_CACHE_SIZE)
def _fabric_routing_topology(spec: FabricTopologySpec) -> FabricTopologySource:
    return spec.topology_type(
        spec.link, dict(spec.nodes), legacy_link_name=spec.legacy_link_name,
        rank_endpoints=spec.rank_endpoints,
    )


TransportTopologySpec = CollectiveTopologySpec | FabricTopologySpec


def _snapshot_transport_topology(
    topology: TransportTopologySpec | TopologySource | FabricTopologySource,
) -> TransportTopologySpec:
    if isinstance(topology, (CollectiveTopologySpec, FabricTopologySpec)):
        return topology
    if isinstance(topology, FabricTopologySource):
        return FabricTopologySpec.snapshot(topology)
    return CollectiveTopologySpec.snapshot(topology)


def _transport_ready(required: Iterable[int], ready_by_rank: Mapping[int, Event]) -> dict[int, Event]:
    """Exact participant coverage; a transport never invents a ready event."""
    expected, supplied = set(required), set(ready_by_rank)
    if expected != supplied:
        missing = ",".join(map(str, sorted(expected - supplied)))
        unexpected = ",".join(map(str, sorted(supplied - expected)))
        raise ModelingError(
            f"transport_ready_coverage_mismatch:missing={missing}:"
            f"unexpected={unexpected}")
    return {rank: ready_by_rank[rank] for rank in sorted(expected)}


def chunk_sizes(payload: float, chunk_bytes: float | None,
                max_physical_chunks: int | None = DEFAULT_MAX_PHYSICAL_CHUNKS) -> tuple[float, ...]:
    """Split a payload into the declared physical chunks, or fail explicitly."""
    if not payload:
        return ()
    if chunk_bytes is None or float(chunk_bytes) >= float(payload):
        return (float(payload),)
    size = float(chunk_bytes)
    count = max(1, math.ceil(float(payload) / size - 1e-12))
    if max_physical_chunks is not None:
        if (isinstance(max_physical_chunks, bool)
                or not isinstance(max_physical_chunks, int)
                or max_physical_chunks < 1):
            raise ModelingError(
                f"chunk_max_physical_chunks_invalid:{max_physical_chunks}")
        if count > max_physical_chunks:
            raise ModelingError(
                "transport_chunk_expansion_unbounded:"
                f"{count}>{max_physical_chunks}")
    remaining, result = float(payload), []
    while remaining > 1e-9:
        current = min(size, remaining)
        result.append(current)
        remaining -= current
    return tuple(result)


def chunk_count(payload: float, chunk_bytes: float | None) -> int:
    """Number of physical frames without materializing their tuple."""
    if not payload:
        return 0
    if chunk_bytes is None or float(chunk_bytes) >= float(payload):
        return 1
    return max(1, math.ceil(float(payload) / float(chunk_bytes) - 1e-12))


def chunk_size_at(payload: float, chunk_bytes: float | None, index: int) -> float:
    """One physical frame size, including the tail, in O(1)."""
    total = float(payload)
    count = chunk_count(total, chunk_bytes)
    if not 0 <= index < count:
        raise IndexError(index)
    if chunk_bytes is None or float(chunk_bytes) >= total:
        return total
    size = float(chunk_bytes)
    if index == count - 1:
        return total - size * (count - 1)
    return size


@dataclass(frozen=True)
class _ChunkSequenceFields:
    topology: TransportTopologySpec = field(repr=False)
    flow: MessageFlow
    chunk_bytes: float | None
    max_physical_chunks: int | None = DEFAULT_MAX_PHYSICAL_CHUNKS


@dataclass(frozen=True, init=False)
class ChunkSequence(_ChunkSequenceFields, Sequence[RoutedMessage]):
    """Lazy physical frames for one logical flow."""

    def __init__(
        self,
        topology: TransportTopologySpec | TopologySource | FabricTopologySource,
        flow: MessageFlow, chunk_bytes: float | None,
        max_physical_chunks: int | None = DEFAULT_MAX_PHYSICAL_CHUNKS,
    ) -> None:
        _ChunkSequenceFields.__init__(
            self,
            _snapshot_transport_topology(topology), flow, chunk_bytes, max_physical_chunks,
        )

    def __len__(self) -> int:
        if self.flow.messages <= 0:
            return 0
        per_message = chunk_count(self.flow.payload_bytes, self.chunk_bytes)
        count = per_message * self.flow.messages
        if self.max_physical_chunks is not None and count > self.max_physical_chunks:
            raise ModelingError(
                "transport_chunk_expansion_unbounded:"
                f"{count}>{self.max_physical_chunks}")
        return count

    @overload
    def __getitem__(self, index: int) -> RoutedMessage: ...

    @overload
    def __getitem__(self, index: slice[int | None, int | None, int | None]) -> Sequence[RoutedMessage]: ...

    def __getitem__(
        self, index: int | slice[int | None, int | None, int | None],
    ) -> RoutedMessage | Sequence[RoutedMessage]:
        total = len(self)
        if not isinstance(index, int):
            raise TypeError("chunk sequence requires an integer index")
        if index < 0:
            index += total
        if not 0 <= index < total:
            raise IndexError(index)
        per_message = chunk_count(self.flow.payload_bytes, self.chunk_bytes)
        chunk_index = index % per_message
        size = chunk_size_at(
            self.flow.payload_bytes, self.chunk_bytes, chunk_index)
        return self.topology.route_message(MessageFlow(
            self.flow.source, self.flow.destination, size, 1,
            rail_id=self.flow.rail_id))


@dataclass(frozen=True)
class FlowPath:
    """One logical message and its already-framed transfer chunks."""

    flow: MessageFlow
    chunks: Sequence[RoutedMessage]

    @property
    def useful_bytes(self) -> float:
        return float(self.flow.useful_bytes)

    @property
    def hop_count(self) -> int:
        return len(self.chunks[0].hops) if self.chunks else 0


class _TransportStats(TypedDict):
    chunks: int
    credit_waits: int
    credit_wait_ms: defaultdict[int, float]
    resident: defaultdict[int, float]
    peak_resident: defaultdict[int, float]
    peak_granted: defaultdict[int, float]
    resident_byte_us: defaultdict[int, float]
    last_resident_change: dict[int, float]
    active_chunks: NotRequired[int]
    peak_active_chunks: NotRequired[int]
    peak_active_by_flow: NotRequired[dict[int, int]]


class _FlowBound(TypedDict):
    source: int
    destination: int
    isolated_service_ms: float
    service_bytes: float
    hops: int


class _TransportBound(TypedDict):
    service_ms: float
    bottleneck_resources: tuple[str, ...]
    bottleneck_resource_work_bytes: dict[str, float]
    shared_resource_work_bytes: float
    endpoint_bottleneck_work_bytes: float
    capacity_work_bytes: float
    per_flow_isolated_ms: list[_FlowBound]
    path_startup_us: float
    boundary: str


class _FlowReport(TypedDict):
    source: int
    destination: int
    useful_bytes: float
    chunks: int
    hops: int
    complete_ms: float | None


class _TransportReport(TypedDict):
    boundary: str
    flows: list[_FlowReport]
    span_ms: float
    duration_ms: float
    started_ms: float
    service_lower_bound_ms: float
    per_flow_isolated_service_ms: list[_FlowBound]
    path_startup_us: float
    hop_startup_boundary: str
    shared_resource_work_bytes: float
    endpoint_bottleneck_work_bytes: float
    bottleneck_resource_work_bytes: dict[str, float]
    capacity_work_bytes: float
    bottleneck_resources: tuple[str, ...]
    chunks: int
    active_chunks_at_end: int
    peak_active_chunks: int
    peak_active_chunks_by_flow: dict[int, int]
    credit_waits: int
    receiver_capacity_bytes: dict[int, float]
    receiver_buffer_ids: dict[int, str]
    receiver_reserved_peak_bytes: dict[int, float]
    receiver_resident_peak_bytes: dict[int, float]
    receiver_resident_bytes_at_end: dict[int, float]
    receiver_resident_byte_us: dict[int, float]
    residency_window_ms: float
    receiver_mean_resident_bytes: dict[str, float]
    credit_wait_ms: dict[int, float]
    service_vs_span: str
    unknowns: dict[str, str]


class TransportRun:
    """Live completion/credit state for one :class:`TransportPlan` start."""

    def __init__(
        self, plan: TransportPlan, completions: Iterable[Event], stats: _TransportStats,
        started_ms: float, send_completions: Iterable[Event] = (),
    ) -> None:
        self.plan = plan
        self.completions = tuple(completions)
        self.send_completions = tuple(send_completions) if send_completions else tuple(completions)
        self._stats = stats
        self.started_ms = started_ms

    def report(self) -> _TransportReport:
        stats = self._stats
        times = {path.flow: event.time for path, event in
                 zip(self.plan.flows, self.completions, strict=True)}
        complete = [value for value in times.values() if value is not None]
        span_ms = max(complete) if complete else self.started_ms
        duration = max(0.0, span_ms - self.started_ms)
        bound = self.plan.lower_bound()
        resident = stats["resident"]
        peak = stats["peak_resident"]
        byte_us = dict(stats["resident_byte_us"])
        residency_end = max(
            [span_ms, *stats["last_resident_change"].values()])
        residency_window = max(0.0, residency_end - self.started_ms)
        for destination, amount in resident.items():
            byte_us[destination] = byte_us.get(destination, 0.0) + max(
                0.0, span_ms - stats["last_resident_change"].get(
                    destination, self.started_ms)) * MS_PER_S * amount
        return {
            "boundary": "directed_flow_transport",
            "flows": [
                {
                    "source": path.flow.source,
                    "destination": path.flow.destination,
                    "useful_bytes": path.flow.useful_bytes,
                    "chunks": len(path.chunks),
                    "hops": path.hop_count,
                    "complete_ms": event.time,
                }
                for path, event in zip(self.plan.flows, self.completions, strict=True)
            ],
            "span_ms": span_ms,
            "duration_ms": duration,
            "started_ms": self.started_ms,
            "service_lower_bound_ms": bound["service_ms"],
            "per_flow_isolated_service_ms": bound["per_flow_isolated_ms"],
            "path_startup_us": bound["path_startup_us"],
            "hop_startup_boundary": (
                "first_chunk_each_hop_once" if self.plan.hop_startup_us
                else "not_declared"),
            "shared_resource_work_bytes": bound["shared_resource_work_bytes"],
            "endpoint_bottleneck_work_bytes": bound["endpoint_bottleneck_work_bytes"],
            "bottleneck_resource_work_bytes": bound[
                "bottleneck_resource_work_bytes"],
            "capacity_work_bytes": bound["capacity_work_bytes"],
            "bottleneck_resources": bound["bottleneck_resources"],
            "chunks": stats["chunks"],
            "active_chunks_at_end": stats.get("active_chunks", 0),
            "peak_active_chunks": stats.get("peak_active_chunks", 0),
            "peak_active_chunks_by_flow": {
                int(index): value for index, value in
                stats.get("peak_active_by_flow", {}).items()},
            "credit_waits": stats["credit_waits"],
            "receiver_capacity_bytes": dict(self.plan.receive_capacity),
            "receiver_buffer_ids": {
                int(rank): value for rank, value in self.plan.receive_buffer_ids},
            "receiver_reserved_peak_bytes": {
                int(key): value for key, value in stats["peak_granted"].items()},
            "receiver_resident_peak_bytes": {
                int(key): value for key, value in peak.items()},
            "receiver_resident_bytes_at_end": {
                int(key): value for key, value in resident.items()},
            "receiver_resident_byte_us": {
                int(key): value for key, value in byte_us.items()},
            "residency_window_ms": residency_window,
            "receiver_mean_resident_bytes": ({
                str(dest): (value / (residency_window * MS_PER_S)
                            if residency_window else 0.0)
                for dest, value in byte_us.items()}),
            "credit_wait_ms": {
                int(key): value for key, value in stats["credit_wait_ms"].items()},
            "service_vs_span": "lower_bound_excludes_credit_waits_and_endpoint_pipeline",
            "unknowns": dict(self.plan.unknowns),
        }


class _ResourceWork(TypedDict):
    useful: dict[str, float]
    wire: dict[str, float]
    transactions: dict[str, int]
    frames: dict[str, tuple[int, int]]


@dataclass(frozen=True, slots=True)
class _TransportUnknown:
    name: str
    reason: str


@dataclass(frozen=True)
class _TransportPlanFields:
    topology: TransportTopologySpec = field(repr=False)
    flows: tuple[FlowPath, ...]
    chunk_bytes: float | None = None
    max_physical_chunks: int | None = DEFAULT_MAX_PHYSICAL_CHUNKS
    receive_capacity: tuple[tuple[int, float], ...] = ()
    receive_buffer_ids: tuple[tuple[int, str], ...] = ()
    hop_startup_us: float = 0.0
    unknown_fields: tuple[_TransportUnknown, ...] = ()


@dataclass(frozen=True, init=False)
class TransportPlan(_TransportPlanFields):
    """Chunk-pipelined directed flows over one declared physical topology."""

    def __init__(
        self, topology: TransportTopologySpec | TopologySource | FabricTopologySource,
        flows: tuple[FlowPath, ...],
        chunk_bytes: float | None = None, max_physical_chunks: int | None = DEFAULT_MAX_PHYSICAL_CHUNKS,
        receive_capacity: tuple[tuple[int, float], ...] = (), receive_buffer_ids: tuple[tuple[int, str], ...] = (),
        hop_startup_us: float = 0.0, unknowns: tuple[tuple[str, str], ...] | None = None,
        *, unknown_fields: tuple[_TransportUnknown, ...] = (),
    ) -> None:
        if unknowns is not None:
            unknown_fields = tuple(_TransportUnknown(name, reason) for name, reason in unknowns)
        _TransportPlanFields.__init__(
            self,
            _snapshot_transport_topology(topology), flows, chunk_bytes, max_physical_chunks,
            receive_capacity, receive_buffer_ids, hop_startup_us, unknown_fields,
        )

    @property
    def unknowns(self) -> tuple[tuple[str, str], ...]:
        return tuple((row.name, row.reason) for row in self.unknown_fields)

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(sorted({path.flow.source for path in self.flows}
                            | {path.flow.destination for path in self.flows}))

    def resources(self) -> tuple[Resource, ...]:
        """Topology links/ports; endpoint_rates already bind these resources."""
        if isinstance(self.topology, FabricTopologySpec):
            rates: dict[str, float] = {}
            for path in self.flows:
                flow = path.flow
                rail = flow.rail_id.value if flow.rail_id.present else None
                rates.update(self.topology.cuts(flow.source, flow.destination, rail))
            return tuple(Resource(name, rate, "bytes") for name, rate in rates.items())
        return tuple(self.topology.resources())

    def _capacity(self, destination: int) -> float | None:
        for rank, value in self.receive_capacity:
            if rank == destination:
                return value
        return None

    def _buffer_id(self, destination: int) -> str:
        for rank, value in self.receive_buffer_ids:
            if rank == destination:
                return value
        return f"{self.topology.namespace}rank:{destination}"

    def _port_stages(self, path: FlowPath) -> int:
        """Source injection + link hops + destination receipt for one path."""
        if not path.chunks:
            return 0
        source, destination = path.flow.source, path.flow.destination
        names = {
            name
            for hop in path.chunks[0].hops
            for name in (hop.resource, *hop.additional_resources)
        }
        return (path.hop_count
                + int(any(name.endswith(f":tx:port{source}") for name in names))
                + int(any(name.endswith(f":rx:port{destination}") for name in names)))

    @property
    def stage_count(self) -> int:
        """Maximum route-stage count across flows."""
        return max((self._port_stages(path) for path in self.flows), default=0)

    def resource_work(self) -> _ResourceWork:
        """Return useful, wire and transaction totals per capacity resource."""
        useful: defaultdict[str, float] = defaultdict(float)
        wire: defaultdict[str, float] = defaultdict(float)
        transactions: defaultdict[str, int] = defaultdict(int)
        frames: dict[str, tuple[int, int]] = {}
        for path in self.flows:
            for chunk in path.chunks:
                for hop in chunk.hops:
                    useful[hop.resource] += hop.useful_bytes
                    wire[hop.resource] += hop.wire_bytes
                    for name in hop.additional_resources:
                        useful[name] += hop.useful_bytes
                        wire[name] += hop.wire_bytes
                    if hop.transactions is not None:
                        transactions[hop.resource] += hop.transactions
                    if hop.transaction_frame is not None:
                        frames[hop.resource] = hop.transaction_frame
        return {
            "useful": dict(useful), "wire": dict(wire),
            "transactions": dict(transactions), "frames": frames,
        }

    def lower_bound(self) -> _TransportBound:
        """Aggregate shared-resource bound and per-flow isolated bounds."""
        rates = {resource.name: resource.rate for resource in self.resources()}
        work = self.resource_work()
        wire = work["wire"]
        service = max((amount / rates[name] for name, amount in wire.items()
                       if name in rates), default=0.0)
        bottleneck = tuple(sorted(
            name for name, amount in wire.items()
            if name in rates and math.isclose(
                amount / rates[name], service,
                rel_tol=1e-12, abs_tol=BOTTLENECK_ABS_TOL)))
        per_flow: list[_FlowBound] = []
        for path in self.flows:
            flow_wire: defaultdict[str, float] = defaultdict(float)
            for chunk in path.chunks:
                for hop in chunk.hops:
                    flow_wire[hop.resource] += hop.wire_bytes
                    for name in hop.additional_resources:
                        flow_wire[name] += hop.wire_bytes
            isolated = max((amount / rates[name]
                            for name, amount in flow_wire.items() if name in rates),
                           default=0.0)
            per_flow.append({
                "source": path.flow.source,
                "destination": path.flow.destination,
                "isolated_service_ms": isolated,
                "service_bytes": sum(flow_wire.values()),
                "hops": path.hop_count,
            })
        path_startup = max(
            (self._port_stages(path) * float(self.hop_startup_us)
             for path in self.flows),
            default=0.0)
        endpoint_names = {
            name for name in bottleneck
            if ":tx:port" in name or ":rx:port" in name or "endpoint:" in name
        }
        link_bottlenecks = tuple(
            name for name in bottleneck if name not in endpoint_names)
        return {
            "service_ms": service,
            "bottleneck_resources": bottleneck,
            "bottleneck_resource_work_bytes": {
                name: wire[name] for name in bottleneck},
            "shared_resource_work_bytes": sum(
                wire[name] for name in
                (link_bottlenecks if link_bottlenecks else bottleneck)),
            "endpoint_bottleneck_work_bytes": sum(
                wire[name] for name in endpoint_names),
            "capacity_work_bytes": sum(wire.values()),
            "per_flow_isolated_ms": per_flow,
            "path_startup_us": path_startup,
            "boundary": "aggregate_resource_work_excludes_startup_and_waits",
        }

    def _flow_ports(self, path: FlowPath) -> tuple[bool, bool]:
        if not path.chunks:
            return False, False
        names = {
            name
            for hop in path.chunks[0].hops
            for name in (hop.resource, *hop.additional_resources)
        }
        source, destination = path.flow.source, path.flow.destination
        return (any(name.endswith(f":tx:port{source}") for name in names),
                any(name.endswith(f":rx:port{destination}") for name in names))

    def _ensure_receive_pool(self, engine: Engine, destination: int) -> str | None:
        for rank, capacity in self.receive_capacity:
            if rank != destination:
                continue
            if capacity <= 0:
                raise ModelingError(
                    f"transport_receive_capacity_zero:{destination}")
            pool = f"transport:rx:{self._buffer_id(destination)}"
            if pool in engine.pools:
                if not math.isclose(engine.pools[pool], capacity,
                                    rel_tol=1e-12, abs_tol=1e-9):
                    raise ModelingError(
                        f"transport_receive_capacity_conflict:{destination}:"
                        f"{engine.pools[pool]}!={capacity}")
            else:
                engine.extend(pools={pool: capacity})
            return pool
        return None

    def start(
        self, engine: Engine, name: str, ready_by_rank: Mapping[int, Event], *,
        release_events: Mapping[int, Event | tuple[Event, ...] | list[Event]] | None = None,
        owner: str = "", start_ms: float | None = None,
    ) -> TransportRun:
        """[Cohesive-Pipeline] Submit physical chunks with per-ready admission and Engine credits."""
        required = self.ranks
        initial = _transport_ready(required, ready_by_rank)
        releases: dict[int, tuple[Event, ...]] = {}
        for rank, value in (release_events or {}).items():
            releases[int(rank)] = tuple(value) if isinstance(value, (tuple, list)) else (value,)
        completions = [engine.future(f"{name}:flow{index}:complete") for index in range(len(self.flows))]
        send_completions = [
            engine.future(f"{name}:flow{index}:send_complete") for index in range(len(self.flows))
        ]
        stats: _TransportStats = {
            "chunks": 0, "credit_waits": 0,
            "credit_wait_ms": defaultdict(float),
            "resident": defaultdict(float),
            "peak_resident": defaultdict(float),
            "peak_granted": defaultdict(float),
            "resident_byte_us": defaultdict(float),
            "last_resident_change": {},
        }
        started = (min((initial[rank].time or 0.0 for rank in required), default=0.0)
                   if start_ms is None else float(start_ms))
        for path in self.flows:
            stats["last_resident_change"].setdefault(path.flow.destination, started)
        pools = {destination: self._ensure_receive_pool(engine, destination)
                 for destination, _ in self.receive_capacity}
        expected = [len(path.chunks) for path in self.flows]
        arrived_count = [0] * len(self.flows)
        completed = [False] * len(self.flows)
        service_events: list[dict[int, tuple[Event, ...]]] = [{} for _ in self.flows]
        release_cursor: defaultdict[int, int] = defaultdict(int)
        issued = [0] * len(self.flows)
        hop0_done = [0] * len(self.flows)
        active = [0] * len(self.flows)
        stats["active_chunks"] = 0
        stats["peak_active_chunks"] = 0
        stats["peak_active_by_flow"] = {}
        window: list[int | None] = []
        for path in self.flows:
            if not path.chunks:
                window.append(0)
                continue
            capacity = self._capacity(path.flow.destination)
            if capacity is None:
                window.append(None)
            else:
                largest = chunk_size_at(path.flow.payload_bytes, self.chunk_bytes, 0)
                window.append(max(1, int(float(capacity) // largest + 1e-9)))

        def note_residency(destination: int, now: float) -> None:
            last = stats["last_resident_change"].get(destination, started)
            delta = max(0.0, float(now) - float(last))
            stats["resident_byte_us"][destination] += delta * MS_PER_S * stats["resident"][destination]
            stats["last_resident_change"][destination] = now
            current = stats["resident"][destination]
            if current > stats["peak_resident"][destination]:
                stats["peak_resident"][destination] = current

        def add_resident(destination: int, useful: float, now: float) -> None:
            note_residency(destination, now)
            stats["resident"][destination] += useful
            note_residency(destination, now)

        def remove_resident(destination: int, useful: float, now: float) -> None:
            note_residency(destination, now)
            stats["resident"][destination] = max(
                0.0, stats["resident"][destination] - useful)
            note_residency(destination, now)

        def complete_flow(flow_index: int) -> None:
            if completed[flow_index]:
                return
            completed[flow_index] = True
            send_event = send_completions[flow_index]
            if not send_event.done:
                engine.resolve(send_event)
            event = completions[flow_index]
            if not event.done:
                engine.resolve(event)

        def arrived(
            flow_index: int, destination: int, useful: float, prefix: str,
            allocation: Allocation | None, received_event: Event,
        ) -> None:
            add_resident(destination, useful, engine.now)
            arrived_count[flow_index] += 1
            active[flow_index] -= 1
            stats["active_chunks"] -= 1
            if self.flows[flow_index].hop_count == 0:
                hop0_done[flow_index] += 1
            schedule_release(prefix, destination, useful, received_event, allocation)
            pump(flow_index)
            if arrived_count[flow_index] == expected[flow_index]:
                complete_flow(flow_index)

        def track_grant(destination: int, source_event: Event, destination_event: Event) -> None:
            pool = pools.get(destination)
            if pool is None:
                return
            granted = engine.allocated.get(pool, 0.0)
            if granted > stats["peak_granted"][destination]:
                stats["peak_granted"][destination] = granted
            ready_at = max(source_event.time or 0.0, destination_event.time or 0.0)
            wait = max(0.0, engine.now - ready_at)
            if wait > 1e-12:
                stats["credit_waits"] += 1
                if wait > stats["credit_wait_ms"][destination]:
                    stats["credit_wait_ms"][destination] = wait

        def schedule_release(
            prefix: str, destination: int, useful: float, arrival: Event, allocation: Allocation | None,
        ) -> None:
            events = releases.get(destination, ())
            explicit = destination in releases
            cursor = release_cursor[destination]
            while cursor < len(events) and events[cursor].done:
                cursor += 1
            release_cursor[destination] = cursor
            if explicit and cursor >= len(events):
                return
            after = [arrival]
            if cursor < len(events):
                after.append(events[cursor])
            def callback(_event: Event) -> None:
                remove_resident(destination, useful, engine.now)

            engine.submit(
                prefix + ":release", after=tuple(after),
                free=(allocation,) if allocation is not None else (),
                owner=owner, on_complete=callback,
            )

        def on_hop0_done(flow_index: int, chunk_index: int) -> None:
            hop0_done[flow_index] += 1
            if chunk_index + 1 >= expected[flow_index]:
                send_event = send_completions[flow_index]
                if not send_event.done:
                    engine.resolve(send_event)
            else:
                pump(flow_index)

        def issue_chunk(flow_index: int, chunk_index: int) -> None:
            self._issue_chunk(
                engine, name, owner, flow_index, chunk_index, initial, pools,
                service_events, expected, active, stats, track_grant, on_hop0_done,
                arrived)

        def pump(flow_index: int) -> None:
            if expected[flow_index] == 0:
                return
            flow_window = window[flow_index]
            if flow_window is None:
                limit = min(expected[flow_index], hop0_done[flow_index] + 1)
            else:
                limit = min(expected[flow_index],
                            arrived_count[flow_index] + flow_window + 1)
            while issued[flow_index] < limit:
                chunk_index = issued[flow_index]
                issued[flow_index] += 1
                issue_chunk(flow_index, chunk_index)

        for flow_index, path in enumerate(self.flows):
            if not path.chunks:
                def complete_empty(_event: Event, fi: int = flow_index) -> None:
                    complete_flow(fi)

                engine.submit(
                    f"{name}:flow{flow_index}:empty",
                    after=(initial[path.flow.source], initial[path.flow.destination]),
                    owner=owner, on_complete=complete_empty)
                continue
            pump(flow_index)

        return TransportRun(self, completions, stats, started, send_completions)

    def _issue_chunk(
        self, engine: Engine, name: str, owner: str, flow_index: int, chunk_index: int,
        initial: Mapping[int, Event], pools: Mapping[int, str | None],
        service_events: list[dict[int, tuple[Event, ...]]], expected: list[int], active: list[int],
        stats: _TransportStats, track_grant: Callable[[int, Event, Event], None],
        on_hop0_done: Callable[[int, int], None],
        arrived: Callable[[int, int, float, str, Allocation | None, Event], None],
    ) -> None:
        path = self.flows[flow_index]
        chunk = path.chunks[chunk_index]
        destination = path.flow.destination
        useful = float(chunk.flow.useful_bytes)
        prefix = f"{name}:flow{flow_index}:chunk{chunk_index}"
        previous_services = service_events[flow_index].get(
            chunk_index - 1) if chunk_index else None
        dependencies = [initial[path.flow.source], initial[destination]]
        if previous_services:
            dependencies.append(previous_services[0])
        allocation = None
        pool = pools.get(destination)
        if pool is not None:
            allocation = Allocation(
                prefix + ":credit", pool, useful, (0,))
            def granted(_event: Event) -> None:
                track_grant(destination, initial[path.flow.source], initial[destination])

            grant = engine.submit(
                prefix + ":grant", after=tuple(dependencies),
                acquire=(allocation,), owner=owner, on_complete=granted)
            dependencies = [grant]
        else:
            dependencies = [engine.submit(
                prefix + ":gate", after=tuple(dependencies), owner=owner)]
        has_tx, has_rx = self._flow_ports(path)
        per_message = chunk_count(path.flow.payload_bytes, self.chunk_bytes)
        message_chunk_index = (
            chunk_index % per_message if per_message > 0 else chunk_index
        )
        previous = dependencies[0]
        chunk_service: list[Event] = []

        def mark_sent(_event: Event) -> None:
            on_hop0_done(flow_index, chunk_index)

        for hop_index, hop in enumerate(chunk.hops):
            hop_dependencies = [previous]
            if previous_services:
                hop_dependencies.append(previous_services[hop_index])
            startup = float(self.hop_startup_us)
            if message_chunk_index == 0 and startup:
                if has_tx and hop_index == 0:
                    gate = engine.submit(
                        prefix + ":inject:startup",
                        after=tuple(hop_dependencies),
                        latency=startup / MS_PER_S, owner=owner,
                        metadata=TaskSubmissionFields({"startup_boundary": "source_injection_once"}))
                    hop_dependencies = [gate]
                gate = engine.submit(
                    prefix + f":hop{hop_index}:startup",
                    after=tuple(hop_dependencies),
                    latency=startup / MS_PER_S, owner=owner,
                    metadata=TaskSubmissionFields({"startup_boundary": "per_hop_protocol_once"}))
                hop_dependencies = [gate]
            completion: _OnCompletion = {"on_complete": mark_sent} if hop_index == 0 else {}
            service = engine.submit(
                prefix + f":hop{hop_index}:service", hop.demand,
                after=tuple(hop_dependencies), owner=owner, coupled=True,
                native_hook=hop_index == 0,
                **completion)
            arrival = engine.submit(
                prefix + f":hop{hop_index}:arrival", after=(service,),
                latency=hop.latency_ms, owner=owner)
            chunk_service.append(service)
            previous = arrival
        service_events[flow_index][chunk_index] = tuple(chunk_service)
        if chunk_index >= 2:
            service_events[flow_index].pop(chunk_index - 2, None)
        if message_chunk_index == 0 and float(self.hop_startup_us) and has_rx:
            previous = engine.submit(
                prefix + ":receive:startup", after=(previous,),
                latency=float(self.hop_startup_us) / MS_PER_S, owner=owner,
                metadata=TaskSubmissionFields({"startup_boundary": "destination_receipt_once"}))
        def received(event: Event) -> None:
            arrived(flow_index, destination, useful, prefix, allocation, event)

        engine.submit(
            prefix + ":received", after=(previous,), owner=owner,
            native_hook=True, on_complete=received)
        active[flow_index] += 1
        stats["active_chunks"] += 1
        if stats["active_chunks"] > stats["peak_active_chunks"]:
            stats["peak_active_chunks"] = stats["active_chunks"]
        by_flow = stats["peak_active_by_flow"]
        by_flow[flow_index] = max(by_flow.get(flow_index, 0),
                                  active[flow_index])
        stats["chunks"] += 1
