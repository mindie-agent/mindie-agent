# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Finite direct-peer and full-mesh collective transport primitives.

[Role] Schedule explicitly selected independent remote-window peer messages on
  the existing topology and Engine, including asymmetric cross-DP cohorts and
  topology-declared full-mesh ReduceScatter/AllGather phases.
[Invariants] Each directed cell is routed and framed once. A declared mesh
  phase issues one equal payload to every directed peer concurrently behind a
  single physical phase startup; AllReduce keeps dependent ReduceScatter then
  AllGather phases, so its span is two peer services rather than 2*(W-1) ring
  rounds. A sender owns a declared finite number of outstanding slots. Missing
  chunk/startup/credit inputs remain unknowns, never fitted defaults. A slot is
  reused only after remote arrival. No peer waits for an unrelated prior peer's
  receive. Rank completion includes every required incoming and outgoing
  message.
[Timeouts & Locks] O(ranks * outstanding slots) in-flight state; bounded chunk
  count per message; virtual events.
[Side-Effect Policy] Engine tasks only; no I/O or hardware execution.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

from mindie_agent.sim.ir.total_values import JsonNull, JsonValue, Slot
from mindie_agent.sim.prediction.runtime.engine_types import TaskSubmissionFields
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware_links import MessageFlow

from ..communication import CommunicationWork, RoutedHop, RoutedMessage
from ..engine import Allocation
from .peer_traffic import PeerTraffic
from .ring_pairwise import (
    CollectivePlanOptions,
    PairwiseGroup,
    _joint_complete,
    _ready_by_rank,
    _RecipeValue,
)
from .ring_pairwise import (
    plan_options as collective_plan_options,
)
from .transport import (
    DEFAULT_MAX_PHYSICAL_CHUNKS,
    CollectiveTopologySpec,
    TopologySource,
    TransportOptions,
    _OnCompletion,
    chunk_count,
    chunk_size_at,
)

if TYPE_CHECKING:
    from mindie_agent.sim.schema.operators import OpSpec

    from ..engine import Engine, Event
    from ..runtime.stage import ProgramRuntime


US_PER_MS = 1000.0


def _nullable_json(value: int | float | str | None) -> JsonValue:
    return JsonNull.NULL if value is None else value


def _plan_options_to_wire(raw: CollectivePlanOptions) -> dict[str, JsonValue]:
    out: dict[str, JsonValue] = {}
    if "max_inflight_per_rank" in raw:
        out["max_inflight_per_rank"] = _nullable_json(raw["max_inflight_per_rank"])
    if "chunk_bytes" in raw:
        out["chunk_bytes"] = _nullable_json(raw["chunk_bytes"])
    if "hop_startup_us" in raw:
        out["hop_startup_us"] = raw["hop_startup_us"]
    if "receive_capacity_bytes" in raw:
        cap = raw["receive_capacity_bytes"]
        items = cap.items() if isinstance(cap, Mapping) else cap
        out["receive_capacity_bytes"] = [[int(rk), float(val)] for rk, val in items]
    if "receive_buffer_ids" in raw:
        bufs = raw["receive_buffer_ids"]
        items_b = bufs.items() if isinstance(bufs, Mapping) else bufs
        out["receive_buffer_ids"] = [[int(rk), str(val)] for rk, val in items_b]
    if "receive_capacity_bytes_per_peer" in raw:
        out["receive_capacity_bytes_per_peer"] = _nullable_json(raw["receive_capacity_bytes_per_peer"])
    if "receive_buffer_id" in raw:
        out["receive_buffer_id"] = _nullable_json(raw["receive_buffer_id"])
    if "max_physical_chunks" in raw:
        out["max_physical_chunks"] = raw["max_physical_chunks"]
    if "rail_id" in raw:
        out["rail_id"] = _nullable_json(raw["rail_id"])
    return out


def resolve_transport_options(recipe: _RecipeValue, op: OpSpec) -> TransportOptions:
    """Resolve the selected recipe's transport options once for all consumers."""
    raw = collective_plan_options(recipe, op)
    if "transport" in raw:
        return raw["transport"]
    return TransportOptions.from_mapping(_plan_options_to_wire(raw))


def validate_rail_id(rail_id: JsonValue | None) -> int | str | None:
    """Validate and normalize an optional fabric rail identifier."""
    if rail_id is None:
        return None
    if isinstance(rail_id, bool):
        raise ModelingError("direct_peer_rail_id_invalid")
    if isinstance(rail_id, int):
        if rail_id < 0:
            raise ModelingError("direct_peer_rail_id_invalid")
        return int(rail_id)
    if isinstance(rail_id, str):
        stripped = rail_id.strip()
        if stripped:
            return stripped
    raise ModelingError("direct_peer_rail_id_invalid")


def _require_positive_float(value: float, error_code: str) -> None:
    if isinstance(value, bool):
        raise ModelingError(error_code)
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise ModelingError(error_code)


def validate_direct_peer_options(
    *,
    rail_id: int | str | None,
    chunk_bytes: float | None,
    hop_startup_us: float,
    receive_buffer_id: str | None,
    receive_capacity_bytes_per_peer: float | None,
    max_inflight_per_rank: int | None = None,
    check_max_inflight: bool = False,
    max_physical_chunks: int | None = None,
    check_max_physical_chunks: bool = False,
    receive_capacity_bytes: tuple[tuple[int, float], ...] = (),
    receive_buffer_ids: tuple[tuple[int, str], ...] = (),
) -> int | str | None:
    """Validate shared direct-peer transport options and return normalized rail_id."""
    normalized_rail = validate_rail_id(rail_id)
    if check_max_inflight and max_inflight_per_rank is not None and (
        not isinstance(max_inflight_per_rank, int)
        or isinstance(max_inflight_per_rank, bool)
        or max_inflight_per_rank < 1
    ):
        raise ModelingError("direct_peer_window_requires_positive_integer")
    if check_max_physical_chunks and max_physical_chunks is not None and (
        isinstance(max_physical_chunks, bool)
        or not isinstance(max_physical_chunks, int)
        or max_physical_chunks < 1
    ):
        raise ModelingError("direct_peer_max_physical_chunks_requires_positive_integer")
    if chunk_bytes is not None:
        _require_positive_float(
            chunk_bytes, "direct_peer_chunk_bytes_requires_positive_number",
        )
    if (
        not isinstance(hop_startup_us, (int, float))
        or isinstance(hop_startup_us, bool)
        or not math.isfinite(float(hop_startup_us))
        or float(hop_startup_us) < 0
    ):
        raise ModelingError("direct_peer_hop_startup_requires_nonnegative_number")
    if receive_buffer_id is not None and not str(receive_buffer_id):
        raise ModelingError("direct_peer_receive_buffer_id_invalid")
    if receive_capacity_bytes_per_peer is not None:
        _require_positive_float(
            receive_capacity_bytes_per_peer,
            "direct_peer_receive_capacity_requires_positive_number",
        )
    for _rank, raw_cap in receive_capacity_bytes:
        _require_positive_float(
            raw_cap, "direct_peer_receive_capacity_requires_positive_number",
        )
    for _rank, raw_buf in receive_buffer_ids:
        if not str(raw_buf):
            raise ModelingError("direct_peer_receive_buffer_id_invalid")
    if receive_capacity_bytes_per_peer is not None and receive_capacity_bytes:
        raise ModelingError("direct_peer_receive_capacity_conflict")
    return normalized_rail


@dataclass(frozen=True)
class _DirectPeerGroupFields(PairwiseGroup):
    # None means the physical bound is the actual remote peer count: one
    # outstanding destination slot per peer, not a fitted vendor window.
    max_inflight_per_rank: int | None = None
    chunk_bytes: float | None = None
    hop_startup_us: float = 0.0
    receive_capacity_bytes_per_peer: float | None = None
    receive_buffer_id: str | None = None
    max_physical_chunks: int | None = DEFAULT_MAX_PHYSICAL_CHUNKS
    receive_capacity_bytes: tuple[tuple[int, float], ...] = ()
    receive_buffer_ids: tuple[tuple[int, str], ...] = ()
    rail_id: int | str | None = None


@dataclass(frozen=True, init=False)
class DirectPeerGroup(_DirectPeerGroupFields):
    def __init__(
        self, ranks: tuple[int, ...], volumes: tuple[tuple[int, float], ...], rounds: int,
        topology: CollectiveTopologySpec | TopologySource, peer_traffic: PeerTraffic | None = None,
        max_inflight_per_rank: int | None = None, chunk_bytes: float | None = None,
        hop_startup_us: float = 0.0, receive_capacity_bytes_per_peer: float | None = None,
        receive_buffer_id: str | None = None, max_physical_chunks: int | None = DEFAULT_MAX_PHYSICAL_CHUNKS,
        receive_capacity_bytes: tuple[tuple[int, float], ...] = (),
        receive_buffer_ids: tuple[tuple[int, str], ...] = (), rail_id: int | str | None = None,
    ) -> None:
        normalized_rail = validate_direct_peer_options(
            rail_id=rail_id, chunk_bytes=chunk_bytes, hop_startup_us=hop_startup_us,
            receive_buffer_id=receive_buffer_id, receive_capacity_bytes_per_peer=receive_capacity_bytes_per_peer,
            max_physical_chunks=max_physical_chunks, check_max_physical_chunks=True,
            receive_capacity_bytes=receive_capacity_bytes, receive_buffer_ids=receive_buffer_ids,
        )
        _DirectPeerGroupFields.__init__(
            self, ranks, volumes, rounds, CollectiveTopologySpec.snapshot(topology), peer_traffic,
            max_inflight_per_rank, chunk_bytes, hop_startup_us, receive_capacity_bytes_per_peer,
            receive_buffer_id, max_physical_chunks, receive_capacity_bytes, receive_buffer_ids, normalized_rail,
        )

    def _receive_pool_spec(self, source: int, destination: int) -> tuple[float | None, str | None]:
        rank_cap = next(
            (float(val) for r, val in self.receive_capacity_bytes if int(r) == destination),
            None,
        )
        rank_buf = next(
            (str(val) for r, val in self.receive_buffer_ids if int(r) == destination),
            None,
        )
        if rank_cap is not None:
            buf_id = rank_buf or self.receive_buffer_id or f"{self.topology.namespace}rank:{destination}"
            return rank_cap, f"transport:rx:{buf_id}"
        if self.receive_capacity_bytes_per_peer is not None:
            identity = (
                rank_buf
                or self.receive_buffer_id
                or f"{self.topology.namespace}peer:{source}>{destination}"
            )
            return float(self.receive_capacity_bytes_per_peer), f"transport:rx:{identity}"
        return None, None

    def start_participants(
        self, engine: Engine, name: str, ready_by_rank: Mapping[int, Event], *, owner: str = "",
        release_events: Mapping[int | tuple[int, int], Event | tuple[Event, ...] | list[Event]] | None = None,
    ) -> dict[int, Event]:
        initial = _ready_by_rank(self.ranks, ready_by_rank)
        count = len(self.ranks)
        if count <= 1:
            return initial
        chunked = bool(
            self.chunk_bytes is not None or self.hop_startup_us
            or self.receive_capacity_bytes
            or self.receive_capacity_bytes_per_peer is not None
            or release_events is not None
        )
        volumes = dict(self.volumes)
        peer = self.peer_traffic
        expected_receive = [0] * count
        for src in range(count):
            for dst in range(count):
                if src != dst and self._payload(src, dst, volumes, peer):
                    expected_receive[dst] += 1
        window = (self.max_inflight_per_rank if self.max_inflight_per_rank is not None
                  else max(1, count - 1))
        complete = {r: engine.future(f"{name}:rank{r}:complete") for r in self.ranks}
        issued = [0] * count
        outstanding = [0] * count
        received = [0] * count
        explicit_events: dict[tuple[int | str, int], tuple[Event, ...]] = {}
        release_cursor: dict[tuple[int, int], int] = {}
        if chunked:
            for key, value in (release_events or {}).items():
                events = tuple(value) if isinstance(value, (tuple, list)) else (value,)
                if isinstance(key, tuple):
                    explicit_events[(int(key[0]), int(key[1]))] = events
                else:
                    explicit_events[("dest", int(key))] = events

        def retire(index: int) -> None:
            if (issued[index] == count - 1 and not outstanding[index]
                    and received[index] == expected_receive[index]
                    and initial[self.ranks[index]].done):
                event = complete[self.ranks[index]]
                if not event.done:
                    engine.resolve(event)

        def finish_message(index: int, destination_index: int) -> None:
            outstanding[index] -= 1
            received[destination_index] += 1
            retire(destination_index)
            issue(index)

        def release_chunk(
            prefix: str, pair: tuple[int, int], allocation: Allocation | None, arrival: Event,
        ) -> None:
            _, destination = pair
            events = explicit_events.get(
                pair, explicit_events.get(("dest", destination), ()))
            explicit = pair in explicit_events or ("dest", destination) in explicit_events
            cursor = release_cursor.get(pair, 0)
            while cursor < len(events) and events[cursor].done:
                cursor += 1
            release_cursor[pair] = cursor
            if explicit and cursor >= len(events):
                return
            after = (arrival, events[cursor]) if cursor < len(events) else (arrival,)
            if allocation is not None:
                engine.submit(prefix + ":release", after=after, free=(allocation,), owner=owner)

        def issue(index: int) -> None:
            while issued[index] < count - 1 and outstanding[index] < window:
                offset = issued[index] + 1
                issued[index] += 1
                destination_index = (index + offset) % count
                payload = self._payload(index, destination_index, volumes, peer)
                if not payload:
                    continue
                outstanding[index] += 1
                source, destination = self.ranks[index], self.ranks[destination_index]
                if chunked:
                    pair = (source, destination)
                    has_explicit = pair in explicit_events or ("dest", destination) in explicit_events
                    self._start_peer_message(
                        engine, name, initial, owner, index, destination_index, payload,
                        release_chunk, finish_message, has_explicit_release=has_explicit,
                    )
                    continue
                prefix = f"{name}:rank{source}:peer{destination}"
                previous = engine.submit(
                    prefix + ":ready", after=(initial[source], initial[destination]),
                    owner=owner,
                    metadata=TaskSubmissionFields({"source_rank": source, "destination_rank": destination,
                              "transport_schedule": "direct_peer"}))
                for hop_index, hop in enumerate(self.topology.route_message(
                        MessageFlow(source, destination, payload, rail_id=Slot.of(self.rail_id) if self.rail_id is not None else Slot())).hops):
                    service = engine.submit(
                        f"{prefix}:hop{hop_index}:service",
                        hop.demand, after=(previous,), owner=owner, coupled=True)
                    previous = engine.submit(
                        f"{prefix}:hop{hop_index}:arrival", after=(service,),
                        latency=hop.latency_ms, owner=owner)
                def received_peer(_event: Event, s: int = index, d: int = destination_index) -> None:
                    finish_message(s, d)

                engine.submit(
                    prefix + ":received", after=(previous,), owner=owner,
                    on_complete=received_peer,
                    native_hook=True,
                )
            retire(index)

        for index, rank in enumerate(self.ranks):
            def ready_to_issue(_event: Event, i: int = index) -> None:
                issue(i)

            engine.submit(
                f"{name}:rank{rank}:entry", after=(initial[rank],), owner=owner,
                on_complete=ready_to_issue, native_hook=not chunked,
            )
        return complete

    def _start_peer_message(
        self, engine: Engine, name: str, initial: Mapping[int, Event], owner: str,
        index: int, destination_index: int, payload: float,
        release_chunk: Callable[[str, tuple[int, int], Allocation | None, Event], None],
        finish_message: Callable[[int, int], None], *, has_explicit_release: bool = False,
    ) -> None:
        """[Cohesive-Pipeline] Schedule one direct-peer collective chunk transfer across link resources."""
        source, destination = self.ranks[index], self.ranks[destination_index]
        prefix = f"{name}:rank{source}:peer{destination}"
        capacity, pool = self._receive_pool_spec(source, destination)
        total = chunk_count(float(payload), self.chunk_bytes)
        if (self.max_physical_chunks is not None
                and total > self.max_physical_chunks):
            raise ModelingError(
                "transport_chunk_expansion_unbounded:"
                f"{total}>{self.max_physical_chunks}")
        largest = chunk_size_at(float(payload), self.chunk_bytes, 0)
        if capacity is not None and largest > float(capacity) + 1e-9:
            raise ModelingError(
                "direct_peer_chunk_exceeds_receive_capacity:"
                f"{largest}>{capacity}")
        shared_pool = bool(
            self.receive_capacity_bytes
            or self.receive_buffer_ids
            or self.receive_buffer_id
        )
        atomic_message_credit = (
            pool is not None
            and capacity is not None
            and shared_pool
            and total > 1
            and has_explicit_release
            and float(payload) <= float(capacity) + 1e-9
        )
        if capacity is None or atomic_message_credit:
            chunk_window = None
        else:
            chunk_window = max(
                1, int(float(capacity) // largest + 1e-9))
        services: dict[int, list[Event]] = {}
        remaining = [total]
        arrived_chunks = [0]
        issued_chunks = [0]
        hop0_done = [0]
        pair = (source, destination)
        ready = engine.submit(
            prefix + ":ready", after=(initial[source], initial[destination]),
            owner=owner,
            metadata=TaskSubmissionFields({"source_rank": source, "destination_rank": destination,
                      "transport_schedule": "chunked_direct_peer",
                      "chunk_bytes": self.chunk_bytes if self.chunk_bytes is not None else JsonNull.NULL,
                      "receive_capacity_bytes_per_peer": (
                          self.receive_capacity_bytes_per_peer
                          if self.receive_capacity_bytes_per_peer is not None else JsonNull.NULL
                      ),
                      **({"receive_capacity_bytes": capacity}
                         if capacity is not None and self.receive_capacity_bytes
                         else {})}))
        if pool is not None and capacity is not None:
            if pool in engine.pools:
                if not math.isclose(
                        engine.pools[pool],
                        float(capacity),
                        rel_tol=1e-12, abs_tol=1e-9):
                    raise ModelingError(
                        f"direct_peer_receive_capacity_conflict:{pool}")
            else:
                engine.extend(pools={pool: float(capacity)})
        msg_allocation = None
        message_ready = ready
        if atomic_message_credit and pool is not None:
            msg_allocation = Allocation(
                f"{prefix}:credit", pool, float(payload), (0,))
            message_ready = engine.submit(
                f"{prefix}:grant", after=(ready,),
                acquire=(msg_allocation,), owner=owner)

        def arrived(event: Event, prefix: str, allocation: Allocation | None, hop_count: int) -> None:
            remaining[0] -= 1
            arrived_chunks[0] += 1
            if hop_count == 0:
                hop0_done[0] += 1
            if atomic_message_credit:
                if remaining[0] == 0:
                    release_chunk(prefix, pair, msg_allocation, event)
            else:
                release_chunk(prefix, pair, allocation, event)
            pump()
            if remaining[0]:
                return
            finish_message(index, destination_index)

        def on_hop0_done(chunk_index: int) -> None:
            hop0_done[0] += 1
            if chunk_index + 1 < total:
                pump()

        def schedule_chunk(chunk_index: int) -> None:
            useful = chunk_size_at(
                float(payload), self.chunk_bytes, chunk_index)
            chunk = self.topology.route_message(MessageFlow(
                source, destination, useful, rail_id=Slot.of(self.rail_id) if self.rail_id is not None else Slot())).hops
            dependencies = [message_ready]
            previous_services = services.get(chunk_index - 1)
            if previous_services is not None:
                dependencies.append(previous_services[0])
            allocation = None
            if pool is not None and not atomic_message_credit:
                allocation = Allocation(
                    f"{prefix}:chunk{chunk_index}:credit", pool,
                    useful, (0,))
                gate = engine.submit(
                    f"{prefix}:chunk{chunk_index}:grant",
                    after=tuple(dependencies), acquire=(allocation,),
                    owner=owner)
            else:
                gate = engine.submit(
                    f"{prefix}:chunk{chunk_index}:gate",
                    after=tuple(dependencies), owner=owner)
            previous = gate
            startup_ms = float(self.hop_startup_us) / US_PER_MS
            has_tx = False
            has_rx = False
            if chunk_index == 0 and startup_ms:
                route_resources = {
                    res for hop in chunk
                    for res in (hop.resource, *hop.additional_resources)
                }
                has_tx = any(
                    res.endswith(f":tx:port{source}") for res in route_resources)
                has_rx = any(
                    res.endswith(f":rx:port{destination}") for res in route_resources)
            def mark_sent(_event: Event) -> None:
                on_hop0_done(chunk_index)

            chunk_services: list[Event] = []
            for hop_index, hop in enumerate(chunk):
                dependencies = [previous]
                if previous_services is not None:
                    dependencies.append(previous_services[hop_index])
                if chunk_index == 0 and startup_ms:
                    if has_tx and hop_index == 0:
                        inject = engine.submit(
                            f"{prefix}:inject:startup",
                            after=tuple(dependencies),
                            latency=startup_ms,
                            owner=owner,
                            metadata=TaskSubmissionFields({"startup_boundary": "source_injection_once"}))
                        dependencies = [inject]
                    startup = engine.submit(
                        f"{prefix}:hop{hop_index}:startup",
                        after=tuple(dependencies),
                        latency=startup_ms,
                        owner=owner,
                        metadata=TaskSubmissionFields({"startup_boundary": "per_hop_protocol_once"}))
                    dependencies = [startup]
                completion: _OnCompletion = {"on_complete": mark_sent} if hop_index == 0 else {}
                service = engine.submit(
                    f"{prefix}:chunk{chunk_index}:hop{hop_index}:service",
                    hop.demand, after=tuple(dependencies), owner=owner,
                    coupled=True, native_hook=hop_index == 0,
                    **completion)
                arrival = engine.submit(
                    f"{prefix}:chunk{chunk_index}:hop{hop_index}:arrival",
                    after=(service,), latency=hop.latency_ms, owner=owner)
                chunk_services.append(service)
                previous = arrival
            if chunk_services:
                services[chunk_index] = chunk_services
            if chunk_index == 0 and startup_ms and has_rx:
                previous = engine.submit(
                    f"{prefix}:receive:startup", after=(previous,),
                    latency=startup_ms, owner=owner,
                    metadata=TaskSubmissionFields({"startup_boundary": "destination_receipt_once"}))
            hop_count = len(chunk)
            def chunk_arrived(event: Event) -> None:
                arrived(event, prefix, allocation, hop_count)

            engine.submit(
                f"{prefix}:chunk{chunk_index}:received", after=(previous,),
                owner=owner, native_hook=True, on_complete=chunk_arrived)

        def pump() -> None:
            if chunk_window is None:
                limit = min(total, hop0_done[0] + 1)
            else:
                limit = min(total, arrived_chunks[0] + chunk_window + 1)
            while issued_chunks[0] < limit:
                index_to_issue = issued_chunks[0]
                issued_chunks[0] += 1
                schedule_chunk(index_to_issue)
                if index_to_issue >= 2:
                    services.pop(index_to_issue - 2, None)

        pump()

    def _payload(
        self, source: int, destination: int, volumes: Mapping[int, float], peer: PeerTraffic | None,
    ) -> float:
        return (peer.payload(source, destination) if peer is not None
                else volumes[self.ranks[source]] / (len(self.ranks) - 1))


def _start_joint_ranks(
    plan: DirectMeshPlan | DirectMeshGroup | DirectMeshPhase,
    engine: ProgramRuntime, name: str, ready: Event, owner: str,
) -> Event:
    return _joint_complete(
        engine, name,
        plan.start_participants(
            engine, name, {rank: ready for rank in plan.ranks}, owner=owner,
        ).values(),
        ready, owner,
    )


@dataclass(frozen=True)
class _DirectMeshPhaseFields:
    ranks: tuple[int, ...]
    payload_bytes: float
    topology: CollectiveTopologySpec = field(repr=False)
    phase: str = "peer_phase"
    startup_ms: float = 0.0


@dataclass(frozen=True, init=False)
class DirectMeshPhase(_DirectMeshPhaseFields):
    """One full-mesh peer phase: every directed pair carries the same payload."""

    def __init__(
        self, ranks: tuple[int, ...], payload_bytes: float, topology: CollectiveTopologySpec | TopologySource,
        phase: str = "peer_phase", startup_ms: float = 0.0,
    ) -> None:
        _DirectMeshPhaseFields.__init__(
            self,
            ranks, payload_bytes, CollectiveTopologySpec.snapshot(topology), phase, startup_ms,
        )

    def message_flows(self) -> Iterator[MessageFlow]:
        if not self.payload_bytes or len(self.ranks) <= 1:
            return
        for source in self.ranks:
            for destination in self.ranks:
                if source != destination:
                    yield MessageFlow(source, destination, self.payload_bytes)

    def routed_messages(self) -> Iterator[RoutedMessage]:
        for flow in self.message_flows():
            yield self.topology.route_message(flow)

    def start_participants(
        self, engine: ProgramRuntime, name: str, ready_by_rank: Mapping[int, Event], *, owner: str = "",
    ) -> dict[int, Event]:
        initial = _ready_by_rank(self.ranks, ready_by_rank)
        if not self.payload_bytes or len(self.ranks) <= 1:
            return initial
        gate = engine.submit(
            f"{name}:startup", after=tuple({event: None for event in initial.values()}),
            latency=float(self.startup_ms), owner=owner,
            metadata=TaskSubmissionFields({"transport_schedule": "direct_mesh",
                      "phase": self.phase,
                      "directed_peer_phase": True}))
        received: dict[int, list[Event]] = {rank: [] for rank in self.ranks}
        for route in self.routed_messages():
            source, destination = route.flow.source, route.flow.destination
            prefix = f"{name}:rank{source}:peer{destination}"
            previous = engine.submit(
                prefix + ":ready", after=(gate,), owner=owner,
                metadata=TaskSubmissionFields({"source_rank": source, "destination_rank": destination,
                          "transport_schedule": "direct_mesh",
                          "phase": self.phase}))
            for hop_index, hop in enumerate(route.hops):
                service = engine.submit(
                    f"{prefix}:hop{hop_index}:service", hop.demand,
                    after=(previous,), owner=owner, coupled=True)
                previous = engine.submit(
                    f"{prefix}:hop{hop_index}:arrival", after=(service,),
                    latency=hop.latency_ms, owner=owner)
            received[source].append(previous)
            received[destination].append(previous)
        return {
            rank: (engine.submit(f"{name}:rank{rank}:complete",
                                 after=tuple(parts), owner=owner)
                   if parts else initial[rank])
            for rank, parts in received.items()
        }

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        return _start_joint_ranks(self, engine, name, ready, owner)


@dataclass(frozen=True)
class _DirectMeshGroupFields:
    ranks: tuple[int, ...]
    volumes: tuple[tuple[int, float], ...]
    phases: tuple[DirectMeshPhase, ...]
    topology: CollectiveTopologySpec = field(repr=False)


@dataclass(frozen=True, init=False)
class DirectMeshGroup(_DirectMeshGroupFields):
    """A topology-declared full mesh with dependent physical phases."""

    def __init__(
        self, ranks: tuple[int, ...], volumes: tuple[tuple[int, float], ...],
        phases: tuple[DirectMeshPhase, ...], topology: CollectiveTopologySpec | TopologySource,
    ) -> None:
        _DirectMeshGroupFields.__init__(
            self,
            ranks, volumes, phases, CollectiveTopologySpec.snapshot(topology),
        )

    def phase(self, name: str) -> DirectMeshPhase:
        for phase in self.phases:
            if phase.phase == name:
                return phase
        raise ModelingError(f"direct_mesh_phase_unknown:{name}")

    def start_participants(
        self, engine: ProgramRuntime, name: str, ready_by_rank: Mapping[int, Event], *, owner: str = "",
    ) -> dict[int, Event]:
        events = _ready_by_rank(self.ranks, ready_by_rank)
        for index, phase in enumerate(self.phases):
            events = phase.start_participants(
                engine, f"{name}:phase{index}", events, owner=owner)
        return events

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        return _start_joint_ranks(self, engine, name, ready, owner)


@dataclass(frozen=True)
class DirectMeshPlanPhase:
    """Executable view of one named phase across every declared mesh group."""

    plan: DirectMeshPlan = field(repr=False)
    phase: str = "peer_phase"

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        parts = [
            group.phase(self.phase).start(
                engine, f"{name}:group{index}", ready, owner=owner)
            for index, group in enumerate(self.plan.groups)
            if len(group.ranks) > 1
        ]
        if not parts:
            return ready
        return engine.submit(f"{name}:complete", after=tuple(parts),
                             owner=owner)


@dataclass(frozen=True)
class DirectMeshPlan:
    """Dependent ReduceScatter/AllGather phases over declared directed pairs."""

    family: str
    groups: tuple[DirectMeshGroup, ...]
    #: Marks the plan consumed by the topology collective recipe.
    mesh_algorithm: ClassVar[str] = "direct_mesh"

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(sorted({rank for group in self.groups
                             for rank in group.ranks}))

    @property
    def phase_names(self) -> tuple[str, ...]:
        return (tuple(phase.phase for phase in self.groups[0].phases)
                if self.groups else ())

    def phase_program(self, name: str) -> DirectMeshPlanPhase:
        for group in self.groups:
            group.phase(name)
        return DirectMeshPlanPhase(self, name)

    def start_participants(
        self, engine: ProgramRuntime, name: str, ready_by_rank: Mapping[int, Event], *, owner: str = "",
    ) -> dict[int, Event]:
        _ready_by_rank(self.ranks, ready_by_rank)
        events: dict[int, Event] = {}
        for index, group in enumerate(self.groups):
            part = group.start_participants(
                engine, f"{name}:group{index}",
                {rank: ready_by_rank[rank] for rank in group.ranks},
                owner=owner)
            overlap = set(events) & set(part)
            if overlap:
                raise ModelingError(
                    "direct_mesh_collective_rank_accounted_twice:"
                    + ",".join(map(str, sorted(overlap))))
            events.update(part)
        if set(events) != set(self.ranks):
            raise ModelingError("direct_mesh_collective_group_completion_missing")
        return events

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        return _start_joint_ranks(self, engine, name, ready, owner)

    @staticmethod
    def _accumulate_hop_resources(
        hop: RoutedHop, useful: dict[str, float], wire: dict[str, float],
        transactions: dict[str, int | None], frames: dict[str, tuple[int, int] | None],
    ) -> None:
        for resource in hop.demand:
            useful[resource] = useful.get(resource, 0.0) + hop.useful_bytes
            wire[resource] = wire.get(resource, 0.0) + hop.wire_bytes
            previous_tx = transactions.get(resource, 0)
            if hop.transactions is None or previous_tx is None:
                transactions[resource] = None
            else:
                transactions[resource] = previous_tx + hop.transactions
            if resource not in frames:
                frames[resource] = hop.transaction_frame
            elif frames[resource] != hop.transaction_frame:
                frames[resource] = None

    def accounting(self) -> CommunicationWork:
        """Physical wire of the selected phases, with no aggregate setup term."""
        useful_by_rank: dict[int, float] = {}
        useful: dict[str, float] = {}
        wire: dict[str, float] = {}
        transactions: dict[str, int | None] = {}
        frames: dict[str, tuple[int, int] | None] = {}
        messages, routed_useful, physical_wire = 0, 0.0, 0.0
        max_path_latency = 0.0
        for group in self.groups:
            for rank, volume in group.volumes:
                useful_by_rank[rank] = useful_by_rank.get(rank, 0.0) + volume
            for phase in group.phases:
                for route in phase.routed_messages():
                    messages += 1
                    path_latency = 0.0
                    for hop in route.hops:
                        routed_useful += hop.useful_bytes
                        physical_wire += hop.wire_bytes
                        self._accumulate_hop_resources(
                            hop, useful, wire, transactions, frames
                        )
                        path_latency += hop.latency_ms
                    max_path_latency = max(max_path_latency, path_latency)
        uniform_frames = {
            resource: frame for resource, frame in frames.items()
            if frame is not None
        }
        return CommunicationWork(
            useful_by_rank, useful, wire, transactions, uniform_frames, messages,
            0.0, routed_useful, physical_wire, max_path_latency)

    def wire_by_resource(self) -> dict[str, float]:
        return dict(self.accounting().wire_by_resource)

    def validate_path_model(self, path_model: str | None) -> None:
        if path_model not in {"direct", None}:
            raise ModelingError(
                f"direct_mesh_collective_path_model_unsupported:{path_model}")
        for group in self.groups:
            for phase in group.phases:
                for route in phase.routed_messages():
                    if len(route.hops) != 1:
                        raise ModelingError(
                            "direct_mesh_collective_requires_one_hop_peer")


__all__ = (
    "DirectMeshGroup",
    "DirectMeshPhase",
    "DirectMeshPlan",
    "DirectMeshPlanPhase",
    "DirectPeerGroup",
    "US_PER_MS",
    "resolve_transport_options",
    "validate_direct_peer_options",
    "validate_rail_id",
)
