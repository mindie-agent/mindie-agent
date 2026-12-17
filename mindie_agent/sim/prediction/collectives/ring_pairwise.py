# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bounded ring and pairwise collective transport on the common engine.

[Role]
  Execute declared allreduce, reduce-scatter, allgather and alltoall transport
  rounds, including complete cross-DP cohorts.

[Invariants]
  * A rank's next send follows its own prior first-hop service and its own
    prior receive; peer sends are not serialized by a collective-wide barrier.
  * Every hop is routed and framed once by ``Topology.route_message``, then
    served, propagated and forwarded causally.
  * Empty traffic consumes no wire bytes or latency.

[Timeouts & Locks]
  Virtual events; O(ranks) counters plus actual in-flight messages. Pairwise
  rounds are generated lazily rather than retained.

[Side-Effect Policy]
  Submits tasks to the caller's Engine; no runtime dispatch or external I/O.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    ClassVar,
    Protocol,
    TypeAlias,
    TypedDict,
    TypeVar,
    runtime_checkable,
)

from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.runtime.engine_types import TaskSubmissionFields
from mindie_agent.sim.prediction.values.iteration_work import (
    is_structural_iteration_node,
    iteration_resource_work,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware_links import MessageFlow, TransportOptions

from ..communication import CommunicationWork, RoutedHop, RoutedMessage
from .peer_traffic import PeerTraffic
from .transport import CollectiveTopologySpec, TopologySource, _OnCompletion

_CollectiveOp: TypeAlias = LogicalOpNode | PhysicalKernelOp

_P2P_FAMILIES = frozenset({
    "p2p", "pp_p2p", "p2p_send_recv", "hcom_send", "hcom_send_", "hcom_receive_",
    "hcom_recv_", "hcclsend", "hcclrecv", "hcclsendrecv", "send_recv",
    "send", "recv", "cache_transfer", "state_publish", "state_transfer",
})
_COLLECTIVE_FAMILY_ALIASES = MappingProxyType({
    "all_reduce": "allreduce", "tp_allreduce": "allreduce", "tp_all_reduce": "allreduce",
    "hcclallreduce": "allreduce", "hccl_allreduce": "allreduce",
    "reducescatter": "reduce_scatter", "tp_reduce_scatter": "reduce_scatter",
    "sp_reduce_scatter": "reduce_scatter", "hcclreducescatter": "reduce_scatter",
    "hccl_reduce_scatter": "reduce_scatter",
    "all_gather": "allgather", "tp_allgather": "allgather", "sp_allgather": "allgather",
    "hcclallgather": "allgather", "hccl_allgather": "allgather",
    "all_to_all": "alltoall", "hcclalltoall": "alltoall",
    "all_to_all_v": "alltoallv", "hcclalltoallv": "alltoallv",
})


def _canonical_collective_family(raw: str, *, collapse_p2p: bool = False) -> str:
    token = raw.strip().lower()
    if collapse_p2p and token in _P2P_FAMILIES:
        return "p2p"
    mapped = _COLLECTIVE_FAMILY_ALIASES.get(token)
    return mapped if mapped is not None else token


def _collective_semantics(op: _CollectiveOp) -> CollectiveSemantics | None:
    if op.semantics.present:
        match op.semantics.value:
            case CollectiveSemantics() as sem:
                return sem
            case _:
                return None
    return None


def _physical_collective_spec(op: PhysicalKernelOp) -> CollectiveKernelSpec | None:
    match op.spec:
        case CollectiveKernelSpec() as spec:
            return spec
        case _:
            return None


def _physical_family(op: PhysicalKernelOp) -> str:
    spec = _physical_collective_spec(op)
    return spec.collective if spec is not None else op.family


def _collective_family_of(op: _CollectiveOp) -> str:
    sem = _collective_semantics(op)
    if sem is not None:
        return sem.collective_kind
    if isinstance(op, PhysicalKernelOp):
        return _physical_family(op)
    if op.sharding.collective.present:
        return op.sharding.collective.value
    return op.semantic_kind


def _physical_dtype(op: PhysicalKernelOp) -> str | None:
    spec = _physical_collective_spec(op)
    if spec is not None:
        return spec.dtype.value
    if op.outputs:
        return op.outputs[0].dtype.value
    return op.inputs[0].dtype.value if op.inputs else None


def _logical_port_dtype(op: LogicalOpNode) -> str | None:
    if op.logical_outputs:
        return op.logical_outputs[0].dtype.value
    if op.logical_inputs:
        return op.logical_inputs[0].dtype.value
    for geom in (*op.ports.tensor_outputs, *op.ports.tensor_inputs):
        if geom.dtype.present:
            return geom.dtype.value.value
    return None


def _collective_dtype(op: _CollectiveOp) -> str | None:
    if isinstance(op, PhysicalKernelOp):
        return _physical_dtype(op)
    dt = op.quant.comm_dtype if op.quant.comm_dtype.present else op.quant.payload_dtype
    if dt.present:
        return dt.value.value
    return _logical_port_dtype(op)


def _collective_declared_hbm_bytes(op: _CollectiveOp) -> float:
    if isinstance(op, PhysicalKernelOp) or is_structural_iteration_node(op):
        return 0.0
    rw = op.execution.lowering.resource_work
    if rw.present:
        return float(rw.value.total_hbm_bytes)
    if op.execution.memory.cert_hbm_bytes.present:
        return float(op.execution.memory.cert_hbm_bytes.value)
    return iteration_resource_work(op).total_hbm_bytes

if TYPE_CHECKING:
    from ..engine import Engine, Event
    from ..program.stages import KernelProgram
    from ..runtime.stage import Program, ProgramRuntime

    class _CollectiveProgram(Program, Protocol):
        def validate_path_model(self, path_model: str, /) -> None: ...

    class _CollectiveRecipeContext(Protocol):
        @property
        def native_work(self) -> Mapping[str, float]: ...

        @property
        def minimum_ms(self) -> float: ...

        @property
        def collective_plan(self) -> Callable[[], _CollectiveProgram] | None: ...


_EngineT = TypeVar("_EngineT", contravariant=True)


class _ParticipantGroup(Protocol[_EngineT]):
    @property
    def ranks(self) -> tuple[int, ...]: ...

    def start_participants(
        self, engine: _EngineT, name: str, ready_by_rank: Mapping[int, Event], *, owner: str = "",
    ) -> dict[int, Event]: ...


class _MessageGroup(Protocol):
    @property
    def messages(self) -> tuple[RoutedMessage, ...]: ...


class CollectivePlanOptions(TypedDict, total=False):
    max_inflight_per_rank: int | None
    chunk_bytes: int | None
    hop_startup_us: float
    receive_capacity_bytes: Mapping[int, float] | tuple[tuple[int, float], ...]
    receive_buffer_ids: Mapping[int, str] | tuple[tuple[int, str], ...]
    receive_capacity_bytes_per_peer: float | None
    receive_buffer_id: str | None
    max_physical_chunks: int
    rail_id: str | int | None
    transport: TransportOptions


@runtime_checkable
class _PlanOptionsSource(Protocol):
    @property
    def plan_options(
        self,
    ) -> CollectivePlanOptions | Callable[[_CollectiveOp], CollectivePlanOptions]: ...


@runtime_checkable
class _GroupRailSource(Protocol):
    @property
    def rail_id(self) -> int | str | None: ...


_RecipeValue = TypeVar("_RecipeValue")


def plan_options(recipe: _RecipeValue, op: _CollectiveOp) -> CollectivePlanOptions:
    """A source template may derive its finite peer window from group geometry."""
    if not isinstance(recipe, _PlanOptionsSource):
        return {}
    value = recipe.plan_options
    return value(op) if callable(value) else value


def _ready_by_rank(ranks: tuple[int, ...], ready_by_rank: Mapping[int, Event]) -> dict[int, Event]:
    """Require exact event coverage before a joint schedule submits any work."""
    required, supplied = set(ranks), set(ready_by_rank)
    if required != supplied:
        missing = ",".join(map(str, sorted(required - supplied)))
        unexpected = ",".join(map(str, sorted(supplied - required)))
        raise ModelingError(
            f"collective_ready_coverage_mismatch:missing={missing}:"
            f"unexpected={unexpected}")
    return {rank: ready_by_rank[rank] for rank in ranks}


def _joint_complete(engine: ProgramRuntime, name: str, events: Iterable[Event], ready: Event, owner: str) -> Event:
    return engine.submit(name + ":complete", after=tuple(events) or (ready,),
                         owner=owner)


def _start_plan_groups(
    groups: Iterable[_ParticipantGroup[_EngineT]],
    ranks: tuple[int, ...],
    engine: _EngineT,
    name: str,
    ready_by_rank: Mapping[int, Event],
    *,
    owner: str,
    error_prefix: str,
) -> dict[int, Event]:
    _ready_by_rank(ranks, ready_by_rank)
    events: dict[int, Event] = {}
    for index, group in enumerate(groups):
        part = group.start_participants(
            engine, f"{name}:group{index}",
            {rank: ready_by_rank[rank] for rank in group.ranks}, owner=owner,
        )
        overlap = set(events) & set(part)
        if overlap:
            raise ModelingError(f"{error_prefix}_rank_accounted_twice:" + ",".join(map(str, sorted(overlap))))
        events.update(part)
    if set(events) != set(ranks):
        raise ModelingError(f"{error_prefix}_group_completion_missing")
    return events


def _validate_direct_messages(groups: Iterable[_MessageGroup], path_model: str, error_prefix: str) -> None:
    if path_model not in {"direct", "store_forward"}:
        raise ModelingError(f"{error_prefix}_path_model_unsupported:{path_model}")
    if path_model == "direct" and any(len(message.hops) != 1 for group in groups for message in group.messages):
        raise ModelingError(f"{error_prefix}_multihop_requires_store_forward_declaration")


def _accumulate_hop_resources(
    hop: RoutedHop,
    useful: dict[str, float],
    wire: dict[str, float],
    transactions: dict[str, int | None],
    frames: dict[str, tuple[int, int] | None],
) -> None:
    for resource in hop.demand:
        useful[resource] = (useful[resource] + hop.useful_bytes) if resource in useful else hop.useful_bytes
        wire[resource] = (wire[resource] + hop.wire_bytes) if resource in wire else hop.wire_bytes
        existing_tx = transactions.get(resource)
        if resource not in transactions:
            transactions[resource] = hop.transactions
        elif hop.transactions is None or existing_tx is None:
            transactions[resource] = None
        else:
            transactions[resource] = existing_tx + hop.transactions
        if resource not in frames:
            frames[resource] = hop.transaction_frame
        elif frames[resource] != hop.transaction_frame:
            frames[resource] = None


def _lower_transport_collective(
    context: _CollectiveRecipeContext, *, stage_name: str, path_model: str, error_prefix: str, empty_without_link: bool,
) -> KernelProgram:
    from ..program.stages import KernelProgram, Stage

    if any(amount for role, amount in context.native_work.items() if role != "link"):
        raise ModelingError(f"{error_prefix}_requires_transport_only_work")
    if path_model not in {"direct", "store_forward"}:
        raise ModelingError(f"{error_prefix}_path_model_unsupported:{path_model}")
    has_link = bool(context.native_work["link"]) if "link" in context.native_work else False
    if context.collective_plan is None:
        if not has_link:
            return KernelProgram((), minimum_ms=context.minimum_ms)
        raise ModelingError(f"{error_prefix}_requires_bound_topology")
    if empty_without_link and not has_link:
        return KernelProgram((), minimum_ms=context.minimum_ms)
    plan = context.collective_plan()
    plan.validate_path_model(path_model)
    return KernelProgram((Stage(stage_name, program=Slot.of(plan)),), minimum_ms=context.minimum_ms)


@dataclass(frozen=True)
class RingGroup:
    ranks: tuple[int, ...]
    rounds: int
    messages: tuple[RoutedMessage, ...]

    def start(self, engine: Engine, name: str, ready: Event, *, owner: str = "") -> Event:
        events = self.start_participants(
            engine, name, {rank: ready for rank in self.ranks}, owner=owner)
        return _joint_complete(engine, name, events.values(), ready, owner)

    def start_participants(
        self, engine: Engine, name: str, ready_by_rank: Mapping[int, Event], *, owner: str = "",
    ) -> dict[int, Event]:
        """Per-rank receive-forward completion without a collective-wide gate."""
        initial = _ready_by_rank(self.ranks, ready_by_rank)
        if not self.ranks:
            return {}
        if self.rounds <= 0 or not self.messages or not any(
                message.flow.useful_bytes for message in self.messages):
            return initial
        count = len(self.ranks)
        if len(self.messages) != count or len(set(self.ranks)) != count:
            raise ModelingError("ring_collective_message_rank_count_invalid")
        complete = {rank: engine.future(f"{name}:rank{rank}:complete")
                    for rank in self.ranks}
        issued = [-1] * count
        sent = [-1] * count
        received = [-1] * count
        sends = [initial[rank] for rank in self.ranks]
        arrivals = [initial[rank] for rank in self.ranks]

        def retire(index: int) -> None:
            event = complete[self.ranks[index]]
            predecessor = (index - 1) % count
            if (sent[index] >= self.rounds - 1
                    and received[predecessor] >= self.rounds - 1 and not event.done):
                engine.resolve(event)

        def issue(index: int) -> None:
            next_round = issued[index] + 1
            predecessor = (index - 1) % count
            if (next_round >= self.rounds or sent[index] < next_round - 1
                    or received[predecessor] < next_round - 1):
                return
            issued[index] = next_round
            message = self.messages[index]
            prefix = f"{name}:rank{self.ranks[index]}:round{next_round}"
            dependencies = ((initial[self.ranks[index]],
                             initial[message.flow.destination])
                            if next_round == 0
                            else (sends[index], arrivals[predecessor]))
            previous = engine.submit(
                prefix + ":ready", after=dependencies,
                owner=owner, metadata=TaskSubmissionFields({"source_rank": message.flow.source,
                                       "destination_rank": message.flow.destination,
                                       "round": next_round}),
            )

            def transmitted(event: Event) -> None:
                sent[index] = next_round
                sends[index] = event
                retire(index)
                issue(index)

            for hop_index, hop in enumerate(message.hops):
                completion: _OnCompletion = {"on_complete": transmitted} if hop_index == 0 else {}
                service = engine.submit(
                    f"{prefix}:hop{hop_index}:service", hop.demand,
                    after=(previous,), owner=owner, coupled=True,
                    native_hook=hop_index == 0, **completion,
                )
                previous = engine.submit(
                    f"{prefix}:hop{hop_index}:arrival", after=(service,),
                    latency=hop.latency_ms, owner=owner,
                )

            def arrived(event: Event) -> None:
                received[index] = next_round
                arrivals[index] = event
                receiver = (index + 1) % count
                retire(receiver)
                issue(receiver)

            engine.submit(prefix + ":received", after=(previous,), on_complete=arrived,
                          owner=owner, native_hook=True)

        for index in range(count):
            issue(index)
        return complete


@dataclass(frozen=True)
class RingPlan:
    family: str
    groups: tuple[RingGroup, ...]

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(sorted({rank for group in self.groups for rank in group.ranks}))

    def start(self, engine: Engine, name: str, ready: Event, *, owner: str = "") -> Event:
        events = self.start_participants(
            engine, name, {rank: ready for rank in self.ranks}, owner=owner)
        return _joint_complete(engine, name, events.values(), ready, owner)

    def start_participants(
        self, engine: Engine, name: str, ready_by_rank: Mapping[int, Event], *, owner: str = "",
    ) -> dict[int, Event]:
        return _start_plan_groups(self.groups, self.ranks, engine, name, ready_by_rank, owner=owner, error_prefix="ring_collective")

    def validate_path_model(self, path_model: str) -> None:
        _validate_direct_messages(self.groups, path_model, "ring_collective")


@dataclass(frozen=True)
class _PairwiseGroupFields:
    ranks: tuple[int, ...]
    volumes: tuple[tuple[int, float], ...]
    rounds: int
    topology: CollectiveTopologySpec = field(repr=False)
    peer_traffic: PeerTraffic | None = field(default=None, repr=False)


@dataclass(frozen=True, init=False)
class PairwiseGroup(_PairwiseGroupFields):
    """Causal alltoall rounds with uniform totals or explicit directed cells."""

    def __init__(
        self, ranks: tuple[int, ...], volumes: tuple[tuple[int, float], ...], rounds: int,
        topology: CollectiveTopologySpec | TopologySource, peer_traffic: PeerTraffic | None = None,
    ) -> None:
        _PairwiseGroupFields.__init__(
            self,
            ranks, volumes, rounds, CollectiveTopologySpec.snapshot(topology), peer_traffic,
        )

    def start(self, engine: Engine, name: str, ready: Event, *, owner: str = "") -> Event:
        events = self.start_participants(
            engine, name, {rank: ready for rank in self.ranks}, owner=owner)
        return _joint_complete(engine, name, events.values(), ready, owner)

    def start_participants(
        self, engine: Engine, name: str, ready_by_rank: Mapping[int, Event], *, owner: str = "",
    ) -> dict[int, Event]:
        initial = _ready_by_rank(self.ranks, ready_by_rank)
        if not self.ranks:
            return {}
        if self.rounds != max(len(self.ranks) - 1, 0):
            raise ModelingError(
                "pairwise_collective_round_count_conflicts_with_schedule")
        volumes = dict(self.volumes)
        if set(volumes) != set(self.ranks):
            raise ModelingError("pairwise_collective_volume_rank_count_invalid")
        if self.peer_traffic is not None:
            if self.peer_traffic.size != len(self.ranks):
                raise ModelingError(
                    "pairwise_collective_peer_group_size_mismatch")
            for index, rank in enumerate(self.ranks):
                total = self.peer_traffic.row_total(index)
                if not math.isclose(
                        total, volumes[rank], abs_tol=1e-9, rel_tol=1e-12):
                    raise ModelingError(
                        f"pairwise_collective_peer_row_total_mismatch:{rank}")
        if not self.rounds or not any(volumes.values()):
            return initial
        count, rounds = len(self.ranks), self.rounds
        complete = {rank: engine.future(f"{name}:rank{rank}:complete")
                    for rank in self.ranks}
        sent_count = [0] * count
        expected_receive = [0] * count
        send_busy = [False] * count
        next_round = [0] * count
        last_send = [initial[rank] for rank in self.ranks]
        received = [initial[rank] for rank in self.ranks]
        pending: list[dict[int, Event]] = [{} for _ in range(count)]

        def retire(index: int) -> None:
            if sent_count[index] == rounds and expected_receive[index] == rounds:
                event = complete[self.ranks[index]]
                if not event.done:
                    engine.resolve(event)

        def deliver(index: int, round_index: int, event: Event) -> None:
            """Advance a receiver by contiguous rounds; buffer only early arrivals."""
            if round_index < expected_receive[index]:
                raise ModelingError("pairwise_collective_receive_round_regressed")
            if round_index > expected_receive[index]:
                if round_index in pending[index]:
                    raise ModelingError("pairwise_collective_receive_round_duplicate")
                pending[index][round_index] = event
                return
            while True:
                received[index] = event
                expected_receive[index] += 1
                retire(index)
                issue(index)
                following = expected_receive[index]
                next_arrival = pending[index].pop(following, None)
                if next_arrival is None:
                    return
                event = next_arrival

        def issue(index: int) -> None:
            round_index = next_round[index]
            if round_index >= rounds or send_busy[index]:
                return
            if (round_index and (sent_count[index] < round_index
                                 or expected_receive[index] < round_index)):
                return
            send_busy[index] = True
            next_round[index] = round_index + 1
            source = self.ranks[index]
            destination_index = (index + round_index + 1) % count
            destination = self.ranks[destination_index]
            payload = (self.peer_traffic.payload(index, destination_index)
                       if self.peer_traffic is not None
                       else volumes[source] / rounds)
            dependencies = [initial[source]]
            if payload:
                dependencies.append(initial[destination])
            if round_index:
                dependencies.extend((last_send[index], received[index]))
            prefix = f"{name}:rank{source}:round{round_index}"

            def arrived(event: Event) -> None:
                deliver(destination_index, round_index, event)

            def dispatched(event: Event) -> None:
                if not payload:
                    last_send[index] = event
                    sent_count[index] += 1
                    send_busy[index] = False
                    retire(index)
                    issue(index)
                    engine.submit(
                        prefix + ":received",
                        after=(event, initial[destination]),
                        on_complete=arrived,
                        owner=owner, native_hook=True)
                    return
                message = self.topology.route_message(MessageFlow(
                    source, destination, payload))
                previous = event

                def sent(event: Event) -> None:
                    last_send[index] = event
                    sent_count[index] += 1
                    send_busy[index] = False
                    retire(index)
                    issue(index)

                for hop_index, hop in enumerate(message.hops):
                    completion: _OnCompletion = {"on_complete": sent} if hop_index == 0 else {}
                    service = engine.submit(
                        f"{prefix}:hop{hop_index}:service",
                        hop.demand, after=(previous,),
                        owner=owner, coupled=True,
                        native_hook=hop_index == 0, **completion,
                    )
                    previous = engine.submit(
                        f"{prefix}:hop{hop_index}:arrival", after=(service,),
                        latency=hop.latency_ms, owner=owner,
                    )

                engine.submit(
                    prefix + ":received",
                    after=(previous, initial[destination]),
                    on_complete=arrived,
                    owner=owner, native_hook=True)

            engine.submit(
                prefix + ":ready", after=tuple(dependencies), owner=owner,
                metadata=TaskSubmissionFields({"source_rank": source, "destination_rank": destination,
                          "round": round_index}),
                on_complete=dispatched, native_hook=True,
            )

        for index in range(count):
            issue(index)
        return complete


@dataclass(frozen=True)
class PairwisePlan:
    family: str
    groups: tuple[PairwiseGroup, ...]
    startup_rounds: int | None = None
    startup_application: str = "startup_model"

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(sorted({rank for group in self.groups for rank in group.ranks}))

    def start(self, engine: Engine, name: str, ready: Event, *, owner: str = "") -> Event:
        events = self.start_participants(
            engine, name, {rank: ready for rank in self.ranks}, owner=owner)
        return _joint_complete(engine, name, events.values(), ready, owner)

    def start_participants(
        self, engine: Engine, name: str, ready_by_rank: Mapping[int, Event], *, owner: str = "",
    ) -> dict[int, Event]:
        return _start_plan_groups(self.groups, self.ranks, engine, name, ready_by_rank, owner=owner, error_prefix="pairwise_collective")

    def validate_path_model(self, path_model: str) -> None:
        if path_model not in {"direct", "store_forward"}:
            raise ModelingError(
                f"pairwise_collective_path_model_unsupported:{path_model}")
        if path_model == "direct":
            for group in self.groups:
                volumes = dict(group.volumes)
                group_rail = group.rail_id if isinstance(group, _GroupRailSource) else None
                if group.peer_traffic is not None:
                    if group.peer_traffic.size != len(group.ranks):
                        raise ModelingError(
                            "pairwise_collective_peer_group_size_mismatch")
                    for source_index, source in enumerate(group.ranks):
                        for destination_index, destination in enumerate(group.ranks):
                            if source_index == destination_index:
                                continue
                            payload = group.peer_traffic.payload(
                                source_index, destination_index)
                            if (payload and len(group.topology.route(
                                    source, destination, rail_id=group_rail)) != 1):
                                raise ModelingError(
                                    "pairwise_collective_multihop_requires_"
                                    "store_forward_declaration")
                    continue
                if not any(volumes.values()):
                    continue
                for source in group.ranks:
                    if not volumes[source]:
                        continue
                    for destination in group.ranks:
                        if (source != destination
                                and len(group.topology.route(
                                    source, destination, rail_id=group_rail)) != 1):
                            raise ModelingError(
                                "pairwise_collective_multihop_requires_"
                                "store_forward_declaration")


@dataclass(frozen=True)
class RingCollective:
    """Transport-only uniform chunks, with an explicit physical path model."""

    path_model: str = "direct"
    algorithm: ClassVar[str] = "ring"

    def lower(self, context: _CollectiveRecipeContext) -> KernelProgram:
        return _lower_transport_collective(
            context, stage_name="ring", path_model=self.path_model,
            error_prefix="ring_collective", empty_without_link=True,
        )


@dataclass(frozen=True)
class PairwiseCollective:
    """Transport-only balanced alltoall with an explicit physical path model."""

    path_model: str = "direct"
    algorithm: ClassVar[str] = "pairwise"

    def lower(self, context: _CollectiveRecipeContext) -> KernelProgram:
        return _lower_transport_collective(
            context, stage_name="pairwise", path_model=self.path_model,
            error_prefix="pairwise_collective", empty_without_link=False,
        )


@dataclass(frozen=True)
class OneShotGroup:
    """Single-round concurrent direct collective conserving physical wire bytes.

    All remote peers transmit concurrently in one round over their routed links.
    ``startup_ms`` carries the hardware-derived vector kernel launch floor
    (from SKU ``kernel_invocations["vector"]`` / L0 ``P15``+``P16``) charged
    once at the joint synchronization boundary; each routed hop still pays its
    own physical propagation latency ``hop.latency_ms`` and link bandwidth.
    """

    ranks: tuple[int, ...]
    messages: tuple[RoutedMessage, ...]
    startup_ms: float = 0.0

    def start(self, engine: Engine, name: str, ready: Event, *, owner: str = "") -> Event:
        events = self.start_participants(
            engine, name, {rank: ready for rank in self.ranks}, owner=owner)
        return _joint_complete(engine, name, events.values(), ready, owner)

    def start_participants(
        self, engine: Engine, name: str, ready_by_rank: Mapping[int, Event], *, owner: str = "",
    ) -> dict[int, Event]:
        initial = _ready_by_rank(self.ranks, ready_by_rank)
        if not self.ranks:
            return {}
        if not self.messages or not any(
                message.flow.useful_bytes for message in self.messages):
            return initial
        rank_set = set(self.ranks)
        if len(rank_set) != len(self.ranks):
            raise ModelingError("oneshot_collective_duplicate_rank")
        for message in self.messages:
            src, dst = message.flow.source, message.flow.destination
            if src == dst or src not in rank_set or dst not in rank_set:
                raise ModelingError(
                    f"oneshot_collective_message_endpoint_invalid:{src}>{dst}")
        joint_ready = engine.submit(
            f"{name}:sync", after=tuple(initial[rank] for rank in self.ranks),
            latency=float(self.startup_ms or 0.0), owner=owner,
        )
        arrivals = []
        for index, message in enumerate(self.messages):
            if not message.flow.useful_bytes:
                continue
            prefix = (
                f"{name}:m{index}:r{message.flow.source}"
                f">{message.flow.destination}:oneshot"
            )
            previous = joint_ready
            for hop_index, hop in enumerate(message.hops):
                service = engine.submit(
                    f"{prefix}:hop{hop_index}:service", hop.demand,
                    after=(previous,), owner=owner, coupled=True,
                )
                previous = engine.submit(
                    f"{prefix}:hop{hop_index}:arrival", after=(service,),
                    latency=hop.latency_ms, owner=owner,
                )
            arrivals.append(previous)
        done = engine.submit(
            f"{name}:barrier", after=tuple(arrivals) if arrivals else (joint_ready,),
            owner=owner,
        )
        return {rank: done for rank in self.ranks}


@dataclass(frozen=True)
class OneShotPlan:
    """Single-round concurrent plan over one or more disjoint collective groups."""

    family: str
    groups: tuple[OneShotGroup, ...]

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(sorted({rank for group in self.groups for rank in group.ranks}))

    def start(self, engine: Engine, name: str, ready: Event, *, owner: str = "") -> Event:
        events = self.start_participants(
            engine, name, {rank: ready for rank in self.ranks}, owner=owner)
        return _joint_complete(engine, name, events.values(), ready, owner)

    def start_participants(
        self, engine: Engine, name: str, ready_by_rank: Mapping[int, Event], *, owner: str = "",
    ) -> dict[int, Event]:
        return _start_plan_groups(self.groups, self.ranks, engine, name, ready_by_rank, owner=owner, error_prefix="oneshot_collective")

    def validate_path_model(self, path_model: str) -> None:
        _validate_direct_messages(self.groups, path_model, "oneshot_collective")

    def accounting(self, *, source_ranks: Iterable[int] | None = None) -> CommunicationWork:
        """Derive wire/useful/framing accounting directly from executed messages."""
        sources = (
            None if source_ranks is None
            else frozenset(int(rank) for rank in source_ranks)
        )
        useful_by_rank: dict[int, float] = {}
        useful: dict[str, float] = {}
        wire: dict[str, float] = {}
        transactions: dict[str, int | None] = {}
        transaction_frames: dict[str, tuple[int, int] | None] = {}
        count = 0
        routed_useful = 0.0
        physical_wire = 0.0
        max_path_latency = 0.0
        setup_ms = 0.0
        for group in self.groups:
            group_path_latency = 0.0
            group_active = False
            for message in group.messages:
                if not message.flow.useful_bytes:
                    continue
                if sources is not None and message.flow.source not in sources:
                    continue
                group_active = True
                src = message.flow.source
                useful_by_rank[src] = (
                    useful_by_rank.get(src, 0.0) + message.flow.useful_bytes
                )
                count += message.flow.messages
                path_latency = 0.0
                for hop in message.hops:
                    routed_useful += hop.useful_bytes
                    physical_wire += hop.wire_bytes
                    _accumulate_hop_resources(hop, useful, wire, transactions, transaction_frames)
                    path_latency += hop.latency_ms
                group_path_latency = max(group_path_latency, path_latency)
                max_path_latency = max(max_path_latency, path_latency)
            if group_active:
                setup_ms = max(
                    setup_ms, float(group.startup_ms or 0.0) + group_path_latency
                )
        uniform_frames = {
            resource: frame for resource, frame in transaction_frames.items()
            if frame is not None
        }
        return CommunicationWork(
            useful_by_rank, useful, wire, transactions, uniform_frames,
            count, setup_ms, routed_useful, physical_wire, max_path_latency,
        )


@dataclass(frozen=True)
class OneShotCollective:
    """Single-round concurrent collective using SKU-declared link ports and hop latency."""

    path_model: str = "store_forward"
    algorithm: ClassVar[str] = "oneshot"

    def lower(self, context: _CollectiveRecipeContext) -> KernelProgram:
        return _lower_transport_collective(
            context, stage_name="oneshot", path_model=self.path_model,
            error_prefix="oneshot_collective", empty_without_link=True,
        )
