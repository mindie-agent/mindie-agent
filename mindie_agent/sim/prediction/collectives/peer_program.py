# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Submit declared direct peer programs for shared-engine cohort replay."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Literal, TypeAlias, TypedDict

from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.collectives.band_plan import BandCollectivePlan
from mindie_agent.sim.prediction.collectives.direct_peer import (
    DirectPeerGroup,
    _nullable_json,
    validate_direct_peer_options,
    validate_rail_id,
)
from mindie_agent.sim.prediction.collectives.protocol import MS_PER_S
from mindie_agent.sim.prediction.collectives.ring_pairwise import (
    CollectivePlanOptions,
    PairwiseCollective,
    PairwiseGroup,
    PairwisePlan,
    _joint_complete,
    _ready_by_rank,
)
from mindie_agent.sim.prediction.communication import (
    CommunicationWork,
    MessageFlow,
    RoutedHop,
    _CommunicationReport,
)
from mindie_agent.sim.prediction.program import KernelProgram, Stage
from mindie_agent.sim.prediction.runtime.engine_types import (
    Event,
    EventCallback,
    TaskSubmissionFields,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import OpSpec

from .plans import collective_family
from .transport import (
    DEFAULT_MAX_PHYSICAL_CHUNKS,
    TransportOptions,
    _routing_topology,
)

if TYPE_CHECKING:
    from ..engine import Engine
    from ..runtime.stage import ProgramRuntime
    from .protocol import _CollectiveTopology
    from .ring_pairwise import _CollectiveRecipeContext
    from .topology import Topology

_ReleaseEvents: TypeAlias = Mapping[int | tuple[int, int], Event | tuple[Event, ...] | list[Event]]
class _DirectPeerAccountingOptions(TypedDict, total=False):
    chunk_bytes: float
    hop_startup_us: float
    receive_capacity_bytes_per_peer: float
    receive_buffer_id: str
    rail_id: int | str


class _DirectPeerAccounting(_CommunicationReport, _DirectPeerAccountingOptions):
    unused_serial_round_estimate_ms: float
    latency_model: str
    max_inflight_per_rank: int | None
    max_physical_chunks: int | None
    unknowns: dict[str, str]
    service_rate_policy: str
    coverage: str


TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="hicann/hccl",
        revision="c2d6790464654ccf58aca39448de4b65fdc7b184",
        relative_path="src/ops/all_reduce/algorithm/template/aicpu/ins_temp_all_reduce_mesh_1D_two_shot.cc",
        source_sha256="00a81cd91df30b50132b5eb22328d7c468a16a185432d8649c76ad8e14434784",
    ),
)

_P2P_FAMILIES = frozenset({
    "p2p", "pp_p2p", "p2p_send_recv", "hcom_send", "hcom_send_", "hcom_receive_",
    "hcom_recv_", "hcclsend", "hcclrecv", "hcclsendrecv",
    "send_recv", "cache_transfer", "state_publish", "state_transfer",
})
_COLLECTIVE_ALIASES = MappingProxyType({
    "all_reduce": "allreduce",
    "hcclallreduce": "allreduce",
    "all_gather": "allgather",
    "hcclallgather": "allgather",
    "reducescatter": "reduce_scatter",
    "hcclreducescatter": "reduce_scatter",
    "all_to_all": "alltoall",
    "hcclalltoall": "alltoall",
    "all_to_all_v": "alltoallv",
    "hcclalltoallv": "alltoallv",
})


def _resolve_direct_peer_collective(op: OpSpec | None) -> str:
    """Resolve the direct-peer collective kind and its P2P aliases."""
    if not isinstance(op, OpSpec):
        return "alltoall"
    lowering = op.execution.lowering
    native = lowering.native_kind
    family = collective_family(op).strip().lower()
    if family in _P2P_FAMILIES or (native.present and native.value.value.strip().lower() in _P2P_FAMILIES):
        return "p2p"
    symbol = lowering.aclnn_symbol
    if symbol.present and symbol.value.value.strip().lower() in _P2P_FAMILIES:
        return "p2p"
    return _COLLECTIVE_ALIASES.get(family, family or "alltoall")

def _resolve_hop_service_caps(
    topology: _CollectiveTopology,
    hops: tuple[RoutedHop, ...],
    *,
    source: int,
    destination: int,
    rail_id: int | str | None,
    collective: str,
    group_ranks: tuple[int, ...],
    algorithm: str,
) -> list[dict[str, float]]:
    """Resolve per-hop service rate caps without mutating physical link ceilings."""
    if not hops:
        return [{} for _ in hops]
    route_entries = (
        topology.route(source, destination, rail_id=rail_id)
        if rail_id is not None else topology.route(source, destination)
    )
    scope = topology.scope_for_group(group_ranks)
    caps_list: list[dict[str, float]] = []
    for hop_index, hop in enumerate(hops):
        if hop_index >= len(route_entries):
            raise ModelingError(f"direct_peer_route_hop_missing:{source}:{destination}:{hop_index}")
        link_name = route_entries[hop_index][0]
        svc_rate, flow_cap = topology.matched_hop_service_rate_bytes_per_ms(
            link_name,
            collective=collective,
            group=group_ranks,
            algorithm=algorithm,
            scope=scope,
        )
        eff_rate = float(svc_rate or 0.0)
        if flow_cap is not None and float(flow_cap) > 0.0:
            eff_rate = min(eff_rate, float(flow_cap)) if eff_rate > 0.0 else float(flow_cap)
        hop_caps: dict[str, float] = {}
        if eff_rate > 0.0:
            for res_name in hop.demand:
                if ":switch:" in str(res_name) or str(res_name).startswith("switch:"):
                    continue
                hop_caps[str(res_name)] = eff_rate
        caps_list.append(hop_caps)
    return caps_list


def _uses_capped_direct_submission(group: DirectPeerGroup, release_events: _ReleaseEvents | None) -> bool:
    """True when group runs unchunked direct-peer with per-hop service caps on Engine."""
    if release_events is not None:
        return False
    return not (
        group.chunk_bytes is not None
        or group.hop_startup_us > 0.0
        or group.receive_capacity_bytes_per_peer is not None
        or group.receive_capacity_bytes
    )


def _p2p_device_startup_ms(topology: _CollectiveTopology, collective: str, group_ranks: tuple[int, ...]) -> float:
    """Resolve declared P2P device startup (ms); P18/P19 tables do not calibrate point-to-point startup."""
    if collective != "p2p":
        return 0.0
    startup_us = float(topology.declared_device_startup_us("p2p", group_ranks) or 0.0)
    return startup_us / MS_PER_S if startup_us > 0.0 else 0.0


def _start_windowed_capped_group(
    group: DirectPeerGroup,
    engine: Engine,
    name: str,
    ready_by_rank: Mapping[int, Event],
    *,
    collective: str,
    algorithm: str,
    owner: str = "",
) -> dict[int, Event]:
    """Run direct-peer transfers with per-hop service caps and full fabric overlap on Engine."""
    initial = _ready_by_rank(group.ranks, ready_by_rank)
    count = len(group.ranks)
    if count <= 1:
        return initial
    volumes = dict(group.volumes)
    peer = group.peer_traffic
    expected_receive = [0] * count
    has_traffic = False
    for src in range(count):
        for dst in range(count):
            if src != dst and group._payload(src, dst, volumes, peer):
                expected_receive[dst] += 1
                has_traffic = True
    if not has_traffic:
        return initial
    topology = _routing_topology(group.topology)
    if TYPE_CHECKING:
        assert isinstance(topology, Topology)
    startup_ms = _p2p_device_startup_ms(topology, collective, group.ranks)
    entry_ready = (
        {
            r: engine.submit(
                f"{name}:rank{r}:startup",
                after=(initial[r],),
                latency=startup_ms,
                owner=owner,
                metadata=TaskSubmissionFields({"service_boundary": "p2p_device_startup"}),
            )
            for r in group.ranks
        }
        if startup_ms > 0.0
        else initial
    )
    window = (
        int(group.max_inflight_per_rank)
        if group.max_inflight_per_rank is not None
        else max(1, count - 1)
    )
    complete = {r: engine.future(f"{name}:rank{r}:complete") for r in group.ranks}
    issued = [0] * count
    outstanding = [0] * count
    received = [0] * count
    rail_id = group.rail_id

    def retire(index: int) -> None:
        if (
            issued[index] == count - 1
            and not outstanding[index]
            and received[index] == expected_receive[index]
            and entry_ready[group.ranks[index]].done
        ):
            event = complete[group.ranks[index]]
            if not event.done:
                engine.resolve(event)

    def finish_message(_event: Event, /, *, index: int, destination_index: int) -> None:
        outstanding[index] -= 1
        received[destination_index] += 1
        retire(destination_index)
        issue(index)

    def issue(index: int) -> None:
        while issued[index] < count - 1 and outstanding[index] < window:
            offset = issued[index] + 1
            issued[index] += 1
            destination_index = (index + offset) % count
            payload = group._payload(index, destination_index, volumes, peer)
            if not payload:
                continue
            outstanding[index] += 1
            source, destination = group.ranks[index], group.ranks[destination_index]
            prefix = f"{name}:rank{source}:peer{destination}"
            previous = engine.submit(
                prefix + ":ready",
                after=(entry_ready[source], entry_ready[destination]),
                owner=owner,
                metadata=TaskSubmissionFields({
                    "source_rank": source,
                    "destination_rank": destination,
                    "transport_schedule": "direct_peer",
                }),
            )
            hops = group.topology.route_message(
                MessageFlow(source, destination, payload, rail_id=Slot.of(rail_id) if rail_id is not None else Slot())
            ).hops
            hop_caps_list = _resolve_hop_service_caps(
                topology,
                hops,
                source=source,
                destination=destination,
                rail_id=rail_id,
                collective=collective,
                group_ranks=tuple(group.ranks),
                algorithm=algorithm,
            )
            for hop_index, (hop, hop_caps) in enumerate(zip(hops, hop_caps_list, strict=True)):
                service = engine.submit(
                    f"{prefix}:hop{hop_index}:service",
                    hop.demand,
                    after=(previous,),
                    caps=hop_caps,
                    owner=owner,
                    coupled=True,
                )
                previous = engine.submit(
                    f"{prefix}:hop{hop_index}:arrival",
                    after=(service,),
                    latency=hop.latency_ms,
                    owner=owner,
                )
            finish: EventCallback = partial(finish_message, index=index, destination_index=destination_index)
            engine.submit(
                prefix + ":received",
                after=(previous,),
                owner=owner,
                on_complete=finish,
                native_hook=True,
            )
        retire(index)

    def enter(_event: Event, /, *, index: int) -> None:
        issue(index)

    for index, rank in enumerate(group.ranks):
        start: EventCallback = partial(enter, index=index)
        engine.submit(
            f"{name}:rank{rank}:entry",
            after=(entry_ready[rank],),
            owner=owner,
            on_complete=start,
            native_hook=True,
        )
    return complete


@dataclass(frozen=True)
class _DirectPeerServicePlan:
    """Service-rate-aware direct-peer program preserving physical L* ceilings."""

    plan: PairwisePlan
    collective: str
    algorithm: str = "direct_peer"

    @property
    def family(self) -> str:
        return self.plan.family

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(self.plan.ranks)

    @property
    def groups(self) -> tuple[PairwiseGroup, ...]:
        return tuple(self.plan.groups)

    def validate_path_model(self, path_model: str) -> None:
        self.plan.validate_path_model(path_model)

    def start_participants(
        self, engine: Engine, name: str, ready_by_rank: Mapping[int, Event], *,
        owner: str = "", release_events: _ReleaseEvents | None = None,
    ) -> dict[int, Event]:
        _ready_by_rank(self.ranks, ready_by_rank)
        events: dict[int, Event] = {}
        for index, group in enumerate(self.plan.groups):
            if not isinstance(group, DirectPeerGroup):
                raise ModelingError("direct_peer_requires_direct_peer_group")
            sub_ready = {rank: ready_by_rank[rank] for rank in group.ranks}
            if _uses_capped_direct_submission(group, release_events):
                part = _start_windowed_capped_group(
                    group,
                    engine,
                    f"{name}:group{index}",
                    sub_ready,
                    collective=self.collective,
                    algorithm=self.algorithm,
                    owner=owner,
                )
            else:
                part = group.start_participants(
                    engine, f"{name}:group{index}", sub_ready,
                    owner=owner, release_events=release_events,
                )
            events.update(part)
        return events

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        events = self.start_participants(
            engine, name, {rank: ready for rank in self.ranks}, owner=owner,
        )
        return _joint_complete(engine, name, events.values(), ready, owner)


@dataclass(frozen=True)
class DirectPeerCollective(PairwiseCollective):
    """Declared coalesced peer window; not an inferred vendor token scheduler."""

    max_inflight_per_rank: int | None = field(default=None, kw_only=True)
    chunk_bytes: float | None = field(default=None, kw_only=True)
    hop_startup_us: float = field(default=0.0, kw_only=True)
    receive_capacity_bytes_per_peer: float | None = field(
        default=None, kw_only=True)
    receive_buffer_id: str | None = field(default=None, kw_only=True)
    max_physical_chunks: int | None = field(default=DEFAULT_MAX_PHYSICAL_CHUNKS, kw_only=True)
    rail_id: int | str | None = field(default=None, kw_only=True)
    algorithm: ClassVar[str] = "direct_peer"

    def __post_init__(self) -> None:
        validate_direct_peer_options(
            rail_id=self.rail_id,
            chunk_bytes=self.chunk_bytes,
            hop_startup_us=self.hop_startup_us,
            receive_buffer_id=self.receive_buffer_id,
            receive_capacity_bytes_per_peer=self.receive_capacity_bytes_per_peer,
            max_inflight_per_rank=self.max_inflight_per_rank,
            check_max_inflight=True,
        )

    def resolve_transport(self, op: OpSpec | None = None) -> TransportOptions:
        return TransportOptions.from_mapping({
            "chunk_bytes": _nullable_json(self.chunk_bytes),
            "hop_startup_us": self.hop_startup_us,
            "receive_capacity_bytes_per_peer": _nullable_json(self.receive_capacity_bytes_per_peer),
            "receive_buffer_id": _nullable_json(self.receive_buffer_id),
            "max_inflight_per_rank": _nullable_json(self.max_inflight_per_rank),
            "max_physical_chunks": _nullable_json(self.max_physical_chunks),
            "rail_id": _nullable_json(self.rail_id),
        })

    def lower(self, context: _CollectiveRecipeContext) -> KernelProgram:
        if any(amount for role, amount in context.native_work.items() if role != "link"):
            raise ModelingError("pairwise_collective_requires_transport_only_work")
        if self.path_model not in {"direct", "store_forward"}:
            raise ModelingError(
                f"pairwise_collective_path_model_unsupported:{self.path_model}"
            )
        if context.collective_plan is None:
            if not context.native_work.get("link"):
                return KernelProgram((), minimum_ms=context.minimum_ms)
            raise ModelingError("pairwise_collective_requires_bound_topology")
        plan = context.collective_plan()
        if isinstance(plan, BandCollectivePlan):
            return KernelProgram(
                (Stage("pairwise", program=Slot.of(plan)),), minimum_ms=context.minimum_ms,
            )
        plan.validate_path_model(self.path_model)
        from ..program.binding import RecipeContext

        op = context.op if isinstance(context, RecipeContext) else None
        if not isinstance(plan, PairwisePlan):
            raise ModelingError("direct_peer_requires_pairwise_plan")
        service_plan = _DirectPeerServicePlan(
            plan=plan,
            collective=_resolve_direct_peer_collective(op),
            algorithm=self.algorithm,
        )
        return KernelProgram(
            (Stage("pairwise", program=Slot.of(service_plan)),),
            minimum_ms=context.minimum_ms,
        )

    @property
    def plan_options(self) -> CollectivePlanOptions:
        # The frozen wire options carry integer chunk sizes and finite limits.
        # Fractional chunks and an unlimited bound use the resolved contract.
        if self.max_physical_chunks is None or (
            self.chunk_bytes is not None and self.chunk_bytes != int(self.chunk_bytes)
        ):
            return {"transport": self.resolve_transport()}
        result: CollectivePlanOptions = {"max_inflight_per_rank": self.max_inflight_per_rank}
        if self.chunk_bytes is not None:
            result["chunk_bytes"] = int(self.chunk_bytes)
        if self.hop_startup_us:
            result["hop_startup_us"] = self.hop_startup_us
        if self.receive_capacity_bytes_per_peer is not None:
            result["receive_capacity_bytes_per_peer"] = (
                self.receive_capacity_bytes_per_peer)
        if self.receive_buffer_id is not None:
            result["receive_buffer_id"] = self.receive_buffer_id
        if self.rail_id is not None:
            result["rail_id"] = self.rail_id
        result["max_physical_chunks"] = self.max_physical_chunks
        return result

    def transport_unknowns(self) -> dict[str, str]:
        unknowns = {}
        if self.max_inflight_per_rank is None:
            unknowns["finite_vendor_peer_window"] = (
                "not_declared; topology-derived remote-peer bound used")
        if self.chunk_bytes is None:
            unknowns["transfer_chunk_bytes"] = (
                "not_declared; one peer message per hop")
        if not self.hop_startup_us:
            unknowns["protocol_startup_us"] = (
                "not_declared; no startup gate submitted")
        if self.receive_capacity_bytes_per_peer is None:
            unknowns["receive_capacity_bytes_per_peer"] = (
                "not_declared; no finite receive credit")
        return unknowns

    def accounting_description(self, accounting: CommunicationWork) -> _DirectPeerAccounting:
        report = accounting.to_dict()
        options: _DirectPeerAccountingOptions = {}
        if self.chunk_bytes is not None:
            options["chunk_bytes"] = self.chunk_bytes
        if self.hop_startup_us:
            options["hop_startup_us"] = self.hop_startup_us
        if self.receive_capacity_bytes_per_peer is not None:
            options["receive_capacity_bytes_per_peer"] = self.receive_capacity_bytes_per_peer
        if self.receive_buffer_id is not None:
            options["receive_buffer_id"] = self.receive_buffer_id
        if self.rail_id is not None:
            options["rail_id"] = self.rail_id
        return {
            **report,
            **options,
            "setup_ms": 0.0,
            "unused_serial_round_estimate_ms": report["setup_ms"],
            "latency_model": (
                "chunk_pipeline_with_receive_credits"
                if self.chunk_bytes is not None or self.receive_capacity_bytes_per_peer is not None
                else "per_hop_arrival_in_finite_direct_peer_window"
            ),
            "max_inflight_per_rank": self.max_inflight_per_rank,
            "max_physical_chunks": self.max_physical_chunks,
            "unknowns": self.transport_unknowns(),
            "service_rate_policy": "topology_matched_service_rate_separate_from_physical_ceiling",
            "coverage": "transport_only; caller_local_work_separate",
        }



def direct_peer_collective(
    *, rail_id: int | str | None = None, path_model: str = "direct",
    max_inflight_per_rank: int | None = None, chunk_bytes: float | None = None,
    hop_startup_us: float = 0.0, receive_capacity_bytes_per_peer: float | None = None,
    receive_buffer_id: str | None = None, max_physical_chunks: int | None = DEFAULT_MAX_PHYSICAL_CHUNKS,
) -> DirectPeerCollective:
    """Normalize the declared rail at the recipe construction boundary."""
    return DirectPeerCollective(
        path_model=path_model,
        rail_id=validate_rail_id(rail_id),
        max_inflight_per_rank=max_inflight_per_rank,
        chunk_bytes=chunk_bytes,
        hop_startup_us=hop_startup_us,
        receive_capacity_bytes_per_peer=receive_capacity_bytes_per_peer,
        receive_buffer_id=receive_buffer_id,
        max_physical_chunks=max_physical_chunks,
    )


__all__ = ("direct_peer_collective", "SOURCES", "TARGET_BACKEND")
