# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Governed direct-peer collective operator recipe.

[Role] Expose the governed ``DirectPeerCollective`` operator recipe bound to
  the L2 direct-peer transport primitives in ``prediction.collectives`` and
  Wave 0b-1's dual physical-vs-service transport receipt.
[Invariants] Local quantization, packing and expert computation remain separate
  caller work. Missing chunk/startup/credit inputs stay explicit unknowns.
  Single-peer SDMA flow caps and matched service rates constrain Engine service
  time strictly via per-stage caps / lowered service capacities without ever
  mutating physical link ceilings (L*) or serializing independent fabric hops.
[Timeouts & Locks] Pure frozen recipe descriptor; no I/O or locks.
[Side-Effect Policy] Pure recipe descriptor; delegates transport execution to
  ``prediction.collectives.direct_peer`` and ``prediction.collectives.protocol``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import ClassVar, Literal

from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.prediction.collectives import PairwiseCollective
from mindie_agent.sim.prediction.collectives.band_plan import BandCollectivePlan
from mindie_agent.sim.prediction.collectives.direct_peer import validate_direct_peer_options
from mindie_agent.sim.prediction.collectives.protocol import (
    LoweredCollective,
    MS_PER_S,
    lower_directed_transfers,
    publish_evaluated_transport_receipt,
)
from mindie_agent.sim.prediction.collectives.ring_pairwise import _joint_complete, _ready_by_rank
from mindie_agent.sim.prediction.communication import MessageFlow
from mindie_agent.sim.prediction.program import KernelProgram, Stage
from mindie_agent.sim.prediction.topology import (
    DEFAULT_MAX_PHYSICAL_CHUNKS,
    TransportOptions,
)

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
    "p2p", "pp_p2p", "p2p_send_recv", "hcom_send", "hcclsendrecv",
    "send_recv", "cache_transfer", "state_publish", "state_transfer",
})
_COLLECTIVE_ALIASES = {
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
}


def _resolve_direct_peer_collective(op) -> str:
    """Resolve canonical collective/P2P family from op metadata or family."""
    meta = dict(getattr(op, "metadata", ()) or ()) if op is not None else {}
    for key in ("upstream_abi", "native_kind", "collective"):
        cand = str(meta.get(key) or "").strip().lower()
        if cand in _P2P_FAMILIES:
            return "p2p"
    raw = str(meta.get("collective") or getattr(op, "family", "") or "").strip().lower()
    if raw in _P2P_FAMILIES:
        return "p2p"
    return _COLLECTIVE_ALIASES.get(raw, raw or "alltoall")


def _group_directed_edges(group) -> tuple[tuple[int, int, float], ...]:
    """Extract off-diagonal directed (src, dst, payload_bytes) edges for one group."""
    ranks = tuple(group.ranks)
    count = len(ranks)
    if count <= 1:
        return ()
    volumes = dict(group.volumes)
    peer = getattr(group, "peer_traffic", None)
    edges: list[tuple[int, int, float]] = []
    for src_idx, src in enumerate(ranks):
        for dst_idx, dst in enumerate(ranks):
            if src_idx == dst_idx:
                continue
            payload = (
                float(peer.payload(src_idx, dst_idx))
                if peer is not None
                else float(volumes[src]) / float(count - 1)
            )
            if payload > 0.0:
                edges.append((int(src), int(dst), payload))
    return tuple(edges)


def _resolve_hop_service_caps(
    topology,
    hops,
    *,
    source: int,
    destination: int,
    rail_id: int | str | None,
    collective: str,
    group_ranks: tuple[int, ...],
    algorithm: str,
) -> list[dict[str, float]]:
    """Resolve per-hop service rate caps without mutating physical link ceilings."""
    rate_fn = getattr(topology, "matched_hop_service_rate_bytes_per_ms", None)
    if rate_fn is None or not hops:
        return [{} for _ in hops]
    route_entries = (
        topology.route(source, destination, rail_id=rail_id)
        if rail_id is not None else topology.route(source, destination)
    )
    scope = topology.scope_for_group(group_ranks) if hasattr(topology, "scope_for_group") else ""
    caps_list: list[dict[str, float]] = []
    for hop_index, hop in enumerate(hops):
        link_name = (
            route_entries[hop_index][0]
            if hop_index < len(route_entries)
            else (getattr(hop, "link", "") or getattr(hop, "link_name", ""))
        )
        svc_rate, flow_cap = rate_fn(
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


def _lower_direct_peer_group(
    group,
    *,
    collective: str,
    group_axis: str,
    stack: str,
    op_id: str,
    algorithm: str,
) -> LoweredCollective:
    """Lower one direct-peer group through Wave 0b-1 dual physical/service lowering."""
    return lower_directed_transfers(
        collective,
        tuple(group.ranks),
        group.topology,
        _group_directed_edges(group),
        group_axis=group_axis,
        stack=stack,
        communicator_id=op_id,
        rail_id=getattr(group, "rail_id", None),
        algorithm=algorithm,
    )


def _uses_capped_direct_submission(group, release_events) -> bool:
    """True when group runs unchunked direct-peer with per-hop service caps on Engine."""
    if release_events is not None:
        return False
    if (
        getattr(group, "chunk_bytes", None) is not None
        or float(getattr(group, "hop_startup_us", 0.0) or 0.0) > 0.0
        or getattr(group, "receive_capacity_bytes_per_peer", None) is not None
        or bool(getattr(group, "receive_capacity_bytes", ()))
    ):
        return False
    return hasattr(getattr(group, "topology", None), "matched_hop_service_rate_bytes_per_ms")


def _p2p_device_startup_ms(topology, collective: str, group_ranks: tuple[int, ...]) -> float:
    """Resolve declared P2P device startup (ms); P18/P19 tables do not calibrate point-to-point startup."""
    if (
        collective != "p2p"
        or not hasattr(topology, "declared_device_startup_us")
    ):
        return 0.0
    startup_us = float(topology.declared_device_startup_us("p2p", group_ranks) or 0.0)
    return startup_us / MS_PER_S if startup_us > 0.0 else 0.0


def _start_windowed_capped_group(
    group,
    engine,
    name: str,
    ready_by_rank,
    *,
    collective: str,
    algorithm: str,
    owner: str = "",
):
    """Run direct-peer transfers with per-hop service caps and full fabric overlap on Engine."""
    initial = _ready_by_rank(group.ranks, ready_by_rank)
    count = len(group.ranks)
    if count <= 1:
        return initial
    volumes = dict(group.volumes)
    peer = getattr(group, "peer_traffic", None)
    expected_receive = [0] * count
    has_traffic = False
    for src in range(count):
        for dst in range(count):
            if src != dst and group._payload(src, dst, volumes, peer):
                expected_receive[dst] += 1
                has_traffic = True
    if not has_traffic:
        return initial
    startup_ms = _p2p_device_startup_ms(group.topology, collective, tuple(group.ranks))
    entry_ready = (
        {
            r: engine.submit(
                f"{name}:rank{r}:startup",
                after=(initial[r],),
                latency=startup_ms,
                owner=owner,
                metadata={"service_boundary": "p2p_device_startup"},
            )
            for r in group.ranks
        }
        if startup_ms > 0.0
        else initial
    )
    window = (
        int(group.max_inflight_per_rank)
        if getattr(group, "max_inflight_per_rank", None) is not None
        else max(1, count - 1)
    )
    complete = {r: engine.future(f"{name}:rank{r}:complete") for r in group.ranks}
    issued = [0] * count
    outstanding = [0] * count
    received = [0] * count
    rail_id = getattr(group, "rail_id", None)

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

    def finish_message(index: int, destination_index: int) -> None:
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
                metadata={
                    "source_rank": source,
                    "destination_rank": destination,
                    "transport_schedule": "direct_peer",
                },
            )
            hops = group.topology.route_message(
                MessageFlow(source, destination, payload, rail_id=rail_id)
            ).hops
            hop_caps_list = _resolve_hop_service_caps(
                group.topology,
                hops,
                source=source,
                destination=destination,
                rail_id=rail_id,
                collective=collective,
                group_ranks=tuple(group.ranks),
                algorithm=algorithm,
            )
            for hop_index, (hop, hop_caps) in enumerate(zip(hops, hop_caps_list)):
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
            engine.submit(
                prefix + ":received",
                after=(previous,),
                owner=owner,
                on_complete=lambda _, s=index, d=destination_index: finish_message(s, d),
                native_hook=True,
            )
        retire(index)

    for index, rank in enumerate(group.ranks):
        engine.submit(
            f"{name}:rank{rank}:entry",
            after=(entry_ready[rank],),
            owner=owner,
            on_complete=lambda _, i=index: issue(i),
            native_hook=True,
        )
    return complete


@dataclass(frozen=True)
class _DirectPeerServicePlan:
    """Service-rate-aware direct-peer program preserving physical L* ceilings."""

    plan: object
    collective: str
    op_id: str = ""
    group_axis: str = ""
    stack: str = "default"
    algorithm: str = "direct_peer"

    @property
    def family(self) -> str:
        return str(getattr(self.plan, "family", self.collective))

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(self.plan.ranks)

    @property
    def groups(self) -> tuple:
        return tuple(self.plan.groups)

    def validate_path_model(self, path_model) -> None:
        self.plan.validate_path_model(path_model)

    def accounting(self):
        return self.plan.accounting()

    def lowered_groups(self) -> tuple[LoweredCollective, ...]:
        return tuple(
            _lower_direct_peer_group(
                group,
                collective=self.collective,
                group_axis=self.group_axis,
                stack=self.stack,
                op_id=self.op_id,
                algorithm=self.algorithm,
            )
            for group in self.plan.groups
        )

    def evaluated_transport_receipt(
        self,
        *,
        op_id: str = "",
        replica: int = 0,
        stage: int = 0,
        source_ranks: Sequence[int] | frozenset[int] | None = None,
    ) -> dict[str, object]:
        """Publish canonical EvaluatedTransportReceipt separating physical L* from service caps."""
        lowered = self.lowered_groups()
        if len(lowered) == 1:
            return publish_evaluated_transport_receipt(
                lowered[0],
                op_id=op_id or self.op_id,
                replica=replica,
                stage=stage,
                family=self.collective,
                group_axis=self.group_axis,
                source_ranks=source_ranks,
            )
        from mindie_agent.sim.prediction.collectives.band_plan import BandCollectiveGroup

        band_groups = tuple(
            BandCollectiveGroup(tuple(g.ranks), low, g.topology)
            for g, low in zip(self.plan.groups, lowered)
        )
        topology = self.plan.groups[0].topology if self.plan.groups else None
        band_plan = BandCollectivePlan(
            family=self.collective,
            groups=band_groups,
            topology=topology,
            group_axis=self.group_axis,
        )
        return band_plan.evaluated_transport_receipt(
            op_id=op_id or self.op_id,
            replica=replica,
            stage=stage,
            source_ranks=source_ranks,
        )

    def start_participants(self, engine, name: str, ready_by_rank, *, owner: str = "", release_events=None):
        _ready_by_rank(self.ranks, ready_by_rank)
        events = {}
        for index, group in enumerate(self.plan.groups):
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

    def start(self, engine, name: str, ready, *, owner: str = ""):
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

    def __post_init__(self):
        normalized_rail = validate_direct_peer_options(
            rail_id=self.rail_id,
            chunk_bytes=self.chunk_bytes,
            hop_startup_us=self.hop_startup_us,
            receive_buffer_id=self.receive_buffer_id,
            receive_capacity_bytes_per_peer=self.receive_capacity_bytes_per_peer,
            max_inflight_per_rank=self.max_inflight_per_rank,
            check_max_inflight=True,
        )
        if normalized_rail != self.rail_id:
            object.__setattr__(self, "rail_id", normalized_rail)

    def resolve_transport(self, op=None):
        return TransportOptions.from_mapping(self.plan_options)

    def lower(self, context):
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
                (Stage("pairwise", program=plan),), minimum_ms=context.minimum_ms,
            )
        plan.validate_path_model(self.path_model)
        op = getattr(context, "op", None)
        meta = dict(getattr(op, "metadata", ()) or ()) if op is not None else {}
        service_plan = _DirectPeerServicePlan(
            plan=plan,
            collective=_resolve_direct_peer_collective(op),
            op_id=str(getattr(op, "op_id", "") or ""),
            group_axis=str(meta.get("group_axis") or meta.get("comm_axis") or ""),
            stack=str(meta.get("collective_stack") or meta.get("stack_id") or "default"),
            algorithm=self.algorithm,
        )
        return KernelProgram(
            (Stage("pairwise", program=service_plan),),
            minimum_ms=context.minimum_ms,
        )

    def evaluated_transport_receipt(
        self,
        topology,
        ranks: Sequence[int],
        directed_edges: Sequence[tuple[int, int, int | float]],
        *,
        collective: str = "p2p",
        op_id: str = "",
        group_axis: str = "",
        stack: str = "default",
        replica: int = 0,
        stage: int = 0,
        source_ranks: Sequence[int] | frozenset[int] | None = None,
    ) -> dict[str, object]:
        """Lower directed edges and publish a dual physical/service EvaluatedTransportReceipt."""
        norm = str(collective or "p2p").strip().lower()
        resolved = "p2p" if norm in _P2P_FAMILIES else _COLLECTIVE_ALIASES.get(norm, norm)
        lowered = lower_directed_transfers(
            resolved,
            tuple(int(r) for r in ranks),
            topology,
            directed_edges,
            group_axis=group_axis,
            stack=stack,
            communicator_id=op_id,
            rail_id=self.rail_id,
            algorithm=self.algorithm,
        )
        return publish_evaluated_transport_receipt(
            lowered,
            op_id=op_id,
            replica=replica,
            stage=stage,
            family=resolved,
            group_axis=group_axis,
            source_ranks=source_ranks,
        )

    @property
    def plan_options(self):
        result = {"max_inflight_per_rank": self.max_inflight_per_rank}
        if self.chunk_bytes is not None:
            result["chunk_bytes"] = self.chunk_bytes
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

    def transport_unknowns(self):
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

    def accounting_description(self, accounting):
        result = accounting.to_dict()
        serial = result.pop("setup_ms")
        return {**result, "setup_ms": 0.0,
                "unused_serial_round_estimate_ms": serial,
                "latency_model": (
                    "chunk_pipeline_with_receive_credits"
                    if self.chunk_bytes is not None
                    or self.receive_capacity_bytes_per_peer is not None
                    else "per_hop_arrival_in_finite_direct_peer_window"),
                **self.plan_options,
                "unknowns": self.transport_unknowns(),
                "service_rate_policy": "topology_matched_service_rate_separate_from_physical_ceiling",
                "coverage": "transport_only; caller_local_work_separate"}


__all__ = ["DirectPeerCollective", "SOURCES", "TARGET_BACKEND"]
