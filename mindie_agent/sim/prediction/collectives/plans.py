# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Collective plan binding, joint group validation and wire-byte accounting.

[Role]
  Bind ring, pairwise, direct-peer, direct-mesh and startup-wave collective
  plans over a ``Topology`` and account physical wire bytes and hop startup
  once.

[Invariants]
  * ``transport_plan`` freezes iterable/generator ``flows`` once at entry so
    multi-pass capacity, buffer-ID, and path construction never exhaust input
    generators.
  * Joint plans cover complete physical groups, account each rank once, and
    never merge unrelated groups.
  * A direct mesh requires one declared ``per_pair`` hop between every
    single-node peer pair.

[Timeouts & Locks]
  Bounded participant groups and bounded ``_transport_bindings`` cache; no
  threads, sleeps, locks or I/O.

[Side-Effect Policy]
  Populates bounded per-Topology transport option and band collective plan
  caches only.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, runtime_checkable

from mindie_agent.sim.ir.op_contracts import OpShardingContract, PeerTrafficRow
from mindie_agent.sim.ir.op_contracts import PeerTraffic as PeerTrafficDeclaration
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware_links import Link, MessageFlow
from mindie_agent.sim.schema.operators import OpSpec

from ..communication import CommunicationWork, RoutedMessage
from .peer_traffic import PeerTraffic, _peer_totals_match
from .protocol import _unique
from .ring_pairwise import (
    OneShotGroup,
    OneShotPlan,
    PairwiseGroup,
    PairwisePlan,
    RingGroup,
    RingPlan,
)
from .transport import (
    DEFAULT_MAX_PHYSICAL_CHUNKS,
    ChunkSequence,
    FlowPath,
    TransportOptions,
    TransportPlan,
    chunk_count,
    chunk_size_at,
    chunk_sizes,
)
from .waves import WaveGroup, WavePlan, _recipe_algorithm
from .waves import collective_family as collective_family

if TYPE_CHECKING:
    from ..program.binding import Recipe
    from .band_plan import BandCollectivePlan, _BandTopology
    from .direct_peer import DirectMeshPlan
    from .startup import CollectiveStartup

_InvocationKey: TypeAlias = tuple[int | str, int] | int | str
_JointPlan: TypeAlias = "RingPlan | PairwisePlan | OneShotPlan | DirectMeshPlan | WavePlan"
_RankGroups: TypeAlias = tuple[tuple[int, ...], ...]
_RankCapacities: TypeAlias = Mapping[int, float] | tuple[tuple[int, float], ...]
_RankBuffers: TypeAlias = Mapping[int, str] | tuple[tuple[int, str], ...]

MAX_TRANSPORT_BINDINGS = 8192
MAX_BAND_COLLECTIVE_PLAN_CACHE = 4096
DIRECT_MESH_FAMILIES = frozenset({"allreduce", "reduce_scatter", "allgather"})
DIRECT_MESH_PHASES = MappingProxyType({
    "allreduce": ("reduce_scatter", "all_gather"),
    "reduce_scatter": ("reduce_scatter",),
    "allgather": ("all_gather",),
})
DIRECT_MESH_MAX_PEERS = 8
ONESHOT_FAMILIES = frozenset({
    "allreduce", "reduce_scatter", "allgather", "alltoall", "alltoallv",
})
_COLLECTIVE_FAMILY_ALIASES = MappingProxyType({
    "all_reduce": "allreduce",
    "all_gather": "allgather",
    "all_to_all": "alltoall",
    "all_to_all_v": "alltoallv",
})


def collective_group_axis(sharding: OpShardingContract, default: str = "tp") -> str:
    axis = sharding.group_axis if sharding.group_axis.present else sharding.comm_axis
    return axis.value.value if axis.present else default


def _peer_source_rank(row: PeerTrafficRow) -> int:
    return row.source_rank


def bind_peer_traffic(decl: PeerTrafficDeclaration, size: int) -> PeerTraffic:
    """Bind typed peer traffic to the ordered group and validate its byte ledger."""
    if size < 1:
        raise ModelingError(f"peer_traffic_group_size_invalid:{size}")
    if decl.rows and decl.cells:
        raise ModelingError("peer_traffic_conflicting_matrix_representations")
    model = decl.model.value_or("matrix" if decl.rows or decl.cells else "uniform_peers")
    if model == "uniform_peers":
        if decl.rows or decl.cells or len(decl.source_bytes) != size:
            raise ModelingError(f"peer_traffic_source_bytes_shape_invalid:{size}")
        if size == 1 and any(decl.source_bytes):
            raise ModelingError("peer_traffic_singleton_requires_zero_source_bytes")
        values = decl.source_bytes
    else:
        if size == 1 and any(decl.source_bytes):
            raise ModelingError("peer_traffic_singleton_requires_zero_source_bytes")
        if decl.rows:
            rows = sorted(decl.rows, key=_peer_source_rank)
            if tuple(row.source_rank for row in rows) != tuple(range(size)):
                raise ModelingError(f"peer_traffic_payload_bytes_shape_invalid:{size}")
            if any(len(row.payload_bytes) != size or (row.scale_bytes and len(row.scale_bytes) != size)
                   for row in rows):
                raise ModelingError(f"peer_traffic_payload_bytes_shape_invalid:{size}")
            values = tuple(
                payload + scale for row in rows
                for payload, scale in zip(row.payload_bytes, row.scale_bytes or (0.0,) * size, strict=True)
            )
        else:
            matrix = [0.0] * (size * size)
            for cell in decl.cells:
                if (not 0 <= cell.source < size or not 0 <= cell.destination < size
                        or cell.payload_bytes < 0 or cell.protocol_bytes < 0):
                    raise ModelingError("peer_traffic_payload_bytes_cell_invalid")
                matrix[cell.source * size + cell.destination] += cell.payload_bytes + cell.protocol_bytes
            values = tuple(matrix)
        if any(values[i * size + i] for i in range(size)):
            raise ModelingError("peer_traffic_matrix_requires_zero_diagonal")
        model = "matrix"
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ModelingError("peer_traffic_payload_bytes_value_invalid")
    return PeerTraffic(model, size, values, decl.direction)


@dataclass(frozen=True, slots=True)
class CollectivePlanningOptions:
    """Per-invocation planning inputs supplied by the collective caller."""

    peer_volume_basis: Literal["per_rank", "group_mean"] = "per_rank"
    startup_mode: Slot[str] = EMPTY_SLOT
    collective_algorithm: Slot[str] = EMPTY_SLOT
    local_copy_by_rank: Slot[tuple[int, ...]] = EMPTY_SLOT


_DEFAULT_PLANNING_OPTIONS = CollectivePlanningOptions()


def peer_declared_volume(peer: PeerTraffic, basis: Literal["per_rank", "group_mean"], index: int) -> float:
    if basis == "group_mean":
        return math.fsum(float(peer.row_total(i)) for i in range(peer.size)) / peer.size
    if basis == "per_rank":
        return float(peer.row_total(index))
    raise ModelingError(f"peer_traffic_volume_basis_unknown:{basis}")


_BandPlanCacheKey: TypeAlias = tuple[
    str, _RankGroups, tuple[tuple[int, float], ...], PeerTraffic | None,
    str, str | None, str | None, str, Slot[float], Slot[float], CollectivePlanningOptions,
]


if TYPE_CHECKING:
    @runtime_checkable
    class _PlanningTopology(_BandTopology, Protocol):
        _transport_bindings: dict[_InvocationKey, TransportOptions]
        _explicit_joint_ops: dict[_InvocationKey, str]
        _band_collective_plans: OrderedDict[_BandPlanCacheKey, BandCollectivePlan | None]

        @property
        def _rank_node(self) -> Mapping[int, int]: ...

        def ranks(self, replica: int, stage: int) -> tuple[int, ...]: ...

        def groups(
            self, axis: str, replica: int, stage: int, *, sharding: OpShardingContract,
        ) -> _RankGroups: ...

        def startup_descriptor(
            self, op: OpSpec, group_size: int, *, startup_mode: Slot[str],
        ) -> CollectiveStartup: ...

        def messages(
            self, op: OpSpec, replica: int, volume: float, *, rail_id: int | str | None,
            planning: CollectivePlanningOptions,
        ) -> Iterator[tuple[MessageFlow, int]]: ...

        def _oneshot_startup_ms(self) -> float: ...

        def mesh_phase_startup_ms(self, links: Iterable[Link]) -> float: ...

        def bound_mesh_plan(self, op: OpSpec, replica: int) -> DirectMeshPlan | None: ...

        def bind_oneshot_plan(self, op: OpSpec, replica: int, plan: OneShotPlan, *, volume: float) -> None: ...

        def clear_oneshot_plan(self, op: OpSpec, replica: int) -> None: ...

        def bound_oneshot_plan(self, op: OpSpec, replica: int, *, volume: float | None) -> OneShotPlan | None: ...


def _band_plan_cache_key(
    norm_family: str,
    unique_groups: tuple[tuple[int, ...], ...],
    volume_by_rank: Mapping[int, float],
    *,
    peer: PeerTraffic | None,
    stack: str,
    expansion_mode: str | None,
    dtype: str | None,
    axis: str,
    api_override: Slot[float],
    local_copy: Slot[float],
    planning: CollectivePlanningOptions,
) -> _BandPlanCacheKey:
    """Commit to the inputs that can change band selection or physical work."""
    return (
        norm_family, unique_groups,
        tuple((rank, float(volume_by_rank[rank])) for ranks in unique_groups for rank in ranks),
        peer, stack, expansion_mode, dtype, axis, api_override, local_copy, planning,
    )

def _retag_band_plan_communicator(plan: BandCollectivePlan | None, comm_id: str) -> BandCollectivePlan | None:
    """Return ``plan`` verbatim or re-tagged with ``comm_id`` on its frozen groups."""
    if plan is None or all(group.lowered.communicator_id == comm_id for group in plan.groups):
        return plan
    return replace(
        plan,
        groups=tuple(
            replace(group, lowered=replace(group.lowered, communicator_id=comm_id))
            for group in plan.groups
        ),
    )


class _TopologyPlansMixin:
    def transport_plan(
        self, flows: Iterable[MessageFlow], *, chunk_bytes: float | None = None,
        receive_capacity_bytes: Mapping[int, float] | float | None = None,
        hop_startup_us: float = 0.0, max_physical_chunks: int | None = DEFAULT_MAX_PHYSICAL_CHUNKS,
        transport: TransportOptions | dict[str, JsonValue] | None = None,
        receive_buffer_id: Mapping[int, str] | str | None = None,
        rail_id: int | str | None = None,
    ) -> TransportPlan:
        """Plan directed flows with actual routes, chunks and receive credits."""
        if TYPE_CHECKING:
            assert isinstance(self, _PlanningTopology)
        # Freeze once at entry so generator/iterator inputs are never exhausted
        # across capacity, buffer-ID, and path passes.
        frozen_flows = tuple(flows)
        if transport is not None:
            options = TransportOptions.from_mapping(transport)
            if (chunk_bytes is not None or receive_capacity_bytes is not None
                    or receive_buffer_id is not None
                    or float(hop_startup_us or 0.0)
                    or max_physical_chunks != DEFAULT_MAX_PHYSICAL_CHUNKS
                    or rail_id is not None):
                raise ModelingError("transport_options_conflict")
            chunk_bytes = options.chunk_bytes.value if options.chunk_bytes.present else None
            receive_capacity_bytes = (
                dict(options.receive_capacity_bytes)
                if options.receive_capacity_bytes else None)
            if options.receive_buffer_ids:
                receive_buffer_id = dict(options.receive_buffer_ids)
            hop_startup_us = options.hop_startup_us
            max_physical_chunks = options.max_physical_chunks.value if options.max_physical_chunks.present else None
            rail_id = options.rail_id.value if options.rail_id.present else None
        elif rail_id is not None:
            rail_id = TransportOptions.from_mapping({"rail_id": rail_id}).rail_id.value
        if max_physical_chunks is not None and (
                isinstance(max_physical_chunks, bool)
                or not isinstance(max_physical_chunks, int)
                or max_physical_chunks < 1):
            raise ModelingError(
                f"transport_max_physical_chunks_invalid:{max_physical_chunks}")
        if chunk_bytes is not None:
            try:
                chunk = float(chunk_bytes)
            except (TypeError, ValueError):
                raise ModelingError(
                    f"transport_chunk_bytes_invalid:{chunk_bytes}") from None
            if not math.isfinite(chunk) or chunk <= 0:
                raise ModelingError(f"transport_chunk_bytes_invalid:{chunk_bytes}")
        else:
            chunk = None
        try:
            startup = float(hop_startup_us or 0.0)
        except (TypeError, ValueError):
            raise ModelingError(
                f"transport_hop_startup_invalid:{hop_startup_us}") from None
        if not math.isfinite(startup) or startup < 0:
            raise ModelingError(f"transport_hop_startup_invalid:{hop_startup_us}")

        for flow in frozen_flows:
            if not isinstance(flow, MessageFlow):
                raise ModelingError("transport_flow_must_be_message_flow")

        capacity = []
        if receive_capacity_bytes is not None:
            if isinstance(receive_capacity_bytes, Mapping):
                capacity_items: Iterable[tuple[int, float]] = receive_capacity_bytes.items()
            else:
                capacity_items = ((rank, receive_capacity_bytes)
                         for rank in sorted({flow.destination for flow in frozen_flows}))
            for rank, value in capacity_items:
                amount = float(value)
                if not math.isfinite(amount) or amount < 0:
                    raise ModelingError(
                        f"transport_receive_capacity_invalid:{rank}:{value}")
                capacity.append((int(rank), amount))

        buffer_ids = []
        if receive_buffer_id is not None:
            if isinstance(receive_buffer_id, Mapping):
                buffer_items: Iterable[tuple[int, str]] = receive_buffer_id.items()
            else:
                buffer_items = ((rank, receive_buffer_id)
                         for rank in sorted({flow.destination for flow in frozen_flows}))
            for rank, buffer in buffer_items:
                text = str(buffer)
                if not text:
                    raise ModelingError(
                        f"transport_receive_buffer_id_invalid:{rank}")
                buffer_ids.append((int(rank), text))
        known = {rank for rank, _ in capacity}
        for rank in known:
            if not any(item[0] == rank for item in buffer_ids):
                buffer_ids.append(
                    (rank, f"{self.namespace}rank:{rank}"))
        buffer_ids = sorted(buffer_ids)

        paths = []
        for flow in frozen_flows:
            if (isinstance(flow.messages, bool)
                    or not isinstance(flow.messages, int)
                    or flow.messages < 0):
                raise ModelingError(
                    f"transport_flow_messages_invalid:{flow.messages}")
            if rail_id is not None:
                if flow.rail_id.present and flow.rail_id.value != rail_id:
                    raise ModelingError(
                        f"transport_rail_id_conflict:{flow.rail_id}!={rail_id}")
                if not flow.rail_id.present:
                    flow = MessageFlow(
                        flow.source, flow.destination, flow.payload_bytes,
                        flow.messages, rail_id=Slot.of(rail_id))
            per_message = (chunk_count(flow.payload_bytes, chunk)
                           if flow.messages else 0)
            count = per_message * flow.messages
            if max_physical_chunks is not None and count > max_physical_chunks:
                raise ModelingError(
                    "transport_chunk_expansion_unbounded:"
                    f"{count}>{max_physical_chunks}")
            cap = next((value for rank, value in capacity
                        if rank == flow.destination), None)
            if cap is not None and cap <= 0:
                raise ModelingError(
                    f"transport_receive_capacity_zero:{flow.destination}")
            largest = (chunk_size_at(flow.payload_bytes, chunk, 0)
                       if per_message else 0.0)
            if cap is not None and largest > cap + 1e-9:
                raise ModelingError(
                    "transport_chunk_exceeds_receive_capacity:"
                    f"{largest}>{cap}")
            chunks = ChunkSequence(
                self, flow, chunk, max_physical_chunks)
            paths.append(FlowPath(flow, chunks))

        unknowns = []
        if chunk is None:
            unknowns.append(("transfer_chunk_bytes",
                             "not_declared; one logical message per hop"))
        else:
            physical = max((len(path.chunks) for path in paths), default=0)
            unknowns.append((
                "transfer_physical_chunks",
                f"{physical}_declared_chunks_lazy"))
        if not capacity:
            unknowns.append(("receive_capacity_bytes",
                             "not_declared; no finite receive credit"))
        if not startup:
            unknowns.append(("protocol_startup_us",
                             "not_declared; no startup gate submitted"))
        return TransportPlan(
            self, tuple(paths), chunk, max_physical_chunks,
            tuple(sorted(capacity)), tuple(buffer_ids), startup,
            tuple(unknowns))

    def _joint_groups(self, op: OpSpec, participants: Mapping[int, float]) -> tuple[str, _RankGroups, dict[int, float]]:
        """Resolve complete physical groups and one volume per source rank."""
        if TYPE_CHECKING:
            assert isinstance(self, _PlanningTopology)
        if not isinstance(participants, Mapping):
            raise ModelingError("joint_collective_participants_must_be_mapping")
        sharding = op.sharding
        axis = collective_group_axis(sharding)
        stage = sharding.source_stage.value_or(op.stage)
        if not 0 <= stage < self.parallel.pp:
            raise ModelingError(f"joint_collective_source_stage_invalid:{stage}")
        values = {}
        for replica, volume in participants.items():
            if (not isinstance(replica, int) or isinstance(replica, bool)
                    or not 0 <= replica < self.parallel.dp):
                raise ModelingError(f"joint_collective_replica_invalid:{replica}")
            try:
                value = float(volume)
            except (TypeError, ValueError):
                raise ModelingError(f"joint_collective_volume_invalid:{volume}") from None
            if not math.isfinite(value) or value < 0:
                raise ModelingError(f"joint_collective_volume_invalid:{volume}")
            values[replica] = value

        volume_by_rank = {}
        for replica in sorted(values):
            for rank in self.ranks(replica, stage):
                if rank in volume_by_rank:
                    raise ModelingError(
                        f"joint_collective_rank_accounted_twice:{rank}")
                volume_by_rank[rank] = values[replica]

        groups: list[tuple[int, ...]] = []
        seen: set[tuple[int, ...]] = set()
        owner: dict[int, tuple[int, ...]] = {}
        for replica in sorted(values):
            for ranks in self.groups(axis, replica, stage, sharding=sharding):
                if ranks in seen:
                    continue
                for rank in ranks:
                    previous = owner.get(rank)
                    if previous is not None and previous != ranks:
                        raise ModelingError(
                            f"joint_collective_group_membership_conflict:{rank}")
                seen.add(ranks)
                groups.append(ranks)
                for rank in ranks:
                    owner[rank] = ranks

        for ranks in groups:
            if len(set(ranks)) != len(ranks):
                raise ModelingError("joint_collective_group_membership_duplicate")
            missing = sorted(set(ranks) - set(volume_by_rank))
            if missing:
                raise ModelingError(
                    "joint_collective_group_membership_missing:"
                    + ",".join(map(str, missing)))
        unmapped = sorted(set(volume_by_rank) - set(owner))
        if unmapped:
            raise ModelingError(
                "joint_collective_group_membership_unmapped:"
                + ",".join(map(str, unmapped)))
        return collective_family(op), tuple(groups), volume_by_rank

    def joint_plan(
        self, op: OpSpec, participants: Mapping[int, float], *, algorithm: str = "ring",
        max_inflight_per_rank: int | None = 1, chunk_bytes: float | None = None,
        hop_startup_us: float = 0.0, receive_capacity_bytes: _RankCapacities | None = None,
        receive_buffer_ids: _RankBuffers | None = None,
        receive_capacity_bytes_per_peer: float | None = None, receive_buffer_id: str | None = None,
        max_physical_chunks: int | None = DEFAULT_MAX_PHYSICAL_CHUNKS,
        rail_id: int | str | None = None, transport: TransportOptions | JsonValue | None = None,
        planning: CollectivePlanningOptions = _DEFAULT_PLANNING_OPTIONS,
    ) -> _JointPlan:
        """[Cohesive-Pipeline] Bind complete cross-DP cohorts without inferring a runtime algorithm."""
        if TYPE_CHECKING:
            assert isinstance(self, _PlanningTopology)
        if transport is not None:
            options = TransportOptions.from_mapping(transport)
            if (chunk_bytes is not None or receive_capacity_bytes is not None
                    or receive_buffer_ids is not None
                    or receive_capacity_bytes_per_peer is not None
                    or receive_buffer_id is not None
                    or max_inflight_per_rank != 1
                    or float(hop_startup_us or 0.0)
                    or max_physical_chunks != DEFAULT_MAX_PHYSICAL_CHUNKS
                    or rail_id is not None):
                raise ModelingError("transport_options_conflict")
            chunk_bytes = options.chunk_bytes.value if options.chunk_bytes.present else None
            hop_startup_us = options.hop_startup_us
            receive_capacity_bytes = options.receive_capacity_bytes
            receive_buffer_ids = options.receive_buffer_ids
            receive_capacity_bytes_per_peer = (
                options.receive_capacity_bytes_per_peer.value if options.receive_capacity_bytes_per_peer.present else None)
            receive_buffer_id = options.receive_buffer_id.value if options.receive_buffer_id.present else None
            max_inflight_per_rank = options.max_inflight_per_rank.value if options.max_inflight_per_rank.present else None
            max_physical_chunks = options.max_physical_chunks.value if options.max_physical_chunks.present else None
            rail_id = options.rail_id.value if options.rail_id.present else None
        else:
            if receive_capacity_bytes is None:
                receive_capacity_bytes = ()
            elif isinstance(receive_capacity_bytes, Mapping):
                receive_capacity_bytes = tuple(sorted(
                    (int(rank), float(val)) for rank, val in receive_capacity_bytes.items()))
            else:
                receive_capacity_bytes = tuple(sorted(
                    (int(rank), float(val)) for rank, val in receive_capacity_bytes))
            if receive_buffer_ids is None:
                receive_buffer_ids = ()
            elif isinstance(receive_buffer_ids, Mapping):
                receive_buffer_ids = tuple(sorted(
                    (int(rank), str(val)) for rank, val in receive_buffer_ids.items()))
            else:
                receive_buffer_ids = tuple(sorted(
                    (int(rank), str(val)) for rank, val in receive_buffer_ids))
        resolved = TransportOptions(
            chunk_bytes=Slot.of(chunk_bytes) if chunk_bytes is not None else Slot(), hop_startup_us=hop_startup_us,
            receive_capacity_bytes=receive_capacity_bytes,
            receive_buffer_ids=receive_buffer_ids,
            receive_capacity_bytes_per_peer=Slot.of(receive_capacity_bytes_per_peer) if receive_capacity_bytes_per_peer is not None else Slot(),
            receive_buffer_id=Slot.of(receive_buffer_id) if receive_buffer_id is not None else Slot(),
            max_inflight_per_rank=Slot.of(max_inflight_per_rank) if max_inflight_per_rank is not None else Slot(),
            max_physical_chunks=Slot.of(max_physical_chunks) if max_physical_chunks is not None else Slot(),
            rail_id=TransportOptions.from_mapping({"rail_id": rail_id if rail_id is not None else JsonNull.NULL}).rail_id)
        rail_id = resolved.rail_id.value if resolved.rail_id.present else None
        if algorithm not in {"ring", "pairwise", "oneshot", "direct_peer", "direct_mesh",
                             "startup_waves"}:
            raise ModelingError(f"joint_collective_algorithm_unsupported:{algorithm}")
        if algorithm != "direct_peer" and rail_id is not None:
            raise ModelingError(f"{algorithm}_collective_does_not_accept_rail_id")
        if (algorithm not in {"direct_peer", "startup_waves"}
                and (chunk_bytes is not None or hop_startup_us
                     or receive_capacity_bytes or receive_buffer_ids
                     or receive_capacity_bytes_per_peer is not None)):
            raise ModelingError(
                f"{algorithm}_collective_does_not_accept_chunked_peer_options")
        if algorithm == "startup_waves" and (receive_capacity_bytes or receive_buffer_ids):
            raise ModelingError(
                "startup_waves_collective_does_not_accept_per_rank_receive_capacity")
        family, unique_groups, volume_by_rank = self._joint_groups(
            op, participants)
        sharding = op.sharding
        op_id = op.op_id
        bound_replicas = tuple(sorted(int(replica) for replica in participants))
        if len(self._transport_bindings) >= MAX_TRANSPORT_BINDINGS:
            self._transport_bindings.clear()
        for replica in bound_replicas:
            self._transport_bindings[(id(op), replica)] = resolved
            self._transport_bindings[(op_id, replica)] = resolved
        alltoall = str(family).strip().lower() in {"alltoall", "alltoallv"}
        startup = None
        if alltoall and unique_groups:
            startup = self.startup_descriptor(
                op, len(next(iter(unique_groups))), startup_mode=planning.startup_mode)
        if algorithm == "direct_mesh":
            return self._joint_direct_mesh_plan(family, unique_groups, volume_by_rank, op)
        if algorithm == "oneshot":
            plan = self._joint_oneshot_plan(family, unique_groups, volume_by_rank, op, planning)
            for replica, vol in participants.items():
                self.bind_oneshot_plan(op, replica, plan, volume=vol)
            return plan
        for replica in participants:
            self.clear_oneshot_plan(op, replica)
        explicit_ops = self._explicit_joint_ops
        if len(explicit_ops) >= MAX_TRANSPORT_BINDINGS:
            explicit_ops.clear()
        for replica in bound_replicas:
            explicit_ops[(id(op), replica)] = algorithm
            explicit_ops[(op_id, replica)] = algorithm
        if algorithm == "ring":
            if sharding.peer_traffic.present:
                raise ModelingError(
                    "peer_traffic_ring_collective_unsupported")
            phases = {"allreduce": 2, "reduce_scatter": 1, "allgather": 1}
            if family not in phases:
                raise ModelingError(f"ring_collective_family_unsupported:{family}")
            ring_groups: list[RingGroup] = []
            for ranks in unique_groups:
                volumes = {rank: volume_by_rank[rank] for rank in ranks}
                if len(set(volumes.values())) > 1:
                    raise ModelingError(
                        "ring_collective_requires_equal_per_rank_volume")
                rounds = max(phases[family] * (len(ranks) - 1), 0)
                if sharding.steps.value_or(rounds) != rounds:
                    raise ModelingError(
                        "ring_collective_round_count_conflicts_with_algorithm")
                if len(ranks) <= 1 or not next(iter(volumes.values()), 0):
                    messages: tuple[RoutedMessage, ...] = ()
                else:
                    messages = tuple(self.route_message(MessageFlow(
                        rank, ranks[(index + 1) % len(ranks)],
                        volumes[rank] / rounds,
                    )) for index, rank in enumerate(ranks))
                ring_groups.append(RingGroup(ranks, rounds, messages))
            return RingPlan(family, tuple(ring_groups))

        if not sharding.peer_traffic.present:
            if family == "alltoallv":
                raise ModelingError(
                    "pairwise_collective_alltoallv_requires_explicit_peer_matrix")
            if family != "alltoall":
                raise ModelingError(f"pairwise_collective_family_unsupported:{family}")
            peer = None
        else:
            if family not in {"alltoall", "alltoallv"}:
                raise ModelingError(
                    "peer_traffic_requires_peer_collective")
            sizes = {len(ranks) for ranks in unique_groups}
            if len(sizes) > 1:
                raise ModelingError("peer_traffic_group_size_inconsistent")
            peer = (bind_peer_traffic(sharding.peer_traffic.value, next(iter(sizes)))
                    if sizes else None)
        peer_groups: list[PairwiseGroup] = []
        wave_groups: list[WaveGroup] = []
        for ranks in unique_groups:
            rounds = max(len(ranks) - 1, 0)
            if alltoall:
                startup = self.startup_descriptor(op, len(ranks), startup_mode=planning.startup_mode)
            if peer is not None:
                if peer.size != len(ranks):
                    raise ModelingError(
                        f"peer_traffic_group_size_mismatch:"
                        f"{peer.size}!={len(ranks)}")
                totals = []
                for index, rank in enumerate(ranks):
                    total = peer.row_total(index)
                    declared = volume_by_rank[rank]
                    if not _peer_totals_match(
                            peer_declared_volume(peer, planning.peer_volume_basis, index), declared):
                        raise ModelingError(
                            f"peer_traffic_source_volume_mismatch:{rank}:"
                            f"{total}!={declared}")
                    totals.append((rank, total))
            else:
                totals = [(rank, volume_by_rank[rank]) for rank in ranks]
            if algorithm == "direct_peer":
                from .direct_peer import DirectPeerGroup
                peer_groups.append(DirectPeerGroup(
                    ranks, tuple(totals), rounds, self, peer_traffic=peer,
                    max_inflight_per_rank=max_inflight_per_rank,
                    chunk_bytes=chunk_bytes,
                    hop_startup_us=hop_startup_us,
                    receive_capacity_bytes_per_peer=(
                        receive_capacity_bytes_per_peer),
                    receive_buffer_id=receive_buffer_id,
                    max_physical_chunks=max_physical_chunks,
                    receive_capacity_bytes=receive_capacity_bytes,
                    receive_buffer_ids=receive_buffer_ids,
                    rail_id=rail_id))
            elif algorithm == "startup_waves":
                wave_rounds = (startup.startup_rounds
                               if startup is not None else rounds)
                wave_groups.append(WaveGroup(
                    ranks, tuple(totals), wave_rounds, self, peer_traffic=peer,
                    max_inflight_per_rank=max_inflight_per_rank,
                    chunk_bytes=chunk_bytes,
                    hop_startup_us=hop_startup_us,
                    receive_capacity_bytes_per_peer=(
                        receive_capacity_bytes_per_peer),
                    receive_buffer_id=receive_buffer_id,
                    max_physical_chunks=max_physical_chunks))
            else:
                peer_groups.append(PairwiseGroup(
                    ranks, tuple(totals), rounds, self, peer_traffic=peer))
        if algorithm == "startup_waves":
            return WavePlan(
                family, tuple(wave_groups),
                startup_rounds=(startup.startup_rounds
                                if startup is not None else None))
        return PairwisePlan(
            family, tuple(peer_groups),
            startup_rounds=(startup.startup_rounds if startup is not None else None),
            startup_application=("physical_program_owns_arrivals"
                                 if alltoall else "startup_model"))

    def _joint_oneshot_plan(
        self, family: str, unique_groups: _RankGroups, volume_by_rank: Mapping[int, float],
        op: OpSpec, planning: CollectivePlanningOptions,
    ) -> OneShotPlan:
        """Bind a single-round all-peer one-shot plan from hardware link + launch physics.

        For ``allgather``, ``reduce_scatter``, and uniform ``alltoall``, each rank
        splits its declared TX volume equally across all ``G - 1`` remote peers in
        one concurrent round (utilizing every parallel pair on ``per_pair`` meshes
        and full egress port bandwidth on switched fabrics while conserving exact
        per-rank TX bytes).  For ``allreduce``, each rank broadcasts its full
        logical tensor ``M_api`` directly to every remote peer so small/medium
        collectives save ``(2G - 3)`` hop latencies while large payloads naturally
        yield to Ring on total link service.  Explicit ``peer_traffic`` matrices
        (``alltoall`` / ``alltoallv``) emit each directed peer payload verbatim.
        """
        if TYPE_CHECKING:
            assert isinstance(self, _PlanningTopology)
        from mindie_agent.sim.schema.hardware_links import api_bytes_from_link_volume

        sharding = op.sharding
        norm = _COLLECTIVE_FAMILY_ALIASES.get(str(family).strip().lower(), str(family).strip().lower())
        if norm not in ONESHOT_FAMILIES:
            raise ModelingError(f"oneshot_collective_family_unsupported:{family}")
        peer = None
        if sharding.peer_traffic.present:
            if norm not in {"alltoall", "alltoallv"}:
                raise ModelingError("peer_traffic_requires_peer_collective")
            sizes = {len(ranks) for ranks in unique_groups}
            if len(sizes) > 1:
                raise ModelingError("peer_traffic_group_size_inconsistent")
            peer = bind_peer_traffic(sharding.peer_traffic.value, next(iter(sizes))) if sizes else None
        elif norm == "alltoallv":
            raise ModelingError(
                "oneshot_collective_alltoallv_requires_explicit_peer_matrix")
        startup_ms = self._oneshot_startup_ms()
        groups = []
        for ranks in unique_groups:
            count = len(ranks)
            volumes = {rank: float(volume_by_rank[rank]) for rank in ranks}
            if count <= 1 or not any(volumes.values()):
                groups.append(OneShotGroup(ranks, (), startup_ms=0.0))
                continue
            routed = []
            if peer is not None:
                if peer.size != count:
                    raise ModelingError(
                        f"peer_traffic_group_size_mismatch:{peer.size}!={count}")
                for src_idx, src in enumerate(ranks):
                    declared = volumes[src]
                    if not _peer_totals_match(
                            peer_declared_volume(peer, planning.peer_volume_basis, src_idx), declared):
                        raise ModelingError(
                            f"peer_traffic_source_volume_mismatch:{src}:"
                            f"{peer.row_total(src_idx)}!={declared}")
                    for dst_idx, dst in enumerate(ranks):
                        if src_idx == dst_idx:
                            continue
                        payload = float(peer.payload(src_idx, dst_idx))
                        if payload > 0.0:
                            routed.append(self.route_message(MessageFlow(src, dst, payload)))
            elif norm == "allreduce":
                for src in ranks:
                    vol = volumes[src]
                    if vol <= 0.0:
                        continue
                    api_bytes = op.execution.memory.api_bytes_per_rank
                    per_peer = float(api_bytes_from_link_volume(norm, count, vol, api_bytes))
                    if per_peer <= 0.0:
                        continue
                    for dst in ranks:
                        if dst != src:
                            routed.append(self.route_message(MessageFlow(src, dst, per_peer)))
            else:
                peers = float(count - 1)
                for src in ranks:
                    vol = volumes[src]
                    if vol <= 0.0:
                        continue
                    per_peer = vol / peers
                    for dst in ranks:
                        if dst != src:
                            routed.append(self.route_message(MessageFlow(src, dst, per_peer)))
            groups.append(OneShotGroup(ranks, tuple(routed), startup_ms=startup_ms))
        return OneShotPlan(norm, tuple(groups))

    def _joint_direct_mesh_plan(
        self, family: str, unique_groups: _RankGroups, volume_by_rank: Mapping[int, float], op: OpSpec,
    ) -> DirectMeshPlan:
        if TYPE_CHECKING:
            assert isinstance(self, _PlanningTopology)
        from .direct_peer import DirectMeshGroup, DirectMeshPhase, DirectMeshPlan

        sharding = op.sharding
        family = {"all_reduce": "allreduce", "all_gather": "allgather"}.get(family, family)
        if family not in DIRECT_MESH_FAMILIES:
            raise ModelingError(
                f"direct_mesh_collective_family_unsupported:{family}")
        names = DIRECT_MESH_PHASES[family]
        groups = []
        for ranks in unique_groups:
            if len(ranks) <= 1:
                continue
            if len(ranks) > DIRECT_MESH_MAX_PEERS:
                raise ModelingError(
                    f"direct_mesh_collective_exceeds_declared_peers:{len(ranks)}")
            volumes = {rank: volume_by_rank[rank] for rank in ranks}
            if len(set(volumes.values())) > 1:
                raise ModelingError(
                    "direct_mesh_collective_requires_equal_per_rank_volume")
            if len({self._rank_node[rank] for rank in ranks}) != 1:
                raise ModelingError(
                    "direct_mesh_collective_requires_single_node_group")
            rounds = len(names) * (len(ranks) - 1)
            if sharding.steps.value_or(rounds) != rounds:
                raise ModelingError(
                    "direct_mesh_collective_round_count_conflicts_with_declaration")
            links = []
            for source in ranks:
                for destination in ranks:
                    if source == destination:
                        continue
                    path = self.route(source, destination)
                    if len(path) != 1:
                        raise ModelingError(
                            "direct_mesh_collective_requires_one_hop_peer")
                    link = self.links[path[0][0]]
                    if link.semantics != "per_pair":
                        raise ModelingError(
                            "direct_mesh_collective_requires_per_pair_links")
                    links.append(link)
            volume = next(iter(volumes.values()), 0.0)
            payload = volume / rounds if rounds else 0.0
            startup_ms = self.mesh_phase_startup_ms(links)
            phase_startups = [startup_ms] * len(names)
            from mindie_agent.sim.schema.hardware_links import api_bytes_from_link_volume

            from .protocol import (
                MS_PER_S as _MS_PER_S,
            )
            from .protocol import (
                _candidate_bands,
                _infer_group_scope,
                select_band,
            )
            if _candidate_bands(ranks, self, _infer_group_scope(ranks, self)):
                api_bytes = op.execution.memory.api_bytes_per_rank
                api_b = api_bytes_from_link_volume(family, len(ranks), volume, api_bytes)
                band = select_band(family, ranks, self, api_b)
                band_ms = float(band.startup_us) / _MS_PER_S
                if band.startup_scope == "collective":
                    phase_startups = [band_ms] + [0.0] * max(0, len(names) - 1)
                else:
                    phase_startups = [band_ms] * len(names)
            groups.append(DirectMeshGroup(
                ranks, tuple((rank, volumes[rank]) for rank in ranks),
                tuple(DirectMeshPhase(
                    ranks, payload, self, phase=name, startup_ms=p_ms)
                    for name, p_ms in zip(names, phase_startups, strict=True)), self))
        return DirectMeshPlan(family, tuple(groups))

    def ring_plan(self, op: OpSpec, replica: int, *, volume: float | None = None) -> RingPlan:
        """Bind a uniform-chunk local ring; no vendor algorithm is inferred."""
        volume = op.link_bytes if volume is None else volume
        try:
            plan = self.joint_plan(op, {replica: volume}, algorithm="ring")
        except ModelingError as error:
            if str(error).startswith("joint_collective_group_membership"):
                raise ModelingError(
                    "ring_collective_requires_complete_local_group") from None
            raise
        if TYPE_CHECKING:
            assert isinstance(plan, RingPlan)
        return RingPlan(plan.family, tuple(
            group for group in plan.groups
            if len(group.ranks) > 1 and group.rounds and group.messages))

    def oneshot_plan(
        self, op: OpSpec, replica: int, *, volume: float | None = None,
        planning: CollectivePlanningOptions = _DEFAULT_PLANNING_OPTIONS,
    ) -> OneShotPlan:
        """Bind a single-round concurrent local one-shot collective."""
        volume = op.link_bytes if volume is None else volume
        try:
            plan = self.joint_plan(op, {replica: volume}, algorithm="oneshot", planning=planning)
        except ModelingError as error:
            if str(error).startswith("joint_collective_group_membership"):
                raise ModelingError(
                    "oneshot_collective_requires_complete_local_group") from None
            raise
        if TYPE_CHECKING:
            assert isinstance(plan, OneShotPlan)
        return OneShotPlan(plan.family, tuple(
            group for group in plan.groups
            if len(group.ranks) > 1 and group.messages))

    def _accounting_flows(
        self, flow: MessageFlow, chunk_bytes: float | None,
        max_physical_chunks: int | None = DEFAULT_MAX_PHYSICAL_CHUNKS,
    ) -> tuple[MessageFlow, ...]:
        """Physical framing units for the public byte ledger."""
        if chunk_bytes is None:
            return (flow,)
        sizes = chunk_sizes(
            flow.payload_bytes, chunk_bytes, max_physical_chunks)
        return tuple(MessageFlow(flow.source, flow.destination, size,
                                 flow.messages, rail_id=flow.rail_id) for size in sizes)

    def _band_plan_accounting(self, plan: BandCollectivePlan, *, source_ranks: Iterable[int] | None = None) -> CommunicationWork:
        """Account a ``BandCollectivePlan``, optionally restricted to ``source_ranks``."""
        return plan.accounting(source_ranks=source_ranks)

    def accounting(
        self, op: OpSpec, replica: int, *, volume: float | None = None,
        transport: TransportOptions | JsonValue | None = None,
        recipe: Recipe | None = None, band_plan: BandCollectivePlan | None = None,
        planning: CollectivePlanningOptions = _DEFAULT_PLANNING_OPTIONS,
    ) -> CommunicationWork:
        """Account the one selected physical plan."""
        if TYPE_CHECKING:
            assert isinstance(self, _PlanningTopology)
        mesh = self.bound_mesh_plan(op, replica)
        if mesh is not None:
            return self._work_with_capacity(mesh.accounting())
        recipe_algo = _recipe_algorithm(recipe)
        oneshot = self.bound_oneshot_plan(op, replica, volume=volume) if recipe_algo in (None, "oneshot") else None
        if oneshot is None and recipe_algo == "oneshot":
            oneshot = self.oneshot_plan(op, replica, volume=volume, planning=planning)
        if oneshot is not None:
            source_stage = op.sharding.source_stage.value_or(op.stage)
            return self._work_with_capacity(oneshot.accounting(source_ranks=self.ranks(replica, source_stage)))
        if band_plan is not None:
            source_stage = op.sharding.source_stage.value_or(op.stage)
            return self._band_plan_accounting(
                band_plan, source_ranks=frozenset(self.ranks(replica, source_stage)),
            )
        op_id = op.op_id
        replica_idx = int(replica)
        lookup_keys: tuple[_InvocationKey, ...] = ((id(op), replica_idx), (op_id, replica_idx), id(op), op_id)
        if transport is None and recipe is not None:
            from .direct_peer import resolve_transport_options
            transport = resolve_transport_options(recipe, op)
        if transport is None:
            transport = next(
                (self._transport_bindings[k] for k in lookup_keys if k in self._transport_bindings),
                None,
            )
        resolved_volume = op.link_bytes if volume is None else volume
        sharding = op.sharding
        explicit_ops = self._explicit_joint_ops
        has_explicit_joint = bool(explicit_ops and any(k in explicit_ops for k in lookup_keys))
        if (recipe is not None and resolved_volume and not has_explicit_joint
                and not op.execution.moe.megamoe_geometry.present):
            from mindie_agent.sim.prediction.collectives.ring_pairwise import (
                plan_options as collective_plan_options,
            )

            plan_algo = recipe_algo or "auto"
            if (plan_algo in {"ring", "pairwise", "auto"}
                    and not collective_plan_options(recipe, op)):
                resolved_band = None
                try:
                    resolved_band = self.band_collective_plan(
                        op, {replica: resolved_volume}, algorithm=plan_algo,
                        transport=transport, planning=planning,
                    )
                except ModelingError as exc:
                    if not str(exc).startswith("joint_collective_group_membership"):
                        raise
                if resolved_band is not None:
                    source_stage = sharding.source_stage.value_or(op.stage)
                    return self._band_plan_accounting(
                        resolved_band,
                        source_ranks=frozenset(self.ranks(replica, source_stage)),
                    )
        if transport is not None:
            options = TransportOptions.from_mapping(transport)
            chunk = options.chunk_bytes.value if options.chunk_bytes.present else None
            max_physical_chunks = options.max_physical_chunks.value if options.max_physical_chunks.present else None
            transport_rail_id = options.rail_id.value if options.rail_id.present else None
        else:
            chunk = None
            max_physical_chunks = DEFAULT_MAX_PHYSICAL_CHUNKS
            transport_rail_id = None
        volume = resolved_volume
        if chunk is not None:
            try:
                chunk = float(chunk)
            except (TypeError, ValueError):
                raise ModelingError(
                    f"transport_chunk_bytes_invalid:{chunk}") from None
            if not math.isfinite(chunk) or chunk <= 0:
                raise ModelingError(
                    f"transport_chunk_bytes_invalid:{chunk}")
        useful_by_rank: dict[int, float] = {}
        useful: dict[str, float] = {}
        wire: dict[str, float] = {}
        transactions: dict[str, int | None] = {}
        transaction_frames: dict[str, tuple[int, int] | None] = {}
        latency, max_path_latency, count = 0.0, 0.0, 0
        routed_useful, physical_wire = 0.0, 0.0
        raw_family = collective_family(op).strip().lower()
        raw_axis = collective_group_axis(sharding).strip().lower()
        is_pp_p2p = raw_family in {"pp_p2p", "p2p", "p2p_send_recv", "send_recv", "hcom_send", "hcclsendrecv"} or raw_axis == "pp"
        p2p_pairs: list[tuple[int, int]] = []
        for flow, rounds in self.messages(
            op, replica, volume, rail_id=transport_rail_id, planning=planning,
        ):
            if is_pp_p2p and flow.source != flow.destination:
                p2p_pairs.append((int(flow.source), int(flow.destination)))
            for physical in self._accounting_flows(
                    flow, chunk, max_physical_chunks):
                useful_by_rank[physical.source] = (
                    useful_by_rank.get(physical.source, 0)
                    + physical.useful_bytes)
                count += physical.messages
                path_latency = 0.0
                for hop in self.route_message(physical).hops:
                    routed_useful += hop.useful_bytes
                    physical_wire += hop.wire_bytes
                    for resource in hop.demand:
                        useful[resource] = useful.get(resource, 0) + hop.useful_bytes
                        wire[resource] = wire.get(resource, 0) + hop.wire_bytes
                        previous_tx = transactions.get(resource, 0)
                        if hop.transactions is None or previous_tx is None:
                            transactions[resource] = None
                        else:
                            transactions[resource] = previous_tx + hop.transactions
                        if resource not in transaction_frames:
                            transaction_frames[resource] = hop.transaction_frame
                        elif transaction_frames[resource] != hop.transaction_frame:
                            transaction_frames[resource] = None
                    path_latency += hop.latency_ms
                max_path_latency = max(max_path_latency, path_latency)
                latency = max(latency, path_latency * rounds)
        if is_pp_p2p and p2p_pairs:
            from .protocol import MS_PER_S as _MS_PER_S

            declared_p2p_ms = max(
                float(self.declared_device_startup_us("p2p", pair) or 0.0) / _MS_PER_S
                for pair in p2p_pairs
            )
            if declared_p2p_ms > latency:
                latency = declared_p2p_ms
        uniform_frames = {
            resource: frame for resource, frame in transaction_frames.items()
            if frame is not None
        }
        return self._work_with_capacity(CommunicationWork(
            useful_by_rank, useful, wire, transactions, uniform_frames, count, latency,
            routed_useful, physical_wire, max_path_latency,
        ))

    def _store_band_collective_plan(self, cache_key: _BandPlanCacheKey, plan: BandCollectivePlan | None) -> None:
        if TYPE_CHECKING:
            assert isinstance(self, _PlanningTopology)
        plan_cache = self._band_collective_plans
        if len(plan_cache) >= MAX_BAND_COLLECTIVE_PLAN_CACHE:
            plan_cache.popitem(last=False)
        plan_cache[cache_key] = plan

    def band_collective_plan(
        self, op: OpSpec, participants: Mapping[int, float], *, algorithm: str = "ring",
        transport: TransportOptions | JsonValue | None = None,
        expansion_mode: str | None = None, stack: str = "default",
        planning: CollectivePlanningOptions = _DEFAULT_PLANNING_OPTIONS,
    ) -> BandCollectivePlan | None:
        """Build one unified ``BandCollectivePlan`` when protocol bands apply.

        Returns ``None`` when no traversed links/channels declare
        ``protocol_bands``, when explicit non-band ``transport`` options or
        non-band algorithms are requested, or when group size ``<= 1``.
        """
        if TYPE_CHECKING:
            assert isinstance(self, _PlanningTopology)
        if algorithm not in {"ring", "pairwise", "auto"}:
            return None
        if transport is not None:
            opts = TransportOptions.from_mapping(transport)
            if (opts.chunk_bytes.present
                    or float(opts.hop_startup_us or 0.0) > 0.0
                    or opts.receive_capacity_bytes
                    or opts.receive_buffer_ids
                    or opts.receive_capacity_bytes_per_peer.present
                    or opts.receive_buffer_id.present
                    or opts.rail_id.present
                    or (opts.max_inflight_per_rank.present
                        and opts.max_inflight_per_rank.value != 1)
                    or (opts.max_physical_chunks.present
                        and opts.max_physical_chunks.value != DEFAULT_MAX_PHYSICAL_CHUNKS)):
                return None
        from .band_plan import build_band_collective_plan
        from .protocol import SUPPORTED_COLLECTIVES, _candidate_bands, _infer_group_scope

        sharding = op.sharding
        raw_family = collective_family(op).strip().lower()
        aliases = {"all_reduce": "allreduce", "all_gather": "allgather",
                   "all_to_all": "alltoall", "all_to_all_v": "alltoallv"}
        norm_family = aliases.get(raw_family, raw_family)
        if norm_family not in SUPPORTED_COLLECTIVES:
            return None
        raw_axis = collective_group_axis(sharding, op.link_scope)
        if raw_axis == "pp":
            return None

        try:
            family, unique_groups, volume_by_rank = self._joint_groups(
                op, participants
            )
        except ModelingError as exc:
            if (not str(exc).startswith("joint_collective_group_membership")
                    or len(participants) != 1 or transport is None
                    or sharding.peer_traffic.present):
                raise
            replica = next(iter(participants))
            vol = float(participants[replica])
            source_stage = sharding.source_stage.value_or(op.stage)
            axis = collective_group_axis(sharding)
            groups = tuple(self.groups(axis, replica, source_stage, sharding=sharding))
            if not groups or all(len(ranks) <= 1 for ranks in groups):
                return None
            family = raw_family
            unique_groups = _unique(groups)
            volume_by_rank = {rank: vol for ranks in unique_groups for rank in ranks}
        norm_family = aliases.get(str(family).strip().lower(), str(family).strip().lower())
        if norm_family not in SUPPORTED_COLLECTIVES:
            return None
        if not unique_groups or all(len(ranks) <= 1 for ranks in unique_groups):
            return None
        exp = expansion_mode
        if not any(
            _candidate_bands(ranks, self, _infer_group_scope(ranks, self))
            for ranks in unique_groups
            if len(ranks) > 1
        ):
            if exp:
                first_group = next(r for r in unique_groups if len(r) > 1)
                scope = _infer_group_scope(first_group, self)
                raise ModelingError(
                    f"collective_band_missing:{norm_family}:scope={scope}:"
                    f"group={len(first_group)}:expansion={exp}"
                )
            return None
        if algorithm == "ring":
            if sharding.peer_traffic.present:
                return None
            phases = {"allreduce": 2, "reduce_scatter": 1, "allgather": 1}
            if norm_family in phases:
                for ranks in unique_groups:
                    rounds = max(phases[norm_family] * (len(ranks) - 1), 0)
                    if sharding.steps.value_or(rounds) != rounds:
                        return None
            elif norm_family != "alltoall":
                return None
        elif algorithm == "auto":
            if sharding.peer_traffic.present or norm_family == "alltoallv":
                has_superpod_band = any(
                    band.protocol.startswith(("hccs_optical", "ub_superpod"))
                    for ranks in unique_groups
                    if len(ranks) > 1
                    for band in _candidate_bands(ranks, self, _infer_group_scope(ranks, self))
                )
                if not has_superpod_band:
                    return None
            phases = {"allreduce": 2, "reduce_scatter": 1, "allgather": 1}
            if norm_family in phases and not sharding.peer_traffic.present:
                for ranks in unique_groups:
                    rounds = max(phases[norm_family] * (len(ranks) - 1), 0)
                    if sharding.steps.value_or(rounds) != rounds:
                        return None
            elif not sharding.peer_traffic.present and norm_family not in {"alltoall", "alltoallv"}:
                return None
        peer = None
        if sharding.peer_traffic.present:
            if norm_family not in {"alltoall", "alltoallv"}:
                return None
            sizes = {len(ranks) for ranks in unique_groups}
            if len(sizes) != 1:
                return None
            peer = bind_peer_traffic(sharding.peer_traffic.value, next(iter(sizes)))
            for ranks in unique_groups:
                for index, rank in enumerate(ranks):
                    declared = volume_by_rank[rank]
                    if not _peer_totals_match(
                            peer_declared_volume(peer, planning.peer_volume_basis, index), declared):
                        return None
        elif norm_family == "alltoallv":
            return None
        stack_id = stack or "default"
        dtype = op.quant.comm_dtype if op.quant.comm_dtype.present else op.quant.payload_dtype
        op_dtype = dtype.value.value if dtype.present else op.dtype or None
        axis = collective_group_axis(sharding, "")
        comm_id = sharding.collective_id.value.value if sharding.collective_id.present else ""
        memory = op.execution.memory
        cache_key = _band_plan_cache_key(
            norm_family, unique_groups, volume_by_rank,
            peer=peer, stack=stack_id, expansion_mode=exp, dtype=op_dtype,
            axis=axis, api_override=memory.api_bytes_per_rank,
            local_copy=memory.local_copy_bytes, planning=planning,
        )
        plan_cache = self._band_collective_plans
        if cache_key in plan_cache:
            plan_cache.move_to_end(cache_key)
            return _retag_band_plan_communicator(plan_cache[cache_key], comm_id)
        try:
            plan = build_band_collective_plan(
                self, norm_family, unique_groups, volume_by_rank,
                peer=peer, stack=stack_id, expansion_mode=exp, dtype=op_dtype,
                group_axis=axis, communicator_id=comm_id, api_override=memory.api_bytes_per_rank,
                local_copy_bytes=memory.local_copy_bytes, local_copy_by_rank=planning.local_copy_by_rank,
                collective_algorithm=planning.collective_algorithm.value if planning.collective_algorithm.present else None,
            )
        except ModelingError as exc:
            if not exp and str(exc).startswith("collective_band_missing"):
                self._store_band_collective_plan(cache_key, None)
                return None
            raise
        self._store_band_collective_plan(cache_key, plan)
        return plan

    def demand(
        self, op: OpSpec, replica: int, *, volume: float | None = None,
        transport: TransportOptions | JsonValue | None = None, recipe: Recipe | None = None,
    ) -> tuple[Mapping[str, float], float]:
        work = self.accounting(
            op, replica, volume=volume, transport=transport, recipe=recipe)
        return work.wire_by_resource, work.setup_ms
