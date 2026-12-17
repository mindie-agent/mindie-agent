# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Directed collective transport obligation projection over SSA ``LogicalOpNode`` graphs.

[Role] Project directed pair/port/die/switch transport obligations and evaluated
  transport receipts from pure SSA ``LogicalOpNode`` sequences.
[Invariants] Operates exclusively on pure SSA ``LogicalOpNode`` graphs.
[Timeouts & Locks] Bounded LRU caches over immutable topology snapshots; no locks or I/O.
[Side-Effect Policy] Returns immutable ``DirectedTransportProjection`` records.
"""
from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypedDict, TypeGuard, TypeVar

from mindie_agent.core.memo_scope import _bounded_lru_cache
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import EMPTY_OP_SHARDING_CONTRACT
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.collectives.port_geometry import (
    CEIL_EPS as _CEIL_EPS,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    collective_axis as _collective_axis,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    collective_execution as _collective_execution,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    collective_group_options as _collective_group_options,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    expansion_mode as _expansion_mode,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    group_sharding as _group_sharding,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    is_collective_node as _is_collective_node,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    node_declared_wire_bytes as _node_declared_wire_bytes,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    node_family as _node_family,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    node_primary_dtype_text as _node_primary_dtype_text,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    node_raw_shape as _node_raw_shape,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    parse_declared_group_ranks as _parse_declared_group_ranks,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    resolve_mesh_axis_and_width as _resolve_mesh_axis_and_width,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    resolve_op_comm_group_spec_logical as resolve_op_comm_group_spec_logical,
)
from mindie_agent.sim.prediction.collectives.reshard_projection import (
    extract_directed_peer_edges as _extract_directed_peer_edges,
)
from mindie_agent.sim.prediction.collectives.reshard_projection import (
    reshard_for_collective_node_logical as _reshard_for_collective_node_logical,
)
from mindie_agent.sim.prediction.results import _TransportRecord, _TransportValue
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import _array, _mapping
from mindie_agent.sim.schema.parallel import ParallelSpec, ReshardAction

if TYPE_CHECKING:
    from mindie_agent.contracts.ir.types import MeshAxisName
    from mindie_agent.sim.ir import RuntimeEnvSemantics
    from mindie_agent.sim.ir.linear_sharding import CollectiveKind
    from mindie_agent.sim.prediction.collectives.band_plan import (
        BandCollectiveGroup,
        BandCollectivePlan,
    )
    from mindie_agent.sim.prediction.collectives.protocol import LoweredCollective
    from mindie_agent.sim.prediction.collectives.topology import Topology
    from mindie_agent.sim.schema.hardware import Hardware

_Value = TypeVar("_Value")

def _megamoe_phase_plans_logical(
    node: LogicalOpNode, topology: Topology, *, replica: int, stack: str,
) -> tuple[ReshardAction | None, BandCollectivePlan | None]:
    from mindie_agent.sim.prediction.collectives.band_plan import (
        BandCollectivePlan,
        build_band_collective_plan_from_reshard,
    )

    # Fusion owns two independent EP exchanges. The final grouped GEMM has no
    # standalone MoeDispatchKernelSpec and must not collapse them into one cut.
    geometry = node.execution.moe.megamoe_geometry.value
    dtype = _node_primary_dtype_text(node)
    quant = node.quant
    dispatch_dtype = quant.dispatch_dtype.text_or(
        quant.input_format.text_or(dtype) if geometry.base.effective_enable_fused_mc2 == Slot.of(1)
        else quant.compute_format.text_or(dtype)
    )
    combine_dtype = quant.combine_dtype.text_or(quant.comm_dtype.text_or(dtype))
    volumes = (
        ("dispatch", geometry.dispatch_link_bytes, dispatch_dtype, geometry.dispatch_traffic),
        ("combine", geometry.combine_link_bytes, combine_dtype, geometry.combine_traffic),
    )
    mesh_axis, width = _resolve_mesh_axis_and_width(_collective_axis(node, default="ep"), topology.parallel, node.sharding)
    if width <= 1:
        return None, None
    src_stage, ranks = node.sharding.source_stage.value_or(node.stage), _parse_declared_group_ranks(node)
    groups_all: list[BandCollectiveGroup] = []
    total_dir_bytes = 0
    for label, volume, dtype, traffic in volumes:
        phase_node = replace(node, sharding=replace(node.sharding, peer_traffic=traffic))
        edges = _extract_directed_peer_edges(phase_node, group_ranks=ranks)
        if volume <= 0.0 and not edges:
            continue
        dir_bytes = math.ceil(volume - _CEIL_EPS) if volume > 0.0 else 0
        total_dir_bytes += dir_bytes
        action = ReshardAction(
            "alltoallv" if edges else "alltoall", mesh_axis, width, dir_bytes, dir_bytes > 0 or bool(edges),
            f"megamoe_{label}", op_id=f"{node.op_id}:{label}", group_ranks=ranks, directed_peer_bytes=edges,
        )
        if (plan := build_band_collective_plan_from_reshard(
            topology, action, replica=replica, stage=src_stage, stack=stack,
            expansion_mode=_expansion_mode(node), dtype=dtype if dtype else None,
        )) is not None:
            groups_all.extend(plan.groups)
    combined = ReshardAction("alltoall", mesh_axis, width, total_dir_bytes, total_dir_bytes > 0, "megamoe_dispatch_combine", op_id=node.op_id, group_ranks=ranks)
    if not groups_all:
        return combined, None
    return combined, BandCollectivePlan(
        family="alltoall", groups=tuple(groups_all), topology=topology,
        group_axis=mesh_axis, group_size=max(len(g.ranks) for g in groups_all),
    )


_TRANSPORT_SCALAR_TYPES = frozenset({type(None), bool, int, float, str})


def _is_transport_value(value: _Value, seen: set[int] | None = None) -> TypeGuard[_TransportValue]:
    scalars = _TRANSPORT_SCALAR_TYPES
    if type(value) in scalars:
        return True
    if isinstance(value, dict) and _mapping(value):
        vid = id(value)
        if seen is not None and vid in seen:
            return True
        for v in value.values():
            if type(v) not in scalars and not _is_transport_value(v, seen):
                return False
        if seen is not None:
            seen.add(vid)
        return True
    if _array(value):
        vid = id(value)
        if seen is not None and vid in seen:
            return True
        for item in value:
            if type(item) not in scalars and not _is_transport_value(item, seen):
                return False
        if seen is not None:
            seen.add(vid)
        return True
    return isinstance(value, (bool, int, float, str))


def _is_transport_record(
    record: dict[str, _Value], *, validated_ids: set[int] | None = None,
) -> TypeGuard[_TransportRecord]:
    scalars = _TRANSPORT_SCALAR_TYPES
    for value in record.values():
        if type(value) not in scalars and not _is_transport_value(value, validated_ids):
            return False
    return True


def _transport_record(
    record: dict[str, _Value], *, validated_ids: set[int] | None = None,
) -> _TransportRecord:
    if _is_transport_record(record, validated_ids=validated_ids):
        return record
    raise ModelingError("transport_projection_record_invalid")


def _is_receipt_groups(value: _TransportValue) -> TypeGuard[Sequence[Sequence[int]]]:
    return _array(value) and all(_array(group) and all(isinstance(rank, int) for rank in group) for group in value)


def _receipt_for_replica(receipt: _TransportRecord, replica: int) -> _TransportRecord:
    from mindie_agent.sim.prediction.collectives.protocol import _build_receipt_invocation_id

    op_id, stage, group_axis = receipt["op_id"], receipt["stage"], receipt["group_axis"]
    collective, communicator_id, coset_id, groups = receipt["collective"], receipt["communicator_id"], receipt["coset_id"], receipt["groups"]
    if not (isinstance(op_id, str) and isinstance(stage, int) and isinstance(group_axis, str)
            and isinstance(collective, str) and isinstance(communicator_id, str)
            and isinstance(coset_id, str) and _is_receipt_groups(groups)):
        raise ModelingError("transport_projection_receipt_identity_invalid")
    invocation_id = _build_receipt_invocation_id(
        op_id=op_id, replica=replica, stage=stage, group_axis=group_axis, collective=collective,
        communicator_id=communicator_id, coset_id=coset_id, groups=groups,
    )
    return {**receipt, "replica": int(replica), "invocation_id": invocation_id}


class DirectedTransportProjection(TypedDict):
    op_id: str
    family: str
    replica: int
    stage: int
    group_axis: str
    group_size: int
    reshard: ReshardAction | None
    plan: BandCollectivePlan | None
    lowered: tuple[LoweredCollective, ...]
    obligations: _TransportRecord | None
    receipt: _TransportRecord | None


_GLOBAL_EP_GROUPS_CACHE_LIMIT = 8


@dataclass(frozen=True, slots=True)
class _EpTopologySnapshot:
    machine: Hardware
    parallel: ParallelSpec
    namespace: str
    collective_startup_mode: str
    runtime_env: RuntimeEnvSemantics | None
    has_primitive_table: bool
    p18_startup_us: float
    p18_eager_startup_us: float
    p18_link_bytes_per_ms: float
    p18_single_peer_cap_bytes_per_ms: float
    p18_single_peer_cap_scopes: frozenset[str]
    p18_measured_scope: str
    p18_measured_collective: str
    p18_measured_world_size: int
    p15_aiv_first_issue_us: float
    p15_issue_interval_us: float
    p15_host_submit_us: float
    p16_stream_event_us: float
    p17_eager_sync_us: float
    p20_pinned_d2h_startup_us: float
    p19_duplex_blocked_us: float
    p19_duplex_eager_us: float
    p19_duplex_bytes_per_ms: float
    p19_uncoalesced_duplex: bool
    vector_invocation_us: float

    def rebuild_topology(self) -> Topology:
        from mindie_agent.sim.prediction.collectives.topology import Topology as _ConcreteTopology

        rebuilt = _ConcreteTopology(
            self.machine,
            self.parallel,
            self.namespace,
            collective_startup_mode=self.collective_startup_mode,
            runtime_env=self.runtime_env,
        )
        rebuilt._has_primitive_table = self.has_primitive_table
        rebuilt.p18_startup_us = self.p18_startup_us
        rebuilt.p18_eager_startup_us = self.p18_eager_startup_us
        rebuilt._p18_link_bytes_per_ms = self.p18_link_bytes_per_ms
        rebuilt._p18_single_peer_cap_bytes_per_ms = self.p18_single_peer_cap_bytes_per_ms
        rebuilt._p18_single_peer_cap_scopes = self.p18_single_peer_cap_scopes
        rebuilt._p18_measured_scope = self.p18_measured_scope
        rebuilt._p18_measured_collective = self.p18_measured_collective
        rebuilt._p18_measured_world_size = self.p18_measured_world_size
        rebuilt._p15_aiv_first_issue_us = self.p15_aiv_first_issue_us
        rebuilt._p15_issue_interval_us = self.p15_issue_interval_us
        rebuilt._p15_host_submit_us = self.p15_host_submit_us
        rebuilt._p16_stream_event_us = self.p16_stream_event_us
        rebuilt._p17_eager_sync_us = self.p17_eager_sync_us
        rebuilt._p20_pinned_d2h_startup_us = self.p20_pinned_d2h_startup_us
        rebuilt._p19_duplex_blocked_us = self.p19_duplex_blocked_us
        rebuilt._p19_duplex_eager_us = self.p19_duplex_eager_us
        rebuilt._p19_duplex_bytes_per_ms = self.p19_duplex_bytes_per_ms
        rebuilt._p19_uncoalesced_duplex = self.p19_uncoalesced_duplex
        rebuilt._vector_invocation_us = self.vector_invocation_us
        return rebuilt


@dataclass(frozen=True, slots=True)
class _EpExplicitActionSpec:
    kind: CollectiveKind
    axis: MeshAxisName
    group_width: int
    op_id: str
    group_ranks: tuple[int, ...]
    directed_peer_bytes: tuple[tuple[int, int, int], ...]
    peer_matrix_bytes: tuple[tuple[int, ...], ...]
    local_copy_bytes: tuple[int, ...]
    transport_rail_id: Slot[int | str]
    source_stage: Slot[int]
    destination_stage: Slot[int]

    def to_reshard_action(self) -> ReshardAction:
        return ReshardAction(
            kind=self.kind,
            axis=self.axis,
            group_width=self.group_width,
            directional_bytes_per_rank=0,
            irreducible=True,
            reason="explicit_edges",
            op_id=self.op_id,
            group_ranks=self.group_ranks,
            directed_peer_bytes=self.directed_peer_bytes,
            source_stage=self.source_stage,
            destination_stage=self.destination_stage,
            transport_rail_id=self.transport_rail_id,
            local_copy_bytes=self.local_copy_bytes,
            peer_matrix_bytes=self.peer_matrix_bytes,
        )


def _topology_ep_snapshot(topology: Topology) -> _EpTopologySnapshot | None:
    from mindie_agent.sim.prediction.collectives.topology import Topology as _ConcreteTopology

    if type(topology) is not _ConcreteTopology or topology._transport_bindings:
        return None
    machine = topology.machine
    if (
        len(topology.collective_protocols) != len(machine.collective_protocols)
        or any(topology.collective_protocols.get(k) != v for k, v in machine.collective_protocols)
        or len(topology.links) != len(machine.links)
        or any(topology.links.get(lk.name) != lk for lk in machine.links)
    ):
        return None
    return _EpTopologySnapshot(
        machine=machine,
        parallel=topology.parallel,
        namespace=topology.namespace,
        collective_startup_mode=topology.collective_startup_mode,
        runtime_env=topology.runtime_env,
        has_primitive_table=topology._has_primitive_table,
        p18_startup_us=topology.p18_startup_us,
        p18_eager_startup_us=topology.p18_eager_startup_us,
        p18_link_bytes_per_ms=topology._p18_link_bytes_per_ms,
        p18_single_peer_cap_bytes_per_ms=topology._p18_single_peer_cap_bytes_per_ms,
        p18_single_peer_cap_scopes=topology._p18_single_peer_cap_scopes,
        p18_measured_scope=topology._p18_measured_scope,
        p18_measured_collective=topology._p18_measured_collective,
        p18_measured_world_size=topology._p18_measured_world_size,
        p15_aiv_first_issue_us=topology._p15_aiv_first_issue_us,
        p15_issue_interval_us=topology._p15_issue_interval_us,
        p15_host_submit_us=topology._p15_host_submit_us,
        p16_stream_event_us=topology._p16_stream_event_us,
        p17_eager_sync_us=topology._p17_eager_sync_us,
        p20_pinned_d2h_startup_us=topology._p20_pinned_d2h_startup_us,
        p19_duplex_blocked_us=topology._p19_duplex_blocked_us,
        p19_duplex_eager_us=topology._p19_duplex_eager_us,
        p19_duplex_bytes_per_ms=topology._p19_duplex_bytes_per_ms,
        p19_uncoalesced_duplex=topology._p19_uncoalesced_duplex,
        vector_invocation_us=topology._vector_invocation_us,
    )


def _ep_plan_action_key(action: ReshardAction) -> _EpExplicitActionSpec | ReshardAction:
    edges = action.directed_peer_bytes
    if (
        edges
        and action.kind not in {"none", "local_slice", "p2p"}
        and edges[0][0] != edges[0][1]
        and edges[0][2] > 0
    ):
        return _EpExplicitActionSpec(
            kind=action.kind,
            axis=action.axis,
            group_width=action.group_width,
            op_id=action.op_id,
            group_ranks=action.group_ranks,
            directed_peer_bytes=edges,
            peer_matrix_bytes=action.peer_matrix_bytes,
            local_copy_bytes=action.local_copy_bytes,
            transport_rail_id=action.transport_rail_id,
            source_stage=action.source_stage,
            destination_stage=action.destination_stage,
        )
    return action


@_bounded_lru_cache(maxsize=_GLOBAL_EP_GROUPS_CACHE_LIMIT)
def _cached_ep_band_groups(
    topo_snapshot: _EpTopologySnapshot,
    target_groups: tuple[tuple[int, ...], ...],
    action_spec: _EpExplicitActionSpec | ReshardAction,
    stack: str,
    eff_dtype: str | None,
    expansion_mode: str | None,
    resolved_algo: str | None,
) -> tuple[str, tuple[BandCollectiveGroup, ...], str, int] | None:
    if not target_groups:
        return None
    from mindie_agent.sim.prediction.collectives.band_plan import (
        BandCollectiveGroup as _BandCollectiveGroup,
    )
    from mindie_agent.sim.prediction.collectives.protocol import lower_reshard_action

    action = action_spec.to_reshard_action() if isinstance(action_spec, _EpExplicitActionSpec) else action_spec
    rebuilt = topo_snapshot.rebuild_topology()
    lowered_list = tuple(
        lower_reshard_action(
            action, grp, rebuilt,
            stack=stack, expansion_mode=expansion_mode, dtype=eff_dtype,
            communicator_id=action.op_id, coset_id=f"g{idx}",
            collective_algorithm=resolved_algo,
        )
        for idx, grp in enumerate(target_groups)
    )
    groups = tuple(_BandCollectiveGroup(ranks=item.group, lowered=item) for item in lowered_list)
    return (
        str(lowered_list[0].collective),
        groups,
        action.axis,
        max((len(item.group) for item in lowered_list), default=0),
    )


def _ep_groups_for_action(
    topology: Topology, snapshot: _EpTopologySnapshot, replica: int, stage: int,
    action: _EpExplicitActionSpec | ReshardAction, options: dict[str, JsonValue],
    stack: str, dtype: str | None, expansion: str | None, algorithm: str | None,
) -> tuple[str, tuple[BandCollectiveGroup, ...], str, int] | None:
    groups = (action.group_ranks,) if action.group_ranks else tuple(
        group for group in topology.groups(
            "ep", replica, action.source_stage.value_or(stage),
            sharding=EMPTY_OP_SHARDING_CONTRACT, metadata=options,
        ) if len(group) > 1
    )
    return _cached_ep_band_groups(
        snapshot, groups, action, stack, dtype, expansion, algorithm.strip() if algorithm else None,
    )


def single_ep_cut_ms(node: LogicalOpNode, topology: Topology, replica: int) -> Slot[float]:
    """Use the same sealed global EP protocol when only one physical cut is requested."""
    if (node.execution.moe.megamoe_geometry.present or not node.sharding.group_axis.present
            or node.sharding.group_axis.value.value != "ep" or not _is_collective_node(node)):
        return EMPTY_SLOT
    stage = node.sharding.source_stage.value_or(node.stage)
    ranks = topology.ranks(replica, stage)
    if not ranks:
        raise ModelingError(f"transport_stage_ranks_missing:{node.op_id}:r{replica}:s{stage}")
    action = _reshard_for_collective_node_logical(node, topology.parallel, source_rank=ranks[0])
    if action is None or action.axis != "ep" or action.kind in {"none", "local_slice", "p2p"}:
        return EMPTY_SLOT
    snapshot = _topology_ep_snapshot(topology)
    if snapshot is None:
        return EMPTY_SLOT
    protocol = _collective_execution(node).protocol
    groups = _ep_groups_for_action(
        topology, snapshot, replica, stage, _ep_plan_action_key(action),
        _collective_group_options(_group_sharding(node, topology.parallel)), "default",
        protocol.value.dtype if protocol.present else _node_primary_dtype_text(node) or None,
        _expansion_mode(node), protocol.value.algorithm if protocol.present else None,
    )
    # Overlapping cosets need the complete merged per-resource sum.
    if groups is None or len(groups[1]) != 1:
        return EMPTY_SLOT
    return Slot.of(groups[1][0].lowered.physical_link_floor_ms)


def project_directed_transport_obligations_logical(
    nodes: Sequence[LogicalOpNode], *, topology: Topology, replica: int = 0, source_rank: int | None = None,
    stack: str = "default", scope_to_replica: bool = False, bound_plan: BandCollectivePlan | None = None,
    ep_projections: dict[tuple[Hashable, ...], DirectedTransportProjection] | None = None,
) -> dict[str, DirectedTransportProjection]:
    """Project forward directed pair/port/die/switch transport obligations for collective SSA nodes."""
    from mindie_agent.sim.prediction.collectives.band_plan import (
        BandCollectivePlan as _BandCollectivePlan,
    )
    from mindie_agent.sim.prediction.collectives.band_plan import (
        build_band_collective_plan_from_reshard,
        publish_evaluated_transport_receipt,
    )

    out: dict[str, DirectedTransportProjection] = {}
    if bound_plan is not None and len(nodes) != 1:
        raise ModelingError("bound_transport_plan_requires_one_occurrence")
    parallel = topology.parallel
    for node in nodes:
        fam = _node_family(node)
        if fam == "barrier":
            continue
        is_mega = node.execution.moe.megamoe_geometry.present
        if not (bound_plan is not None or is_mega or _is_collective_node(node)):
            continue
        src_stage = node.sharding.source_stage.value_or(node.stage)
        stage_ranks = topology.ranks(replica, src_stage)
        if not stage_ranks:
            raise ModelingError(f"transport_stage_ranks_missing:{node.op_id}:r{replica}:s{src_stage}")
        eff_src_rank, memo_key = (stage_ranks[0] if source_rank is None else source_rank), None
        plan: BandCollectivePlan | None
        if bound_plan is not None:
            action, plan = _reshard_for_collective_node_logical(node, parallel, source_rank=eff_src_rank), bound_plan
        elif is_mega:
            action, plan = _megamoe_phase_plans_logical(node, topology, replica=replica, stack=stack)
            if action is None:
                continue
        else:
            action = _reshard_for_collective_node_logical(node, parallel, source_rank=eff_src_rank)
            if action is None:
                continue
            group_sharding, expansion_mode = _group_sharding(node, parallel), _expansion_mode(node)
            protocol = _collective_execution(node).protocol
            algorithm = protocol.value.algorithm if protocol.present else None
            group_options, node_dtype = _collective_group_options(group_sharding), _node_primary_dtype_text(node)
            eff_dtype = protocol.value.dtype if protocol.present else (node_dtype if node_dtype else None)
            topo_snapshot: _EpTopologySnapshot | None = None
            action_key: _EpExplicitActionSpec | ReshardAction = action
            if ep_projections is not None and action.axis == "ep" and not scope_to_replica:
                groups = (action.group_ranks,) if action.group_ranks else topology.groups(
                    "ep", replica, action.source_stage.value if action.source_stage.present else src_stage,
                    sharding=group_sharding, metadata=group_options,
                )
                action_key = _ep_plan_action_key(action)
                memo_key = (
                    id(topology), groups, action_key, fam, src_stage, stack,
                    eff_dtype, expansion_mode, algorithm,
                )
                if (prior := ep_projections.get(memo_key)) is not None:
                    receipt = prior["receipt"]
                    if receipt is not None and prior["replica"] != replica:
                        receipt = _receipt_for_replica(receipt, replica)
                    out[node.op_id] = {**prior, "replica": int(replica), "reshard": action, "receipt": receipt}
                    continue
                if action.kind not in {"none", "local_slice", "p2p"}:
                    topo_snapshot = _topology_ep_snapshot(topology)
            if topo_snapshot is not None:
                cached_groups = _ep_groups_for_action(
                    topology, topo_snapshot, replica, src_stage, action_key, group_options,
                    stack, eff_dtype, expansion_mode, algorithm,
                )
                plan = (
                    _BandCollectivePlan(
                        family=cached_groups[0], groups=cached_groups[1], topology=topology,
                        group_axis=cached_groups[2], group_size=cached_groups[3],
                    )
                    if cached_groups is not None else None
                )
            else:
                plan = build_band_collective_plan_from_reshard(
                    topology, action, replica=replica, stage=src_stage, stack=stack, expansion_mode=expansion_mode,
                    collective_algorithm=algorithm,
                    dtype=eff_dtype,
                    metadata=group_options,
                )
        src_filter = frozenset(stage_ranks) if (scope_to_replica and stage_ranks) else None
        validated_ids: set[int] = set()
        obligations = (
            _transport_record(plan.directed_obligations(source_ranks=src_filter), validated_ids=validated_ids)
            if plan is not None else None
        )
        axis, size = resolve_op_comm_group_spec_logical(node, parallel)
        if plan is not None:
            resolved_axis = plan.group_axis if plan.group_axis else axis
            resolved_size = plan.resolved_group_size if plan.resolved_group_size else size
        else:
            assert action is not None
            resolved_axis, resolved_size = action.group_axis, action.group_size
        receipt = (
            _transport_record(
                publish_evaluated_transport_receipt(
                    obligations, op_id=node.op_id, replica=int(replica), stage=src_stage,
                    family=fam, group_axis=resolved_axis, group_size=resolved_size,
                ),
                validated_ids=validated_ids,
            ) if obligations is not None else None
        )
        out[node.op_id] = {
            "op_id": node.op_id, "family": fam, "replica": int(replica), "stage": src_stage,
            "group_axis": resolved_axis, "group_size": resolved_size, "reshard": action, "plan": plan,
            "lowered": tuple(g.lowered for g in plan.groups) if plan is not None else (),
            "obligations": obligations, "receipt": receipt,
        }
        if memo_key is not None and receipt is not None and ep_projections is not None:
            ep_projections[memo_key] = out[node.op_id]
    return out


def resolve_directed_transport_obligation_logical(
    node: LogicalOpNode, *, topology: Topology, replica: int, bound_plan: BandCollectivePlan | None = None,
    ep_projections: dict[tuple[Hashable, ...], DirectedTransportProjection] | None = None,
) -> DirectedTransportProjection | None:
    """Bind one SSA node to its directed plan and required evaluated receipt."""
    try:
        entry = project_directed_transport_obligations_logical(
            (node,), topology=topology, replica=replica, bound_plan=bound_plan, ep_projections=ep_projections,
        ).get(node.op_id)
    except (ModelingError, ValueError) as exc:
        raise ModelingError(f"transport_projection_failed:r{replica}:{node.op_id}:{exc}") from exc
    if entry is not None and entry["receipt"] is not None:
        return entry
    declared_wire = _node_declared_wire_bytes(node)
    has_required_wire = (
        declared_wire > 0.0 if declared_wire is not None
        else (_is_collective_node(node) and bool(_node_raw_shape(node) or node.sharding.peer_traffic.present))
    )
    if has_required_wire and _node_family(node) != "barrier":
        raise ModelingError(f"transport_obligation_missing:r{replica}:{node.op_id}")
    return None

transport_record = _transport_record
