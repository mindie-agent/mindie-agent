# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise collective planning, accounting, and launch on the shared Engine."""

import ast
from collections.abc import Callable, Mapping
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Literal, Protocol, cast

import pytest
from _support.collective_cases import case, exchange, per_pair_topology, ready_events, topology
from mindie_agent.sim.ir import Slot
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    FabricPortKey,
    ResolvedAbiCapability,
)
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.leaf_linkage import UrmaQueueEntry, UrmaQueueTrace
from mindie_agent.sim.ir.leaf_program import (
    NativePeerProtocolSpec,
    ResourceWorkTerms,
    fabric_pipe_work,
)
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_SHARDING_CONTRACT,
    OpQuantContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_LOWERING_CONTRACT,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT
from mindie_agent.sim.prediction.collectives.band_plan import BandCollectivePlan
from mindie_agent.sim.prediction.collectives.direct_peer import (
    DirectMeshPlan,
    resolve_transport_options,
)
from mindie_agent.sim.prediction.collectives.launch import (
    Mc2LaunchView,
    PrefixedResourceView,
    _LaunchInput,
    build_launch_view,
    launch_native_cohort,
)
from mindie_agent.sim.prediction.collectives.peer_program import (
    _resolve_direct_peer_collective,
    direct_peer_collective,
)
from mindie_agent.sim.prediction.collectives.protocol import lower_collective, select_band
from mindie_agent.sim.prediction.collectives.ring_pairwise import (
    CollectivePlanOptions,
    PairwisePlan,
    RingPlan,
    _collective_declared_hbm_bytes,
)
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.collectives.topology_program import lower_topology_collective
from mindie_agent.sim.prediction.collectives.waves import (
    RECIPE,
    WavePlan,
    _collective_link_bytes,
    _collective_local_copy_bytes,
    startup_waves_recipe,
    startup_waves_selected,
    wave_offsets,
)
from mindie_agent.sim.prediction.communication import MessageFlow
from mindie_agent.sim.prediction.engine import Engine, Resource
from mindie_agent.sim.prediction.operators.moe_transport import _NativePeerExecution
from mindie_agent.sim.prediction.program.binding import RecipeContext
from mindie_agent.sim.prediction.program.stages import KernelProgram, NativeProgram, Stage
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.hardware_links import (
    CollectiveBandSpec,
    Link,
    api_bytes_from_link_volume,
)
from mindie_agent.sim.schema.parallel import ParallelSpec

pytestmark = pytest.mark.tier0


def test_band_plan_cache_reuse_and_wire_accounting() -> None:
    raw = case(tp=2)
    band = CollectiveBandSpec(
        collective="allreduce", stack_id="default", topology_scope="any",
        group_min=2, group_max=2, expansion_mode="AIV",
        payload_min_inclusive=0, payload_max_exclusive=Slot(),
        algorithm="ring", protocol="declared", startup_scope="collective",
        startup_us=10, payload_bytes_per_frame=4, wire_bytes_per_frame=6,
        credit_bytes=0, evidence_id="test_framing",
    )
    raw["machine"]["links"][0]["protocol_bands"] = [band.to_dict()]
    fabric = topology(raw)
    op = exchange(16, family="allreduce")
    plan = fabric.band_collective_plan(op, {0: 16}, expansion_mode="AIV")
    assert isinstance(plan, BandCollectivePlan)
    assert fabric.band_collective_plan(op, {0: 16}, expansion_mode="AIV") is plan

    receipt = plan.evaluated_transport_receipt(op_id=op.op_id, source_ranks=(0,))
    account = plan.accounting(source_ranks=(0,))
    assert account.useful_by_rank == {0: 16}
    assert account.physical_wire_bytes == receipt["total_wire_bytes"] == 24
    assert plan.accounting().physical_wire_bytes == 48

    engine = Engine(fabric.resources())
    complete = plan.start_participants(engine, "band", ready_events(engine, (0, 0.01)))
    engine.advance(until=tuple(complete.values()), first=False)
    assert all(event.done for event in complete.values())
    assert engine.serviced["link:fabric"] == pytest.approx(48)


def test_launch_view_and_prefixed_submission_keep_rank_local_caps() -> None:
    declared = Mc2LaunchView(
        rank=0, peer_labels=(1, 2), peer_classes=((1, "hccs"), (2, "roce")),
        node_ranks=2, intra_latency_ms=Fraction(1, 8), inter_latency_ms=Fraction(1, 4),
        resource_names=(("copy", "die:0:copy"),),
    )
    view = build_launch_view(declared, 1, (0, 2), resource_names={"copy": "die:1:copy"})
    assert view.class_for(0, 0) == "hccs"
    assert view.class_for(1, 2) == "roce"
    assert view.latency_for("roce") == Fraction(1, 4)
    assert dict(declared.resource_names) == {"copy": "die:0:copy"}
    assert dict(view.resource_names) == {"copy": "die:1:copy"}

    engine = Engine((Resource("die:0:copy", 8), Resource("die:1:copy", 8)))
    rank_engine = PrefixedResourceView(engine, 1)
    ready = engine.submit("ready")
    program = KernelProgram((Stage("copy", work={"copy": 8}, caps={"copy": 4}),))
    done = program.start(rank_engine, "rank1", ready)
    engine.advance(until=(done,))
    assert done.time == pytest.approx(2)
    assert engine.serviced == {"die:0:copy": 0, "die:1:copy": 8}


@pytest.mark.parametrize("defer", [False, True])
def test_native_cohort_resolves_directed_queue_arrivals(defer: bool) -> None:
    engine = Engine(())
    launches: list[_LaunchInput] = []
    for rank, release in enumerate((0.0, 1.0)):
        peer = 1 - rank
        queue = UrmaQueueTrace((UrmaQueueEntry(peer, rank, 0, 1, 1, rank, 8),))
        protocol = NativePeerProtocolSpec(
            "urma_peer", (0, 1), rank, 4, 2, queue_trace=Slot.of(queue),
            incoming_peer_ranks=(peer,),
        )
        port = FabricPortKey("nic_port", rank, "p0", "tx")
        stages = (
            Stage("prologue"), Stage("issue"), Stage("transfer", caps={"link": 8}),
            Stage("drain"), Stage("consume"),
        )
        body = _NativePeerExecution(
            protocol, stages, (), (fabric_pipe_work("hccl_tx", 8, port, 8),),
        )
        program = NativeProgram(body, ((port.engine_resource_name, Fraction(8)),))
        launches.append({
            "program": program, "name": f"rank{rank}", "rank_index": rank,
            "ready": engine.submit(f"ready{rank}", latency=release),
            "payload_packet_bytes": 4,
        })
    result = launch_native_cohort(engine, launches, defer=defer)
    engine.advance(until=(result["join"],))
    assert result["rank_indices"] == {"rank0": 0, "rank1": 1}
    assert result["unresolved_edges"] == 0
    assert result["payload_frames"] == {"rank0": {1: 2}, "rank1": {0: 2}}
    assert all(parent.time == pytest.approx(2.0) for parent in result["parents"].values())
    assert sorted(engine.serviced.values()) == pytest.approx([8, 8])


class _PairwiseRecipeFactory(Protocol):
    """RecipeContext's constructor omits the PairwisePlan required by DirectPeerCollective.lower."""

    def __call__(
        self, op: LogicalOpNode | PhysicalKernelOp, work: Mapping[str, float], names: Mapping[str, str],
        rates: Mapping[str, float], core_count: int, /, *,
        native_work: Mapping[str, float], collective_plan: Callable[[], PairwisePlan],
    ) -> RecipeContext: ...


def test_direct_peer_recipe_uses_frozen_plan_options() -> None:
    op = exchange(8)
    standard = direct_peer_collective(chunk_bytes=4, max_inflight_per_rank=1)
    options: CollectivePlanOptions = standard.plan_options
    assert options["chunk_bytes"] == 4
    assert options["max_inflight_per_rank"] == 1

    unlimited = direct_peer_collective(chunk_bytes=2.5, max_physical_chunks=None)
    resolved = resolve_transport_options(unlimited, op)
    assert resolved == unlimited.resolve_transport(op)
    assert resolved.chunk_bytes.value == 2.5
    assert not resolved.max_physical_chunks.present

    fabric = per_pair_topology(2, capacity=8)
    plan = fabric.joint_plan(op, {0: 8}, algorithm="direct_peer")
    assert isinstance(plan, PairwisePlan)
    make_context = cast(_PairwiseRecipeFactory, RecipeContext)
    context = make_context(op, {}, {}, {}, 1, native_work={"link": 8}, collective_plan=lambda: plan)
    assert context.collective_plan is not None and context.collective_plan() is plan
    engine = Engine(fabric.resources())
    done = direct_peer_collective().lower(context).start(engine, "peer", engine.submit("ready"))
    engine.advance(until=(done,))
    assert done.time == pytest.approx(1)
    assert sum(engine.serviced.values()) == pytest.approx(16)


def test_transport_plan_freezes_flows_and_respects_receive_credits() -> None:
    fabric = per_pair_topology(2, capacity=20, framing={"transaction_bytes": 4, "protocol_overhead_bytes": 2})
    flows = (MessageFlow(0, 1, payload) for payload in (10, 2))
    plan = fabric.transport_plan(flows, chunk_bytes=4, receive_capacity_bytes={1: 4})
    assert tuple(tuple(chunk.flow.payload_bytes for chunk in path.chunks) for path in plan.flows) == (
        (4.0, 4.0, 2.0), (2.0,),
    )
    engine = Engine(plan.resources())
    run = plan.start(engine, "chunked", ready_events(engine, (0, 0.05)))
    engine.advance(until=run.completions, first=False)
    report = run.report()
    assert report["receiver_reserved_peak_bytes"] == {1: 4.0}
    assert report["receiver_resident_bytes_at_end"] == {1: 0.0}
    assert sum(engine.serviced.values()) == pytest.approx(24)


def test_topology_matches_channel_identity_to_physical_port() -> None:
    raw = case(tp=2)
    raw["machine"]["links"][0].update(
        scope="node", channel="d2d_intra_node", semantics="per_port", rail_id="rail-a",
    )
    fabric = topology(raw)
    assert fabric.route(0, 1, rail_id="rail-a") == (("fabric", 0, 1),)
    assert fabric.port_key(fabric.links["fabric"], 0, "tx").rail == "rail-a"
    assert fabric.location(1)["rank"] == 1
    assert {resource.name for resource in fabric.resources_for_ranks((0, 1))} == {
        resource.name for resource in fabric.resources()
    }
    with pytest.raises(ValueError, match="physical_route_missing"):
        fabric.route(0, 1, rail_id="rail-b")


def test_topology_program_applies_mesh_service_caps() -> None:
    raw = case(tp=2)
    raw["machine"]["links"][0].update(
        channel="d2d_intra_node", semantics="per_pair", capacity_bytes_per_ms=8, scope="node",
    )
    fabric = topology(raw)
    fabric = type(fabric)(replace(
        fabric.machine, transfer_channels=(("d2d_intra_node", (
            ("mesh_contention_factor", 0.5), ("mesh_contention_min_ranks", 2),
        )),),
    ), fabric.parallel)
    op = exchange(8, family="allreduce")
    plan = fabric.joint_plan(op, {0: 8}, algorithm="direct_mesh")
    program = lower_topology_collective(RecipeContext(op, {}, {}, {}, 1), plan)
    engine = Engine(fabric.resources())
    done = program.start(engine, "mesh", engine.submit("ready"))
    engine.advance(until=(done,))
    assert done.time == pytest.approx(2)
    assert sorted(engine.serviced.values()) == pytest.approx([8, 8])


@pytest.mark.parametrize("chunk_bytes", [None, 2.0])
def test_startup_waves_conserve_rank_payloads(chunk_bytes: float | None) -> None:
    fabric = per_pair_topology(3, capacity=10)
    fabric.collective_startup_mode = "concurrent"
    op = exchange(8)
    assert startup_waves_recipe(op, None, "concurrent") is RECIPE
    assert tuple(wave_offsets(3, 1)) == ((0, 1), (0, 2))
    plan = fabric.joint_plan(op, {0: 8}, algorithm="startup_waves", chunk_bytes=chunk_bytes)
    assert isinstance(plan, WavePlan)
    assert plan.startup_rounds == 1
    engine = Engine(fabric.resources())
    done = plan.start_participants(engine, "waves", ready_events(engine, (0, 0.01, 0.02)))
    engine.advance(until=tuple(done.values()), first=False)
    assert all(event.done for event in done.values())
    assert sum(engine.serviced.values()) == pytest.approx(24)
    with pytest.raises(ModelingError, match="collective_ready_coverage_mismatch"):
        plan.start_participants(engine, "incomplete", {})


_CollectiveKindArg = Literal[
    "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "broadcast", "send", "recv", "direct_peer",
]
_MeshDomainArg = Literal["tp", "dp", "pp", "ep", "pcp", "dcp", "local_tp", "replicated"]
_BindingOriginArg = Literal["caller", "stack_policy", "auto_default", "ideal_hardware_primitive"]


def _logical_collective(
    op_id: str,
    *,
    kind: _CollectiveKindArg = "allreduce",
    axis: _MeshDomainArg = "tp",
    wire_bytes: float | None = 16.0,
    hccl_bytes: float = 0.0,
    hbm_bytes: float = 0.0,
    dtype: DTypeCode = DTypeCode.BF16,
    ranks: tuple[int, ...] = (0, 1),
    lowering: OpLoweringContract = EMPTY_OP_LOWERING_CONTRACT,
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
) -> LogicalOpNode:
    sem = CollectiveSemantics(collective_kind=kind, comm_domain=axis, ordered_group_ranks=ranks)
    rw = ResourceWorkTerms(hccl_bytes=hccl_bytes, hbm_read_bytes=hbm_bytes / 2.0, hbm_write_bytes=hbm_bytes / 2.0)
    eff_lowering = replace(lowering, resource_work=Slot.of(rw)) if (hccl_bytes > 0.0 or hbm_bytes > 0.0) else lowering
    eff_sharding = replace(
        sharding,
        group_axis=sharding.group_axis if sharding.group_axis.present else Slot.of(AxisName(axis)),
        wire_bytes=Slot.of(wire_bytes) if wire_bytes is not None else EMPTY_SLOT,
    )
    tensor = TensorSpec("x", (4, 2), dtype, 16)
    return LogicalOpNode(
        op_id=op_id, semantic_kind="allreduce" if kind == "allreduce" else "alltoall",
        layer_idx=0, role="prefill", logical_inputs=(tensor,), logical_outputs=(tensor,),
        data_deps=(), control_deps=(), quant_role="allreduce" if kind == "allreduce" else "alltoall",
        semantics=Slot.of(sem), quant=OpQuantContract(comm_dtype=Slot.of(dtype)),
        sharding=eff_sharding, execution=OpExecutionContract(lowering=eff_lowering),
    )


def _physical_collective(
    op_id: str,
    *,
    collective: _CollectiveKindArg = "allreduce",
    comm_axis: Literal["tp", "etp", "local_tp", "sp", "dp", "ep", "cp", "pcp", "dcp", "dcp_tp", "dcp_dp", "dcp_a2a", "dcp_pcp", "pp", "ulysses", "cfg", "pd"] = "tp",
    payload_bytes: int = 16,
    ranks: tuple[int, ...] = (0, 1),
    binding_origin: _BindingOriginArg = "ideal_hardware_primitive",
    payload_matrix_bytes: tuple[tuple[float, ...], ...] = (),
    aclnn_symbol: str = "HcclAllReduce",
) -> PhysicalKernelOp:
    abi = ResolvedAbiCapability(
        implementation_id="hccl_test", aclnn_symbol=aclnn_symbol, abi_available=True,
        fallback_reason=EMPTY_SLOT, launch_path="hccl",
        binding_origin=binding_origin,
        comm_quant_mode=EMPTY_SLOT,
    )
    spec = CollectiveKernelSpec(
        collective=collective,
        comm_axis=comm_axis,
        payload_bytes=payload_bytes,
        dtype=DTypeCode.BF16,
        payload_matrix_bytes=payload_matrix_bytes,
    )
    group = HcclCommGroup(group_id=f"g:{op_id}", ranks=ranks, transport="HCCS")
    return PhysicalKernelOp(
        occurrence_key=(0, 0, 0, op_id), source_logical_ids=(op_id,), family="allreduce",
        abi_binding=abi, inputs=(), outputs=(), spec=spec, workspace_bytes=0,
        hccl_group=Slot.of(group), stream_id=0, capture_mode="eager", data_deps=(), control_deps=(),
    )


def _typed_topology(
    tp: int,
    *,
    link_semantics: Literal["shared", "per_pair"] = "shared",
    capacity: float = 1000.0,
    bands: tuple[CollectiveBandSpec, ...] = (),
) -> Topology:
    dies = tuple(
        Device(
            rank=r, memory_bytes=1024 ** 3,
            compute_peaks=(("bf16", 1e9), ("fp32", 1e9)),
            rates=(("memory", 1e9), ("vector", 1e9)),
            compute_units=4,
        )
        for r in range(tp)
    )
    if link_semantics == "per_pair":
        links = tuple(
            Link(f"p{src}{dst}", capacity, (src, dst), semantics="per_pair", protocol_bands=bands)
            for src in range(tp) for dst in range(src + 1, tp)
        )
    else:
        links = (Link("fabric", capacity, tuple(range(tp)), semantics="shared", protocol_bands=bands),)
    hw = Hardware("declared-gpu", dies, links, arch_family="declared", ranks_per_node=tp)
    return Topology(hw, ParallelSpec(dp=1, tp=tp, pp=1, ep=1))


def test_logical_and_physical_collectives_pure_ir_end_to_end() -> None:
    band = CollectiveBandSpec(
        collective="allreduce", stack_id="default", topology_scope="any",
        group_min=2, group_max=2, expansion_mode="aiv",
        payload_min_inclusive=0, payload_max_exclusive=Slot(),
        algorithm="ring", protocol="declared", startup_scope="collective",
        startup_us=10, payload_bytes_per_frame=4, wire_bytes_per_frame=6,
        credit_bytes=0, evidence_id="test_pure_ir",
    )
    fabric = _typed_topology(2, bands=(band,))

    logical_ar = _logical_collective("logical.ar", kind="allreduce", wire_bytes=16.0)
    plan_l = fabric.band_collective_plan(logical_ar, {0: 16.0}, expansion_mode="AIV")
    assert isinstance(plan_l, BandCollectivePlan)
    assert plan_l.accounting().physical_wire_bytes == 48
    assert isinstance(fabric.ring_plan(logical_ar, 0), RingPlan)
    assert fabric.accounting(logical_ar, 0).physical_wire_bytes == 32
    selected = select_band(logical_ar, (0, 1), fabric, 16, expansion_mode="AIV")
    assert selected.algorithm == band.algorithm and selected.expansion_mode == "aiv"
    assert lower_collective(logical_ar, (0, 1), fabric, 16, expansion_mode="AIV").total_wire_bytes == 48

    # LogicalOpNode without wire_bytes resolves from resource_work.hccl_bytes; pure SSA tensor bytes do not mask local_hbm
    logical_rw = _logical_collective("logical.rw", kind="allreduce", wire_bytes=None, hccl_bytes=16.0, hbm_bytes=0.0)
    assert _collective_link_bytes(logical_rw) == 16.0
    assert _collective_declared_hbm_bytes(logical_rw) == 0.0
    logical_hbm = _logical_collective("logical.hbm", kind="allreduce", wire_bytes=16.0, hbm_bytes=64.0)
    assert _collective_declared_hbm_bytes(logical_hbm) == 64.0
    logical_cert = replace(logical_rw, execution=OpExecutionContract(memory=OpMemoryContract(cert_hbm_bytes=Slot.of(40.0))))
    assert _collective_declared_hbm_bytes(logical_cert) == 40.0

    # PP axis suppression for pure SSA LogicalOpNode
    logical_pp = _logical_collective("logical.pp", kind="allreduce", axis="pp", sharding=OpShardingContract(destination_stage=Slot.of(1)))
    assert fabric.band_collective_plan(logical_pp, {0: 16.0}, expansion_mode="AIV") is None

    # PhysicalKernelOp end-to-end + exact inverse of api_bytes_from_link_volume + G<=1 zero-division guard
    phys_ar = _physical_collective("phys.ar", collective="allreduce", payload_bytes=16, ranks=(0, 1))
    assert _collective_link_bytes(phys_ar) == 16.0
    assert api_bytes_from_link_volume("allreduce", 2, _collective_link_bytes(phys_ar)) == 16.0
    phys_rs = _physical_collective("phys.rs", collective="reduce_scatter", payload_bytes=16, ranks=(0, 1, 2, 3))
    assert api_bytes_from_link_volume("reduce_scatter", 4, _collective_link_bytes(phys_rs)) == 16.0
    phys_ag = _physical_collective("phys.ag", collective="allgather", payload_bytes=16, ranks=(0, 1, 2, 3))
    assert api_bytes_from_link_volume("allgather", 4, _collective_link_bytes(phys_ag)) == 16.0
    phys_singleton = _physical_collective("phys.g1", collective="allreduce", payload_bytes=16, ranks=(0,))
    assert _collective_link_bytes(phys_singleton) == 0.0
    phys_a2av = _physical_collective(
        "phys.a2av", collective="alltoallv", payload_bytes=0, ranks=(0, 1),
        payload_matrix_bytes=((4.0, 12.0), (8.0, 4.0)),
    )
    assert _collective_link_bytes(phys_a2av) == 12.0
    assert _collective_local_copy_bytes(phys_a2av) == Slot.of(4.0)
    assert isinstance(fabric.band_collective_plan(phys_ar, {0: 16.0}, expansion_mode="AIV"), BandCollectivePlan)
    assert lower_collective(phys_ar, (0, 1), fabric, 16, expansion_mode="AIV").total_wire_bytes == 48


def test_pure_ir_waves_direct_peer_and_mesh_lowering() -> None:
    # startup_waves_selected on LogicalOpNode (binding_state & abi_id) and PhysicalKernelOp (binding_origin)
    unbound_a2a = _logical_collective(
        "a2a.unbound", kind="alltoall",
        lowering=OpLoweringContract(binding_state=Slot.of("unbound_formula_projection")),
    )
    assert startup_waves_selected(unbound_a2a, "concurrent")
    assert startup_waves_recipe(unbound_a2a, None, "concurrent") is RECIPE
    bound_state_a2a = _logical_collective(
        "a2a.bound_state", kind="alltoall",
        lowering=OpLoweringContract(binding_state=Slot.of("bound_implementation")),
    )
    assert not startup_waves_selected(bound_state_a2a, "concurrent")
    bound_abi_a2a = _logical_collective(
        "a2a.bound_abi", kind="alltoall",
        lowering=OpLoweringContract(abi_id=Slot.of("HcclAlltoAll")),
    )
    assert not startup_waves_selected(bound_abi_a2a, "concurrent")
    phys_ideal = _physical_collective("phys.a2a", collective="alltoall", binding_origin="ideal_hardware_primitive")
    phys_bound = _physical_collective("phys.a2a.b", collective="alltoall", binding_origin="stack_policy")
    assert startup_waves_selected(phys_ideal, "concurrent")
    assert not startup_waves_selected(phys_bound, "concurrent")

    # direct_peer P2P resolution for LogicalOpNode (send/recv & SymbolName .value.value) and PhysicalKernelOp
    logical_send = _logical_collective("p2p.send", kind="send", axis="pp")
    logical_recv = _logical_collective("p2p.recv", kind="recv", axis="pp")
    logical_sym = _logical_collective(
        "p2p.sym", kind="alltoall",
        lowering=OpLoweringContract(aclnn_symbol=Slot.of(SymbolName("hcom_send"))),
    )
    phys_send = _physical_collective("phys.send", collective="send", comm_axis="pp", aclnn_symbol="HcclSend")
    assert _resolve_direct_peer_collective(logical_send) == "p2p"
    assert _resolve_direct_peer_collective(logical_recv) == "p2p"
    assert _resolve_direct_peer_collective(logical_sym) == "p2p"
    assert _resolve_direct_peer_collective(phys_send) == "p2p"

    # resolve_transport_options + direct_peer + direct_mesh topology_program with LogicalOpNode in RecipeContext
    dp_recipe = direct_peer_collective(chunk_bytes=4, max_inflight_per_rank=1)
    assert resolve_transport_options(dp_recipe, unbound_a2a).chunk_bytes == Slot.of(4.0)
    fabric = _typed_topology(2, link_semantics="per_pair", capacity=8.0)
    logical_ar = _logical_collective("mesh.ar", kind="allreduce", wire_bytes=8.0)
    mesh_plan = fabric.joint_plan(logical_ar, {0: 8.0}, algorithm="direct_mesh")
    assert isinstance(mesh_plan, DirectMeshPlan)
    program = lower_topology_collective(RecipeContext(logical_ar, {}, {}, {}, 1), mesh_plan)
    engine = Engine(fabric.resources())
    done = program.start(engine, "logical_mesh", engine.submit("ready"))
    engine.advance(until=(done,))
    assert sorted(engine.serviced.values()) == [8.0, 8.0]


def test_collectives_ast_pure_ir_and_zero_legacy_ratchet() -> None:
    root = Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "prediction" / "collectives"
    owned_files = (
        "band_plan.py", "direct_peer.py", "peer_program.py", "plans.py",
        "protocol.py", "ring_pairwise.py", "topology.py", "topology_program.py", "waves.py",
    )
    banned_attrs = {"recipe", "local_shape", "semantic_shape", "padded_shape", "launch_shape", "precision_abi"}
    bridge_only_attrs = {"link_bytes", "hbm_bytes", "link_scope", "kernel_binding"}
    for filename in owned_files:
        source = (root / filename).read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "fusion_regions" in node.module:
                # Replay reads SSA declarations through these typed accessors.
                # Region construction and legacy recipe projections stay outside transport.
                allowed = {
                    "ring_pairwise.py": {"is_structural_iteration_node", "iteration_resource_work"},
                    "waves.py": {"iteration_wire_bytes"},
                }
                assert node.module == "mindie_agent.sim.prediction.fusion_regions"
                assert {item.name for item in node.names} <= allowed.get(filename, set())
            if isinstance(node, ast.Import) and any("fusion_regions" in item.name for item in node.names):
                raise AssertionError(f"{filename}:{node.lineno} imports fusion_regions directly")
            if isinstance(node, ast.Attribute):
                if node.attr == "semantic_projection":
                    raise AssertionError(f"{filename}:{node.lineno} calls semantic_projection")
                if node.attr in banned_attrs and isinstance(node.value, ast.Name) and node.value.id in {"op", "call"}:
                    raise AssertionError(f"{filename}:{node.lineno} reads forbidden .{node.attr}")
                if (
                    node.attr in bridge_only_attrs
                    and filename not in {"waves.py", "ring_pairwise.py"}
                    and isinstance(node.value, ast.Name)
                    and node.value.id in {"op", "call"}
                ):
                    raise AssertionError(f"{filename}:{node.lineno} reads bridge-only .{node.attr}")
