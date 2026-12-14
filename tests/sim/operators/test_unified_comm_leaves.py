# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit tests for L3 fabric consolidation across all 4 comm leaf sites."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.sim.hub.evaluator import _bind_fabric, _dispatch_scale_traffic
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    FabricPortKey,
    HcclOpExpansionMode,
    ModelingError,
    PhysicalRouteKey,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
)
from mindie_agent.sim.ir.leaf_linkage import (
    CacheTransferContract,
    RoutingRealizationContract,
    TokenRouteWitness,
)
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, PipeWorkTerm
from mindie_agent.sim.ir.leaf_specs import (
    AicpuCommKernelSpec,
    CacheCommitKernelSpec,
    CollectiveKernelSpec,
    DirectedWireTransfer,
    GdnParams,
    MoeDispatchKernelSpec,
    RecurrentKernelSpec,
    RecurrentStateTransfer,
)
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.collectives import (
    AICPU_COMM_LEAF_DESCRIPTOR,
    COLLECTIVES_DESCRIPTOR,
    CollectiveLeaf,
)
from mindie_agent.sim.prediction.operators.collectives import leaf as collectives_leaf_mod
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    CCU_MULTISTREAM_TWO_RANK_SWITCH_BYTES,
)
from mindie_agent.sim.prediction.operators.moe_transport import MoeTransportLeaf, bind_native_peer
from mindie_agent.sim.prediction.operators.recurrent import RECURRENT_DESCRIPTOR
from mindie_agent.sim.prediction.operators.sparse_indexer.leaf import SPARSE_INDEXER_LEAF
from mindie_agent.sim.prediction.runtime.engine import Resource
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program

pytestmark = pytest.mark.tier0

_A5 = "Ascend950DT_9582"
_A3 = "Ascend910_9382"
_A2 = "Ascend910B4"


def _group(hw: ResolvedHardwareEnv, ranks: tuple[int, ...], tier_name: str, *, transport: str = "") -> HcclCommGroup:
    tier = hw.fabric.value.tier(tier_name).value
    tx = transport or ("RoCE" if tier_name in {"d2d_inter_node", "d2d_inter_pod"} else "HCCS")
    return HcclCommGroup(
        f"g:{tier_name}",
        ranks,
        tx,
        fabric_tier=tier.tier,
        link_semantics=tier.semantics,
        effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(len(ranks)),
    )


def _collective_op(
    hw: ResolvedHardwareEnv,
    *,
    collective: str = "allreduce",
    symbol: str = "HcclAllReduce",
    mode: HcclOpExpansionMode = "CCU_MS",
    ranks: tuple[int, ...] = (0, 1, 2, 3),
    tier_name: str = "d2d_intra_node",
    payload_bytes: int = 65_536,
    dtype: DTypeCode = DTypeCode.BF16,
    reduction_op_kind: str = "sum",
    chunk_bytes: int = 0,
    capture_mode: str = "aclgraph_full",
) -> PhysicalKernelOp:
    group = _group(hw, ranks, tier_name)
    abi = ResolvedAbiCapability(
        collective, symbol, True, EMPTY_SLOT, "hccl", "caller", EMPTY_SLOT,
        hccl_expansion_mode=Slot.of(mode),
    )
    spec = CollectiveKernelSpec(
        collective=collective,
        payload_bytes=payload_bytes,
        dtype=dtype,
        reduction_op_kind=reduction_op_kind,
        chunk_bytes=chunk_bytes,
    )
    return PhysicalKernelOp(
        (0, 0, ranks[0], collective), (collective,), "collectives", abi, (), (), spec,
        0, Slot.of(group), 0, capture_mode, (), (),
    )


def _assert_directional_ports(program: LeafExecutionProgram) -> list[FabricPortKey]:
    ports: list[FabricPortKey] = []
    for stage, _ in program.stage_runs():
        for term in stage.work.extended:
            if isinstance(term, PipeWorkTerm) and term.fabric.present:
                port = term.fabric.value.port
                assert port.direction in {"tx", "rx"}
                assert port.direction == ("tx" if term.pipe == "hccl_tx" else "rx")
                ports.append(port)
    return ports


# ---------------------------------------------------------------------------
# 1. CollectiveLeaf: CCU_MS, Multi-Slice CCU Sync, & Companion AICPU Triggers
# ---------------------------------------------------------------------------


def test_collective_leaf_ccu_ms_mode_and_selector_downgrades() -> None:
    hw = resolve_hardware_env(_A5)
    leaf = CollectiveLeaf()

    # Both executors move the same bytes. Their reduction mechanisms differ.
    op_ms = _collective_op(hw, mode="CCU_MS", payload_bytes=4 * 1024 * 1024, capture_mode="eager")
    op_sched = _collective_op(hw, mode="CCU_SCHED", payload_bytes=4 * 1024 * 1024, capture_mode="eager")
    prog_ms = leaf.build_program(op_ms, hw)
    prog_sched = leaf.build_program(op_sched, hw)

    assert prog_ms.core_type == "HCCL"
    assert prog_sched.core_type == "HCCL"
    assert prog_ms.stages[0].stage_id == "publish_peer_buffers"
    assert all(stage.work.total_aiv_ops == 0 and stage.work.aicpu_ms == 0.0 for stage in prog_ms.stages)
    assert prog_ms.total_work.total_aiv_ops == 0
    assert prog_ms.lineage.theoretical_bound.compute_floor_us == 0.0
    assert _assert_directional_ports(prog_ms)
    ms_sync = sum(s.latency_ms for s in prog_ms.stages if s.stage_id in {"publish_peer_buffers", "ccu_postsync"})
    sched_sync = sum(s.latency_ms for s in prog_sched.stages if s.stage_id in {"publish_peer_buffers", "ccu_postsync"})
    assert ms_sync > 0 and sched_sync > 0
    assert prog_ms.total_work.hccl_bytes == prog_sched.total_work.hccl_bytes == 6 * 1024 * 1024
    ms_reduce = next(s for s in prog_ms.stages if s.stage_id == "reduce.0")
    sched_reduce = next(s for s in prog_sched.stages if s.stage_id == "reduce.0")
    assert ms_reduce.deliveries == sched_reduce.deliveries
    assert sched_reduce.latency_ms == pytest.approx(1024**2 / 35e6)
    assert ms_reduce.latency_ms < sched_reduce.latency_ms

    # INT8 SUM and a 2-rank payload at 8 MiB both bypass CCU_SCHED.
    prog_int8 = leaf.build_program(
        _collective_op(hw, mode="CCU_MS", dtype=DTypeCode.INT8, payload_bytes=65_536, capture_mode="eager"), hw,
    )
    assert prog_int8.core_type == "AICPU" and prog_int8.total_work.aicpu_ms > 0
    assert all(stage.work.total_aiv_ops == 0 for stage in prog_int8.stages)
    prog_2p_big = leaf.build_program(
        _collective_op(
            hw, mode="CCU_MS", ranks=(0, 1),
            payload_bytes=CCU_MULTISTREAM_TWO_RANK_SWITCH_BYTES, capture_mode="eager",
        ), hw,
    )
    prog_2p_sched = leaf.build_program(
        _collective_op(
            hw, mode="CCU_SCHED", ranks=(0, 1),
            payload_bytes=CCU_MULTISTREAM_TWO_RANK_SWITCH_BYTES, capture_mode="eager",
        ), hw,
    )
    assert [s.latency_ms for s in prog_2p_big.stages] == pytest.approx([s.latency_ms for s in prog_2p_sched.stages])

    # CCU_MS rejected fail-closed on non-A5 architectures.
    hw_a3 = resolve_hardware_env(_A3)
    with pytest.raises(ValueError, match="collective_ccu_unsupported:A3"):
        leaf.build_program(_collective_op(hw_a3, mode="CCU_MS"), hw_a3)


def test_collective_leaf_multi_slice_ccu_sync_and_byte_conservation() -> None:
    hw = resolve_hardware_env(_A5)
    leaf = CollectiveLeaf()
    payload = 64 * 1024 * 1024
    single = leaf.build_program(_collective_op(hw, mode="CCU_MS", payload_bytes=payload, chunk_bytes=32 * 1024 * 1024), hw)
    sliced = leaf.build_program(_collective_op(hw, mode="CCU_MS", payload_bytes=payload, chunk_bytes=8 * 1024 * 1024), hw)

    presyncs = [s for s in sliced.stages if s.stage_id in {"publish_peer_buffers"} or s.stage_id.startswith("ccu_presync.")]
    postsyncs = [s for s in sliced.stages if s.stage_id.startswith("ccu_postsync.")]
    assert len(presyncs) == 2
    assert len(postsyncs) == 2
    assert sliced.total_work.hccl_bytes == single.total_work.hccl_bytes
    assert sliced.lineage.theoretical_bound.link_floor_us == pytest.approx(single.lineage.theoretical_bound.link_floor_us)
    assert sum(s.latency_ms for s in (*presyncs, *postsyncs)) > sum(
        s.latency_ms for s in single.stages if s.stage_id in {"publish_peer_buffers", "ccu_postsync"}
    )


def test_collective_leaf_companion_aicpu_triggers_on_prod_p2p_and_roce() -> None:
    hw = resolve_hardware_env(_A5)
    leaf = CollectiveLeaf()

    # PROD reduction under CCU_MS -> companion aicpu_launch (never AIV); eager > captured.
    prod_cap = leaf.build_program(
        _collective_op(hw, mode="CCU_MS", reduction_op_kind="prod", capture_mode="aclgraph_full"), hw,
    )
    prod_eager = leaf.build_program(
        _collective_op(hw, mode="CCU_MS", reduction_op_kind="prod", capture_mode="eager"), hw,
    )
    assert any(s.stage_id == "aicpu_launch" for s in prod_cap.stages)
    assert prod_eager.total_work.aicpu_ms > prod_cap.total_work.aicpu_ms
    assert prod_eager.core_type == "AICPU"
    assert prod_eager.lineage.core_type == "HCCL"

    # P2P Send under CCU_MS -> companion aicpu_p2p_launch.
    p2p = leaf.build_program(
        _collective_op(
            hw, collective="send", symbol="HcclSend", mode="CCU_MS", ranks=(0, 1), capture_mode="eager",
        ), hw,
    )
    assert any(s.stage_id == "aicpu_p2p_launch" for s in p2p.stages)
    assert p2p.total_work.aicpu_ms > 0.0
    assert _assert_directional_ports(p2p)

    # Inter-node RoCE -> aicpu_rdma on nic_port.
    roce = leaf.build_program(
        _collective_op(hw, mode="CCU_MS", ranks=(0, 8), tier_name="d2d_inter_node", capture_mode="eager"), hw,
    )
    assert any(s.stage_id == "aicpu_launch" for s in roce.stages)
    ports = _assert_directional_ports(roce)
    assert ports and all(p.resource_kind == "nic_port" for p in ports)


# ---------------------------------------------------------------------------
# 2. Absorbed AicpuCommKernelSpec in Unified CollectiveLeaf
# ---------------------------------------------------------------------------


def test_aicpu_comm_leaf_deleted_and_absorbed_into_collective_leaf() -> None:
    deleted_path = Path(collectives_leaf_mod.__file__).with_name("aicpu_comm_leaf.py")
    assert not deleted_path.exists()

    registry = DefaultLeafFamilyRegistry()
    assert AICPU_COMM_LEAF_DESCRIPTOR.kernel is COLLECTIVES_DESCRIPTOR.kernel
    assert isinstance(AICPU_COMM_LEAF_DESCRIPTOR.kernel, CollectiveLeaf)
    assert registry.descriptor_for_family("aicpu_comm").value is AICPU_COMM_LEAF_DESCRIPTOR

    hw = resolve_hardware_env(_A5)
    group = _group(hw, (0, 1), "d2d_intra_node")
    route_tx = PhysicalRouteKey(0, 1, "d2d_intra_node", "d2d_intra_node:0_to_1", "tx")
    port_tx = FabricPortKey("switch_rail", 0, "d2d_intra_node:0_to_1", "tx")
    route_rx = PhysicalRouteKey(1, 0, "d2d_intra_node", "d2d_intra_node:0_to_1", "rx")
    port_rx = FabricPortKey("switch_rail", 0, "d2d_intra_node:0_to_1", "bidir")
    spec = AicpuCommKernelSpec(
        collective="allreduce",
        comm_domain="tp:0,1",
        group_ranks=(0, 1),
        payload_bytes=16_384,
        transfers=(
            DirectedWireTransfer(route_tx, port_tx, 8_192),
            DirectedWireTransfer(route_rx, port_rx, 8_192),
        ),
    )
    abi = ResolvedAbiCapability(
        "aicpu_comm_companion", "HcclAllReduce", True, EMPTY_SLOT, "hccl", "caller", EMPTY_SLOT,
        hccl_expansion_mode=Slot.of("CCU_MS"),
    )
    op = PhysicalKernelOp(
        (0, 0, 0, "ar.aicpu_comm"), ("ar",), "aicpu_comm", abi, (), (), spec,
        0, Slot.of(group), 0, "eager", (), (),
    )
    assert registry.lookup(op) is AICPU_COMM_LEAF_DESCRIPTOR
    program = CollectiveLeaf().build_program(op, hw)
    assert program.core_type == "AICPU"
    assert [s.stage_id for s in program.stages] == [
        "comm_ready", "expand_descriptors", "expand_ready",
        "wire_exec.sdma.0", "wire_exec.sdma.1",
        "wire_done", "supervisor_teardown", "comm_done",
    ]
    assert program.total_work.hccl_bytes == 8_192
    assert program.total_work.hbm_read_bytes == program.memory_delta.hbm_read_bytes == 8_192
    assert program.total_work.hbm_write_bytes == program.memory_delta.hbm_write_bytes == 8_192
    assert sum(t.amount for t in program.total_work.extended if t.pipe == "sdma") == 16_384
    assert program.lineage.theoretical_bound.link_floor_us > 0.0
    assert len(_assert_directional_ports(program)) == 2

    # A2 AI_CPU AllReduce still fails closed.
    hw_a2 = resolve_hardware_env(_A2)
    a2_op = replace(op, abi_binding=replace(abi, hccl_expansion_mode=Slot.of("AI_CPU")), hccl_group=EMPTY_SLOT)
    with pytest.raises(ModelingError, match="aicpu_comm_expansion_unsupported:A2:AI_CPU:allreduce"):
        CollectiveLeaf().build_program(a2_op, hw_a2)


# ---------------------------------------------------------------------------
# 3. MoeTransportLeaf Unified on fabric_physics.py
# ---------------------------------------------------------------------------


def test_moe_transport_hccl_and_native_peer_use_unified_fabric_physics() -> None:
    hw = resolve_hardware_env(_A5)
    group = _group(hw, (0, 1), "d2d_intra_node")
    routing = RoutingRealizationContract(
        "c3a", "balanced", 2, 2, 2, 0, 1, 2, 1, 1, (1,), 1, 1.0, 1, 1.0,
        ordered_routes=(TokenRouteWitness(0, 0, 0, 1, 0, 0), TokenRouteWitness(1, 0, 0, 0, 0, 1)),
    )
    abi_ms = ResolvedAbiCapability(
        "moe_transport_alltoallv", "HcclAlltoAllV", True, EMPTY_SLOT, "hccl", "caller", EMPTY_SLOT,
        hccl_expansion_mode=Slot.of("CCU_MS"),
    )
    spec = MoeDispatchKernelSpec(
        variant="moe_alltoallv", stage="dispatch", tokens=1, hidden_size=128,
        routing=Slot.of(routing), activation_scale_bytes_per_row=Slot.of(16),
    )
    op = PhysicalKernelOp(
        (0, 0, 0, "moe_a2av"), ("moe_a2av",), "moe_transport", abi_ms, (), (), spec,
        0, Slot.of(group), 0, "eager", (), (),
    )
    program = MoeTransportLeaf().build_program(op, hw)
    assert program.core_type == "HCCL"
    assert any(s.stage_id == "values_alltoallv_ready" and s.stage_role == "launch" for s in program.stages)
    assert any(s.stage_id == "expert_counts_allgather_ready" and s.stage_role == "launch" for s in program.stages)
    assert any(s.stage_id == "scales_alltoallv_ready" and s.stage_role == "launch" for s in program.stages)
    assert program.lineage.theoretical_bound.link_floor_us > 0.0
    assert _assert_directional_ports(program)
    # Verify real lower_leaf_program + _bind_fabric binds all directional ports cleanly.
    lowered = lower_leaf_program(program, hw)
    resources: dict[str, Resource] = {}
    _bind_fabric(hw, op, lowered, resources)
    assert resources

    # DeepEP UBMEM native peer path preserves 5-stage contract and binds cleanly.
    ub_abi = ResolvedAbiCapability(
        "ep_alltoall_dispatch", "ep_alltoall_dispatch", True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT,
    )
    ub_op = PhysicalKernelOp(
        (0, 0, 0, "ep_ubmem"), ("ep_ubmem",), "moe_transport", ub_abi, (), (),
        replace(spec, variant="moe_ep_alltoall_normal", activation_scale_bytes_per_row=EMPTY_SLOT),
        0, Slot.of(group), 0, "eager", (), (),
    )
    ub_prog = MoeTransportLeaf().build_program(ub_op, hw)
    assert ub_prog.execution_kind == "native_peer"
    assert ub_prog.core_type == "HCCL"
    assert ub_prog.stages[0].stage_id == "peer_routes_ready" and ub_prog.stages[0].stage_role == "launch"
    assert _assert_directional_ports(ub_prog)
    native = bind_native_peer(ub_prog, hw)
    assert native.work


def test_moe_transport_aicpu_eager_roce_scale_traffic_and_a3_captured_aiv() -> None:
    routing = RoutingRealizationContract(
        "c3a", "balanced", 2, 2, 2, 0, 1, 2, 1, 1, (1,), 1, 1.0, 1, 1.0,
        ordered_routes=(TokenRouteWitness(0, 0, 0, 1, 0, 0), TokenRouteWitness(1, 0, 0, 0, 0, 1)),
    )
    leaf = MoeTransportLeaf()

    # 1. A3 AI_CPU eager and A5 inter-node RoCE keep core_type == "HCCL" while charging launch latency.
    hw_a3 = resolve_hardware_env(_A3)
    a3_group = _group(hw_a3, (0, 1), "d2d_intra_node")
    a3_spec = MoeDispatchKernelSpec(
        variant="moe_alltoallv", stage="dispatch", tokens=1, hidden_size=128,
        routing=Slot.of(routing), activation_scale_bytes_per_row=Slot.of(16),
    )
    a3_aicpu_abi = ResolvedAbiCapability(
        "moe_transport_alltoallv", "HcclAlltoAllV", True, EMPTY_SLOT, "hccl", "caller", EMPTY_SLOT,
        hccl_expansion_mode=Slot.of("AI_CPU"),
    )
    a3_aicpu_op = PhysicalKernelOp(
        (0, 0, 0, "moe_a3_aicpu"), ("moe_a3_aicpu",), "moe_transport", a3_aicpu_abi, (), (), a3_spec,
        0, Slot.of(a3_group), 0, "eager", (), (),
    )
    a3_aicpu_prog = leaf.build_program(a3_aicpu_op, hw_a3)
    assert a3_aicpu_prog.core_type == "HCCL"
    assert a3_aicpu_prog.total_work.aicpu_ms == 0.0
    assert any(s.stage_role == "launch" and s.latency_ms > 0.0 for s in a3_aicpu_prog.stages)

    hw_a5 = resolve_hardware_env(_A5)
    a5_roce_group = _group(hw_a5, (0, 8), "d2d_inter_node", transport="RoCE")
    a5_roce_abi = ResolvedAbiCapability(
        "moe_transport_alltoallv", "HcclAlltoAllV", True, EMPTY_SLOT, "hccl", "caller", EMPTY_SLOT,
        hccl_expansion_mode=Slot.of("CCU_MS"),
    )
    a5_roce_op = PhysicalKernelOp(
        (0, 0, 0, "moe_a5_roce"), ("moe_a5_roce",), "moe_transport", a5_roce_abi, (), (), a3_spec,
        0, Slot.of(a5_roce_group), 0, "eager", (), (),
    )
    a5_roce_prog = leaf.build_program(a5_roce_op, hw_a5)
    assert a5_roce_prog.core_type == "HCCL"
    assert a5_roce_prog.total_work.aicpu_ms == 0.0
    assert any(s.stage_role == "launch" and s.latency_ms > 0.0 for s in a5_roce_prog.stages)
    roce_ports = _assert_directional_ports(a5_roce_prog)
    assert roce_ports and all(p.resource_kind == "nic_port" for p in roce_ports)

    # 2. Exact stage IDs ("scales_alltoallv" and "dispatch") preserve evaluator._dispatch_scale_traffic.
    assert any(s.stage_id == "scales_alltoallv" for s in a3_aicpu_prog.stages)
    assert (
        _dispatch_scale_traffic(a3_spec, a3_aicpu_prog, reading=True),
        _dispatch_scale_traffic(a3_spec, a3_aicpu_prog, reading=False),
    ) == (16, 16)
    a2a_spec = replace(a3_spec, variant="moe_alltoall")
    a2a_abi = ResolvedAbiCapability(
        "moe_transport_alltoall", "HcclAlltoAll", True, EMPTY_SLOT, "hccl", "caller", EMPTY_SLOT,
        hccl_expansion_mode=Slot.of("AIV"),
    )
    a2a_op = PhysicalKernelOp(
        (0, 0, 0, "moe_a3_a2a"), ("moe_a3_a2a",), "moe_transport", a2a_abi, (), (), a2a_spec,
        0, Slot.of(a3_group), 0, "aclgraph_full", (), (),
    )
    a2a_prog = leaf.build_program(a2a_op, hw_a3)
    assert any(s.stage_id == "dispatch" for s in a2a_prog.stages)
    assert (
        _dispatch_scale_traffic(a2a_spec, a2a_prog, reading=True),
        _dispatch_scale_traffic(a2a_spec, a2a_prog, reading=False),
    ) == (16, 16)

    # An unrelated P18 host issue sample cannot supply intra-node launch work.
    assert not any(s.stage_id.endswith("wire_startup") for s in a2a_prog.stages)
    assert a2a_prog.core_type == "HCCL"
    assert any(s.stage_id == "dispatch_ready" and s.stage_role == "launch" for s in a2a_prog.stages)

    a3_aiv_a2av_op = replace(
        a3_aicpu_op,
        abi_binding=replace(a3_aicpu_abi, hccl_expansion_mode=Slot.of("AIV")),
        capture_mode="aclgraph_full",
    )
    a3_aiv_a2av_prog = leaf.build_program(a3_aiv_a2av_op, hw_a3)
    assert a3_aiv_a2av_prog.core_type == "HCCL"
    assert not any(s.stage_id.endswith("wire_startup") for s in a3_aiv_a2av_prog.stages)
    assert not a3_aiv_a2av_prog.total_work.aicpu_ms


# ---------------------------------------------------------------------------
# 4. RecurrentLeaf State Transfers Unified on fabric_physics.py
# ---------------------------------------------------------------------------


def test_recurrent_leaf_state_transfers_route_through_fabric_physics() -> None:
    hw = resolve_hardware_env(_A5)
    group = _group(hw, (0, 1), "d2d_intra_node")
    tx_port = FabricPortKey("switch_rail", 0, "d2d_intra_node:0_to_1", "tx")
    rx_port = FabricPortKey("switch_rail", 0, "d2d_intra_node:0_to_1", "rx")
    tx_tr = RecurrentStateTransfer(PhysicalRouteKey(0, 1, "d2d_intra_node", "d2d_intra_node:0_to_1", "tx"), tx_port, 4_096)
    rx_tr = RecurrentStateTransfer(PhysicalRouteKey(1, 0, "d2d_intra_node", "d2d_intra_node:0_to_1", "rx"), rx_port, 2_048)
    spec = RecurrentKernelSpec(
        variant="gdn_decode",
        lengths=(1,),
        dtype=DTypeCode.BF16,
        state_dtype=DTypeCode.FP32,
        gdn=Slot.of(GdnParams(hv=2, hk=2, hq=2, dk=32, dv=32)),
        state_transfers=Slot.of((tx_tr, rx_tr)),
    )
    abi = ResolvedAbiCapability("RecurrentGatedDeltaRule", "aclnnRecurrentGatedDeltaRule", True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    op = PhysicalKernelOp(
        (0, 0, 0, "gdn_state_comm"), ("gdn_state_comm",), "recurrent", abi, (), (), spec,
        0, Slot.of(group), 0, "eager", (), (),
    )
    program = RECURRENT_DESCRIPTOR.kernel.build_program(op, hw)
    assert program.lineage.core_type == "HCCL"
    assert program.total_work.hccl_bytes == 4_096
    assert program.lineage.theoretical_bound.link_floor_us > 0.0
    ports = _assert_directional_ports(program)
    assert set(ports) == {tx_port, rx_port}

    lowered = lower_leaf_program(program, hw)
    resources: dict[str, Resource] = {}
    _bind_fabric(hw, op, lowered, resources)
    assert tx_port.engine_resource_name in resources and rx_port.engine_resource_name in resources

    # Invalid direction fails closed.
    bad_tr = RecurrentStateTransfer(PhysicalRouteKey(1, 0, "d2d_intra_node", "d2d_intra_node:0_to_1", "tx"), tx_port, 4_096)
    bad_op = replace(op, spec=replace(spec, state_transfers=Slot.of((bad_tr,))))
    with pytest.raises(ValueError, match="recurrent_state_transfer_invalid_direction"):
        RECURRENT_DESCRIPTOR.kernel.build_program(bad_op, hw)


# ---------------------------------------------------------------------------
# 5. SparseIndexerLeaf Cache Transfer Unified on fabric_physics.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("direction", "tier_name", "transport", "ranks", "src_ranks", "dst_ranks", "expected_dir"),
    [
        ("prefill_to_decode", "d2d_inter_node", "RoCE", (0, 8), (0,), (8,), "tx"),
        ("hbm_to_host", "host_d2h", "PCIe_D2H", (0, 1), (0,), (0,), "tx"),
        ("host_to_hbm", "host_h2d", "PCIe_H2D", (0, 1), (0,), (0,), "rx"),
    ],
)
def test_sparse_indexer_cache_transfer_routes_through_fabric_physics(
    direction: str,
    tier_name: str,
    transport: str,
    ranks: tuple[int, ...],
    src_ranks: tuple[int, ...],
    dst_ranks: tuple[int, ...],
    expected_dir: str,
) -> None:
    hw = resolve_hardware_env(_A5 if tier_name == "d2d_inter_node" else _A2)
    group = _group(hw, ranks, tier_name, transport=transport)
    transfer = CacheTransferContract(
        transfer_id="tx_idx",
        state_plane="index_k",
        direction=direction,
        prefill_dtype=DTypeCode.BF16,
        decode_dtype=DTypeCode.BF16,
        prefill_layout="ND",
        decode_layout="ND",
        src_ranks=src_ranks,
        dst_ranks=dst_ranks,
        byte_ranges=((0, 65_536),),
        payload_bytes=65_536,
        scale_bytes=0,
        wire_bytes=65_536,
        transport=transport,
    )
    spec = CacheCommitKernelSpec(
        variant="index_cache_writer", state_plane="index_k", tokens=16, row_bytes=4096,
        transfer=Slot.of(transfer),
    )
    abi = ResolvedAbiCapability(
        "OffloadKVExchangeKernel", "OffloadKVExchangeKernel", True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT,
    )
    op = PhysicalKernelOp(
        (0, 0, 0, "idx_offload"), ("idx_offload",), "sparse_indexer", abi, (), (), spec,
        0, Slot.of(group), 0, "eager", (), (),
    )
    program = SPARSE_INDEXER_LEAF.kernel.build_program(op, hw)
    assert program.lineage.core_type == "HCCL"
    assert program.total_work.hccl_bytes == 65_536
    assert program.lineage.theoretical_bound.link_floor_us > 0.0
    ports = _assert_directional_ports(program)
    assert ports and all(p.direction == expected_dir for p in ports)

    lowered = lower_leaf_program(program, hw)
    resources: dict[str, Resource] = {}
    _bind_fabric(hw, op, lowered, resources)
    assert ports[0].engine_resource_name in resources
