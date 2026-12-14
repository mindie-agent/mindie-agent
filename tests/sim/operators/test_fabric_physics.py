# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit tests for L3 unified fabric, HCCL selector, wire exchange, and MC2 DAG physics."""

from __future__ import annotations

from collections import deque
from dataclasses import replace

import pytest
from mindie_agent.sim.hub.evaluator import _bind_fabric
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.bindings import (
    CommFabricTopology,
    FabricPortKey,
    FabricTierSpec,
    HcclOpExpansionMode,
    ModelingError,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
)
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    LeafExecutionProgram,
    LeafStageSpec,
    PipeWorkTerm,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    AIV_MESH_CLOS_MAX_BYTES,
    AIV_ONESHOT_PCIE_MAX_BYTES,
    AIV_PLACEMENT_PIPES,
    CCU_MEMORY_SLICE_BYTES,
    CCU_MULTISTREAM_TWO_RANK_SWITCH_BYTES,
    CCU_MULTISTREAM_UBX_MIN_BYTES,
    MC2_MEGAMOE_RING_DEPTH,
    MC2_TP_RING_DEPTH,
    UB_MAX_DATA_SIZE_BYTES,
    CollectiveKind,
    DirectedPeerFlow,
    FabricRouteBinding,
    Mc2PipelineConfig,
    Mc2WaveSpec,
    PipelinedMc2Dag,
    WireExchangeOptions,
    WireRoundTraffic,
    build_pipelined_mc2_dag,
    compute_ccu_max_slice_bytes,
    emit_wire_exchange_stages,
    is_aiv_oneshot_allreduce,
    resolve_aicpu_launch_floor_ms,
    resolve_fabric_route,
    resolve_hccl_executor,
    resolve_port_key,
)
from mindie_agent.sim.prediction.operators.collectives.fabric_routes import ub_small_message_util
from mindie_agent.sim.prediction.runtime.engine import Engine, Resource
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program

pytestmark = pytest.mark.tier0

_SKU_A2 = "Ascend910B4"
_SKU_A3_9362 = "Ascend910_9362"
_SKU_A3_9382 = "Ascend910_9382"
_SKU_A5_950DT = "Ascend950DT_9582"
_SKU_A5_950PR = "Ascend950PR_9579"
_ALL_SKUS = (_SKU_A2, _SKU_A3_9362, _SKU_A3_9382, _SKU_A5_950DT, _SKU_A5_950PR)


def _comm_group(
    hw: ResolvedHardwareEnv,
    *,
    ranks: tuple[int, ...] = (0, 1, 2, 3),
    tier_name: str = "d2d_intra_node",
) -> HcclCommGroup:
    transport = "RoCE" if tier_name in ("d2d_inter_node", "d2d_inter_pod") else "HCCS"
    if tier_name == "infer":
        return HcclCommGroup("g:infer", ranks, transport, fabric_tier="infer")
    tier = hw.fabric.value.tier(tier_name).value
    return HcclCommGroup(
        f"g:{tier_name}",
        ranks,
        transport,
        fabric_tier=tier.tier,
        link_semantics=tier.semantics,
        effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(len(ranks)),
    )


def _collective_op(
    group: HcclCommGroup,
    *,
    collective: CollectiveKind = "allreduce",
    mode: HcclOpExpansionMode | None = None,
    payload_bytes: int = 1024 * 1024,
) -> PhysicalKernelOp:
    abi = ResolvedAbiCapability(
        collective,
        "HcclAllReduce",
        True,
        EMPTY_SLOT,
        "hccl",
        "caller",
        EMPTY_SLOT,
        hccl_expansion_mode=Slot.of(mode) if mode is not None else EMPTY_SLOT,
    )
    spec = CollectiveKernelSpec(collective="allreduce", payload_bytes=payload_bytes)
    return PhysicalKernelOp(
        (0, 0, group.ranks[0], collective),
        (collective,),
        "collectives",
        abi,
        (),
        (),
        spec,
        0,
        Slot.of(group),
        0,
        "aclgraph_full",
        (),
        (),
    )


def _wrap_program(
    stages: tuple[LeafStageSpec, ...],
    edges: tuple[SyncEdge, ...],
    *,
    link_floor_us: float = 1.0,
) -> LeafExecutionProgram:
    lineage = CaptureAndCalibrationLineage(
        (0, 0, 0, "fabric_test"),
        ("fabric_test",),
        "collectives",
        "fabric_test",
        "HcclAllReduce",
        "AIV",
        CaptureEligibility(True, "aclgraph_full", "device_kernel"),
        TheoreticalLowerBound(0.0, 0.0, link_floor_us, 0.0, l_star_us=link_floor_us),
    )
    return LeafExecutionProgram(
        (0, 0, 0, "fabric_test"),
        "collectives",
        "fabric_test",
        "dag",
        ResourceWorkTerms(),
        lineage,
        StreamOverlapContract(0, "comm_hccl_tp_sp"),
        stages=stages,
        sync_edges=edges,
    )


def _assert_acyclic_and_complete(stages: tuple[LeafStageSpec, ...], edges: tuple[SyncEdge, ...]) -> None:
    stage_ids = [s.stage_id for s in stages]
    assert len(stage_ids) == len(set(stage_ids))
    known = set(stage_ids)
    indeg = {sid: 0 for sid in stage_ids}
    adj: dict[str, list[str]] = {sid: [] for sid in stage_ids}
    for edge in edges:
        assert edge.src_stage in known
        assert edge.dst_stage in known
        assert edge.src_stage != edge.dst_stage
        adj[edge.src_stage].append(edge.dst_stage)
        indeg[edge.dst_stage] += 1
    queue = deque(sid for sid, deg in indeg.items() if deg == 0)
    visited = 0
    while queue:
        cur = queue.popleft()
        visited += 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    assert visited == len(stage_ids)


# ---------------------------------------------------------------------------
# 1. All 5 Bundled Hardware SKUs: Tiered Primitive Resolution & Port Keys
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sku", _ALL_SKUS)
def test_resolve_fabric_route_tiered_bands_across_all_five_bundled_skus(sku: str) -> None:
    hw = resolve_hardware_env(sku)
    group = _comm_group(hw, ranks=(0, 1, 2, 3), tier_name="d2d_intra_node")
    route = resolve_fabric_route(hw, group, local_die=0)

    assert route.local_die == 0
    assert route.local_rank_index == 0
    assert 0.0 < route.service_bw_gbps <= route.tier.physical_peak_gbps
    assert 0.0 < route.endpoint_service_gbps <= route.endpoint_peak_gbps
    assert route.physical_hop_us > 0.0
    assert route.startup_eager_us > 0.0
    assert route.startup_blocked_us > 0.0
    if hw.soc_arch == "A5":
        assert route.status_sync_us == pytest.approx(2.064435547, rel=1e-4)
    else:
        assert route.status_sync_us == pytest.approx(2.0 * route.physical_hop_us)
    assert route.event_us >= 0.0
    assert route.aiv_barrier_us >= route.event_us or route.aiv_barrier_us > 0.0
    assert route.aic_barrier_us >= 0.0
    assert route.paired_sync_us >= 0.0
    assert resolve_aicpu_launch_floor_ms(hw) >= 0.0


def test_a5_950dt_aic_barrier_and_blocked_startup_tiered_resolution() -> None:
    hw = resolve_hardware_env(_SKU_A5_950DT)
    route = resolve_fabric_route(hw, _comm_group(hw, ranks=tuple(range(8))), local_die=0)
    assert route.transport == "UB"
    # P13 mode0_aic_barrier_ns has no p50 on A5; must fall through cleanly to aiv_barrier_us > 0.
    assert route.aiv_barrier_us > 0.0
    assert route.aic_barrier_us == pytest.approx(route.aiv_barrier_us)
    # P18 startup_blocked_ns p50 exists on A5_950DT and is strictly smaller than eager startup.
    assert 0.0 < route.startup_blocked_us < route.startup_eager_us


def test_infer_tier_and_directional_port_keys_across_transports() -> None:
    hw_a3 = resolve_hardware_env(_SKU_A3_9382)
    sio_route = resolve_fabric_route(hw_a3, _comm_group(hw_a3, ranks=(0, 1), tier_name="infer"), local_die=0)
    assert sio_route.tier.tier == "d2d_intra_package"
    assert sio_route.transport == "SIO"
    sio_tx = resolve_port_key(sio_route, 1, "tx")
    assert sio_tx == FabricPortKey("sio_link", 0, "d2d_intra_package:0_to_1", "tx")

    hccs_route = resolve_fabric_route(hw_a3, _comm_group(hw_a3, ranks=(0, 1, 2, 3), tier_name="infer"), local_die=0)
    assert hccs_route.tier.tier == "d2d_intra_node"
    assert hccs_route.transport == "HCCS"
    assert resolve_port_key(hccs_route, 2, "rx") == FabricPortKey("hccs_port", 0, "d2d_intra_node:0", "rx")

    hw_a5 = resolve_hardware_env(_SKU_A5_950DT)
    ub_route = resolve_fabric_route(hw_a5, _comm_group(hw_a5, ranks=tuple(range(8)), tier_name="infer"), local_die=0)
    assert ub_route.transport == "UB"
    assert resolve_port_key(ub_route, 3, "tx") == FabricPortKey("switch_rail", 0, "d2d_intra_node:0_to_3", "tx")

    sp_route = resolve_fabric_route(hw_a5, _comm_group(hw_a5, ranks=(0, 8), tier_name="infer"), local_die=0)
    assert sp_route.tier.tier == "d2d_superpod"
    assert sp_route.service_bw_gbps == pytest.approx(sp_route.tier.service_bw_gbps)

    hw_a2 = resolve_hardware_env(_SKU_A2)
    roce_route = resolve_fabric_route(hw_a2, _comm_group(hw_a2, ranks=(0, 8), tier_name="infer"), local_die=0)
    assert roce_route.transport == "ROCE"
    assert resolve_port_key(roce_route, 8, "tx") == FabricPortKey("nic_port", 0, "d2d_inter_node:0", "tx")

    host_group = HcclCommGroup("g:h2d", tuple(range(8)), "PCIe_H2D", fabric_tier="host_h2d")
    pcie_route = resolve_fabric_route(hw_a2, host_group, local_die=0)
    assert pcie_route.transport == "PCIE"
    assert pcie_route.service_bw_gbps == pytest.approx(min(pcie_route.tier.service_bw_gbps, 200.0 / 8.0))
    assert resolve_port_key(pcie_route, 1, "tx") == FabricPortKey("pcie_rc", 0, "host_h2d:0", "tx")


# ---------------------------------------------------------------------------
# 2. HCCL SelectorEngine Priority Matrix & Hard Rejection Truth
# ---------------------------------------------------------------------------


def test_hccl_selector_a5_ccu_ms_and_ccu_sched_never_fallback_to_aiv() -> None:
    hw = resolve_hardware_env(_SKU_A5_950DT)
    group8 = _comm_group(hw, ranks=tuple(range(8)), tier_name="d2d_intra_node")
    route8 = resolve_fabric_route(hw, group8, local_die=0)
    op_ms = _collective_op(group8, mode="CCU_MS")
    op_sched = _collective_op(group8, mode="CCU_SCHED")

    assert resolve_hccl_executor(op_ms, hw, route8, collective="allreduce", payload_bytes=4 * 1024 * 1024, dtype="bf16") == "ccu_ms"
    # The Mesh1D CCU reducer rejects INT8 for SUM and MAX.
    assert resolve_hccl_executor(op_ms, hw, route8, collective="allreduce", payload_bytes=4 * 1024 * 1024, dtype="int8") == "aicpu_sdma"
    assert resolve_hccl_executor(op_ms, hw, route8, collective="allreduce", payload_bytes=4 * 1024 * 1024, dtype="int8", reduce_op="max") == "aicpu_sdma"
    # PROD / FP64 / CCU exhaustion / P2P -> AICPU_TS (never AIV).
    assert resolve_hccl_executor(op_sched, hw, route8, collective="allreduce", payload_bytes=4 * 1024 * 1024, dtype="bf16", reduce_op="prod") == "aicpu_sdma"
    assert resolve_hccl_executor(op_sched, hw, route8, collective="allreduce", payload_bytes=4 * 1024 * 1024, dtype="fp64") == "aicpu_sdma"
    assert resolve_hccl_executor(op_sched, hw, route8, collective="allreduce", payload_bytes=4 * 1024 * 1024, dtype="bf16", ccu_exhausted=True) == "aicpu_sdma"
    assert resolve_hccl_executor(op_sched, hw, route8, collective="send", payload_bytes=4096, dtype="bf16") == "aicpu_sdma"
    assert resolve_hccl_executor(op_sched, hw, route8, collective="allreduce", payload_bytes=4096, dtype="bf16", is_2die_full_mesh=True) == "aicpu_sdma"

    # CCU_MS size splits: 2P >= 8 MiB exceeds the 4 MiB CCU_SCHED cap; UBX aligned < 32 MiB -> CCU_SCHED.
    group2 = _comm_group(hw, ranks=(0, 1), tier_name="d2d_intra_node")
    route2 = resolve_fabric_route(hw, group2, local_die=0)
    op2_ms = _collective_op(group2, mode="CCU_MS")
    assert resolve_hccl_executor(op2_ms, hw, route2, collective="allreduce", payload_bytes=CCU_MULTISTREAM_TWO_RANK_SWITCH_BYTES - 1, dtype="bf16") == "ccu_ms"
    assert resolve_hccl_executor(op2_ms, hw, route2, collective="allreduce", payload_bytes=CCU_MULTISTREAM_TWO_RANK_SWITCH_BYTES, dtype="bf16") == "aicpu_sdma"
    assert resolve_hccl_executor(op_ms, hw, route8, collective="allreduce", payload_bytes=CCU_MULTISTREAM_UBX_MIN_BYTES - 1, dtype="bf16", ubx_clos_mesh_aligned=True) == "ccu_sched"
    assert resolve_hccl_executor(op_ms, hw, route8, collective="allreduce", payload_bytes=CCU_MULTISTREAM_UBX_MIN_BYTES, dtype="bf16", ubx_clos_mesh_aligned=True) == "ccu_ms"

    # CCU_SCHED rejects AlltoAllV on CLOS (per_port) and ranks > 64 -> AICPU_TS.
    group_sp = _comm_group(hw, ranks=tuple(range(16)), tier_name="d2d_superpod")
    route_sp = resolve_fabric_route(hw, group_sp, local_die=0)
    assert resolve_hccl_executor(_collective_op(group_sp, mode="CCU_SCHED"), hw, route_sp, collective="alltoallv", payload_bytes=1024 * 1024, dtype="bf16") == "aicpu_sdma"
    group_128 = _comm_group(hw, ranks=tuple(range(128)), tier_name="d2d_superpod")
    route_128 = resolve_fabric_route(hw, group_128, local_die=0)
    assert resolve_hccl_executor(_collective_op(group_128, mode="CCU_SCHED"), hw, route_128, collective="allreduce", payload_bytes=1024 * 1024, dtype="bf16") == "aicpu_sdma"


def test_hccl_selector_deterministic_rollback_aiv_and_strict_only() -> None:
    hw = resolve_hardware_env(_SKU_A5_950DT)
    group8 = _comm_group(hw, ranks=tuple(range(8)), tier_name="d2d_intra_node")
    route8 = resolve_fabric_route(hw, group8, local_die=0)
    op_ms = _collective_op(group8, mode="CCU_MS")
    op_aiv = _collective_op(group8, mode="AIV")

    # DETERMINISTIC_STRICT: AllReduce rejected by CCU_MS/CCU_SCHED/AIV -> AICPU_TS; RS allowed <= 8P mesh.
    assert resolve_hccl_executor(op_ms, hw, route8, collective="allreduce", payload_bytes=65536, dtype="bf16", deterministic=True) == "aicpu_sdma"
    assert resolve_hccl_executor(op_aiv, hw, route8, collective="allreduce", payload_bytes=65536, dtype="bf16", deterministic=True) == "aicpu_sdma"
    assert resolve_hccl_executor(op_ms, hw, route8, collective="reduce_scatter", payload_bytes=65536, dtype="bf16", deterministic=True) == "ccu_ms"

    # IsRollBackAiv: PCIe-mix + BigClosRange + AlltoAllV/Send -> AIV.
    assert resolve_hccl_executor(op_ms, hw, route8, collective="alltoallv", payload_bytes=65536, dtype="bf16", pcie_mix_big_clos=True) == "aiv"
    assert resolve_hccl_executor(op_ms, hw, route8, collective="send", payload_bytes=65536, dtype="bf16", pcie_mix_big_clos=True) == "aiv"

    # AIV limits: topo_level_count >= 3, level2_ub_rtp, >64 MiB MESH_1D_CLOS -> AICPU_TS.
    assert resolve_hccl_executor(op_aiv, hw, route8, collective="allreduce", payload_bytes=65536, dtype="bf16", topo_level_count=3) == "aicpu_sdma"
    assert resolve_hccl_executor(op_aiv, hw, route8, collective="allreduce", payload_bytes=65536, dtype="bf16", level2_ub_rtp=True) == "aicpu_rdma"
    assert resolve_hccl_executor(op_aiv, hw, route8, collective="allreduce", payload_bytes=AIV_MESH_CLOS_MAX_BYTES + 1, dtype="bf16", ubx_clos_mesh_aligned=True) == "aicpu_sdma"

    # strict_only fails closed on rejection; CCU on A3 fails closed.
    with pytest.raises(ModelingError, match="hccl_executor_strict_only_rejected"):
        resolve_hccl_executor(op_ms, hw, route8, collective="allreduce", payload_bytes=65536, dtype="int8", strict_only=True)
    hw_a3 = resolve_hardware_env(_SKU_A3_9382)
    group_a3 = _comm_group(hw_a3, ranks=(0, 1, 2, 3), tier_name="d2d_intra_node")
    route_a3 = resolve_fabric_route(hw_a3, group_a3, local_die=0)
    with pytest.raises(ModelingError, match="hccl_ccu_unsupported"):
        resolve_hccl_executor(_collective_op(group_a3, mode="CCU_SCHED"), hw_a3, route_a3, collective="allreduce", payload_bytes=4096, dtype="bf16")

    # AIV one-shot threshold checks (A5 UB 8P SelectorEngine 31,272 -> 31,274 B vs 1 KiB PCIe-mix).
    assert is_aiv_oneshot_allreduce(route8, 31_272) is True
    assert is_aiv_oneshot_allreduce(route8, 31_274) is False
    assert is_aiv_oneshot_allreduce(route8, AIV_ONESHOT_PCIE_MAX_BYTES - 1, pcie_mix=True) is True
    assert is_aiv_oneshot_allreduce(route8, AIV_ONESHOT_PCIE_MAX_BYTES, pcie_mix=True) is True
    assert is_aiv_oneshot_allreduce(route8, AIV_ONESHOT_PCIE_MAX_BYTES + 1, pcie_mix=True) is False


# ---------------------------------------------------------------------------
# 3. Wire Exchange Emission: Multi-Slice CCU, AICPU Launch, & 3-Pipe AIV
# ---------------------------------------------------------------------------


def test_emit_wire_exchange_ccu_multi_slice_and_fast_launch_conservation() -> None:
    hw = resolve_hardware_env(_SKU_A5_950DT)
    group = _comm_group(hw, ranks=(0, 1, 2, 3), tier_name="d2d_intra_node")
    route = resolve_fabric_route(hw, group, local_die=0)
    assert compute_ccu_max_slice_bytes(512 * 1024 * 1024, 4) == 128 * 1024 * 1024
    assert compute_ccu_max_slice_bytes(2 * 1024 * 1024 * 1024, 2) == UB_MAX_DATA_SIZE_BYTES
    assert compute_ccu_max_slice_bytes(4096, 8) == CCU_MEMORY_SLICE_BYTES

    shard = 16 * 1024 * 1024
    rd = WireRoundTraffic(
        stage_prefix="rs",
        outgoing=tuple(DirectedPeerFlow(p, shard) for p in (1, 2, 3)),
        incoming=tuple(DirectedPeerFlow(p, shard) for p in (1, 2, 3)),
        reduced_bytes=3 * shard,
    )
    single = emit_wire_exchange_stages(
        route,
        "ccu_ms",
        (rd,),
        WireExchangeOptions(collective="allreduce", captured=True, ccu_single_loop=True, slice_window_bytes=32 * 1024 * 1024),
    )
    sliced = emit_wire_exchange_stages(
        route,
        "ccu_ms",
        (rd,),
        WireExchangeOptions(collective="allreduce", captured=True, ccu_single_loop=True, slice_window_bytes=8 * 1024 * 1024),
    )
    assert single.outer_slice_count == 1
    assert sliced.outer_slice_count == 2
    assert single.total_tx_bytes == sliced.total_tx_bytes == 3 * shard
    assert single.total_rx_bytes == sliced.total_rx_bytes == 3 * shard
    assert single.link_floor_us == pytest.approx(sliced.link_floor_us)
    # Exact byte conservation across slices & zero AIV/AICPU work on CCU.
    assert sum(d.amount for s in sliced.stages for d in s.deliveries if d.counter_id == "hccl_tx_bytes") == 3 * shard
    assert sum(d.amount for s in sliced.stages for d in s.deliveries if d.counter_id == "hccl_rx_bytes") == 3 * shard
    assert all(s.work.total_aiv_ops == 0 and s.work.aicpu_ms == 0.0 for s in sliced.stages)
    # Multi-slice repeats PreSync/PostSync per outer slice and disables FastLaunchSaveCtx.
    sliced_sync_ms = sum(s.latency_ms for s in sliced.stages if s.stage_id.startswith(("ccu_presync", "ccu_postsync")))
    single_sync_ms = sum(s.latency_ms for s in single.stages if s.stage_id.startswith(("ccu_presync", "ccu_postsync")))
    assert sliced_sync_ms > single_sync_ms
    _assert_acyclic_and_complete(sliced.stages, sliced.sync_edges)


def test_emit_wire_exchange_aiv_three_pipe_placement_and_aicpu_launch() -> None:
    hw = resolve_hardware_env(_SKU_A5_950DT)
    group = _comm_group(hw, ranks=(0, 1, 2, 3), tier_name="d2d_intra_node")
    route = resolve_fabric_route(hw, group, local_die=0)
    rd = WireRoundTraffic(
        stage_prefix="ar",
        outgoing=tuple(DirectedPeerFlow(p, 65536) for p in (1, 2, 3)),
        incoming=tuple(DirectedPeerFlow(p, 65536) for p in (1, 2, 3)),
        reduced_bytes=3 * 65536,
    )

    aiv_em = emit_wire_exchange_stages(
        route,
        "aiv",
        (rd,),
        WireExchangeOptions(collective="allreduce", captured=True, active_aiv_units=16),
    )
    exchange_stage = next(s for s in aiv_em.stages if s.stage_id == "ar.exchange")
    reduce_stage = next(s for s in aiv_em.stages if s.stage_id == "ar.reduce")
    for stage in (exchange_stage, reduce_stage):
        assert tuple(p.pipe for p in stage.placement) == AIV_PLACEMENT_PIPES
        assert all(p.units == tuple(range(16)) for p in stage.placement)
        assert stage.coupled
    expected_rate = route.service_bw_gbps * 1e6 * ub_small_message_util(route.tier, "aiv", "allreduce", 65536)
    assert {c.pipe_name: c.max_rate for c in exchange_stage.caps} == {"hccl": pytest.approx(expected_rate)}
    atomic = hw.primitive_band("P04_mte3_store", "atomic_rmw_bytes_per_s").value / 1000
    assert {c.pipe_name: c.max_rate for c in reduce_stage.caps} == {"hbm_w": atomic}
    assert all(
        isinstance(term, PipeWorkTerm)
        and term.fabric.present
        and term.fabric.value.port.direction == ("tx" if term.pipe == "hccl_tx" else "rx")
        for term in exchange_stage.work.extended
    )
    assert all(s.work.aicpu_ms == 0.0 for s in aiv_em.stages)

    # Lower through real lower_leaf_program to verify all 3 AIV/MTE rows retain placement alongside the atomic cap.
    lowered = lower_leaf_program(_wrap_program(aiv_em.stages, aiv_em.sync_edges, link_floor_us=aiv_em.link_floor_us), hw)
    lowered_reduce = next(st for st in lowered.program.stages if st.name == "ar.reduce")
    assert len(lowered_reduce.placement) >= 3
    assert all(len(units) == 16 for units in lowered_reduce.placement.values())
    write_bytes_per_ms = hw.rate_overlay.value.hbm_write_rate.value / 1000
    assert lowered_reduce.caps["hbm_bus_w@d0"] == pytest.approx(atomic / write_bytes_per_ms)

    # Companion AICPU launch: eager cache miss scales above captured cache hit; P2P uses aicpu_p2p_launch.
    aicpu_cap = emit_wire_exchange_stages(
        route, "aicpu_sdma", (rd,), WireExchangeOptions(collective="allreduce", captured=True, aicpu_launch_floor_ms=0.05),
    )
    aicpu_eager = emit_wire_exchange_stages(
        route, "aicpu_sdma", (rd,), WireExchangeOptions(collective="allreduce", captured=False, aicpu_launch_floor_ms=0.05),
    )
    cap_launch = next(s for s in aicpu_cap.stages if s.stage_id == "aicpu_launch")
    eager_launch = next(s for s in aicpu_eager.stages if s.stage_id == "aicpu_launch")
    assert cap_launch.work.aicpu_ms == pytest.approx(0.05)
    assert eager_launch.work.aicpu_ms > cap_launch.work.aicpu_ms
    p2p_em = emit_wire_exchange_stages(
        route,
        "aicpu_sdma",
        (WireRoundTraffic("p2p", (DirectedPeerFlow(1, 4096),), ()),),
        WireExchangeOptions(collective="send", captured=True, aicpu_launch_floor_ms=0.02),
    )
    assert any(s.stage_id == "aicpu_p2p_launch" for s in p2p_em.stages)

    # Empty rounds, charge_memory_copy=False, duplicate prefixes, and status_bytes_per_peer.
    assert emit_wire_exchange_stages(route, "aiv", (), WireExchangeOptions(collective="allreduce")).stages == ()
    no_copy = emit_wire_exchange_stages(
        route,
        "sdma",
        (
            WireRoundTraffic("step", (DirectedPeerFlow(1, 4096),), (), status_bytes_per_peer=32),
            WireRoundTraffic("step", (DirectedPeerFlow(1, 4096),), ()),
        ),
        WireExchangeOptions(collective="alltoall", charge_memory_copy=False, charge_startup=True),
    )
    assert all(s.work.hbm_read_bytes == 0.0 and s.work.hbm_write_bytes == 0.0 for s in no_copy.stages)
    assert no_copy.startup_floor_us == pytest.approx(route.status_sync_us)
    _assert_acyclic_and_complete(no_copy.stages, no_copy.sync_edges)

    # Explicit bidir port rejected fail-closed.
    bad_round = WireRoundTraffic(
        stage_prefix="bad",
        outgoing=(DirectedPeerFlow(1, 1024, Slot.of(FabricPortKey("hccs_port", 0, "d2d_intra_node:0", "bidir"))),),
        incoming=(),
    )
    with pytest.raises(ModelingError, match="wire_exchange_explicit_port_direction_mismatch"):
        emit_wire_exchange_stages(route, "aiv", (bad_round,), WireExchangeOptions(collective="send"))


# ---------------------------------------------------------------------------
# 4. Pipelined MC2 Wave DAG Builder: W=1,2,3,6, lag=0,1 & TP MC2 Patterns
# ---------------------------------------------------------------------------


def _megamoe_waves(count: int) -> tuple[Mc2WaveSpec, ...]:
    return tuple(
        Mc2WaveSpec(
            wave_index=w,
            dispatch_stage=Slot.of(LeafStageSpec(f"dispatch_{w}", keep_empty=True)),
            compute_stages=(
                LeafStageSpec(f"gmm1_{w}", keep_empty=True),
                LeafStageSpec(f"act_{w}", keep_empty=True),
                LeafStageSpec(f"gmm2_{w}", keep_empty=True),
            ),
            combine_stage=Slot.of(LeafStageSpec(f"combine_{w}", keep_empty=True)),
        )
        for w in range(count)
    )


@pytest.mark.parametrize("wave_count", (1, 2, 3, 6))
@pytest.mark.parametrize("gmm2_lag", (0, 1))
def test_build_pipelined_mc2_dag_megamoe_waves_and_lowering(wave_count: int, gmm2_lag: int) -> None:
    hw = resolve_hardware_env(_SKU_A5_950DT)
    route = resolve_fabric_route(hw, _comm_group(hw, ranks=tuple(range(8))), local_die=0)
    config = Mc2PipelineConfig(
        pattern="megamoe_wave",
        ring_depth=MC2_MEGAMOE_RING_DEPTH,
        gmm2_lag=gmm2_lag,
        prologue_stages=(LeafStageSpec("prologue_0", keep_empty=True),),
        epilogue_stages=(LeafStageSpec("epilogue_0", keep_empty=True),),
        shared_expert_stages=(LeafStageSpec("shared_0", keep_empty=True),),
    )
    dag: PipelinedMc2Dag = build_pipelined_mc2_dag(route, _megamoe_waves(wave_count), config, link_floor_us=12.5)
    _assert_acyclic_and_complete(dag.stages, dag.sync_edges)
    assert dag.link_floor_us == pytest.approx(12.5)

    edge_set = {(e.src_stage, e.dst_stage, e.kind) for e in dag.sync_edges}
    if gmm2_lag == 1 and wave_count >= 2:
        assert ("gmm1_0", "gmm1_1", "barrier_aic") in edge_set
        assert (f"gmm2_{wave_count - 2}", f"gmm2_{wave_count - 1}", "barrier_aic") in edge_set
        for w in range(1, wave_count):
            assert (f"gmm1_{w}", f"gmm2_{w - 1}", "barrier_aic") in edge_set
        for w in range(1, wave_count - 1):
            assert (f"gmm2_{w - 1}", f"gmm1_{w + 1}", "barrier_aic") in edge_set
    else:
        for w in range(wave_count):
            assert (f"gmm1_{w}", f"gmm2_{w}", "barrier_aic") in edge_set
        for w in range(wave_count - 1):
            assert (f"gmm2_{w}", f"gmm1_{w + 1}", "barrier_aic") in edge_set

    for w in range(MC2_MEGAMOE_RING_DEPTH, wave_count):
        assert (f"gmm1_{w - MC2_MEGAMOE_RING_DEPTH}", f"dispatch_{w}", "control") in edge_set
        assert (f"gmm2_{w - MC2_MEGAMOE_RING_DEPTH}", f"act_{w}", "control") in edge_set

    # Verify zero leaf_dependency_stage_missing in real lower_leaf_program!
    lowered = lower_leaf_program(_wrap_program(dag.stages, dag.sync_edges, link_floor_us=dag.link_floor_us), hw)
    assert len(lowered.program.stages) == len(dag.stages)


def test_build_pipelined_mc2_dag_tp_patterns_and_prologue_overlap() -> None:
    hw = resolve_hardware_env(_SKU_A5_950DT)
    route = resolve_fabric_route(hw, _comm_group(hw, ranks=(0, 1, 2, 3)), local_die=0)

    # tp_matmul_then_comm (MatmulReduceScatter / MatmulAllReduce, ring_depth=2).
    rs_waves = tuple(
        Mc2WaveSpec(
            w, EMPTY_SLOT, (LeafStageSpec(f"matmul_{w}", keep_empty=True),),
            Slot.of(LeafStageSpec(f"comm_{w}", keep_empty=True)),
        )
        for w in range(4)
    )
    rs_dag = build_pipelined_mc2_dag(
        route, rs_waves, Mc2PipelineConfig("tp_matmul_then_comm", MC2_TP_RING_DEPTH), link_floor_us=5.0,
    )
    _assert_acyclic_and_complete(rs_dag.stages, rs_dag.sync_edges)
    rs_edges = {(e.src_stage, e.dst_stage, e.kind) for e in rs_dag.sync_edges}
    assert ("matmul_0", "comm_0", "barrier_aic") in rs_edges
    assert ("comm_0", "matmul_2", "control") in rs_edges
    assert ("comm_1", "matmul_3", "control") in rs_edges

    # tp_comm_then_matmul (AllGatherMatmul): comm_0 overlaps prologue_stages!
    ag_waves = tuple(
        Mc2WaveSpec(
            w, Slot.of(LeafStageSpec(f"comm_{w}", keep_empty=True)),
            (LeafStageSpec(f"matmul_{w}", keep_empty=True),), EMPTY_SLOT,
        )
        for w in range(4)
    )
    ag_dag = build_pipelined_mc2_dag(
        route,
        ag_waves,
        Mc2PipelineConfig(
            "tp_comm_then_matmul",
            MC2_TP_RING_DEPTH,
            prologue_stages=(LeafStageSpec("prologue_0", keep_empty=True),),
            epilogue_stages=(LeafStageSpec("epilogue_0", keep_empty=True),),
        ),
        link_floor_us=6.0,
    )
    _assert_acyclic_and_complete(ag_dag.stages, ag_dag.sync_edges)
    ag_edges = {(e.src_stage, e.dst_stage, e.kind) for e in ag_dag.sync_edges}
    assert ("prologue_0", "comm_0", "control") not in ag_edges
    assert ("prologue_0", "matmul_0", "control") in ag_edges
    assert ("comm_0", "matmul_0", "data") in ag_edges
    assert ("matmul_0", "comm_2", "control") in ag_edges
    lowered = lower_leaf_program(_wrap_program(ag_dag.stages, ag_dag.sync_edges, link_floor_us=6.0), hw)
    assert len(lowered.program.stages) == len(ag_dag.stages)


def test_mc2_and_fabric_fail_closed_invariants() -> None:
    hw = resolve_hardware_env(_SKU_A5_950DT)
    group = _comm_group(hw, ranks=(0, 1, 2, 3), tier_name="d2d_intra_node")
    route = resolve_fabric_route(hw, group, local_die=0)
    roce_group = _comm_group(hw, ranks=(0, 8), tier_name="d2d_inter_node")
    roce_route = resolve_fabric_route(hw, roce_group, local_die=0)

    # MC2 & state_transfer executor routing across UB vs RoCE.
    assert resolve_hccl_executor(_collective_op(group, mode="AIV"), hw, route, collective="mc2_dispatch", payload_bytes=4096, dtype="bf16") == "aiv"
    assert resolve_hccl_executor(_collective_op(roce_group, mode="AIV"), hw, roce_route, collective="mc2_combine", payload_bytes=4096, dtype="bf16") == "rdma_urma"
    assert resolve_hccl_executor(_collective_op(group, mode="SDMA"), hw, route, collective="state_transfer", payload_bytes=4096, dtype="bf16") == "sdma"
    assert resolve_hccl_executor(_collective_op(roce_group, mode="SDMA"), hw, roce_route, collective="state_transfer", payload_bytes=4096, dtype="bf16") == "rdma_urma"

    # Shared-rail port key resolution.
    shared_tier = FabricTierSpec("d2d_intra_node", "node", "UB_SHARED", "shared", 100.0, 80.0, 2.0, domain_max_ranks=4)
    shared_route = FabricRouteBinding(
        shared_tier, (0, 1, 2, 3), 0, 0, 8, "UB", 80.0, 25.0, 20.0, 2.0, 5.0, 5.0, 4.0, 0.5, 0.5, 0.5, 0.5,
    )
    assert resolve_port_key(shared_route, 1, "tx") == FabricPortKey("switch_rail", 0, "d2d_intra_node:0", "tx")

    # Fail-closed validation errors.
    with pytest.raises(ModelingError, match="fabric_route_invalid_group_or_die"):
        resolve_fabric_route(hw, group, local_die=7)
    with pytest.raises(ModelingError, match="fabric_route_topology_required"):
        resolve_fabric_route(replace(hw, fabric=EMPTY_SLOT), group, local_die=0)
    with pytest.raises(ModelingError, match="mc2_dag_inputs_invalid"):
        build_pipelined_mc2_dag(route, (), Mc2PipelineConfig("megamoe_wave", 3), link_floor_us=0.0)
    dup_wave = Mc2WaveSpec(
        0, EMPTY_SLOT,
        (LeafStageSpec("dup"), LeafStageSpec("dup"), LeafStageSpec("gmm2_0")), EMPTY_SLOT,
    )
    with pytest.raises(ModelingError, match="mc2_dag_duplicate_stage_id"):
        build_pipelined_mc2_dag(route, (dup_wave,), Mc2PipelineConfig("megamoe_wave", 3), link_floor_us=0.0)
    bad_wave = Mc2WaveSpec(0, EMPTY_SLOT, (LeafStageSpec("only_one"),), EMPTY_SLOT)
    with pytest.raises(ModelingError, match="mc2_megamoe_wave_requires_three_compute_stages"):
        build_pipelined_mc2_dag(route, (bad_wave,), Mc2PipelineConfig("megamoe_wave", 3), link_floor_us=0.0)


def test_bind_fabric_mixed_groups_and_shared_rail_linear_engine_scaling() -> None:
    # 1. Mixed group sizes sharing pcie_rc bind cleanly with zero fabric_port_rate_mismatch.
    hw_a2 = resolve_hardware_env(_SKU_A2)
    payload = 8_000_000
    group2 = HcclCommGroup("g:h2d_2", (0, 1), "PCIe_H2D", fabric_tier="host_h2d")
    group8 = HcclCommGroup("g:h2d_8", tuple(range(8)), "PCIe_H2D", fabric_tier="host_h2d")
    route2 = resolve_fabric_route(hw_a2, group2, local_die=0)
    route8 = resolve_fabric_route(hw_a2, group8, local_die=0)
    rd = WireRoundTraffic("h2d", (DirectedPeerFlow(1, payload),), ())
    opts = WireExchangeOptions(collective="state_transfer", charge_startup=False, charge_memory_copy=False)
    em2 = emit_wire_exchange_stages(route2, "sdma", (rd,), opts)
    em8 = emit_wire_exchange_stages(route8, "sdma", (rd,), opts)
    for em in (em2, em8):
        ex = next(s for s in em.stages if s.stage_id == "h2d.exchange")
        assert all(
            isinstance(t, PipeWorkTerm) and t.fabric.present and t.fabric.value.port_rate == 0.0
            for t in ex.work.extended if t.pipe == "hccl_tx"
        )
        assert {t.pipe: t.amount for t in ex.work.extended} == {"sdma": payload, "hccl_tx": payload}

    resources: dict[str, Resource] = {}
    op2, op8 = _collective_op(group2, collective="state_transfer"), _collective_op(group8, collective="state_transfer")
    low2 = lower_leaf_program(_wrap_program(em2.stages, em2.sync_edges, link_floor_us=em2.link_floor_us), hw_a2)
    low8 = lower_leaf_program(_wrap_program(em8.stages, em8.sync_edges, link_floor_us=em8.link_floor_us), hw_a2)
    _bind_fabric(hw_a2, op2, low2, resources)
    _bind_fabric(hw_a2, op8, low8, resources)
    canonical_port = FabricPortKey("pcie_rc", 0, "host_h2d:0", "tx")
    assert resources[canonical_port.engine_resource_name].rate == pytest.approx(25.5 * 1_000_000.0)
    # RC-derated cut (25.0 GB/s on 8P vs 25.5 GB/s on 2P) limits transfer service exactly once.
    ex2 = next(s for s in em2.stages if s.stage_id == "h2d.exchange")
    ex8 = next(s for s in em8.stages if s.stage_id == "h2d.exchange")
    assert ex8.latency_ms == ex2.latency_ms == route8.physical_hop_us / 1000
    for stage, expected in ((ex2, 25.5e6), (ex8, 25e6)):
        assert next(cap.max_rate for cap in stage.caps if cap.pipe_name == "hccl") == pytest.approx(expected)

    # 2. Concurrent shared-rail ranks in real discrete-event Engine scale linearly with R (not R^2).
    hw_base = resolve_hardware_env(_SKU_A5_950DT)
    shared_tier = FabricTierSpec(
        "d2d_intra_node", "node", "UB_SHARED", "shared", 100.0, 80.0, 0.0,
        domain_max_ranks=8, usable_for_override=True,
    )
    hw_shared = replace(hw_base, fabric=Slot.of(CommFabricTopology(1, 8, EMPTY_SLOT, (shared_tier,))))

    def _shared_rail_makespan_ms(rank_count: int) -> float:
        ranks = tuple(range(rank_count))
        grp = HcclCommGroup(f"g:shared_{rank_count}", ranks, "HCCS", fabric_tier="d2d_intra_node")
        shared_res: dict[str, Resource] = {}
        bound_programs = []
        for rank in ranks:
            rt = resolve_fabric_route(hw_shared, grp, local_die=rank)
            peer = (rank + 1) % rank_count
            round_i = WireRoundTraffic(f"r{rank}", (DirectedPeerFlow(peer, payload),), ())
            em_i = emit_wire_exchange_stages(
                rt, "sdma", (round_i,),
                WireExchangeOptions(collective="alltoall", charge_startup=False, charge_memory_copy=False),
            )
            prog_i = replace(_wrap_program(em_i.stages, em_i.sync_edges, link_floor_us=em_i.link_floor_us), occurrence_key=(0, 0, rank, f"sh_{rank}"))
            op_i = replace(_collective_op(grp, collective="alltoall"), occurrence_key=(0, 0, rank, f"sh_{rank}"))
            low_i = lower_leaf_program(prog_i, hw_shared)
            _, bound_i = _bind_fabric(hw_shared, op_i, low_i, shared_res)
            bound_programs.append((rank, bound_i))
        rail_key = FabricPortKey("switch_rail", 0, "d2d_intra_node:0", "tx").engine_resource_name
        assert shared_res[rail_key].rate == pytest.approx(80.0 * 1_000_000.0)
        # Provision independent per-die staging capacity above the shared rail.
        engine = Engine((*shared_res.values(), Resource("sdma", rank_count * 80e6)))
        start = engine.boundary("start")
        done_events = tuple(
            bound.bind_resources(shared_res).program.start(engine, f"rank_{rank}", start)
            for rank, bound in bound_programs
        )
        engine.advance(until=done_events, first=False)
        return engine.now_ms

    makespan_2 = _shared_rail_makespan_ms(2)
    makespan_4 = _shared_rail_makespan_ms(4)
    expected_2 = 0.2 / ub_small_message_util(shared_tier, "sdma", "alltoall", payload)
    assert makespan_2 == pytest.approx(expected_2)
    assert makespan_4 == pytest.approx(2.0 * expected_2)
    assert makespan_4 / makespan_2 == pytest.approx(2.0)
