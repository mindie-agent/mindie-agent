# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""White-box physics tests for Wave 2B collectives, UB ramp, MC2 sync/V2/V3/MegaMoE."""

from __future__ import annotations

from dataclasses import replace
from math import prod
from typing import Literal

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import (
    DTypeCode,
    HcclOpExpansionMode,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
)
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureEligibility,
    RoutingRealizationContract,
    TensorPortContract,
)
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, StageRole
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec, MoeDispatchKernelSpec
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    bind_collective_service,
    resolve_fabric_route,
)
from mindie_agent.sim.prediction.operators.collectives.leaf import COLLECTIVES_DESCRIPTOR
from mindie_agent.sim.prediction.operators.mc2 import MC2_LEAF_DESCRIPTOR

pytestmark = pytest.mark.tier0

_A5 = "Ascend950DT_9582"
_A3_9362 = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"


def _group(hw: ResolvedHardwareEnv, ranks: tuple[int, ...], tier_name: str = "d2d_intra_node") -> HcclCommGroup:
    tier = hw.fabric.value.tier(tier_name).value
    return HcclCommGroup(
        f"ep:{tier_name}", ranks, "HCCS", fabric_tier=tier.tier,
        link_semantics=tier.semantics, effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(len(ranks)),
    )


def _coll_op(
    hw: ResolvedHardwareEnv,
    collective: Literal["allreduce", "allgather", "reduce_scatter", "alltoall"],
    payload: int,
    *,
    ranks: tuple[int, ...] = (0, 1),
    tier_name: str = "d2d_intra_node",
    mode: HcclOpExpansionMode = "AI_CPU",
    capture: Literal["eager", "aclgraph_full", "aclgraph_piecewise"] = "aclgraph_full",
) -> PhysicalKernelOp:
    sym_map: dict[str, str] = {
        "allreduce": "HcclAllReduce", "allgather": "HcclAllGather",
        "reduce_scatter": "HcclReduceScatter", "alltoall": "HcclAlltoAll",
    }
    spec = CollectiveKernelSpec(collective=collective, payload_bytes=payload, dtype=DTypeCode.BF16)
    abi = ResolvedAbiCapability(
        collective, sym_map[collective], True, EMPTY_SLOT, "hccl", "caller", EMPTY_SLOT,
        hccl_expansion_mode=Slot.of(mode),
    )
    return PhysicalKernelOp(
        (0, 0, ranks[0], f"coll.{collective}"), (f"coll.{collective}",), "collectives", abi,
        (), (), spec, 0, Slot.of(_group(hw, ranks, tier_name)), 0, capture, (), (),
    )


def test_p18_npugraph_startup_binding_on_a3_and_a5() -> None:
    for sku in (_A3_9362, _A3_9382):
        hw = resolve_hardware_env(sku)
        pkg_route = resolve_fabric_route(hw, _group(hw, (0, 1), "d2d_intra_package"), local_die=0)
        node_route = resolve_fabric_route(hw, _group(hw, (0, 1), "d2d_intra_node"), local_die=0)
        assert pkg_route.startup_blocked_us > 15.0
        assert node_route.startup_blocked_us > 45.0

        ar_pkg = COLLECTIVES_DESCRIPTOR.kernel.build_program(
            _coll_op(hw, "allreduce", 4096, ranks=(0, 1), tier_name="d2d_intra_package", mode="AI_CPU"), hw,
        )
        ag_pkg = COLLECTIVES_DESCRIPTOR.kernel.build_program(
            _coll_op(hw, "allgather", 4096, ranks=(0, 1), tier_name="d2d_intra_package", mode="AI_CPU"), hw,
        )
        ar_node = COLLECTIVES_DESCRIPTOR.kernel.build_program(
            _coll_op(hw, "allreduce", 4096, ranks=(0, 1), tier_name="d2d_intra_node", mode="AI_CPU"), hw,
        )
        ar_pkg_ms = sum(s.work.aicpu_ms + s.latency_ms for s in ar_pkg.stages if s.stage_role in {StageRole.WIRE_LAUNCH, StageRole.WIRE_STARTUP})
        ag_pkg_ms = sum(s.work.aicpu_ms + s.latency_ms for s in ag_pkg.stages if s.stage_role in {StageRole.WIRE_LAUNCH, StageRole.WIRE_STARTUP})
        ar_node_ms = sum(s.work.aicpu_ms + s.latency_ms for s in ar_node.stages if s.stage_role in {StageRole.WIRE_LAUNCH, StageRole.WIRE_STARTUP})
        assert ar_pkg_ms * 1000.0 == pytest.approx(80.9406, rel=1e-4)
        # The graph sample includes the AICPU launch. The sealed P18 tier
        # floor is net of launch and can independently limit the 9362.
        tier_floor = hw.primitive_band("P18_hccl_collective_band", "startup_blocked_ns", mode="d2d_intra_package")
        net_us = tier_floor.value_or(0.0) / 1_000
        assert ag_pkg_ms * 1000.0 == pytest.approx(max(49.1425, pkg_route.aicpu_launch_floor_ms * 1_000 + net_us), rel=1e-4)
        assert ar_node_ms * 1000.0 == pytest.approx(83.0141, rel=1e-4)

    hw5 = resolve_hardware_env(_A5)
    ccu2 = COLLECTIVES_DESCRIPTOR.kernel.build_program(
        _coll_op(hw5, "allreduce", 4096, ranks=(0, 1), mode="CCU_SCHED"), hw5,
    )
    ccu2_ctrl_us = sum(s.latency_ms for s in ccu2.stages if s.stage_role in {StageRole.CCU_PRESYNC, StageRole.CCU_POSTSYNC}) * 1000.0
    assert ccu2_ctrl_us == pytest.approx(15.92, rel=1e-3)
    ccu4 = COLLECTIVES_DESCRIPTOR.kernel.build_program(
        _coll_op(hw5, "allreduce", 4096, ranks=(0, 1, 2, 3), mode="CCU_SCHED"), hw5,
    )
    ccu4_ctrl_us = sum(s.latency_ms for s in ccu4.stages if s.stage_role != StageRole.WIRE_REDUCE) * 1000.0
    assert ccu4_ctrl_us == pytest.approx(4 * 0.6 + 6.0 + 4.0)


def _collective_stage_total_us(prog: LeafExecutionProgram) -> float:
    total_us = 0.0
    for st in prog.stages:
        hccl_cap = next((c.max_rate for c in st.caps if c.pipe_name == "hccl"), 0.0)
        busiest = max((t.amount for t in st.work.extended if t.pipe in {"hccl_tx", "hccl_rx"}), default=0.0)
        wire_us = (busiest / hccl_cap) * 1_000.0 if hccl_cap > 0.0 and busiest > 0.0 else 0.0
        total_us += max(st.latency_ms * 1_000.0, wire_us)
    return total_us


def test_aiv_reduce_scatter_alltoall_rendezvous_and_oneshot_rank_scaling() -> None:
    hw5 = resolve_hardware_env(_A5)
    hw3 = resolve_hardware_env(_A3_9382)
    assert hw5.runtime_env.value.hccl_op_expansion_mode == "CCU_SCHED"

    for collective in ("reduce_scatter", "alltoall"):
        coll: Literal["reduce_scatter", "alltoall"] = collective
        p2 = COLLECTIVES_DESCRIPTOR.kernel.build_program(
            _coll_op(hw5, coll, 8192, ranks=(0, 1), mode="AIV"), hw5,
        )
        p8 = COLLECTIVES_DESCRIPTOR.kernel.build_program(
            _coll_op(hw5, coll, 8192, ranks=tuple(range(8)), mode="AIV"), hw5,
        )
        b2 = next(s for s in p2.stages if s.stage_role is StageRole.RANK_BARRIER)
        b8 = next(s for s in p8.stages if s.stage_role is StageRole.RANK_BARRIER)
        if collective == "reduce_scatter":
            # Explicit AIV mode hits clean R2 3-stage conservation: P19 push RTT prepare + wire + publish.
            assert b2.latency_ms * 1000.0 == pytest.approx(2.064435547, rel=1e-4)
            assert b8.latency_ms == pytest.approx(b2.latency_ms)
            assert _collective_stage_total_us(p2) == pytest.approx(9.049379, rel=1e-3)
            assert _collective_stage_total_us(p8) > _collective_stage_total_us(p2)
            # Non-AIV default CCU_SCHED stays isolated on CCU_PRESYNC/POSTSYNC stages.
            p2_ccu = COLLECTIVES_DESCRIPTOR.kernel.build_program(
                _coll_op(hw5, coll, 8192, ranks=(0, 1), mode="CCU_SCHED"), hw5,
            )
            assert any(s.stage_role is StageRole.CCU_PRESYNC for s in p2_ccu.stages)
            assert not any(s.stage_role is StageRole.RANK_BARRIER for s in p2_ccu.stages)
        else:
            assert b2.latency_ms * 1000.0 >= 12.0
            assert b8.latency_ms > b2.latency_ms

        a3_pkg = COLLECTIVES_DESCRIPTOR.kernel.build_program(
            _coll_op(hw3, coll, 8192, ranks=(0, 1), tier_name="d2d_intra_package", mode="AIV"), hw3,
        )
        assert any(s.stage_role is StageRole.RANK_BARRIER and s.latency_ms > 0.0 for s in a3_pkg.stages)

    os2 = COLLECTIVES_DESCRIPTOR.kernel.build_program(
        _coll_op(hw5, "allreduce", 16384, ranks=(0, 1), mode="AIV"), hw5,
    )
    os8 = COLLECTIVES_DESCRIPTOR.kernel.build_program(
        _coll_op(hw5, "allreduce", 16384, ranks=tuple(range(8)), mode="AIV"), hw5,
    )
    f2 = next(s for s in os2.stages if s.stage_id == "wait_rank_flags")
    f8 = next(s for s in os8.stages if s.stage_id == "wait_rank_flags")
    assert f2.latency_ms * 1000.0 == pytest.approx(2.064435547, rel=1e-4)
    assert f8.latency_ms == pytest.approx(f2.latency_ms)
    assert _collective_stage_total_us(os2) == pytest.approx(12.300996, rel=1e-3)
    assert _collective_stage_total_us(os8) > _collective_stage_total_us(os2)


def test_bind_collective_service_caps_a5_ccu_ms_tp4_tp8_and_ub_small_msg_ramp() -> None:
    hw5 = resolve_hardware_env(_A5)
    r2 = bind_collective_service(hw5, resolve_fabric_route(hw5, _group(hw5, (0, 1)), local_die=0), "ccu_ms", "allreduce")
    r4 = bind_collective_service(hw5, resolve_fabric_route(hw5, _group(hw5, tuple(range(4))), local_die=0), "ccu_ms", "allreduce")
    r8 = bind_collective_service(hw5, resolve_fabric_route(hw5, _group(hw5, tuple(range(8))), local_die=0), "ccu_ms", "allreduce")
    assert r2.endpoint_service_gbps == pytest.approx(27.92, rel=1e-3)
    assert r4.endpoint_service_gbps == pytest.approx(3 * 27.92, rel=2e-2)
    assert r8.endpoint_service_gbps == pytest.approx(7 * 27.92, rel=2e-2)
    assert r8.endpoint_service_gbps < 210.0

    # UB small-message ramp: <=512KB rate is strictly lower than 128MB, and service time is monotone.
    sizes = (16 * 1024, 128 * 1024, 512 * 1024, 4 * 1024**2, 128 * 1024**2)
    caps_rate: list[float] = []
    wire_ms: list[float] = []
    for sz in sizes:
        prog = COLLECTIVES_DESCRIPTOR.kernel.build_program(
            _coll_op(hw5, "allgather", sz, ranks=(0, 1), mode="AI_CPU"), hw5,
        )
        ex = next(s for s in prog.stages if s.stage_role is StageRole.WIRE_EXCHANGE)
        hccl_cap = next(c for c in ex.caps if c.pipe_name == "hccl")
        caps_rate.append(hccl_cap.max_rate)
        wire_ms.append(sz / hccl_cap.max_rate)
    assert caps_rate[0] < caps_rate[2] < caps_rate[3] < caps_rate[4]
    assert all(wire_ms[i] < wire_ms[i + 1] for i in range(len(wire_ms) - 1))


def _mc2_op(
    hw: ResolvedHardwareEnv, *, combine: bool, tokens: int, ep: int = 4,
    experts: int = 128, top_k: int = 8, hidden: int = 2048,
) -> PhysicalKernelOp:
    is_a5 = hw.soc_arch == "A5"
    stage: Literal["dispatch", "combine"] = "combine" if combine else "dispatch"
    variant: Literal["mc2_dispatch", "mc2_combine"] = "mc2_combine" if combine else "mc2_dispatch"
    symbol = (
        (symbols.MoeDistributeCombineV3 if is_a5 else symbols.MoeDistributeCombineV2)
        if combine else (symbols.MoeDistributeDispatchV3 if is_a5 else symbols.MoeDistributeDispatchV2)
    )
    impl = f"mc2_{stage}_{'arch35' if is_a5 else 'arch22'}"
    local_exp = experts // ep
    rows = tokens * top_k
    per_exp = tuple(rows // local_exp + (1 if i < rows % local_exp else 0) for i in range(local_exp))
    routing = RoutingRealizationContract(
        "w2b", "balanced", ep, experts, experts, 0, top_k, rows * ep, tokens, rows,
        per_exp, sum(c > 0 for c in per_exp), float(rows), rows, 1.0,
        uniform_source_assignments=(rows,) * ep,
    )
    in_rows = rows if combine else tokens
    out_rows = tokens if combine else rows
    spec = MoeDispatchKernelSpec(
        variant=variant, stage=stage, routing=Slot.of(routing),
        tokens=tokens, hidden_size=hidden, top_k=top_k,
        dtype=DTypeCode.BF16, dispatch_dtype=DTypeCode.BF16, combine_dtype=DTypeCode.BF16,
    )
    abi = ResolvedAbiCapability(
        impl, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT, hccl_expansion_mode=Slot.of("AIV"),
    )
    return PhysicalKernelOp(
        (0, 0, 0, f"mc2_{stage}"), (f"mc2_{stage}",), "mc2_protocol", abi, (), (), spec, 0,
        Slot.of(_group(hw, tuple(range(ep)))), 0, "aclgraph_full", (), (),
        input_ports=(TensorPortContract("x", "ND", DTypeCode.BF16, (in_rows, hidden), (in_rows, hidden), 2 * in_rows * hidden, 2 * in_rows * hidden),),
        output_ports=(TensorPortContract("y", "ND", DTypeCode.BF16, (out_rows, hidden), (out_rows, hidden), 2 * out_rows * hidden, 2 * out_rows * hidden),),
        capture_eligibility=Slot.of(CaptureEligibility(True, "aclgraph_full", "device_kernel")),
    )


def test_mc2_serial_rendezvous_floor_and_a5_v3_nonserial_causal_edge() -> None:
    hw5 = resolve_hardware_env(_A5)
    for combine in (False, True):
        prog = MC2_LEAF_DESCRIPTOR.kernel.build_program(_mc2_op(hw5, combine=combine, tokens=4, ep=4), hw5)
        ids = [s.stage_id for s in prog.stages]
        assert "aiv_rendezvous" in ids and "peer_transfer.exchange" in ids
        edges = {(e.src_stage, e.dst_stage, e.kind) for e in prog.sync_edges}
        assert ("aiv_rendezvous", "peer_transfer.exchange", "control") in edges
        rend = next(s for s in prog.stages if s.stage_id == "aiv_rendezvous")
        ex = next(s for s in prog.stages if s.stage_id == "peer_transfer.exchange")
        assert rend.latency_ms * 1000.0 >= 12.0
        assert ex.latency_ms < rend.latency_ms
        assert prog.floor.minimum_ms > 0.0
        assert prog.floor.provenance == "hardware_invocation"

    # Non-serial A5 DispatchV3 (B=64 > 32): SendCumSum -> dispatch_status_flight -> CalCumSum.
    par = MC2_LEAF_DESCRIPTOR.kernel.build_program(_mc2_op(hw5, combine=False, tokens=64, ep=4), hw5)
    par_edges = {(e.src_stage, e.dst_stage, e.kind) for e in par.sync_edges}
    assert ("dispatch_count_cumsum", "dispatch_send", "control") not in par_edges
    assert ("dispatch_send", "dispatch_status_flight", "control") in par_edges
    assert ("dispatch_status_flight", "dispatch_count_cumsum", "control") in par_edges
    by_id = {s.stage_id: s for s in par.stages}
    send_units = set(next(p.units for p in by_id["dispatch_send"].placement if p.pipe == "aiv"))
    count_units = set(next(p.units for p in by_id["dispatch_count_cumsum"].placement if p.pipe == "aiv"))
    assert send_units.isdisjoint(count_units)


def test_a3_arch22_v2_window_traffic_cumsum_join_and_g8g_conservation() -> None:
    hw3 = resolve_hardware_env(_A3_9382)
    disp = MC2_LEAF_DESCRIPTOR.kernel.build_program(_mc2_op(hw3, combine=False, tokens=4, ep=4), hw3)
    d_by_id = {s.stage_id: s for s in disp.stages}
    d_edges = {(e.src_stage, e.dst_stage, e.kind) for e in disp.sync_edges}
    assert {"dispatch_send", "aiv_rendezvous", "peer_transfer.exchange", "dispatch_status_flight",
            "dispatch_count_cumsum", "dispatch_pipe_all", "dispatch_local_copy"} <= set(d_by_id)
    assert ("dispatch_send", "dispatch_status_flight", "control") in d_edges
    assert ("dispatch_status_flight", "dispatch_count_cumsum", "control") in d_edges
    assert ("peer_transfer.exchange", "dispatch_pipe_all", "data") in d_edges
    assert ("dispatch_count_cumsum", "dispatch_pipe_all", "control") in d_edges
    assert ("dispatch_pipe_all", "dispatch_local_copy", "control") in d_edges
    assert d_by_id["peer_transfer.exchange"].work.mte3_bytes > 0
    assert d_by_id["peer_transfer.exchange"].work.hbm_write_bytes > 0
    assert d_by_id["dispatch_local_copy"].work.mte2_aiv_bytes > 0
    assert d_by_id["dispatch_local_copy"].work.hbm_read_bytes > 0
    assert disp.floor.minimum_ms == pytest.approx(0.0025)

    # CombineV2 with G8g A3 native_peer_bytes + capacity-allocated assist_info must preserve hbm_read <= active_input_payload.
    hidden, top_k = 2048, 8
    comb_inputs = (
        TensorPortContract("output", "ND", DTypeCode.BF16, (3, hidden), (32, hidden), 12288, 131072),
        TensorPortContract("assist_info", "ND", DTypeCode.INT32, (4096,), (4096,), 16384, 16384),
        TensorPortContract("ep_send_counts", "ND", DTypeCode.INT32, (128,), (128,), 512, 512),
        TensorPortContract("expand_scales", "ND", DTypeCode.FP32, (32,), (32,), 128, 128),
        TensorPortContract("weights", "ND", DTypeCode.FP32, (8,), (8,), 32, 32),
    )
    comb_outputs = (TensorPortContract("output", "ND", DTypeCode.BF16, (1, hidden), (1, hidden), 4096, 4096),)
    peer_mat = tuple(tuple(3072.0 if i != j else 0.0 for j in range(4)) for i in range(4))
    comb_spec = MoeDispatchKernelSpec(
        variant="mc2_combine", stage="combine", tokens=1.0, hidden_size=hidden, top_k=top_k,
        dtype=DTypeCode.BF16, dispatch_dtype=DTypeCode.BF16, combine_dtype=DTypeCode.BF16,
        native_peer_bytes=peer_mat, mc2_experts=Slot.of(128), mc2_global_bs=Slot.of(4),
        local_expert_rows=Slot.of(8),
    )
    comb_abi = ResolvedAbiCapability(
        "mc2_combine_arch22", symbols.MoeDistributeCombineV2, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT,
        hccl_expansion_mode=Slot.of("AIV"),
    )
    comb_op = PhysicalKernelOp(
        (0, 0, 0, "s0.l0.unpack"), ("s0.l0.unpack",), "mc2_protocol", comb_abi, (), (), comb_spec, 0,
        Slot.of(_group(hw3, (0, 1, 2, 3))), 0, "aclgraph_full", (), (),
        input_ports=comb_inputs, output_ports=comb_outputs,
        capture_eligibility=Slot.of(CaptureEligibility(True, "aclgraph_full", "device_kernel")),
    )
    comb = MC2_LEAF_DESCRIPTOR.kernel.build_program(comb_op, hw3)
    c_by_id = {s.stage_id: s for s in comb.stages}
    assert {"combine_send", "aiv_rendezvous", "peer_transfer.exchange", "combine_pipe_all", "combine_local_copy"} <= set(c_by_id)
    assert c_by_id["peer_transfer.exchange"].work.mte3_bytes == 12288
    assert c_by_id["peer_transfer.exchange"].work.hbm_write_bytes == 12288
    assert c_by_id["combine_local_copy"].work.hbm_read_bytes >= 12288 + 32
    assert comb.total_work.hccl_bytes == 9216
    active_input_payload = sum(p.payload_bytes for p in comb_inputs if not p.onchip_ub_resident)
    assert comb.total_work.hbm_read_bytes <= active_input_payload


def test_megamoe_combine_startup_and_wave_l2_capacity_check() -> None:
    hw5 = resolve_hardware_env(_A5)
    env = hw5.runtime_env.value
    hw5 = replace(hw5, runtime_env=Slot.of(replace(env, installed_providers=env.installed_providers | {"cann_ops_transformer"})))

    # Large banks (H=7168, I=2048, BF16 -> 56 MiB gmm1 bank; 4 banks = 224 MiB > 128 MiB L2) must not warm-reuse.
    ep, local_exp, tokens, top_k, hidden, inter = 4, 4, 64, 4, 7168, 2048
    per_exp = (64,) * local_exp
    received = sum(per_exp)
    routing = RoutingRealizationContract(
        "mega_l2", "balanced", ep, ep * local_exp, ep * local_exp, 0, top_k,
        received * ep, tokens, received, per_exp, local_exp, float(received), received, 1.0,
        uniform_source_assignments=(received,) * ep,
    )
    w1_shape = (local_exp * 2 * inter, hidden)
    w2_shape = (local_exp * hidden, inter)
    inputs = (
        TensorPortContract("x", "ND", DTypeCode.BF16, (tokens, hidden), (tokens, hidden), 2 * tokens * hidden, 2 * tokens * hidden),
        TensorPortContract("weight1", "ND", DTypeCode.BF16, w1_shape, w1_shape, 2 * prod(w1_shape), 2 * prod(w1_shape)),
        TensorPortContract("weight2", "ND", DTypeCode.BF16, w2_shape, w2_shape, 2 * prod(w2_shape), 2 * prod(w2_shape)),
    )
    outputs = (TensorPortContract("y", "ND", DTypeCode.BF16, (tokens, hidden), (tokens, hidden), 2 * tokens * hidden, 2 * tokens * hidden),)
    spec = MoeDispatchKernelSpec(
        variant="megamoe_fused", stage="fused_dispatch_ffn_combine", routing=Slot.of(routing),
        tokens=tokens, hidden_size=hidden, intermediate_size=inter, top_k=top_k,
        dtype=DTypeCode.BF16, dispatch_dtype=DTypeCode.BF16, combine_dtype=DTypeCode.BF16,
        fused_mc2_mode=2, internal_chunks=1,
    )
    abi = ResolvedAbiCapability(
        "cann_megamoe_fusion", symbols.MegaMoe, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT,
        fused_mc2_mode=2, hccl_expansion_mode=Slot.of("AIV"),
    )
    op = PhysicalKernelOp(
        (0, 0, 0, "megamoe"), ("megamoe",), "megamoe", abi, (), (), spec, 0,
        Slot.of(_group(hw5, tuple(range(ep)))), 0, "aclgraph_full", (), (),
        input_ports=inputs, output_ports=outputs,
        capture_eligibility=Slot.of(CaptureEligibility(True, "aclgraph_full", "device_kernel")),
    )
    prog = MC2_LEAF_DESCRIPTOR.kernel.build_program(op, hw5)
    by_id = {s.stage_id: s for s in prog.stages}
    edges = {(e.src_stage, e.dst_stage, e.kind) for e in prog.sync_edges}
    assert "dispatch_0_rendezvous" in by_id and "combine_0_rendezvous" in by_id
    assert ("issue_done", "dispatch_0_rendezvous", "control") in edges
    assert ("dispatch_0_rendezvous", "dispatch_0", "control") in edges
    assert ("gmm2_0", "combine_0_rendezvous", "paired_ffts") in edges
    assert ("combine_0_rendezvous", "combine_0", "control") in edges
    assert prog.floor.minimum_ms == pytest.approx(0.001237)

    # Wave has 4 cold banks of 56 MiB each (> 128 MiB L2) with multi-tile rows per bank -> zero L2 hit on weight1.
    w1_hits = sum(
        a.hit_bytes for s in prog.stages if s.stage_id.startswith("gmm1_")
        for a in s.hbm_accesses if a.operand_port.present and a.operand_port.value.value == "weight1"
    )
    assert w1_hits == 0
