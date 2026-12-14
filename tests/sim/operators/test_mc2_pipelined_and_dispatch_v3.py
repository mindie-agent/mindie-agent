# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock tests for MegaMoe overlap, A5 DispatchV3/CombineV3, and TP MC2 physics."""

from __future__ import annotations

from dataclasses import replace
from math import prod

import pytest
from _support.kernel_invocation import seal_kernel_probe
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.evaluator import submit_iteration_plan
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import DTypeCode, ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureEligibility,
    RoutingRealizationContract,
    TensorPortContract,
)
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, SyncEdge
from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    AIV_PLACEMENT_PIPES,
    resolve_fabric_route,
)
from mindie_agent.sim.prediction.operators.mc2 import MC2_LEAF_DESCRIPTOR
from mindie_agent.sim.prediction.operators.mc2.ep_dispatch_combine import (
    FRAME_WIRE_BYTES,
    wire_row_geometry,
)
from mindie_agent.sim.prediction.operators.mc2.leaf import (
    Mc2ProtocolDeclaration,
    contract,
    native_peer_bytes,
)
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.schema.common import ModelingError

pytestmark = pytest.mark.tier0

_SKU_A5 = "Ascend950DT_9582"
_SKU_A3 = "Ascend910_9382"
_SKU_A3_9362 = "Ascend910_9362"


def _hw(sku: str, *, with_ops_transformer: bool = False) -> ResolvedHardwareEnv:
    hw = resolve_hardware_env(sku)
    if with_ops_transformer and hw.runtime_env.present:
        env = hw.runtime_env.value
        hw = replace(hw, runtime_env=Slot.of(replace(
            env, installed_providers=env.installed_providers | {"cann_ops_transformer"},
        )))
    return hw


def _comm_group(hw: ResolvedHardwareEnv, *, ranks: tuple[int, ...], tier_name: str = "d2d_intra_node", axis: str = "ep") -> HcclCommGroup:
    tier = hw.fabric.value.tier(tier_name).value
    return HcclCommGroup(
        f"{axis}:mc2_test", ranks, "RoCE" if tier_name == "d2d_inter_node" else "HCCS",
        fabric_tier=tier_name, link_semantics=tier.semantics,
        effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(len(ranks)),
    )


def _run_engine_ms(hw: ResolvedHardwareEnv, op: PhysicalKernelOp, program: LeafExecutionProgram) -> float:
    plan = seal_kernel_probe(PhysicalKernelPlan("", hw, "test", "", ((0, (op,)),), (), ()))
    bound = program.bind_vector_service(dict(hw.vector_peaks_tflops))
    submitted = submit_iteration_plan(plan, (op,), lambda _op, _hw: lower_leaf_program(bound, hw))
    submitted.engine.advance()
    (ready, done, _), = submitted.events.values()
    return float(done.time - ready.time)


def _assert_directional_ports_only(program: LeafExecutionProgram) -> None:
    found = False
    for stage in program.stages:
        for term in stage.work.extended:
            if term.fabric.present:
                found = True
                assert term.fabric.value.port.direction in ("tx", "rx")
                assert term.fabric.value.port.direction != "bidir"
    assert found, "expected at least one directional fabric port term"


def _megamoe_op(
    hw: ResolvedHardwareEnv,
    *,
    tokens: int,
    ep: int = 4,
    local_experts: int = 32,
    top_k: int = 4,
    hidden: int = 4096,
    inter: int = 1024,
    fused_mode: int = 3,
    dispatch_dtype: DTypeCode = DTypeCode.MXFP8,
    with_shared: bool = False,
) -> PhysicalKernelOp:
    routed_rows = tokens * top_k
    per_exp = tuple(max(1, routed_rows // local_experts) for _ in range(local_experts))
    received = sum(per_exp)
    routing = RoutingRealizationContract(
        "test_megamoe", "balanced", ep, ep * local_experts, ep * local_experts, 0, top_k,
        received * ep, tokens, received, per_exp, local_experts, float(received), received, 1.0,
        uniform_source_assignments=(received,) * ep,
    )
    weight_dtype = (
        DTypeCode.MXFP4 if dispatch_dtype == DTypeCode.MXFP4
        else DTypeCode.INT8 if dispatch_dtype == DTypeCode.INT8
        else DTypeCode.BF16 if dispatch_dtype == DTypeCode.BF16
        else DTypeCode.MXFP8
    )
    elem_bytes = 2 if weight_dtype == DTypeCode.BF16 else 1
    elem_div = 2 if weight_dtype == DTypeCode.MXFP4 else 1
    w1_shape = (local_experts * 2 * inter, hidden)
    w2_shape = (local_experts * hidden, inter)
    inputs: list[TensorPortContract] = [
        TensorPortContract("x", "ND", DTypeCode.BF16, (tokens, hidden), (tokens, hidden), 2 * tokens * hidden, 2 * tokens * hidden),
        TensorPortContract("weight1", "ND", weight_dtype, w1_shape, w1_shape, prod(w1_shape) * elem_bytes // elem_div, prod(w1_shape) * elem_bytes // elem_div),
        TensorPortContract("weight2", "ND", weight_dtype, w2_shape, w2_shape, prod(w2_shape) * elem_bytes // elem_div, prod(w2_shape) * elem_bytes // elem_div),
    ]
    if with_shared:
        sw1 = (2 * inter, hidden)
        sw2 = (hidden, inter)
        inputs.extend((
            TensorPortContract("shared_weight1", "ND", DTypeCode.BF16, sw1, sw1, 2 * prod(sw1), 2 * prod(sw1)),
            TensorPortContract("shared_weight2", "ND", DTypeCode.BF16, sw2, sw2, 2 * prod(sw2), 2 * prod(sw2)),
        ))
    outputs = (
        TensorPortContract("y", "ND", DTypeCode.BF16, (tokens, hidden), (tokens, hidden), 2 * tokens * hidden, 2 * tokens * hidden),
    )
    spec = MoeDispatchKernelSpec(
        variant="megamoe_fused", stage="fused_dispatch_ffn_combine", routing=Slot.of(routing),
        tokens=tokens, hidden_size=hidden, intermediate_size=inter, top_k=top_k,
        dtype=DTypeCode.BF16, dispatch_dtype=dispatch_dtype, combine_dtype=DTypeCode.BF16,
        fused_mc2_mode=fused_mode,
    )
    abi = ResolvedAbiCapability(
        "cann_megamoe_fusion", symbols.MegaMoe, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT,
        fused_mc2_mode=fused_mode, hccl_expansion_mode=Slot.of("AIV"),
    )
    return PhysicalKernelOp(
        (0, 0, 0, "megamoe"), ("megamoe",), "megamoe", abi, (), (), spec, 0,
        Slot.of(_comm_group(hw, ranks=tuple(range(ep)))), 0, "aclgraph_full", (), (),
        input_ports=tuple(inputs), output_ports=outputs,
        capture_eligibility=Slot.of(CaptureEligibility(True, "aclgraph_full", "device_kernel")),
    )


def test_megamoe_a5_pipelined_dag_strictly_overlaps_in_real_engine() -> None:
    hw = _hw(_SKU_A5, with_ops_transformer=True)
    # mega_moe_wave_a8w8.h gates GMM2 lag on the local source
    # token count. Expanding 1280 by top-k still takes the zero-lag path.
    below = _megamoe_op(hw, tokens=1280, local_experts=64, top_k=4, with_shared=True)
    below_edges = MC2_LEAF_DESCRIPTOR.kernel.build_program(below, hw).sync_edges
    assert ("gmm2_0", "gmm1_1") in {(e.src_stage, e.dst_stage) for e in below_edges}
    op = _megamoe_op(hw, tokens=4096, local_experts=64, top_k=4, with_shared=True)
    program = MC2_LEAF_DESCRIPTOR.kernel.build_program(op, hw)
    _assert_directional_ports_only(program)

    stage_ids = {s.stage_id for s in program.stages}
    waves = sorted(int(sid.split("_")[1]) for sid in stage_ids if sid.startswith("gmm1_"))
    w_count = len(waves)
    assert w_count >= 4

    edge_set = {(e.src_stage, e.dst_stage, e.kind) for e in program.sync_edges}
    # Mandatory AIC tail drain & wave lag=1 interleaving.
    assert ("gmm1_0", "gmm1_1", "barrier_aic") in edge_set
    assert (f"gmm2_{w_count - 2}", f"gmm2_{w_count - 1}", "barrier_aic") in edge_set
    # 3-wave ring backpressure.
    assert ("gmm1_0", "dispatch_3", "control") in edge_set
    assert ("gmm2_0", "act_3", "control") in edge_set
    # Shared expert stages present and overlapping prologue/dispatch_0.
    assert {"shared_gmm1", "shared_act", "shared_gmm2"} <= stage_ids
    assert ("issue_done", "shared_gmm1", "control") in edge_set
    assert ("shared_gmm1", "gmm1_0", "barrier_aic") in edge_set
    assert (f"gmm2_{w_count - 1}", "shared_gmm2", "barrier_aic") in edge_set
    assert ("shared_gmm2", "drain_done", "control") in edge_set

    # Verify paired 2:1 AIV0 vs AIV1 placement across all 3 AIV/MTE pipes.
    by_id = {s.stage_id: s for s in program.stages}
    act0_pipes = {p.pipe: p.units for p in by_id["act_0"].placement}
    disp0_pipes = {p.pipe: p.units for p in by_id["dispatch_0"].placement}
    assert set(act0_pipes) == set(AIV_PLACEMENT_PIPES)
    assert set(disp0_pipes) == set(AIV_PLACEMENT_PIPES)
    assert set(act0_pipes["aiv"]).isdisjoint(set(disp0_pipes["aiv"]))

    # Compare real Engine makespan against a serial chain of the exact same stages.
    pipelined_ms = _run_engine_ms(hw, op, program)
    serial_edges = tuple(
        SyncEdge(program.stages[i].stage_id, program.stages[i + 1].stage_id, "control")
        for i in range(len(program.stages) - 1)
    )
    serial_ms = _run_engine_ms(hw, op, replace(program, sync_edges=serial_edges))
    assert pipelined_ms < serial_ms
    assert program.lineage.theoretical_bound.l_star_us <= pipelined_ms * 1000.0 + 1e-6


def _a5_v3_op(hw: ResolvedHardwareEnv, *, combine: bool, tokens: int, ep: int = 4, experts: int = 128, top_k: int = 8) -> PhysicalKernelOp:
    stage = "combine" if combine else "dispatch"
    symbol = symbols.MoeDistributeCombineV3 if combine else symbols.MoeDistributeDispatchV3
    impl = "mc2_combine_arch35" if combine else "mc2_dispatch_arch35"
    local_exp = experts // ep
    assignments = tokens * top_k
    per_exp = tuple(assignments // local_exp + (1 if i < assignments % local_exp else 0) for i in range(local_exp))
    routing = RoutingRealizationContract(
        "test_v3", "balanced", ep, experts, experts, 0, top_k, assignments * ep, tokens, assignments,
        per_exp, sum(c > 0 for c in per_exp), float(assignments), assignments, 1.0,
        uniform_source_assignments=(assignments,) * ep,
    )
    hidden = 2048
    in_rows = assignments if combine else tokens
    out_rows = tokens if combine else assignments
    spec = MoeDispatchKernelSpec(
        variant="mc2_combine" if combine else "mc2_dispatch", stage=stage, routing=Slot.of(routing),
        tokens=tokens, hidden_size=hidden, top_k=top_k, dtype=DTypeCode.BF16,
        dispatch_dtype=DTypeCode.BF16, combine_dtype=DTypeCode.BF16,
    )
    abi = ResolvedAbiCapability(
        impl, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT, hccl_expansion_mode=Slot.of("AIV"),
    )
    return PhysicalKernelOp(
        (0, 0, 0, f"mc2_{stage}"), (f"mc2_{stage}",), "mc2_protocol", abi, (), (), spec, 0,
        Slot.of(_comm_group(hw, ranks=tuple(range(ep)))), 0, "aclgraph_full", (), (),
        input_ports=(TensorPortContract("x", "ND", DTypeCode.BF16, (in_rows, hidden), (in_rows, hidden), 2 * in_rows * hidden, 2 * in_rows * hidden),),
        output_ports=(TensorPortContract("y", "ND", DTypeCode.BF16, (out_rows, hidden), (out_rows, hidden), 2 * out_rows * hidden, 2 * out_rows * hidden),),
        capture_eligibility=Slot.of(CaptureEligibility(True, "aclgraph_full", "device_kernel")),
    )


@pytest.mark.parametrize("combine", (False, True))
def test_a5_dispatch_combine_v3_monotonic_batch_scaling_and_3pipe_placement(combine: bool) -> None:
    hw = _hw(_SKU_A5)
    batches = (1, 4, 16, 64, 256)
    durations_ms: list[float] = []
    wire_totals: list[float] = []
    active_counts: list[int] = []

    for bs in batches:
        op = _a5_v3_op(hw, combine=combine, tokens=bs)
        program = MC2_LEAF_DESCRIPTOR.kernel.build_program(op, hw)
        _assert_directional_ports_only(program)
        by_id = {s.stage_id: s for s in program.stages}

        # Verify 3-pipe placement without double-scaling PipeCapTerm.
        key_stage = by_id["combine_early_recv" if combine else "dispatch_local_copy"]
        placed = {p.pipe: p.units for p in key_stage.placement}
        assert set(placed) == set(AIV_PLACEMENT_PIPES)
        assert placed["aiv"] == placed["mte2_aiv"] == placed["mte3"]
        assert key_stage.caps == ()
        active_counts.append(len(placed["aiv"]))

        # Lower through real lower_leaf_program and verify all 3 lowered rows receive placement without caps.
        lowered = lower_leaf_program(program.bind_vector_service(dict(hw.vector_peaks_tflops)), hw)
        lowered_stage = next(s for s in lowered.program.stages if s.name == key_stage.stage_id)
        assert {"vector", "mte2_aiv", "mte3"} <= set(lowered_stage.placement)
        assert lowered_stage.caps == {}

        durations_ms.append(_run_engine_ms(hw, op, program))
        wire_totals.append(program.total_work.hccl_bytes)

    assert all(wire_totals[i] < wire_totals[i + 1] for i in range(len(batches) - 1))
    assert all(active_counts[i] <= active_counts[i + 1] for i in range(len(batches) - 1))
    assert active_counts[0] < active_counts[-1]
    assert all(durations_ms[i] <= durations_ms[i + 1] + 1e-9 for i in range(len(batches) - 1))
    assert durations_ms[0] < durations_ms[-1]


def test_a5_dispatch_v3_serial_vs_parallel_status_space_and_combine_late_recv() -> None:
    hw = _hw(_SKU_A5)
    # Serial mode (B=4 <= 32, EP=4 < 16): count_cumsum precedes dispatch_send.
    serial_prog = MC2_LEAF_DESCRIPTOR.kernel.build_program(_a5_v3_op(hw, combine=False, tokens=4, ep=4), hw)
    serial_edges = {(e.src_stage, e.dst_stage, e.kind) for e in serial_prog.sync_edges}
    assert ("dispatch_count_cumsum", "dispatch_send", "control") in serial_edges
    # Parallel mode (B=64 > 32): count_cumsum overlaps dispatch_send on disjoint AIV sets.
    par_prog = MC2_LEAF_DESCRIPTOR.kernel.build_program(_a5_v3_op(hw, combine=False, tokens=64, ep=4), hw)
    par_edges = {(e.src_stage, e.dst_stage, e.kind) for e in par_prog.sync_edges}
    assert ("dispatch_count_cumsum", "dispatch_send", "control") not in par_edges
    par_by_id = {s.stage_id: s for s in par_prog.stages}
    send_units = set(next(p.units for p in par_by_id["dispatch_send"].placement if p.pipe == "aiv"))
    count_units = set(next(p.units for p in par_by_id["dispatch_count_cumsum"].placement if p.pipe == "aiv"))
    assert send_units.isdisjoint(count_units)
    # Verify STATUS_SPACE write bytes >= totalExpertNum * 32.
    assert par_by_id["dispatch_count_cumsum"].work.hbm_write_bytes >= 128 * 32

    # LocalWindowSplitCoreCal rounds up to full early rounds (32 cores).
    # 64 rows all fit the two early rounds. At 96 rows 32 remain late.
    two = MC2_LEAF_DESCRIPTOR.kernel.build_program(_a5_v3_op(hw, combine=True, tokens=64, ep=4), hw)
    assert all(s.stage_id != "combine_late_recv" for s in two.stages)
    comb_prog = MC2_LEAF_DESCRIPTOR.kernel.build_program(_a5_v3_op(hw, combine=True, tokens=96, ep=4), hw)
    comb_ids = {s.stage_id for s in comb_prog.stages}
    assert "combine_late_recv" in comb_ids
    comb_edges = {(e.src_stage, e.dst_stage, e.kind) for e in comb_prog.sync_edges}
    assert ("combine_send", "combine_late_recv", "control") in comb_edges

    # CombineV3 MXFP8 480B+32B=512B framing: mxScalesInFlag_ active when maxBs < N_aiv.
    mx_small = MoeDispatchKernelSpec(variant="mc2_combine", stage="combine", tokens=8, hidden_size=7168,
                                     dtype=DTypeCode.BF16, combine_dtype=DTypeCode.BF16, comm_quant_mode=4)
    mx_large = replace(mx_small, tokens=128)
    small_wire, small_blk = wire_row_geometry(mx_small, hw, 4, combine=True, framed=True, aiv_count=64)
    large_wire, large_blk = wire_row_geometry(mx_large, hw, 4, combine=True, framed=True, aiv_count=64)
    assert small_wire == small_blk * FRAME_WIRE_BYTES and small_blk == 15
    assert large_wire == large_blk * FRAME_WIRE_BYTES and large_blk == 16


@pytest.mark.parametrize(("variant", "symbol", "x1_shape", "x2_shape", "y_shape", "expect_prologue"), (
    ("mc2_matmul_all_reduce", symbols.MatmulAllReduce, (1024, 1024), (1024, 4096), (1024, 4096), False),
    ("mc2_all_gather_matmul", symbols.AllGatherMatmulV2, (256, 4096), (4096, 1024), (1024, 1024), True),
    ("mc2_matmul_reduce_scatter", symbols.MatmulReduceScatterV2, (1024, 1024), (1024, 4096), (256, 4096), False),
))
def test_tp_mc2_zero_declared_work_dependence_and_pipelined_overlap(
    variant: str,
    symbol: str,
    x1_shape: tuple[int, int],
    x2_shape: tuple[int, int],
    y_shape: tuple[int, int],
    expect_prologue: bool,
) -> None:
    hw = _hw(_SKU_A5)
    spec = MoeDispatchKernelSpec(
        variant=variant, stage="mc2_gemm", tokens=x1_shape[0], hidden_size=y_shape[1],
        dtype=DTypeCode.BF16, dispatch_dtype=DTypeCode.BF16, combine_dtype=DTypeCode.BF16,
        internal_chunks=4, independent_buffers=True,
    )
    abi = ResolvedAbiCapability(
        variant, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT, hccl_expansion_mode=Slot.of("AIV"),
    )
    base_op = PhysicalKernelOp(
        (0, 0, 0, variant), (variant,), "mc2_protocol", abi, (), (), spec, 0,
        Slot.of(_comm_group(hw, ranks=(0, 1, 2, 3), axis="tp")), 0, "aclgraph_full", (), (),
        input_ports=(
            TensorPortContract("x1", "ND", DTypeCode.BF16, x1_shape, x1_shape, 2 * prod(x1_shape), 2 * prod(x1_shape)),
            TensorPortContract("x2", "ND", DTypeCode.BF16, x2_shape, x2_shape, 2 * prod(x2_shape), 2 * prod(x2_shape)),
        ),
        output_ports=(
            TensorPortContract("y", "ND", DTypeCode.BF16, y_shape, y_shape, 2 * prod(y_shape), 2 * prod(y_shape)),
        ),
        capture_eligibility=Slot.of(CaptureEligibility(True, "aclgraph_full", "device_kernel")),
    )
    # Fail-closed when required ports are absent.
    with pytest.raises(ModelingError, match="mc2_tp_requires_typed_tensor_ports"):
        MC2_LEAF_DESCRIPTOR.kernel.build_program(replace(base_op, input_ports=(), output_ports=()), hw)

    # PhysicalKernelOp.declared_work is physically deleted; leaf derives work purely from spec/ports.
    prog_clean = MC2_LEAF_DESCRIPTOR.kernel.build_program(base_op, hw)
    assert not hasattr(base_op, "declared_work")
    assert prog_clean.total_work.total_aic_flops > 0
    assert prog_clean.total_work.hccl_bytes > 0
    _assert_directional_ports_only(prog_clean)

    # Exact FLOPs = 2 * M_full * N_eff * K_eff and L2 weight reuse on later waves.
    m_full = max(x1_shape[0], y_shape[0])
    expected_flops = 2.0 * m_full * y_shape[1] * x1_shape[1]
    assert prog_clean.total_work.total_aic_flops == pytest.approx(expected_flops)
    assert prog_clean.total_work.l2_bytes > 0

    edge_set = {(e.src_stage, e.dst_stage, e.kind) for e in prog_clean.sync_edges}
    if expect_prologue:
        assert any(s.stage_id == "local_matmul" for s in prog_clean.stages)
        assert ("local_matmul", "comm_0", "control") not in edge_set
        assert ("local_matmul", "matmul_0", "control") in edge_set
        assert ("comm_0", "matmul_0", "data") in edge_set
    else:
        assert ("matmul_0", "comm_0", "barrier_aic") in edge_set
        assert ("comm_0", "matmul_2", "control") in edge_set

    # Real Engine overlap: pipelined makespan < serial sum of stages.
    pipelined_ms = _run_engine_ms(hw, base_op, prog_clean)
    serial_edges = tuple(
        SyncEdge(prog_clean.stages[i].stage_id, prog_clean.stages[i + 1].stage_id, "control")
        for i in range(len(prog_clean.stages) - 1)
    )
    serial_ms = _run_engine_ms(hw, base_op, replace(prog_clean, sync_edges=serial_edges))
    assert pipelined_ms < serial_ms


def test_live_contract_and_native_peer_bytes_chain_preserved() -> None:
    decl = Mc2ProtocolDeclaration(
        "dispatch", 1024, "bf16", 8.0, 8.0, 16, 4, source_tokens=Slot.of(4.0), top_k=Slot.of(2),
    )
    plan = contract(decl, 64)
    assert plan.kind == "dispatch"
    assert plan.layout.packet_bytes % FRAME_WIRE_BYTES == 0
    peer_matrix = native_peer_bytes(decl)
    assert len(peer_matrix) == 4 and all(len(row) == 4 for row in peer_matrix)
    assert all(peer_matrix[i][i] == 0.0 for i in range(4))
    assert all(peer_matrix[i][j] > 0.0 for i in range(4) for j in range(4) if i != j)
    assert any("ops/fused_moe" in src for src in MC2_LEAF_DESCRIPTOR.upstream_sources)


def _tp_op(
    hw: ResolvedHardwareEnv,
    *,
    variant: str,
    symbol: str,
    inputs: tuple[TensorPortContract, ...],
    outputs: tuple[TensorPortContract, ...],
    world: int = 8,
    tokens: int = 16,
    hidden: int = 7168,
    chunks: int = 2,
    expansion_mode: str = "AIV",
    capture_mode: str = "aclgraph_full",
) -> PhysicalKernelOp:
    spec = MoeDispatchKernelSpec(
        variant=variant, stage="mc2_gemm", tokens=tokens, hidden_size=hidden,
        dtype=DTypeCode.BF16, dispatch_dtype=DTypeCode.BF16, combine_dtype=DTypeCode.BF16,
        internal_chunks=chunks, independent_buffers=True,
    )
    abi = ResolvedAbiCapability(
        variant, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT,
        hccl_expansion_mode=Slot.of(expansion_mode),
    )
    cap = (
        Slot.of(CaptureEligibility(True, "aclgraph_full", "device_kernel"))
        if capture_mode == "aclgraph_full" else EMPTY_SLOT
    )
    return PhysicalKernelOp(
        (0, 0, 0, variant), (variant,), "mc2_protocol", abi, (), (), spec, 0,
        Slot.of(_comm_group(hw, ranks=tuple(range(world)), axis="tp")), 0, capture_mode, (), (),
        input_ports=inputs, output_ports=outputs, capture_eligibility=cap,
    )


def test_tp_mc2_3d_and_head_reshaped_x1_ports_preserve_exact_flops_and_fixpipe() -> None:
    hw = _hw(_SKU_A5)
    m_full, n_eff, k_eff, world = 16, 7168, 2048, 8
    expected_flops = 2.0 * m_full * n_eff * k_eff
    expected_fixpipe = float(m_full * n_eff * 2)

    x1_3d = TensorPortContract("output", "ND", DTypeCode.BF16, (16, 16, 128), (16, 16, 128), 2 * 16 * 2048, 2 * 16 * 2048)
    x1_flat = TensorPortContract("output", "ND", DTypeCode.BF16, (256, 128), (256, 128), 2 * 16 * 2048, 2 * 16 * 2048)
    x2_nk = TensorPortContract("weight", "ND", DTypeCode.BF16, (7168, 2048), (7168, 2048), 2 * 7168 * 2048, 2 * 7168 * 2048)
    x2_kn = TensorPortContract("weight", "ND", DTypeCode.BF16, (2048, 7168), (2048, 7168), 2 * 7168 * 2048, 2 * 7168 * 2048)
    x_scale = TensorPortContract("x_scale", "ND", DTypeCode.FP32, (16, 1), (16, 1), 64, 64)
    y_rs = (TensorPortContract("output", "ND", DTypeCode.BF16, (2, 7168), (2, 7168), 2 * 2 * 7168, 2 * 2 * 7168),)
    y_ar = (TensorPortContract("output", "ND", DTypeCode.BF16, (16, 7168), (16, 7168), 2 * 16 * 7168, 2 * 16 * 7168),)

    # MatmulReduceScatterV2 with 3D x1: with (N,K) x2, (K,N) x2, reversed port order, and without x2 (+ scale tensor).
    for inputs in ((x1_3d, x2_nk), (x1_3d, x2_kn), (x2_nk, x1_3d), (x1_3d,), (x1_3d, x_scale)):
        op = _tp_op(hw, variant="mc2_matmul_reduce_scatter", symbol=symbols.MatmulReduceScatterV2,
                    inputs=inputs, outputs=y_rs, world=world)
        prog = MC2_LEAF_DESCRIPTOR.kernel.build_program(op, hw)
        _assert_directional_ports_only(prog)
        assert prog.total_work.total_aic_flops == pytest.approx(expected_flops)
        assert prog.total_work.fixpipe_bytes == pytest.approx(expected_fixpipe)

    # Multi-head MatmulAllReduce with both 3D (16,16,128) and head-reshaped (256,128) x1.
    for inputs in ((x1_3d, x2_nk), (x1_flat, x2_nk), (x1_3d,), (x1_flat,)):
        op = _tp_op(hw, variant="mc2_matmul_all_reduce", symbol=symbols.MatmulAllReduce,
                    inputs=inputs, outputs=y_ar, world=world)
        prog = MC2_LEAF_DESCRIPTOR.kernel.build_program(op, hw)
        _assert_directional_ports_only(prog)
        assert prog.total_work.total_aic_flops == pytest.approx(expected_flops)
        assert prog.total_work.fixpipe_bytes == pytest.approx(expected_fixpipe)

    # Genuine row mismatch with explicit x2 still fails closed.
    bad_x1 = TensorPortContract("x1", "ND", DTypeCode.BF16, (32, 2048), (32, 2048), 2 * 32 * 2048, 2 * 32 * 2048)
    bad_op = _tp_op(hw, variant="mc2_matmul_all_reduce", symbol=symbols.MatmulAllReduce,
                    inputs=(bad_x1, x2_nk), outputs=y_ar, world=world)
    with pytest.raises(ModelingError, match="mc2_mmar_row_mismatch"):
        MC2_LEAF_DESCRIPTOR.kernel.build_program(bad_op, hw)


@pytest.mark.parametrize("capture_mode", ("eager", "aclgraph_full"))
def test_megamoe_a3_aicpu_preserves_device_launch_and_wire_traffic(capture_mode: str) -> None:
    hw = _hw(_SKU_A3, with_ops_transformer=True)
    base = _megamoe_op(hw, tokens=64, ep=4, local_experts=16, top_k=4, fused_mode=2, dispatch_dtype=DTypeCode.BF16)
    abi = replace(base.abi_binding, hccl_expansion_mode=Slot.of("AI_CPU"))
    cap = base.capture_eligibility if capture_mode == "aclgraph_full" else EMPTY_SLOT
    op = replace(base, abi_binding=abi, capture_mode=capture_mode, capture_eligibility=cap)

    program = MC2_LEAF_DESCRIPTOR.kernel.build_program(op, hw)
    _assert_directional_ports_only(program)
    assert program.total_work.hccl_bytes > 0.0

    by_id = {s.stage_id: s for s in program.stages}
    assert "dispatch_0" in by_id and any(t.fabric.present for t in by_id["dispatch_0"].work.extended)
    assert "combine_0" in by_id and any(t.fabric.present for t in by_id["combine_0"].work.extended)
    edge_set = {(e.src_stage, e.dst_stage, e.kind) for e in program.sync_edges}
    # Graph capture removes host orchestration. AICPU still runs its
    # device metadata task, once for this fused invocation.
    floor = hw.primitive_band("P17_aicpu_metadata_launch", "aicpu_base_ns").value / 1e6
    launch_ms = by_id["dispatch_aicpu_launch"].work.aicpu_ms
    assert floor > 0
    assert ("dispatch_aicpu_launch", "dispatch_0_rendezvous", "control") in edge_set
    assert ("dispatch_0_rendezvous", "dispatch_0", "control") in edge_set
    assert program.total_work.aicpu_ms == launch_ms
    if capture_mode == "eager":
        assert launch_ms > floor
    else:
        assert launch_ms == pytest.approx(floor)
    per_wave = [st for st in program.stages if any(t.fabric.present for t in st.work.extended)]
    assert all(st.coupled and {cap.pipe_name for cap in st.caps} >= {"sdma", "hccl"} for st in per_wave)
    assert sum(t.amount for t in program.total_work.extended if t.pipe == "sdma") > 0
    assert _run_engine_ms(hw, op, program) > 0.0


def test_megamoe_a3_w8a8_level3_promotes_int8_comm_quant_mode() -> None:
    hw = _hw(_SKU_A3, with_ops_transformer=True)
    op = _megamoe_op(
        hw, tokens=32, ep=4, local_experts=16, top_k=4, fused_mode=3,
        dispatch_dtype=DTypeCode.INT8, with_shared=True,
    )
    assert isinstance(op.spec, MoeDispatchKernelSpec) and op.spec.comm_quant_mode == 0
    program = MC2_LEAF_DESCRIPTOR.kernel.build_program(op, hw)
    _assert_directional_ports_only(program)
    assert program.total_work.hccl_bytes > 0.0
    by_id = {s.stage_id: s for s in program.stages}
    assert by_id["issue_done"].work.aiv_ops > 0.0
    assert {"shared_gmm1", "shared_act", "shared_gmm2"} <= set(by_id)
    assert _run_engine_ms(hw, op, program) > 0.0


@pytest.mark.parametrize("sku", (_SKU_A3, _SKU_A5))
def test_allgather_matmul_aicpu_eager_gates_comm_without_blocking_local_matmul(sku: str) -> None:
    hw = _hw(sku)
    x1 = TensorPortContract("x1", "ND", DTypeCode.BF16, (64, 4096), (64, 4096), 2 * 64 * 4096, 2 * 64 * 4096)
    x2 = TensorPortContract("x2", "ND", DTypeCode.BF16, (4096, 1024), (4096, 1024), 2 * 4096 * 1024, 2 * 4096 * 1024)
    y = TensorPortContract("y", "ND", DTypeCode.BF16, (256, 1024), (256, 1024), 2 * 256 * 1024, 2 * 256 * 1024)
    op = _tp_op(
        hw, variant="mc2_all_gather_matmul", symbol=symbols.AllGatherMatmulV2,
        inputs=(x1, x2), outputs=(y,), world=4, tokens=64, hidden=1024, chunks=4,
        expansion_mode="AI_CPU", capture_mode="eager",
    )
    program = MC2_LEAF_DESCRIPTOR.kernel.build_program(op, hw)
    _assert_directional_ports_only(program)
    assert program.total_work.hccl_bytes > 0.0
    by_id = {s.stage_id: s for s in program.stages}
    assert "aicpu_launch" in by_id and by_id["aicpu_launch"].work.aicpu_ms > 0.0
    edge_set = {(e.src_stage, e.dst_stage, e.kind) for e in program.sync_edges}
    assert ("aicpu_launch", "comm_0", "control") in edge_set
    assert ("aicpu_launch", "local_matmul", "control") not in edge_set
    assert ("local_matmul", "comm_0", "control") not in edge_set
    assert ("local_matmul", "matmul_0", "control") in edge_set
    assert _run_engine_ms(hw, op, program) > 0.0


def _a3_v2_op(
    hw: ResolvedHardwareEnv,
    *,
    combine: bool,
    tokens: int = 4,
    ep: int = 4,
    experts: int = 64,
    top_k: int = 4,
    capture_mode: str = "aclgraph_full",
) -> PhysicalKernelOp:
    stage = "combine" if combine else "dispatch"
    symbol = symbols.MoeDistributeCombineV2 if combine else symbols.MoeDistributeDispatchV2
    impl = "mc2_combine_arch22" if combine else "mc2_dispatch_arch22"
    local_exp = experts // ep
    assignments = tokens * top_k
    per_exp = tuple(assignments // local_exp + (1 if i < assignments % local_exp else 0) for i in range(local_exp))
    routing = RoutingRealizationContract(
        "test_a3_v2", "balanced", ep, experts, experts, 0, top_k, assignments * ep, tokens, assignments,
        per_exp, sum(c > 0 for c in per_exp), float(assignments), assignments, 1.0,
        uniform_source_assignments=(assignments,) * ep,
    )
    hidden = 2048
    in_rows = assignments if combine else tokens
    out_rows = tokens if combine else assignments
    spec = MoeDispatchKernelSpec(
        variant="mc2_combine" if combine else "mc2_dispatch", stage=stage, routing=Slot.of(routing),
        tokens=tokens, hidden_size=hidden, top_k=top_k, dtype=DTypeCode.BF16,
        dispatch_dtype=DTypeCode.BF16, combine_dtype=DTypeCode.BF16,
    )
    abi = ResolvedAbiCapability(
        impl, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT, hccl_expansion_mode=Slot.of("AIV"),
    )
    cap = (
        Slot.of(CaptureEligibility(True, "aclgraph_full", "device_kernel"))
        if capture_mode == "aclgraph_full" else EMPTY_SLOT
    )
    return PhysicalKernelOp(
        (0, 0, 0, f"mc2_{stage}"), (f"mc2_{stage}",), "mc2_protocol", abi, (), (), spec, 0,
        Slot.of(_comm_group(hw, ranks=tuple(range(ep)))), 0, capture_mode, (), (),
        input_ports=(TensorPortContract("x", "ND", DTypeCode.BF16, (in_rows, hidden), (in_rows, hidden), 2 * in_rows * hidden, 2 * in_rows * hidden),),
        output_ports=(TensorPortContract("y", "ND", DTypeCode.BF16, (out_rows, hidden), (out_rows, hidden), 2 * out_rows * hidden, 2 * out_rows * hidden),),
        capture_eligibility=cap,
    )


@pytest.mark.parametrize("combine", (False, True))
@pytest.mark.parametrize("capture_mode", ("aclgraph_full", "eager"))
def test_a3_9382_and_9362_mc2_arch22_parity_without_p18_eager_leakage(combine: bool, capture_mode: str) -> None:
    hw_9382 = _hw(_SKU_A3)
    hw_9362 = _hw(_SKU_A3_9362)
    route_9382 = resolve_fabric_route(hw_9382, _comm_group(hw_9382, ranks=(0, 1, 2, 3)), local_die=0)
    route_9362 = resolve_fabric_route(hw_9362, _comm_group(hw_9362, ranks=(0, 1, 2, 3)), local_die=0)
    # P18 measured the two-die package. A four-die call over the
    # intra-node switch cannot borrow its measured eager startup.
    p18 = "P18_hccl_collective_band"
    package_us = hw_9382.primitive_band(p18, "startup_ns", mode="d2d_intra_package").value / 1000
    assert package_us == pytest.approx(119.900312275)
    assert not hw_9382.primitive_band(p18, "startup_ns", mode="d2d_intra_node").found
    assert route_9382.startup_blocked_us == route_9362.startup_blocked_us
    for hw, route in ((hw_9382, route_9382), (hw_9362, route_9362)):
        env = hw.dispatch_envelope.value
        floor = max(1000 * max(env.host_submit_ms, env.issue_interval_ms),
                    2 * route.physical_hop_us + route.aiv_barrier_us + route.event_us)
        assert floor < route.startup_blocked_us == route.startup_eager_us < package_us

    op_9382 = _a3_v2_op(hw_9382, combine=combine, capture_mode=capture_mode)
    op_9362 = _a3_v2_op(hw_9362, combine=combine, capture_mode=capture_mode)
    prog_9382 = MC2_LEAF_DESCRIPTOR.kernel.build_program(op_9382, hw_9382)
    prog_9362 = MC2_LEAF_DESCRIPTOR.kernel.build_program(op_9362, hw_9362)
    _assert_directional_ports_only(prog_9382)
    _assert_directional_ports_only(prog_9362)

    assert [s.stage_id for s in prog_9382.stages] == [s.stage_id for s in prog_9362.stages]
    assert prog_9382.total_work.hccl_bytes == prog_9362.total_work.hccl_bytes
    ex_9382 = next(s for s in prog_9382.stages if s.stage_id == "peer_transfer.exchange")
    ex_9362 = next(s for s in prog_9362.stages if s.stage_id == "peer_transfer.exchange")
    for hw, op, prog, stage, route in (
        (hw_9382, op_9382, prog_9382, ex_9382, route_9382),
        (hw_9362, op_9362, prog_9362, ex_9362, route_9362),
    ):
        rendezvous = max(route.startup_blocked_us, 2 * (route.status_sync_us + route.aiv_barrier_us + route.event_us))
        rend_stage = next(s for s in prog.stages if s.stage_id == "aiv_rendezvous")
        status_extra = route.status_sync_us if not combine else 0.0
        assert rend_stage.latency_ms * 1000 == pytest.approx(rendezvous + route.aiv_barrier_us)
        assert stage.latency_ms * 1000 == pytest.approx(route.physical_hop_us + status_extra)
        expected = rendezvous + route.aiv_barrier_us + route.physical_hop_us + status_extra
        assert expected <= _run_engine_ms(hw, op, prog) * 1000 + 1e-9 < package_us
