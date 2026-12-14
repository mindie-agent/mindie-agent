# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline physics, tiling, two-slot handoff, and HcPre row-semantics tests for TGR/HC."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from graphlib import TopologicalSorter
from math import prod
from typing import Literal

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import op_domain_contracts, op_enums
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    NodeId,
    PortName,
    ResolvedAbiCapability,
    parse_dtype_code,
)
from mindie_agent.sim.ir.leaf_linkage import StreamOverlapContract, TensorPortContract
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, LeafStageSpec, SyncEdge
from mindie_agent.sim.ir.leaf_specs import (
    HyperConnKernelSpec,
    LeafKernelSpec,
    MhcParams,
    TextGatedResidualParams,
    hyper_connection_gate_mix_work,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract, PortBindingRecord
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
from mindie_agent.sim.ir.physical_plan import HC_PRE_FUSED, PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.hyper_connections.leaf import (
    FP32_BYTES,
    HyperConnectionsLeaf,
    _invocation_floor_ms,
    _Storage,
    _text_gate_tiling,
    _tgr_splitk_tile_ks,
    _tgr_sync_latencies_ms,
)
from mindie_agent.sim.prediction.rewrite_mhc_rules import (
    fuse_native_hyper_connections_logical,
)
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.step import MS_PER_SECOND

pytestmark = pytest.mark.tier0

_A5 = "Ascend950DT_9582"
_A3_9362 = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"


def _port(name: str, shape: tuple[int, ...], dtype: str | DTypeCode = DTypeCode.BF16) -> TensorPortContract:
    code = parse_dtype_code(dtype)
    size = int(prod(shape) * dtype_bytes(code))
    return TensorPortContract(name, "ND", code, shape, shape, size, size)


def _op(
    impl: str,
    spec: LeafKernelSpec,
    *,
    inputs: tuple[TensorPortContract, ...] = (),
    outputs: tuple[TensorPortContract, ...] = (),
    stream_overlap: Slot[StreamOverlapContract] = EMPTY_SLOT,
    capture_mode: Literal["eager", "aclgraph_full", "aclgraph_piecewise"] = "aclgraph_full",
) -> PhysicalKernelOp:
    abi = ResolvedAbiCapability(impl, impl, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, "r2_tgr_hc"),
        ("r2_tgr_hc",),
        "hyper_connections",
        abi,
        (),
        (),
        spec,
        0,
        EMPTY_SLOT,
        0,
        capture_mode,
        (),
        (),
        stream_overlap=stream_overlap,
        input_ports=inputs,
        output_ports=outputs,
    )


def _text_gated_op(
    tokens: int,
    *,
    d_dim: int = 8192,
    rank: int = 256,
    hc_mult: int = 4,
    has_gate: bool = True,
    has_gamma: bool = True,
    dtype: DTypeCode = DTypeCode.BF16,
    stream_overlap: Slot[StreamOverlapContract] = EMPTY_SLOT,
) -> PhysicalKernelOp:
    hidden = d_dim // hc_mult
    spec = HyperConnKernelSpec(
        variant="text_gated_residual",
        tokens=tokens,
        hidden_size=hidden,
        dtype=dtype,
        text_gated=Slot.of(
            TextGatedResidualParams(
                hc_mult=hc_mult,
                d_dim=d_dim,
                rank=rank,
                has_gate=has_gate,
                has_gamma=has_gamma,
            )
        ),
    )
    inputs = [
        _port("x", (tokens, d_dim), dtype),
        _port("w_down", (rank, d_dim), dtype),
        _port("w_up", (d_dim, rank), dtype),
    ]
    if has_gate:
        inputs.append(_port("w_gate", (hc_mult, d_dim), dtype))
    if has_gamma:
        inputs.append(_port("gamma", (d_dim,), DTypeCode.FP32))
    outputs = [_port("mixed", (tokens, hidden), dtype)]
    if has_gate:
        outputs.append(_port("inject", (tokens, hc_mult), dtype))
    return _op(
        symbols.TextGatedResidual,
        spec,
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        stream_overlap=stream_overlap,
    )


def _stage_map(program: LeafExecutionProgram) -> dict[str, LeafStageSpec]:
    return {stage.stage_id: stage for stage in program.stages}


def _placement_map(stage: LeafStageSpec) -> dict[str, tuple[int, ...]]:
    return {term.pipe: term.units for term in stage.placement}


def _edges_to(program: LeafExecutionProgram, dst: str) -> set[str]:
    return {edge.src_stage for edge in program.sync_edges if edge.dst_stage == dst}


def _eval_wall_ms(op: PhysicalKernelOp, program: LeafExecutionProgram, sku: str) -> float:
    hw = resolve_hardware_env(sku)
    engine = _typed_engine(hw, (op,))
    lowered = lower_leaf_program(program, hw)
    ready = engine.submit("ready")
    done = lowered.start(engine, "hc", ready)
    engine.advance()
    assert done.time is not None
    return float(done.time)


def _assert_acyclic(program: LeafExecutionProgram) -> None:
    stage_ids = [stage.stage_id for stage in program.stages]
    assert len(stage_ids) == len(set(stage_ids)), "duplicate stage IDs in leaf program"
    id_set = set(stage_ids)
    graph: dict[str, set[str]] = {sid: set() for sid in stage_ids}
    for edge in program.sync_edges:
        assert edge.src_stage in id_set, f"dangling src edge: {edge.src_stage}"
        assert edge.dst_stage in id_set, f"dangling dst edge: {edge.dst_stage}"
        graph[edge.dst_stage].add(edge.src_stage)
    ordered = tuple(TopologicalSorter(graph).static_order())
    assert len(ordered) == len(stage_ids)


def test_a5_non_specialized_does_not_borrow_d10240_fullb_path() -> None:
    hw = resolve_hardware_env(_A5)
    aic = hw.microarch.value.aic_count
    non_spec = _text_gated_op(1, d_dim=8192, rank=256, hc_mult=4, has_gate=True)
    tuned = _text_gated_op(1, d_dim=10240, rank=320, hc_mult=4, has_gate=True)
    assert isinstance(non_spec.spec, HyperConnKernelSpec)
    assert isinstance(tuned.spec, HyperConnKernelSpec)
    t_non = _text_gate_tiling(non_spec.spec, _Storage(16), hw, aic)
    t_tuned = _text_gate_tiling(tuned.spec, _Storage(16), hw, aic)

    assert not t_non.is_tuned
    assert not t_non.a1b4_small
    assert not t_non.fused_reduce_v1
    assert t_non.down_n_tiles == 2
    assert t_non.down_split_k == 14
    assert t_non.down_aics == 28
    assert t_non.gate_split_k == 14
    assert t_non.gate_aics == 14
    assert t_non.gate_aic_offset == 0
    assert t_non.c1_stripes == 22

    assert t_tuned.is_tuned
    assert t_tuned.a1b4_small
    assert t_tuned.fused_reduce_v1
    assert t_tuned.down_n_tiles == 4
    assert t_tuned.down_split_k == 6
    assert t_tuned.down_aics == 24
    assert t_tuned.gate_aic_offset == 24
    assert t_tuned.gate_aics == 6
    assert t_tuned.c1_stripes == 27


def test_a5_non_divisible_splitk_conservation_cohorts_gate_and_syncs() -> None:
    tiles = _tgr_splitk_tile_ks(8192, 14)
    assert tiles == (608, 608, 608, 608, 576, 576, 576, 576, 576, 576, 576, 576, 576, 576)
    assert sum(tiles) == 8192

    hw = resolve_hardware_env(_A5)
    op = _text_gated_op(1, d_dim=8192, rank=256, hc_mult=4, has_gate=True)
    program = HyperConnectionsLeaf().build_program(op, hw)
    _assert_acyclic(program)
    stages = _stage_map(program)

    # Four down cohorts at M=1, A=32: (0..3) 160x608, (4..13) 160x576, (14..17) 96x608, (18..27) 96x576.
    assert _placement_map(stages["down_c0_w_read"])["mte2_aic"] == tuple(range(0, 4))
    assert _placement_map(stages["down_c1_w_read"])["mte2_aic"] == tuple(range(4, 14))
    assert _placement_map(stages["down_c2_w_read"])["mte2_aic"] == tuple(range(14, 18))
    assert _placement_map(stages["down_c3_w_read"])["mte2_aic"] == tuple(range(18, 28))

    # Slowest local tile (160x608) is strictly heavier per core than faster tiles.
    per_core_w = [
        stages[f"down_c{idx}_w_read"].hbm_accesses[0].logical_bytes
        // len(_placement_map(stages[f"down_c{idx}_w_read"])["mte2_aic"])
        for idx in range(4)
    ]
    assert per_core_w == [160 * 608 * 2, 160 * 576 * 2, 96 * 608 * 2, 96 * 576 * 2]
    assert sum(stages[f"down_c{idx}_w_read"].hbm_accesses[0].logical_bytes for idx in range(4)) == 256 * 8192 * 2

    # Gate runs on the same low-index owners (0..13) after their local down cohorts.
    assert _placement_map(stages["gate_c0_w_read"])["mte2_aic"] == tuple(range(0, 4))
    assert _placement_map(stages["gate_c1_w_read"])["mte2_aic"] == tuple(range(4, 14))
    assert _edges_to(program, "gate_c0_x_reload") == {"down_c0_store"}
    assert _edges_to(program, "gate_c1_x_reload") == {"down_c1_store"}
    assert _edges_to(program, "splitk_c0_sync") == {
        "down_c2_store",
        "down_c3_store",
        "gate_c0_store",
        "gate_c1_store",
    }

    # FP32 gate partial sum stores 32 elements per row per tile (not C=4).
    gate_store_bytes = sum(
        stages[f"gate_c{idx}_store"].hbm_accesses[0].logical_bytes for idx in range(2)
    )
    assert gate_store_bytes == 14 * 1 * 32 * FP32_BYTES
    assert stages["splitk_gate_partials_reload"].hbm_accesses[0].logical_bytes == 14 * 1 * 32 * FP32_BYTES

    # Intracore syncs on gate reduce: MTE2->V + (sk-1)*PIPE_V on reduce, V->MTE3 + PIPE_ALL on store.
    sync = _tgr_sync_latencies_ms(hw, single_aiv=False)
    assert stages["splitk_gate_reduce"].latency_ms == pytest.approx(sync.mte2_v_ms + 13 * sync.pipe_v_ms)
    assert stages["splitk_gate_reduced_store"].latency_ms == pytest.approx(sync.v_mte3_ms + sync.pipe_all_ms)
    assert [s.stage_id for s in program.stages].count("splitk_reduce_sync") == 1
    assert [s.stage_id for s in program.stages].count("v1_sync_all") == 1


def test_a5_c1_tail_stripe_two_slot_pingpong_and_non_serial_overlap() -> None:
    hw = resolve_hardware_env(_A5)
    op = _text_gated_op(4, d_dim=8192, rank=256, hc_mult=4, has_gate=True)
    program = HyperConnectionsLeaf().build_program(op, hw)
    _assert_acyclic(program)
    stages = _stage_map(program)

    # Aggregated stages are replaced by 2-slot ping-pong per stripe cohort.
    assert "up_projection" not in stages
    assert "up_output_store" not in stages
    assert "c1_v2_sync" not in stages

    # H=2048 -> 21 full stripes of 96 + 1 tail stripe of 32 = 22 stripes.
    assert _placement_map(stages["c1_s0_c0_w_up_read"])["mte2_aic"] == tuple(range(0, 21))
    assert _placement_map(stages["c1_s1_c0_w_up_read"])["mte2_aic"] == (21,)
    assert stages["c1_s0_c0_w_up_read"].hbm_accesses[0].logical_bytes == 21 * 96 * 256 * 2
    assert stages["c1_s1_c0_w_up_read"].hbm_accesses[0].logical_bytes == 32 * 256 * 2

    # 2-slot ping-pong (slot = c & 1): data deps (5+slot) and storage deps (7+slot).
    assert _edges_to(program, "c1_s0_c0_up_reload") == {"c1_s0_c0_emit_f5"}
    assert _edges_to(program, "c1_s0_c1_act_reload") == {"c1_s0_c0_emit_f5"}
    assert "c1_s0_c0_release_f7" not in _edges_to(program, "c1_s0_c1_act_reload")
    assert _edges_to(program, "c1_s0_c2_act_reload") == {"c1_s0_c1_emit_f6", "c1_s0_c0_release_f7"}
    assert _edges_to(program, "c1_s0_c3_act_reload") == {"c1_s0_c2_emit_f5", "c1_s0_c1_release_f8"}
    assert _edges_to(program, "c1_s0_slot_drain") == {"c1_s0_c2_release_f7", "c1_s0_c3_release_f8"}
    assert _edges_to(program, "epilogue_sync_all") == {"c1_s0_slot_drain", "c1_s1_slot_drain"}

    # M <= 128 reloads act every channel; M=129 (R <= 320) keeps act L1-resident after ch=0.
    assert "c1_s0_c1_act_reload" in stages
    op_129 = _text_gated_op(129, d_dim=8192, rank=256, hc_mult=4, has_gate=True)
    stages_129 = _stage_map(HyperConnectionsLeaf().build_program(op_129, hw))
    assert "c1_s0_c0_act_reload" in stages_129
    assert "c1_s0_c1_act_reload" not in stages_129

    # H=2560 produces 26*96 + 64 = 27 stripes.
    op_h2560 = _text_gated_op(4, d_dim=10240, rank=320, hc_mult=4, has_gate=True)
    stages_h2560 = _stage_map(HyperConnectionsLeaf().build_program(op_h2560, hw))
    assert _placement_map(stages_h2560["c1_s0_c0_w_up_read"])["mte2_aic"] == tuple(range(0, 26))
    assert _placement_map(stages_h2560["c1_s1_c0_w_up_read"])["mte2_aic"] == (26,)

    # Verify ping-pong overlaps Cube(c+1) with AIV(c) rather than serially summing all 4 channels.
    c1_stages = [s for s in program.stages if s.stage_id.startswith("c1_s0_")]
    c1_ids = {s.stage_id for s in c1_stages}
    c1_edges = tuple(e for e in program.sync_edges if e.src_stage in c1_ids and e.dst_stage in c1_ids)
    pipelined = replace(program, stages=tuple(c1_stages), sync_edges=c1_edges)
    serial_edges = tuple(
        SyncEdge(c1_stages[idx - 1].stage_id, c1_stages[idx].stage_id)
        for idx in range(1, len(c1_stages))
    )
    serialized = replace(program, stages=tuple(c1_stages), sync_edges=serial_edges)
    assert _eval_wall_ms(op, pipelined, _A5) < _eval_wall_ms(op, serialized, _A5)


def test_a3_non_specialized_c0_c1_waves_and_p01_cap_without_double_add() -> None:
    for sku, expected_w0, expected_w1 in ((_A3_9362, 20, 12), (_A3_9382, 24, 8)):
        hw = resolve_hardware_env(sku)
        op_gate = _text_gated_op(1, d_dim=8192, rank=256, hc_mult=4, has_gate=True)
        op_nogate = _text_gated_op(1, d_dim=8192, rank=256, hc_mult=4, has_gate=False)
        prog_gate = HyperConnectionsLeaf().build_program(op_gate, hw)
        prog_nogate = HyperConnectionsLeaf().build_program(op_nogate, hw)
        _assert_acyclic(prog_gate)
        _assert_acyclic(prog_nogate)
        sg = _stage_map(prog_gate)
        sng = _stage_map(prog_nogate)

        # C0: 4*64-col down on AICs 0..3 + independent gate tail tile on disjoint AIC 4.
        assert _placement_map(sg["a2_c0_w0_down_0_w_read"])["mte2_aic"] == (0, 1, 2, 3)
        assert _placement_map(sg["a2_c0_w0_gate_0_w_read"])["mte2_aic"] == (4,)
        assert _edges_to(prog_gate, "a2_c0_w0_down_0_x_reload") == {"v0_sync_all"}
        assert _edges_to(prog_gate, "a2_c0_w0_gate_0_x_reload") == {"v0_sync_all"}
        assert _edges_to(prog_gate, "c0_sync") == {"a2_c0_w0_down_0_store", "a2_c0_w0_gate_0_store"}
        assert "a2_c0_w0_gate_0_w_read" not in sng

        # C1: ceil(8192/256) = 32 tasks -> 20+12 on 9362, 24+8 on 9382.
        assert _placement_map(sg["a2_c1_w0_g0_w_read"])["mte2_aic"] == tuple(range(expected_w0))
        assert _placement_map(sg["a2_c1_w1_g0_w_read"])["mte2_aic"] == tuple(range(expected_w1))
        assert _edges_to(prog_gate, "a2_c1_w1_g0_w_read") == {"a2_c1_w0_g0_store"}
        # M <= 128, R <= 320 keeps act L1-resident across wave 1.
        assert "a2_c1_w0_g0_x_reload" in sg
        assert "a2_c1_w1_g0_x_reload" not in sg

        # Effective-owner P01 HBM read cap applied without double-adding time.
        down_read = sng["a2_c0_w0_down_0_w_read"]
        hbm_caps = [cap for cap in down_read.caps if cap.pipe_name == "hbm_r"]
        assert len(hbm_caps) == 1
        expected_cap_bps = min(
            hw.microarch.value.hbm_read_gbps * 1e9,
            hw.cold_aic_hbm_bw(4).value,
            hw.warm_aic_mte2_bw(4).value,
        )
        assert hbm_caps[0].max_rate == pytest.approx(expected_cap_bps / MS_PER_SECOND)
        solo_read = replace(prog_nogate, stages=(down_read,), sync_edges=())
        solo_ms = _eval_wall_ms(op_nogate, solo_read, sku)
        expected_read_ms = down_read.hbm_accesses[0].dram_service_bytes / (expected_cap_bps / MS_PER_SECOND)
        assert solo_ms == pytest.approx(expected_read_ms, rel=0.05)

        # Adding gate never speeds up total wall time.
        assert _eval_wall_ms(op_gate, prog_gate, sku) >= _eval_wall_ms(op_nogate, prog_nogate, sku)


@pytest.mark.parametrize("sku", (_A5, _A3_9362, _A3_9382))
@pytest.mark.parametrize("has_gate", (True, False))
@pytest.mark.parametrize("tokens", (1, 4, 32, 128, 129))
@pytest.mark.parametrize(("rank", "hidden"), ((256, 2048), (320, 2560)))
def test_tgr_byte_flop_vector_conservation_and_acyclic_dag(
    sku: str, has_gate: bool, tokens: int, rank: int, hidden: int,
) -> None:
    channels = 4
    d_dim = channels * hidden
    hw = resolve_hardware_env(sku)
    op = _text_gated_op(tokens, d_dim=d_dim, rank=rank, hc_mult=channels, has_gate=has_gate)
    program = HyperConnectionsLeaf().build_program(op, hw)
    _assert_acyclic(program)

    total_flops = sum(val for stage in program.stages for _, val in stage.work.aic_flops)
    expected_flops = 2 * tokens * d_dim * (rank + (channels if has_gate else 0) + rank)
    assert total_flops == expected_flops

    by_port: dict[str, int] = defaultdict(int)
    for stage in program.stages:
        for access in stage.hbm_accesses:
            if access.operand_port.present:
                by_port[access.operand_port.value.value] += access.logical_bytes

    elem = 2
    assert isinstance(op.spec, HyperConnKernelSpec)
    tiling = _text_gate_tiling(op.spec, _Storage(16), hw, hw.microarch.value.aic_count)
    if tiling.small_m and tiling.is_a5:
        down_m_tiles = 1 if tiling.a1b4_small else (tokens + tiling.down_tile_m - 1) // tiling.down_tile_m
        gate_m_tiles = 1 if tiling.a1b4_small else (tokens + 128 - 1) // 128
        c1_tm = 128 if tokens <= 128 else 256
        c1_m_tiles = (tokens + c1_tm - 1) // c1_tm
    elif tiling.small_m and not tiling.a2_fullb:
        down_m_tiles = (tokens + 32 - 1) // 32
        gate_m_tiles = down_m_tiles
        c1_m_tiles = (tokens + 128 - 1) // 128
    else:
        down_m_tiles, gate_m_tiles, c1_m_tiles = 1, 1, 1
    assert by_port["x"] == tokens * d_dim * elem
    assert by_port["w_down"] == down_m_tiles * rank * d_dim * elem
    assert by_port["w_up"] == c1_m_tiles * d_dim * rank * elem
    assert by_port["mixed"] == tokens * hidden * elem
    if has_gate:
        assert by_port["w_gate"] == gate_m_tiles * channels * d_dim * elem
        assert by_port["inject"] == tokens * channels * elem
    else:
        assert "w_gate" not in by_port
        assert "inject" not in by_port

    v2_ops = sum(
        stage.work.aiv_ops
        for stage in program.stages
        if stage.stage_id == "gated_reduction" or stage.stage_id.endswith("_v2_mix")
    )
    assert v2_ops == hyper_connection_gate_mix_work(tokens, hidden, channels)


def test_working_set_l2_residency_spills_when_weights_plus_workspace_exceed_l2() -> None:
    base_hw = resolve_hardware_env(_A5)
    # Single x tensor (16 KiB) easily fits in a 6 MiB L2, but weights+workspace (~8.1 MiB) exceed it.
    small_l2_arch = replace(base_hw.microarch.value, l2_bytes=6 * 1024 * 1024, l2_effective_fraction=1.0)
    tight_hw = replace(base_hw, microarch=Slot.of(small_l2_arch))
    op = _text_gated_op(1, d_dim=8192, rank=256, hc_mult=4, has_gate=True)

    wide_stages = _stage_map(HyperConnectionsLeaf().build_program(op, base_hw))
    tight_stages = _stage_map(HyperConnectionsLeaf().build_program(op, tight_hw))

    # V0->V2 xn reload is L2-resident on 256 MiB L2, but misses on 6 MiB L2 due to working set > 6 MiB.
    assert wide_stages["c1_s0_c0_xn_reload"].hbm_accesses[0].hit_bytes > 0
    assert tight_stages["c1_s0_c0_xn_reload"].hbm_accesses[0].hit_bytes == 0
    assert tight_stages["c1_s0_c0_xn_reload"].hbm_accesses[0].miss_bytes > 0


@pytest.mark.parametrize(
    ("in_shape", "streams", "hidden", "expected_rows"),
    (
        ((4, 4, 5120), 4, 5120, 4),
        ((2, 3, 4, 2048), 4, 2048, 6),
        ((4, 4 * 5120), 4, 5120, 4),
        ((4, 5120), 4, 5120, 4),
        ((5, 2, 1024), 2, 1024, 5),
        ((3, 8, 1024), 8, 1024, 3),
    ),
)
def test_hc_pre_leaf_edge_wise_row_semantics_never_double_divides(
    in_shape: tuple[int, ...], streams: int, hidden: int, expected_rows: int,
) -> None:
    hw = resolve_hardware_env(_A5)
    mixed = (2 + streams) * streams
    spec = HyperConnKernelSpec(
        variant="mhc_fused_native",
        tokens=1,
        hidden_size=hidden,
        dtype=DTypeCode.BF16,
        mhc=Slot.of(MhcParams(hc_mult=streams, n_mix=mixed, sinkhorn_iters=20)),
    )
    op = _op(
        HC_PRE_FUSED,
        spec,
        inputs=(_port("x", in_shape, DTypeCode.BF16),),
        outputs=(
            _port("output", (expected_rows, hidden), DTypeCode.BF16),
            _port("post", (expected_rows, streams), DTypeCode.FP32),
            _port("comb", (expected_rows, streams, streams), DTypeCode.FP32),
        ),
    )
    program = HyperConnectionsLeaf().build_program(op, hw)
    _assert_acyclic(program)
    stages = _stage_map(program)
    expected_x_bytes = expected_rows * streams * hidden * 2
    assert stages["projection_inputs"].hbm_accesses[0].logical_bytes == expected_x_bytes
    assert stages["residual_inputs"].hbm_accesses[0].logical_bytes == expected_x_bytes
    assert stages["pre_outputs"].hbm_accesses[0].logical_bytes == expected_rows * hidden * 2

    # Also verify A3 MemBase native HcPre symbol resolves exact M rows without double-dividing C.
    a3_hw = resolve_hardware_env(_A3_9362)
    a3_op = _op(
        "_C_ascend.npu_hc_pre_v2",
        spec,
        inputs=(_port("x", in_shape, DTypeCode.BF16),),
        outputs=(
            _port("output", (expected_rows, hidden), DTypeCode.BF16),
            _port("post", (expected_rows, streams), DTypeCode.FP32),
            _port("comb", (expected_rows, streams, streams), DTypeCode.FP32),
        ),
    )
    a3_prog = HyperConnectionsLeaf().build_program(a3_op, a3_hw)
    _assert_acyclic(a3_prog)
    a3_stages = _stage_map(a3_prog)
    assert a3_stages["read_projection_x"].hbm_accesses[0].logical_bytes == expected_x_bytes
    assert a3_stages["pre_outputs"].hbm_accesses[0].logical_bytes == expected_rows * hidden * 2


def _make_hc_pre_subgraph(
    prod_shape: tuple[int, ...],
    rows_hint: int,
    branches: int,
    hidden: int,
) -> tuple[LogicalOpNode, ...]:
    expanded = branches * hidden
    mixed = (2 + branches) * branches
    dt = DTypeCode.BF16

    def _spec(name: str, shape: tuple[int, ...], code: DTypeCode = dt) -> TensorSpec:
        return TensorSpec(name, shape, code, int(prod(shape) * dtype_bytes(code)))

    def _node(
        op_id: str,
        kind: op_enums.KernelFamily,
        deps: tuple[str, ...],
        out_shape: tuple[int, ...],
        out_dt: DTypeCode = dt,
        *,
        hc_role: str = "",
        hc_mult: int = 0,
        hidden_size: int = 0,
        matrix_shape: tuple[int, ...] = (),
        input_bindings: tuple[PortBindingRecord, ...] = (),
        subgraphs: tuple[op_domain_contracts.StructureMembership, ...] = (),
        logical_outputs: tuple[TensorSpec, ...] | None = None,
    ) -> LogicalOpNode:
        outs = logical_outputs or (_spec("output", out_shape, out_dt),)
        return LogicalOpNode(
            op_id=op_id,
            semantic_kind=kind,
            layer_idx=0,
            role="target",
            logical_inputs=(),
            logical_outputs=outs,
            data_deps=deps,
            control_deps=(),
            quant_role="none",
            ports=OpPortContract(
                input_bindings=Slot.of(input_bindings) if input_bindings else EMPTY_SLOT,
            ),
            execution=OpExecutionContract(
                matrix=(
                    Slot.of(MatrixExecutionDeclaration(matrix_shape=Slot.of(matrix_shape)))
                    if matrix_shape
                    else EMPTY_SLOT
                ),
                pointwise=OpPointwiseContract(
                    hc_role=Slot.of(hc_role) if hc_role else EMPTY_SLOT,
                    hc_mult=Slot.of(hc_mult) if hc_mult else EMPTY_SLOT,
                    hidden_size=Slot.of(hidden_size) if hidden_size else EMPTY_SLOT,
                ),
                lowering=OpLoweringContract(structure_subgraphs=subgraphs),
            ),
        )

    members = (
        NodeId("l0_hc_val"),
        NodeId("l0_hc_proj"),
        NodeId("l0_hc_inv"),
        NodeId("l0_hc_aff"),
        NodeId("l0_hc_sink"),
        NodeId("l0_hc_mix"),
    )
    decl = op_domain_contracts.StructureMembership(
        key="sg_hc_pre_0",
        role=Slot.of("hc_pre"),
        member_ids=members,
    )
    producer = _node("l0_prod", "embedding", (), prod_shape, dt)
    val = _node(
        "l0_hc_val", "pointwise", ("l0_prod",), (rows_hint, expanded), dt,
        hc_role="values_fp32",
        input_bindings=(PortBindingRecord(NodeId("l0_prod"), PortName("output")),),
    )
    proj = _node(
        "l0_hc_proj", "gemm", ("l0_hc_val",), (rows_hint, mixed), DTypeCode.FP32,
        matrix_shape=(rows_hint, mixed, expanded),
    )
    inv = _node("l0_hc_inv", "norm", ("l0_hc_val",), (rows_hint, 1), DTypeCode.FP32, hc_role="inverse_rms")
    aff = _node(
        "l0_hc_aff", "pointwise", ("l0_hc_proj", "l0_hc_inv"), (rows_hint, mixed), DTypeCode.FP32,
        hc_role="affine",
    )
    sink = _node(
        "l0_hc_sink", "pointwise", ("l0_hc_aff",), (rows_hint, branches), DTypeCode.FP32,
        hc_role="sinkhorn",
        logical_outputs=(
            _spec("pre", (rows_hint, branches), DTypeCode.FP32),
            _spec("post", (rows_hint, branches), DTypeCode.FP32),
            _spec("comb", (rows_hint, branches, branches), DTypeCode.FP32),
        ),
    )
    mix = _node(
        "l0_hc_mix", "pointwise", ("l0_prod", "l0_hc_sink"), (rows_hint, hidden), dt,
        hc_role="pre_mix",
        subgraphs=(decl,),
    )
    post = _node(
        "l0_hc_post", "pointwise", ("l0_hc_mix", "l0_prod", "l0_hc_sink"), (rows_hint, expanded), dt,
        hc_role="post_mix",
        hc_mult=branches,
        hidden_size=hidden,
        input_bindings=(
            PortBindingRecord(NodeId("l0_hc_mix"), PortName("output")),
            PortBindingRecord(NodeId("l0_prod"), PortName("output")),
            PortBindingRecord(NodeId("l0_hc_sink"), PortName("post")),
            PortBindingRecord(NodeId("l0_hc_sink"), PortName("comb")),
        ),
    )
    return (producer, val, proj, inv, aff, sink, mix, post)


def test_tgr_preserves_bs_ch_input_and_bs_h_output_with_d_dim_work() -> None:
    hw = resolve_hardware_env(_A5)
    batch, seq_len, channels, hidden, rank = 2, 3, 4, 2048, 256
    d_dim = channels * hidden
    tokens = batch * seq_len
    spec = HyperConnKernelSpec(
        variant="text_gated_residual",
        tokens=tokens,
        hidden_size=hidden,
        dtype=DTypeCode.BF16,
        text_gated=Slot.of(
            TextGatedResidualParams(hc_mult=channels, d_dim=d_dim, rank=rank, has_gate=True, has_gamma=True),
        ),
    )
    op = _op(
        symbols.TextGatedResidual,
        spec,
        inputs=(
            _port("x", (batch, seq_len, d_dim), DTypeCode.BF16),
            _port("w_down", (rank, d_dim), DTypeCode.BF16),
            _port("w_up", (d_dim, rank), DTypeCode.BF16),
            _port("w_gate", (channels, d_dim), DTypeCode.BF16),
            _port("gamma", (d_dim,), DTypeCode.FP32),
        ),
        outputs=(
            _port("mixed", (batch, seq_len, hidden), DTypeCode.BF16),
            _port("inject", (batch, seq_len, channels), DTypeCode.BF16),
        ),
    )
    program = HyperConnectionsLeaf().build_program(op, hw)
    _assert_acyclic(program)
    assert op.input_ports[0].logical_shape == (batch, seq_len, channels * hidden)
    assert op.output_ports[0].logical_shape == (batch, seq_len, hidden)
    total_flops = sum(val for stage in program.stages for _, val in stage.work.aic_flops)
    assert total_flops == 2 * tokens * d_dim * (rank + channels + rank)


@pytest.mark.parametrize(
    ("prod_shape", "rows_hint", "branches", "hidden", "expected_m"),
    (
        ((4, 5120), 4, 4, 5120, 4),
        ((4, 4, 5120), 4, 4, 5120, 4),
        ((4, 4 * 5120), 4, 4, 5120, 4),
        ((2, 3, 2, 1024), 6, 2, 1024, 6),
    ),
)
def test_fuse_native_hc_pre_emits_explicit_m_c_h_from_producer_edge(
    prod_shape: tuple[int, ...], rows_hint: int, branches: int, hidden: int, expected_m: int,
) -> None:
    nodes = _make_hc_pre_subgraph(prod_shape, rows_hint, branches, hidden)
    rewritten = fuse_native_hyper_connections_logical(nodes, {0: 20})
    by_id = {n.op_id: n for n in rewritten}
    assert "l0_hc_mix" in by_id
    fused = by_id["l0_hc_mix"]
    assert fused.logical_inputs[0].shape == (expected_m, branches, hidden)
    assert fused.ports.tensor_inputs == (
        op_domain_contracts.TensorGeometry(
            PortName("x"), Slot.of(DTypeCode.BF16), Slot.of((expected_m, branches, hidden)),
        ),
    )
    assert fused.logical_outputs[0].shape == (expected_m, hidden)
    assert fused.logical_outputs[1].shape == (expected_m, branches)
    assert fused.logical_outputs[2].shape == (expected_m, branches, branches)
    kernel = fused.execution.kernels.value.hyper_connection.value
    assert kernel.tokens == expected_m
    assert kernel.hidden_size == hidden
    assert kernel.mhc.value.hc_mult == branches


def test_invocation_floor_ms_explicit_lookup() -> None:
    arch = resolve_hardware_env(_A5).microarch.value
    mix_entry = next(e for e in arch.invocation_floor_entries if e.invocation_class.value == "mix")
    cube_entry = next(e for e in arch.invocation_floor_entries if e.invocation_class.value == "cube")
    vec_entry = next(e for e in arch.invocation_floor_entries if e.invocation_class.value == "vector")
    mix_arch = replace(
        arch,
        invocation_floor_entries=(
            replace(mix_entry, floor_ms=0.012),
            replace(cube_entry, floor_ms=0.008),
            replace(vec_entry, floor_ms=0.005),
        ),
    )
    cube_only = replace(arch, invocation_floor_entries=(replace(cube_entry, floor_ms=0.009),))
    empty = replace(arch, invocation_floor_entries=())

    assert _invocation_floor_ms(mix_arch, has_matrix=True) == pytest.approx(0.012)
    assert _invocation_floor_ms(mix_arch, has_matrix=False) == pytest.approx(0.005)
    assert _invocation_floor_ms(cube_only, has_matrix=True) == pytest.approx(0.009)
    assert _invocation_floor_ms(cube_only, has_matrix=False) == 0.0
    assert _invocation_floor_ms(empty, has_matrix=True) == 0.0
    assert _invocation_floor_ms(empty, has_matrix=False) == 0.0
