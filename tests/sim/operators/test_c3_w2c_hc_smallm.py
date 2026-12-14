# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""White-box split-K physics for TextGatedResidual and invocation floors for Hyper-Connections."""

from __future__ import annotations

from math import prod
from typing import Literal

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    PortName,
    ResolvedAbiCapability,
    parse_dtype_code,
)
from mindie_agent.sim.ir.leaf_linkage import StreamOverlapContract, TensorPortContract
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, LeafStageSpec
from mindie_agent.sim.ir.leaf_specs import (
    AttnResParams,
    EngramGateParams,
    HyperConnKernelSpec,
    LeafKernelSpec,
    MhcParams,
    TextGatedResidualParams,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.hyper_connections.leaf import (
    FP32_BYTES,
    HyperConnectionsLeaf,
)
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.step import NS_PER_MS

pytestmark = pytest.mark.tier0

_A5 = "Ascend950DT_9582"
_A3_9362 = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"
_A2 = "Ascend910B2"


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
        (0, 0, 0, "w2c_hc"),
        ("w2c_hc",),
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
    d_dim: int = 10240,
    rank: int = 320,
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


def _eval_wall_ms(op: PhysicalKernelOp, program: LeafExecutionProgram, sku: str) -> float:
    hw = resolve_hardware_env(sku)
    engine = _typed_engine(hw, (op,))
    lowered = lower_leaf_program(program, hw)
    ready = engine.submit("ready")
    done = lowered.start(engine, "hc", ready)
    engine.advance()
    assert done.time is not None
    return float(done.time)


def _union_pipe_units(stages: dict[str, LeafStageSpec], prefix: str, suffix: str, pipe: str) -> tuple[int, ...]:
    units: set[int] = set()
    for stage_id, stage in stages.items():
        if stage_id.startswith(prefix) and stage_id.endswith(suffix):
            units.update(_placement_map(stage)[pipe])
    return tuple(sorted(units))


def _sum_aic_flops(stages: dict[str, LeafStageSpec], prefix: str, suffix: str) -> tuple[str, float]:
    matched = [
        stage.work.aic_flops[0]
        for stage_id, stage in stages.items()
        if stage_id.startswith(prefix) and stage_id.endswith(suffix)
    ]
    assert matched
    dtypes = {dt for dt, _ in matched}
    assert len(dtypes) == 1
    return next(iter(dtypes)), float(sum(flops for _, flops in matched))


def _sum_hbm_logical_bytes(stages: dict[str, LeafStageSpec], prefix: str, suffix: str) -> int:
    matched = [
        stage for stage_id, stage in stages.items()
        if stage_id.startswith(prefix) and stage_id.endswith(suffix)
    ]
    assert matched
    return sum(access.logical_bytes for stage in matched for access in stage.hbm_accesses)


def test_text_gated_a5_small_m_splitk_five_stage_chain_and_placement() -> None:
    hw = resolve_hardware_env(_A5)
    op = _text_gated_op(1)
    program = HyperConnectionsLeaf().build_program(op, hw)
    stages = _stage_map(program)

    # Five physical stages present with exact PipePlacement and sealed P13 syncs.
    assert _placement_map(stages["text_input"]) == {"mte2_aiv": (0,)}
    assert _placement_map(stages["input_rms"]) == {"aiv": (0,)}
    assert _placement_map(stages["normalized_input_store"]) == {"mte3": (0,)}

    # A5 32-AIC tuned M=1 with gate reserves 8 AICs for gate -> split=6, 4*6=24 down AICs, 6 disjoint gate AICs.
    assert _union_pipe_units(stages, "down_c", "_matmul", "aic") == tuple(range(24))
    assert _union_pipe_units(stages, "down_c", "_matmul", "mte1") == tuple(range(24))
    assert _union_pipe_units(stages, "gate_c", "_matmul", "aic") == tuple(range(24, 30))
    assert _union_pipe_units(stages, "gate_c", "_matmul", "mte1") == tuple(range(24, 30))
    # Exact divmod(D//32, sk) split-K on D=10240, sk=6: divmod(320, 6) = (53, 2) -> 2*1728 + 4*1696 = 10240.
    assert stages["down_c0_matmul"].work.aic_flops == (("bf16", float(8 * 2 * 1 * 1728 * 80)),)
    assert stages["down_c1_matmul"].work.aic_flops == (("bf16", float(16 * 2 * 1 * 1696 * 80)),)
    assert _sum_aic_flops(stages, "down_c", "_matmul") == ("bf16", float(2 * 1 * 10240 * 320))
    assert _sum_aic_flops(stages, "gate_c", "_matmul") == ("bf16", float(2 * 1 * 10240 * 4))

    # Split-K FP32 partial publication to GM workspace (unbound ports).
    assert _union_pipe_units(stages, "down_c", "_store", "fixpipe") == tuple(range(24))
    assert _union_pipe_units(stages, "gate_c", "_store", "fixpipe") == tuple(range(24, 30))
    assert _sum_hbm_logical_bytes(stages, "down_c", "_store") == 6 * 1 * 320 * FP32_BYTES
    assert _sum_hbm_logical_bytes(stages, "gate_c", "_store") == 6 * 1 * 32 * FP32_BYTES
    assert all(
        access.operand_port == EMPTY_SLOT
        for sid, stage in stages.items()
        if sid.startswith(("down_c", "gate_c")) and sid.endswith("_store")
        for access in stage.hbm_accesses
    )

    # Dedicated gate cohorts run in parallel with down cohorts from v0_sync_all and join at splitk_c0_sync.
    edges_into_c0_sync = {edge.src_stage for edge in program.sync_edges if edge.dst_stage == "splitk_c0_sync"}
    assert edges_into_c0_sync == {"down_c0_store", "down_c1_store", "gate_c0_store", "gate_c1_store"}
    edges_from_v0 = {edge.dst_stage for edge in program.sync_edges if edge.src_stage == "v0_sync_all"}
    assert edges_from_v0 == {"down_c0_x_reload", "down_c1_x_reload", "gate_c0_x_reload", "gate_c1_x_reload"}

    # P13 SyncAll + mode2 paired CV sync (single-AIV MIX_1_1 because M=1 < 32).
    mode0_ms = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value / NS_PER_MS
    mode2_ms = hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns").value / NS_PER_MS
    flag_ms = hw.primitive_band("P12_intracore_flag", "flag_ns").value / NS_PER_MS
    assert stages["v0_sync_all"].latency_ms == pytest.approx(mode0_ms + mode2_ms)
    assert stages["splitk_c0_sync"].latency_ms == pytest.approx(mode0_ms + mode2_ms)
    assert stages["v1_sync_all"].latency_ms == pytest.approx(mode0_ms + mode2_ms)
    # C1 2-slot ping-pong (slot = c & 1) emits flags f5/f6 and releases f7/f8 with paired CV sync.
    for ch in range(4):
        slot = ch & 1
        assert stages[f"c1_s0_c{ch}_emit_f{5 + slot}"].latency_ms == pytest.approx(flag_ms + mode2_ms)
        assert stages[f"c1_s0_c{ch}_release_f{7 + slot}"].latency_ms == pytest.approx(flag_ms + mode2_ms)
    assert stages["epilogue_sync_all"].latency_ms == pytest.approx(mode0_ms)

    # Split-K cross-core reduction -> V1 activation -> inject output.
    assert stages["splitk_down_reduce"].work.total_aiv_ops == 6 * 1 * 320
    assert stages["splitk_gate_reduce"].work.total_aiv_ops == 6 * 1 * 4
    assert stages["inject_output"].hbm_accesses[0].operand_port == Slot.of(PortName("inject"))

    # C1 up-projection uses ceil(2560 / 96) = 27 AICs across 26 full + 1 tail stripe; V2 uses 27 AIVs.
    assert _union_pipe_units(stages, "c1_s", "_up_matmul", "aic") == tuple(range(27))
    assert _union_pipe_units(stages, "c1_s", "_up_matmul", "mte1") == tuple(range(27))
    assert _union_pipe_units(stages, "c1_s", "_v2_mix", "aiv") == tuple(range(27))
    assert _union_pipe_units(stages, "c1_s", "_text_output", "mte3") == tuple(range(27))
    assert all(
        stage.hbm_accesses[0].operand_port == Slot.of(PortName("mixed"))
        for sid, stage in stages.items()
        if sid.startswith("c1_s") and sid.endswith("_text_output")
    )

    # Workspace matches A5 fusedSmall layout (raw_cols = 320 + 32 = 352, splitk = 6).
    expected_ws = 1 * (10240 + 320) * 2 + 2 * 1 * 352 * 2 + 2 * 1 * 352 * FP32_BYTES * 6 + 1 * 10240 * 2
    assert program.memory_delta.workspace_peak_bytes == expected_ws
    assert program.memory_delta.ub_peak_bytes > 0
    assert program.floor.minimum_ms == pytest.approx(0.001237)
    assert program.floor.provenance == "hardware_invocation"

    wall_ms = _eval_wall_ms(op, program, _A5)
    assert wall_ms * 1000.0 > 7.0


def test_text_gated_a5_small_m_generic_padded_k_and_non_fused_reduce() -> None:
    hw = resolve_hardware_env(_A5)
    # Non-32-aligned D=100 splits into exact (32, 32, 32, 4) across 4 split-K shards (sum = 100, zero over-ceil).
    op = _text_gated_op(4, d_dim=100, rank=64, hc_mult=4, has_gate=True)
    program = HyperConnectionsLeaf().build_program(op, hw)
    stages = _stage_map(program)

    assert stages["down_c0_matmul"].work.aic_flops == (("bf16", float(3 * 2 * 4 * 32 * 64)),)
    assert stages["down_c1_matmul"].work.aic_flops == (("bf16", float(1 * 2 * 4 * 4 * 64)),)
    assert _sum_aic_flops(stages, "down_c", "_matmul") == ("bf16", float(2 * 4 * 100 * 64))
    assert _sum_aic_flops(stages, "gate_c", "_matmul") == ("bf16", float(2 * 4 * 100 * 4))
    assert _sum_hbm_logical_bytes(stages, "down_c", "_store") == 4 * 4 * 64 * FP32_BYTES
    assert _sum_hbm_logical_bytes(stages, "gate_c", "_store") == 4 * 4 * 32 * FP32_BYTES
    assert "splitk_down_reduced_store" in stages
    assert "splitk_gate_reduced_store" in stages
    assert "splitk_reduce_sync" in stages
    assert "down_output_reload" in stages

    mode0_ms = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value / NS_PER_MS
    mode4_ms = hw.primitive_band("P13_crosscore_sync", "mode4_intra_block_ns").value / NS_PER_MS
    flag_ms = hw.primitive_band("P12_intracore_flag", "flag_ns").value / NS_PER_MS
    assert stages["splitk_reduce_sync"].latency_ms == pytest.approx(mode0_ms)
    assert stages["c1_s0_c0_emit_f5"].latency_ms == pytest.approx(flag_ms + mode4_ms)
    assert stages["c1_s0_c1_emit_f6"].latency_ms == pytest.approx(flag_ms + mode4_ms)

    # Tuned M=128 uses general fusedSmall split-K=14 (exact divmod(320, 14): 12*736 + 2*704 = 10240)
    # with non-fused V1 and C1 2-slot mode4 CV sync.
    op_128 = _text_gated_op(128)
    prog_128 = HyperConnectionsLeaf().build_program(op_128, hw)
    stages_128 = _stage_map(prog_128)
    assert _sum_hbm_logical_bytes(stages_128, "down_c", "_store") == 14 * 128 * 320 * FP32_BYTES
    assert _sum_aic_flops(stages_128, "down_c", "_matmul") == ("bf16", float(2 * 128 * 10240 * 320))
    assert stages_128["c1_s0_c0_emit_f5"].latency_ms == pytest.approx(flag_ms + mode4_ms)
    assert "splitk_reduce_sync" in stages_128


def test_text_gated_a5_without_gate_and_large_m_ring_path() -> None:
    hw = resolve_hardware_env(_A5)
    # Without gate, A5 M=1 uses all 32 AICs (4 N-tiles * 8 K-splits), exact K=10240 (8*1280).
    op_no_gate = _text_gated_op(1, has_gate=False)
    prog_no_gate = HyperConnectionsLeaf().build_program(op_no_gate, hw)
    stages_no_gate = _stage_map(prog_no_gate)
    assert _placement_map(stages_no_gate["down_c0_matmul"]) == {
        "aic": tuple(range(32)),
        "mte1": tuple(range(32)),
    }
    ((down_dt, down_flops),) = stages_no_gate["down_c0_matmul"].work.aic_flops
    assert (down_dt, down_flops) == ("bf16", float(2 * 1 * 10240 * 320))
    assert stages_no_gate["down_c0_store"].hbm_accesses[0].logical_bytes == 8 * 1 * 320 * FP32_BYTES
    assert not any(sid.startswith("gate_") for sid in stages_no_gate)
    assert "inject_output" not in stages_no_gate

    # Large-M (M=2048 > 1216) uses per-core ring workspace and paired CV sync without global SyncAll or split-K.
    op_large = _text_gated_op(2048)
    prog_large = HyperConnectionsLeaf().build_program(op_large, hw)
    stages_large = _stage_map(prog_large)
    assert "splitk_down_partials_store" not in stages_large
    assert "epilogue_sync_all" not in stages_large
    assert "down_output_store" in stages_large
    mode4_ms = hw.primitive_band("P13_crosscore_sync", "mode4_intra_block_ns").value / NS_PER_MS
    assert stages_large["v0_sync"].latency_ms == pytest.approx(mode4_ms)
    assert stages_large["c0_sync"].latency_ms == pytest.approx(mode4_ms)
    assert _placement_map(stages_large["down_projection"]) == {
        "aic": tuple(range(32)),
        "mte1": tuple(range(32)),
    }


@pytest.mark.parametrize("sku", [_A3_9362, _A3_9382])
def test_text_gated_a3_fullb_splitk_10_and_generic_small_m(sku: str) -> None:
    hw = resolve_hardware_env(sku)
    op = _text_gated_op(4)
    program = HyperConnectionsLeaf().build_program(op, hw)
    stages = _stage_map(program)

    assert _placement_map(stages["down_projection"]) == {
        "aic": tuple(range(20)),
        "mte1": tuple(range(20)),
    }
    assert stages["splitk_down_partials_store"].hbm_accesses[0].logical_bytes == 10 * 4 * 320 * FP32_BYTES
    assert stages["splitk_gate_partials_store"].hbm_accesses[0].logical_bytes == 10 * 4 * 4 * FP32_BYTES
    mode0_ms = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value / NS_PER_MS
    mode2_ms = hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns").value / NS_PER_MS
    assert stages["splitk_c0_sync"].latency_ms == pytest.approx(mode0_ms + mode2_ms)
    assert program.floor.minimum_ms == pytest.approx(0.005)
    assert program.floor.provenance == "hardware_invocation"

    wall_ms = _eval_wall_ms(op, program, sku)
    assert wall_ms * 1000.0 > 18.0

    # Generic A3 small-M (non-fullB) uses wave-scheduled C0/C1 tiles with exact core placement and P13 barrier.
    generic = _text_gated_op(4, d_dim=2048, rank=128, hc_mult=4)
    generic_prog = HyperConnectionsLeaf().build_program(generic, hw)
    generic_stages = _stage_map(generic_prog)
    assert "splitk_down_partials_store" not in generic_stages
    assert "a2_c0_w0_down_0_store" in generic_stages
    assert _placement_map(generic_stages["a2_c0_w0_down_0_matmul"]) == {"aic": (0, 1), "mte1": (0, 1)}
    assert _placement_map(generic_stages["a2_c0_w0_gate_0_matmul"]) == {"aic": (2,), "mte1": (2,)}
    assert _placement_map(generic_stages["a2_c1_w0_g0_matmul"]) == {
        "aic": tuple(range(8)),
        "mte1": tuple(range(8)),
    }
    assert generic_stages["c0_sync"].latency_ms == pytest.approx(mode0_ms + mode2_ms)


def test_text_gated_respects_stream_overlap_core_partition() -> None:
    hw = resolve_hardware_env(_A5)
    aic_part = tuple(range(16, 32))
    aiv_part = tuple(range(32, 64))
    op = _text_gated_op(
        4,
        stream_overlap=Slot.of(
            StreamOverlapContract(1, "compute_shared_expert", aic_core_partition=aic_part, aiv_core_partition=aiv_part)
        ),
    )
    program = HyperConnectionsLeaf().build_program(op, hw)
    aic_set = set(aic_part)
    aiv_set = set(aiv_part)
    for stage in program.stages:
        for place in stage.placement:
            if place.pipe in {"aic", "mte1", "mte2_aic", "fixpipe"}:
                assert set(place.units) <= aic_set
            elif place.pipe in {"aiv", "mte2_aiv", "mte3"}:
                assert set(place.units) <= aiv_set


@pytest.mark.parametrize(
    ("sku", "expected_mix_ms", "expected_vec_ms"),
    [
        (_A5, 0.001237, 0.000877),
        (_A3_9362, 0.005, 0.0025),
        (_A3_9382, 0.005, 0.0025),
        (_A2, 0.005, 0.0025),
    ],
)
def test_non_hc_pre_variants_enforce_sealed_device_invocation_floors(
    sku: str, expected_mix_ms: float, expected_vec_ms: float,
) -> None:
    hw = resolve_hardware_env(sku)
    leaf = HyperConnectionsLeaf()

    # MIX kernels: TextGatedResidual and HcPre.
    tgr_prog = leaf.build_program(_text_gated_op(2), hw)
    assert tgr_prog.floor.minimum_ms == pytest.approx(expected_mix_ms)
    assert tgr_prog.floor.provenance == "hardware_invocation"

    hc_pre_op = _op(
        "HcPre",
        HyperConnKernelSpec(variant="mhc_fused_native", tokens=2, hidden_size=256, mhc=Slot.of(MhcParams(4))),
        inputs=(
            _port("x", (2, 4, 256)),
            _port("hc_fn", (24, 1024), DTypeCode.FP32),
            _port("hc_scale", (3,), DTypeCode.FP32),
            _port("hc_base", (24,), DTypeCode.FP32),
        ),
        outputs=(
            _port("y", (2, 256)),
            _port("post", (2, 4), DTypeCode.FP32),
            _port("comb", (2, 4, 4), DTypeCode.FP32),
        ),
    )
    pre_prog = leaf.build_program(hc_pre_op, hw)
    assert pre_prog.floor.minimum_ms == pytest.approx(expected_mix_ms)
    assert pre_prog.floor.provenance == "hardware_invocation"

    # AIV kernels: HcPost, AttnResFwd (unfused + fused_chain), hc_sinkhorn, Triton combine, aux vector HC, engram.
    vector_ops = (
        _op(
            "HcPost",
            HyperConnKernelSpec(variant="mhc_post_mix", tokens=2, hidden_size=64, mhc=Slot.of(MhcParams(4))),
            inputs=(
                _port("x", (2, 64)),
                _port("residual", (2, 4, 64)),
                _port("post", (2, 4), DTypeCode.FP32),
                _port("comb", (2, 4, 4), DTypeCode.FP32),
            ),
            outputs=(_port("y", (2, 4, 64)),),
        ),
        _op(
            "AttnResFwd",
            HyperConnKernelSpec(
                variant="attn_res_prefix", tokens=2, hidden_size=64, attn_res=Slot.of(AttnResParams(2, 2, 2))
            ),
            inputs=(
                _port("prefix_sum", (2, 64)),
                _port("block_residual", (2, 2, 64)),
                _port("proj_weight", (1, 64)),
                _port("norm_weight", (64,)),
            ),
            outputs=(_port("hidden_states", (2, 64)),),
        ),
        _op(
            "AttnResFwd",
            HyperConnKernelSpec(
                variant="attn_res_prefix",
                tokens=2,
                hidden_size=512,
                attn_res=Slot.of(AttnResParams(2, 1, 1024, fused_chain=True)),
            ),
            inputs=(
                _port("prefix_sum", (2, 512)),
                _port("block_residual", (2, 2, 512)),
                _port("proj_weight", (1, 512)),
                _port("norm_weight", (512,)),
            ),
            outputs=(
                _port("prefix_out", (2, 512)),
                _port("hidden_states", (2, 512)),
                _port("materialized", (2, 512)),
            ),
        ),
        _op(
            "hc_sinkhorn",
            HyperConnKernelSpec(
                variant="mhc_sinkhorn", tokens=2, hidden_size=64, mhc=Slot.of(MhcParams(4, 24, 4))
            ),
            inputs=(_port("mixes", (2, 24), DTypeCode.FP32),),
            outputs=(_port("out", (2, 24), DTypeCode.FP32),),
        ),
        _op(
            "_hc_combine_final_kernel",
            HyperConnKernelSpec(variant="mhc_post_mix", tokens=2, hidden_size=64, mhc=Slot.of(MhcParams(4))),
            inputs=(_port("residual", (2, 256)), _port("block", (2, 64)), _port("injection", (2, 4))),
            outputs=(_port("out", (2, 256)),),
        ),
        _op(
            "hc_inv_rms",
            VectorNormKernelSpec(rows=2, width=256, input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.FP32),
            inputs=(_port("x", (2, 256)),),
            outputs=(_port("inv_rms", (2,), DTypeCode.FP32),),
        ),
        _op(
            "engram_gate",
            HyperConnKernelSpec(
                variant="engram_gate", tokens=2, hidden_size=64, engram_gate=Slot.of(EngramGateParams(2, 64, 1))
            ),
            inputs=(
                _port("x", (2, 64)),
                _port("kv", (2, 64)),
                _port("query_weight", (1, 64)),
                _port("key_weight", (1, 64)),
                _port("token_mask", (2,), DTypeCode.INT8),
            ),
            outputs=(_port("y", (2, 64)),),
        ),
    )
    for op in vector_ops:
        prog = leaf.build_program(op, hw)
        assert prog.floor.minimum_ms == pytest.approx(expected_vec_ms)
        assert prog.floor.provenance == "hardware_invocation"

    # Empty-rank guard (tokens=0) still produces zero floor and provenance="none".
    empty_prog = leaf.build_program(_text_gated_op(0), hw)
    assert empty_prog.floor.minimum_ms == 0.0
    assert empty_prog.floor.provenance == "none"
