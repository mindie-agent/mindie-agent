# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 2F white-box physics tests for A5 MXFP4/NVFP4/FP8 matrix and FIA MXFP8/FP8 KV."""

from __future__ import annotations

from dataclasses import replace
from math import ceil

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.roofline import dram_service, kernel_roofline
from mindie_agent.sim.ir import DTypeCode, ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_linkage import (
    ScalePlane,
    ScalePlaneKind,
    StorageFormat,
    TensorPortContract,
)
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, LeafStageSpec
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    MatrixKernelSpec,
    MxQuantEpilogueParams,
    PagedAttentionParams,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalTensorLayout
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.attention.leaf import (
    ATTENTION_LEAF_DESCRIPTOR,
    FIA_ABI,
)
from mindie_agent.sim.prediction.operators.mx_quant_matrix import MX_QUANT_MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program

pytestmark = pytest.mark.tier0

_A5 = "Ascend950DT_9582"


def _mx_op(impl: str, symbol: str, spec: MatrixKernelSpec) -> PhysicalKernelOp:
    abi = ResolvedAbiCapability(impl, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, "mx_gemm"), ("mx_gemm",), "mx_quant_matrix", abi,
        (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
    )


def _run_mx(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> tuple[LeafExecutionProgram, float]:
    leaf = MX_QUANT_MATRIX_DESCRIPTOR.kernel.build_program(op, hw)
    engine = _typed_engine(hw, (op,))
    done = lower_leaf_program(leaf, hw).start(engine, "mx_gemm", engine.submit("ready"))
    engine.advance()
    assert done.time is not None and done.time > 0
    dur_us = done.time * 1000.0
    assert 0.0 < leaf.lineage.theoretical_bound.l_star_us <= dur_us + 1e-6
    return leaf, dur_us


def _stage_map(leaf: LeafExecutionProgram) -> dict[str, LeafStageSpec]:
    return {stage.stage_id: stage for stage, _ in leaf.stage_runs()}


def _port(
    name: str,
    shape: tuple[int, ...],
    dtype: DTypeCode,
    layout: StorageFormat = "ND",
    *,
    scale_plane: ScalePlaneKind = "none",
    scale_group: int = 0,
) -> TensorPortContract:
    elem = 4 if dtype in {DTypeCode.FP32, DTypeCode.INT32} else 1 if dtype in {
        DTypeCode.INT8, DTypeCode.FP8_E4M3, DTypeCode.FP8_E8M0, DTypeCode.MXFP8,
    } else 2
    size = elem
    for dim in shape:
        size *= dim
    if scale_plane == "none":
        return TensorPortContract(name, layout, dtype, shape, shape, size, size)
    scales = ScalePlane(scale_plane, dtype, "", shape, size, scale_group)
    return TensorPortContract(name, layout, dtype, shape, shape, size, size, scales=scales)


def _layout(port: TensorPortContract) -> PhysicalTensorLayout:
    return PhysicalTensorLayout(
        port.port_name, port.logical_shape, port.physical_shape,
        port.storage_format, port.dtype, port.payload_bytes, port.physical_bytes,
    )


def _fia_op(
    *,
    batch: int,
    kv_len: int,
    num_q_heads: int = 32,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    page_size: int = 128,
    kv_layout: StorageFormat = "PA_BSND",
    kv_dtype: DTypeCode = DTypeCode.MXFP8,
    with_e8m0_ports: bool = False,
) -> PhysicalKernelOp:
    blocks = max(1, batch * ceil(kv_len / page_size))
    spec = AttentionKernelSpec(
        variant="gqa_decode",
        phase="decode",
        batch_size=batch,
        query_tokens=batch,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        v_head_dim=head_dim,
        sequences=((1, kv_len),) * batch,
        causal=True,
        kv_layout=kv_layout,
        kv_dtype=kv_dtype,
        query_dtype=DTypeCode.BF16,
        output_dtype=DTypeCode.BF16,
        paged=Slot.of(PagedAttentionParams(page_size=page_size)),
    )
    abi = ResolvedAbiCapability(
        "fused_infer_attention_score", FIA_ABI, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT, abi_id=FIA_ABI,
    )
    inputs: list[TensorPortContract] = [
        _port("query", (batch, num_q_heads, head_dim), DTypeCode.BF16, "TND"),
        _port("key_cache", (blocks, page_size, num_kv_heads, head_dim), kv_dtype, kv_layout),
        _port("value_cache", (blocks, page_size, num_kv_heads, head_dim), kv_dtype, kv_layout),
        _port("block_table", (batch, max(1, ceil(kv_len / page_size))), DTypeCode.INT32),
    ]
    if with_e8m0_ports or kv_dtype == DTypeCode.MXFP8:
        scale_shape = (blocks, page_size, num_kv_heads, head_dim // 32)
        inputs.extend((
            _port("key_antiquant_scale", scale_shape, DTypeCode.FP8_E8M0, kv_layout,
                  scale_plane="e8m0_block1x32", scale_group=32),
            _port("value_antiquant_scale", scale_shape, DTypeCode.FP8_E8M0, kv_layout,
                  scale_plane="e8m0_block1x32", scale_group=32),
        ))
    outputs = (_port("output", (batch, num_q_heads, head_dim), DTypeCode.BF16, "TND"),)
    input_tuple = tuple(inputs)
    return PhysicalKernelOp(
        (0, 0, 0, "fia"), ("fia",), "attention", abi,
        tuple(_layout(p) for p in input_tuple), tuple(_layout(p) for p in outputs),
        spec, 0, EMPTY_SLOT, 0, "eager", (), (),
        input_ports=input_tuple, output_ports=outputs,
    )


def _run_fia(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> tuple[LeafExecutionProgram, float, float]:
    program = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(op, hw)
    engine = _typed_engine(hw, (op,))
    done = lower_leaf_program(program, hw).start(engine, "fia", engine.submit("ready"))
    engine.advance()
    assert done.time is not None and done.time > 0
    row, _ = kernel_roofline(op, hw, 0.0, done.time * 1000.0, Slot.of(program))
    assert 0.0 < row.l_star_us <= row.duration_us + 1e-6
    service = dram_service(program)
    assert service.read_bytes == program.memory_delta.hbm_read_bytes
    assert service.write_bytes == program.memory_delta.hbm_write_bytes
    assert service.l2_hit_bytes == program.memory_delta.l2_hit_bytes == program.total_work.l2_bytes
    return program, row.duration_us, row.l_star_us


def _aic_owners(program: LeafExecutionProgram) -> int:
    return max(len(pl.units) for st, _ in program.stage_runs() for pl in st.placement if pl.pipe == "aic")


def test_a5_mxfp4_mte1_kouter_128b_and_padded_e8m0_scale() -> None:
    hw = resolve_hardware_env(_A5)
    arch = hw.microarch.value
    base_spec = MatrixKernelSpec(
        m=1, n=4096, k=4096,
        dtype_a=DTypeCode.FP4_E2M1, dtype_b=DTypeCode.FP4_E2M1, compute_dtype=DTypeCode.MXFP4,
        activation_scale_format=DTypeCode.FP8_E8M0, weight_scale_format=DTypeCode.FP8_E8M0,
        transpose_a=False, transpose_b=True, tile_m=16, tile_n=128, tile_k=512,
    )
    k_inner, _ = _run_mx(_mx_op("mxfp4_gemm", symbols.QuantMatmulV5, base_spec), hw)
    k_outer_b, _ = _run_mx(
        _mx_op("mxfp4_gemm", symbols.QuantMatmulV5, replace(base_spec, transpose_b=False)), hw,
    )
    k_outer_a, _ = _run_mx(
        _mx_op("mxfp4_gemm", symbols.QuantMatmulV5, replace(base_spec, transpose_a=True)), hw,
    )
    inner_cap = next(c for c in _stage_map(k_inner)["load_operands"].caps if c.pipe == "mte1")
    outer_b_cap = next(c for c in _stage_map(k_outer_b)["load_operands"].caps if c.pipe == "mte1")
    outer_a_cap = next(c for c in _stage_map(k_outer_a)["load_operands"].caps if c.pipe == "mte1")
    assert outer_b_cap.max_rate < inner_cap.max_rate * 0.85
    assert outer_a_cap.max_rate < inner_cap.max_rate * 0.95
    # When A dominates MTE1 (tile_m > tile_n => l0a = 4*l0b), K-outer A approaches the 128B/cyc half-rate ceiling.
    tall_spec = replace(base_spec, m=4096, n=128, tile_m=256, tile_n=64)
    tall_inner, _ = _run_mx(_mx_op("mxfp4_gemm", symbols.QuantMatmulV5, tall_spec), hw)
    tall_outer_a, _ = _run_mx(
        _mx_op("mxfp4_gemm", symbols.QuantMatmulV5, replace(tall_spec, transpose_a=True)), hw,
    )
    tall_inner_cap = next(c for c in _stage_map(tall_inner)["load_operands"].caps if c.pipe == "mte1")
    tall_outer_a_cap = next(c for c in _stage_map(tall_outer_a)["load_operands"].caps if c.pipe == "mte1")
    assert tall_outer_a_cap.max_rate < tall_inner_cap.max_rate * 0.65

    # Exact padded M=16 E8M0 scale MTE1 (64B/cyc serial) + 128B/cyc K-outer B verification.
    m_issued, n_issued, k_issued, n_tiles = 16, 4096, 4096, 32
    l0a = m_issued * n_tiles * k_issued // 2
    l0b = n_issued * 1 * k_issued // 2
    padded_scales = (m_issued * n_tiles + n_issued) * (k_issued // 32)
    modes = dict(arch.service_mode_rates_per_s)
    modes.update(hw.rate_overlay.value.rates)
    a_rate = modes["mte1_l0a"]
    b_kouter_rate = min(modes["mte1_l0b"], arch.aic_count * arch.clock_hz * 128)
    scale_rate = arch.aic_count * arch.clock_hz * 64
    # LoadData2DMx moves data and scales. Check their bytes and the original
    # physical service time independently of the cap's byte normalization.
    expected_ms = (l0a / a_rate + l0b / b_kouter_rate + padded_scales / scale_rate) * 1000.0
    assert k_outer_b.total_work.mte1_bytes == l0a + l0b + padded_scales
    assert k_outer_b.total_work.mte1_bytes / outer_b_cap.max_rate == pytest.approx(expected_ms, rel=1e-4)

    # Activation E8M0 scale HBM read respects L2 sector and DRAM burst alignment.
    scale_accesses = [
        (access, count)
        for stage, count in k_inner.stage_runs()
        for access in stage.hbm_accesses
        if access.operand_port.present and access.operand_port.value.value == "scale_a"
    ]
    assert scale_accesses
    assert sum(a.miss_bytes * c for a, c in scale_accesses) % arch.l2_sector_bytes == 0
    assert sum(a.dram_service_bytes * c for a, c in scale_accesses) % arch.hbm_burst_granule_bytes == 0


def test_a5_mxfp4_rejects_illegal_tn16_and_penalizes_forced_unaligned_fixpipe() -> None:
    hw = resolve_hardware_env(_A5)
    w4a8_narrow = MatrixKernelSpec(
        m=1, n=576, k=7168,
        dtype_a=DTypeCode.FP8_E4M3, dtype_b=DTypeCode.FP4_E2M1, compute_dtype=DTypeCode.FP8_E4M3,
        activation_scale_format=DTypeCode.FP8_E8M0, weight_scale_format=DTypeCode.FP8_E8M0,
        transpose_b=True,
    )
    leaf_w4a8, _ = _run_mx(_mx_op(symbols.QuantBatchMatmulV3, symbols.QuantBatchMatmulV3, w4a8_narrow), hw)
    assert leaf_w4a8.shipping_tiling.value.tile_n >= 32
    assert leaf_w4a8.shipping_tiling.value.tile_n % 32 == 0

    mxfp4_kouter = MatrixKernelSpec(
        m=1, n=576, k=7168,
        dtype_a=DTypeCode.FP4_E2M1, dtype_b=DTypeCode.FP4_E2M1, compute_dtype=DTypeCode.MXFP4,
        activation_scale_format=DTypeCode.FP8_E8M0, weight_scale_format=DTypeCode.FP8_E8M0,
        transpose_b=False,
    )
    leaf_kouter, _ = _run_mx(_mx_op("mxfp4_gemm", symbols.QuantMatmulV5, mxfp4_kouter), hw)
    assert leaf_kouter.shipping_tiling.value.tile_n >= 64
    assert leaf_kouter.shipping_tiling.value.tile_n % 64 == 0

    # Forced tn=16 on N=576 (N % 32 == 0, but tn % 32 != 0) must trigger Fixpipe unaligned penalty.
    aligned_base = MatrixKernelSpec(
        m=16, n=576, k=1024,
        dtype_a=DTypeCode.FP4_E2M1, dtype_b=DTypeCode.FP4_E2M1, compute_dtype=DTypeCode.MXFP4,
        activation_scale_format=DTypeCode.FP8_E8M0, weight_scale_format=DTypeCode.FP8_E8M0,
        transpose_b=True, tile_m=16, tile_n=32,
    )
    leaf_tn32, _ = _run_mx(_mx_op("mxfp4_gemm", symbols.QuantMatmulV5, aligned_base), hw)
    leaf_tn16, _ = _run_mx(_mx_op("mxfp4_gemm", symbols.QuantMatmulV5, replace(aligned_base, tile_n=16)), hw)
    cap32 = next(c for c in _stage_map(leaf_tn32)["fixpipe"].caps if c.pipe == "fixpipe")
    cap16 = next(c for c in _stage_map(leaf_tn16)["fixpipe"].caps if c.pipe == "fixpipe")
    # The 36 narrow tiles need two waves on 32 AICs. Remove their idle slots
    # before comparing per-owner Fixpipe rates against the 18-tile single wave.
    per_aic_32 = cap32.max_rate / leaf_tn32.shipping_tiling.value.active_cores
    per_aic_16 = cap16.max_rate / leaf_tn16.shipping_tiling.value.active_cores
    assert leaf_tn16.double_buffer.value.tile_waves == 2
    assert per_aic_16 / per_aic_32 == pytest.approx((36 / (2 * 32)) * (0.25 / 0.80), rel=1e-4)


def test_a5_mx_first_miss_rtt_ub_peak_and_pertensor_fp8_nvfp4_pipelining() -> None:
    hw = resolve_hardware_env(_A5)
    arch = hw.microarch.value

    mx4_m1 = MatrixKernelSpec(
        m=1, n=7168, k=7168,
        dtype_a=DTypeCode.FP4_E2M1, dtype_b=DTypeCode.FP4_E2M1, compute_dtype=DTypeCode.MXFP4,
        activation_scale_format=DTypeCode.FP8_E8M0, weight_scale_format=DTypeCode.FP8_E8M0,
        transpose_b=True,
    )
    leaf_mx4, dur_mx4 = _run_mx(_mx_op("mxfp4_gemm", symbols.QuantMatmulV5, mx4_m1), hw)
    assert leaf_mx4.double_buffer.present
    rtt_ns = leaf_mx4.double_buffer.value.first_miss_rtt_ns
    assert rtt_ns > 1000.0
    assert leaf_mx4.floor.setup_ms * 1e6 == pytest.approx(rtt_ns)
    assert leaf_mx4.memory_delta.ub_peak_bytes == 0
    assert dur_mx4 > leaf_mx4.memory_delta.hbm_read_bytes * 1e6 / hw.cold_aic_hbm_bw(32).value + 1.0

    # W4A8_MXFP4 SWAT and FP8 128x128 report positive UB peak and keep folded stage_runs <= 24.
    w4a8_spec = replace(mx4_m1, dtype_a=DTypeCode.FP8_E4M3, compute_dtype=DTypeCode.FP8_E4M3)
    leaf_w4a8, _ = _run_mx(_mx_op(symbols.QuantBatchMatmulV3, symbols.QuantBatchMatmulV3, w4a8_spec), hw)
    assert 0 < leaf_w4a8.memory_delta.ub_peak_bytes <= arch.ub_bytes

    fp8_128 = MatrixKernelSpec(
        m=4096, n=7168, k=7168,
        dtype_a=DTypeCode.FP8_E4M3, dtype_b=DTypeCode.FP8_E4M3, compute_dtype=DTypeCode.FP8_E4M3,
        activation_scale_format=DTypeCode.FP32, weight_scale_format=DTypeCode.FP32,
        transpose_b=True,
        mx_quant=Slot.of(MxQuantEpilogueParams(weight_scale_group_size=128, activation_scale_group_size=128)),
    )
    leaf_fp8_128, _ = _run_mx(_mx_op(symbols.QuantBatchMatmulV3, symbols.QuantBatchMatmulV3, fp8_128), hw)
    assert 0 < leaf_fp8_128.memory_delta.ub_peak_bytes <= arch.ub_bytes
    assert len(list(leaf_fp8_128.stage_runs())) <= 24

    # Per-Tensor FP8 and NVFP4 must use K-panel pipelining, tile search, and cube_caps on A5.
    pertensor_fp8 = MatrixKernelSpec(
        m=4096, n=4096, k=4096,
        dtype_a=DTypeCode.FP8_E4M3, dtype_b=DTypeCode.FP8_E4M3, compute_dtype=DTypeCode.FP8_E4M3,
        activation_scale_format=DTypeCode.FP32, weight_scale_format=DTypeCode.FP32,
        transpose_b=True,
    )
    leaf_pt, dur_pt = _run_mx(_mx_op(symbols.QuantBatchMatmulV3, symbols.QuantBatchMatmulV3, pertensor_fp8), hw)
    assert leaf_pt.tile_waves
    assert leaf_pt.shipping_tiling.value.tile_n == 256
    assert any(c.pipe == "aic" for c in _stage_map(leaf_pt)["mmad"].caps)
    assert dur_pt < 1.40 * leaf_pt.lineage.theoretical_bound.l_star_us

    nvfp4_spec = MatrixKernelSpec(
        m=4096, n=4096, k=4096,
        dtype_a=DTypeCode.FP4_E2M1, dtype_b=DTypeCode.FP4_E2M1, compute_dtype=DTypeCode.FP4_E2M1,
        activation_scale_pack="nvfp4", weight_scale_pack="nvfp4",
        transpose_b=True,
    )
    leaf_nv, dur_nv = _run_mx(_mx_op(symbols.QuantBatchMatmulV3, symbols.QuantBatchMatmulV3, nvfp4_spec), hw)
    assert leaf_nv.tile_waves
    assert leaf_nv.shipping_tiling.value.tile_n == 256
    assert any(c.pipe == "aic" for c in _stage_map(leaf_nv)["mmad"].caps)
    assert dur_nv < 1.70 * leaf_nv.lineage.theoretical_bound.l_star_us


def test_a5_fia_decode_mxfp8_kv_e8m0_scale_burst_antiquant_ub_and_pipe_barrier() -> None:
    hw = resolve_hardware_env(_A5)
    arch = hw.microarch.value

    # page_size=64 with D=128 gives 64 * 4 = 256B E8M0 scale per page -> 2x amplified to 512B cacheline burst.
    prog_mx, dur_mx, _ = _run_fia(
        _fia_op(batch=1, kv_len=4096, num_q_heads=32, num_kv_heads=4, head_dim=128, page_size=64,
                kv_dtype=DTypeCode.MXFP8),
        hw,
    )
    prog_fp8, dur_fp8, _ = _run_fia(
        _fia_op(batch=1, kv_len=4096, num_q_heads=32, num_kv_heads=4, head_dim=128, page_size=64,
                kv_dtype=DTypeCode.FP8_E4M3),
        hw,
    )
    stages_mx = {s.stage_id: s for s in prog_mx.stages}
    assert "key_scale_load" in stages_mx and "value_scale_load" in stages_mx
    k_scale_access = stages_mx["key_scale_load"].hbm_accesses[0]
    logical_k_scales = 4096 * 4 * (128 // 32)
    assert k_scale_access.logical_bytes == logical_k_scales
    assert k_scale_access.sector_bytes == 512
    assert k_scale_access.aligned_bytes == 2 * logical_k_scales
    assert k_scale_access.dram_service_bytes == 2 * logical_k_scales
    k_scale_cap = next(c for c in stages_mx["key_scale_load"].caps if c.pipe == "hbm_r")
    assert k_scale_cap.max_rate * 1000.0 <= hw.gather_cold_bw(256).value + 1.0

    # MXFP8 AIV antiquant charges FP8->FP32->BF16 (3 ops/elem) + E8M0 expand (3 ops/32 elems) + P12 PipeBarrier.
    k_elems = 4096 * 4 * 128
    expected_k_ops = 3 * k_elems + 3 * (k_elems // 32)
    assert stages_mx["key_antiquant"].work.total_aiv_ops == expected_k_ops
    assert stages_mx["value_antiquant"].work.total_aiv_ops == expected_k_ops
    assert stages_mx["key_antiquant"].latency_ms > 0.0
    assert stages_mx["value_antiquant"].latency_ms > 0.0
    assert stages_mx["key_antiquant"].work.mte3_bytes == 2 * k_elems
    assert 0 < prog_mx.memory_delta.ub_peak_bytes <= arch.ub_bytes
    assert prog_mx.total_work.hbm_read_bytes > prog_fp8.total_work.hbm_read_bytes
    assert prog_mx.total_work.total_aiv_ops > prog_fp8.total_work.total_aiv_ops
    assert dur_mx > dur_fp8

    # FP8 KV with explicit E8M0 scale ports also activates MXFP8 KV physics.
    prog_fp8_e8m0, _, _ = _run_fia(
        _fia_op(batch=1, kv_len=4096, num_q_heads=32, num_kv_heads=4, head_dim=128, page_size=64,
                kv_dtype=DTypeCode.FP8_E4M3, with_e8m0_ports=True),
        hw,
    )
    assert prog_fp8_e8m0.total_work.hbm_read_bytes == prog_mx.total_work.hbm_read_bytes
    assert prog_fp8_e8m0.total_work.total_aiv_ops == prog_mx.total_work.total_aiv_ops


@pytest.mark.parametrize("kv_dtype", (DTypeCode.MXFP8, DTypeCode.FP8_E4M3))
def test_a5_fia_decode_small_batch_active_cores_and_flashdecode_stage2_sync(kv_dtype: DTypeCode) -> None:
    hw = resolve_hardware_env(_A5)
    barrier_ns = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value

    # B=1,2 with H=32/4, kv=4096 trigger CANN SplitDequant FlashDecode (32 AICs + Stage-2 SyncAll).
    for batch in (1, 2):
        prog, _, _ = _run_fia(_fia_op(batch=batch, kv_len=4096, kv_dtype=kv_dtype), hw)
        stages = {s.stage_id: s for s in prog.stages}
        assert _aic_owners(prog) == 32
        assert "flashdecode_partials_write" in stages
        assert "flashdecode_sync" in stages
        assert "flashdecode_partials_read" in stages
        assert "flashdecode_merge" in stages
        assert stages["flashdecode_sync"].latency_ms * 1e6 == pytest.approx(barrier_ns)

    # B=4 -> loop_count=16 >= 0.4*32 -> 16 active AICs without FlashDecode; B=8,16 -> 32 AICs without FD.
    prog_b4, _, _ = _run_fia(_fia_op(batch=4, kv_len=4096, kv_dtype=kv_dtype), hw)
    assert _aic_owners(prog_b4) == 16
    assert all(s.stage_id != "flashdecode_sync" for s in prog_b4.stages)

    for batch in (8, 16):
        prog_bn, _, _ = _run_fia(_fia_op(batch=batch, kv_len=4096, kv_dtype=kv_dtype), hw)
        assert _aic_owners(prog_bn) == 32
        assert all(s.stage_id != "flashdecode_sync" for s in prog_bn.stages)
