# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline zero-mock WB-04 whitebox physics tests for paged MLA, QSFA, MQSMLA, TQ4 and FlashMLA."""

from __future__ import annotations

from dataclasses import replace
from math import ceil

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_program import (
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
)
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MlaParams, PagedAttentionParams
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import PAGED_MLA_LEAF
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program

_A3_9362 = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"
_A5_9582 = "Ascend950DT_9582"


def _port(name: str, size: int = 256, dtype: DTypeCode = DTypeCode.BF16) -> TensorPortContract:
    return TensorPortContract(name, "ND", dtype, (max(1, size // 2),), (max(1, size // 2),), size, size)


def _op(
    implementation: str, symbol: str, spec: AttentionKernelSpec, *,
    inputs: tuple[TensorPortContract, ...],
) -> PhysicalKernelOp:
    binding = ResolvedAbiCapability(implementation, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    out = (_port("output", max(256, spec.query_tokens * spec.num_q_heads * 512 * 2)),)
    return PhysicalKernelOp(
        (0, 0, 0, "paged_mla"), ("paged_mla",), "paged_mla", binding, (), (), spec,
        0, EMPTY_SLOT, 0, "eager", (), (), input_ports=inputs, output_ports=out,
    )


def _stages(program: LeafExecutionProgram) -> dict[str, LeafStageSpec]:
    return {stage.stage_id: stage for stage, _ in program.stage_runs()}


def _port_accesses(program: LeafExecutionProgram, port_name: str) -> tuple[DirectionalHbmAccess, ...]:
    target = Slot.of(PortName(port_name))
    return tuple(a for st, _ in program.stage_runs() for a in st.hbm_accesses if a.operand_port == target)


def _active_aics(program: LeafExecutionProgram) -> int:
    qk = next(st for st, _ in program.stage_runs() if st.stage_id == "qk")
    return len(next(pl.units for pl in qk.placement if pl.pipe == "aic"))


def test_tq4_mode3_ori_1024_vs_cmp_258_burst_amp_and_err3_zero_inverse_rotation() -> None:
    """Mode 3 TQ4 uses ori_kv=1024 B/tok BF16, cmp_kv=258 B/tok, 512B burst amp, and LUT-only dequant."""
    hw = resolve_hardware_env(_A3_9362)
    spec = AttentionKernelSpec(
        variant="mqsmla_v41", query_tokens=1, num_q_heads=64, sequences=((1, 640),),
        kv_dtype=DTypeCode.INT4, query_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16,
        fa_quant_mode="turboquant_v4", kv_layout="TURBOQUANT_V4",
        mla=Slot.of(MlaParams(512, qk_rope_head_dim=64)),
        paged=Slot.of(PagedAttentionParams(page_size=128, ori_bank_tokens=128, cmp_bank_tokens=512, cmp_ratio=4)),
    )
    op = _op(
        "cann_mixed_quant_sparse_flash_mla", symbols.MixedQuantSparseFlashMla, spec,
        inputs=(_port("query"), _port("ori_kv"), _port("cmp_kv", dtype=DTypeCode.INT4), _port("cmp_sparse_indices")),
    )
    program = PAGED_MLA_LEAF.kernel.build_program(op, hw)
    lower_leaf_program(program, hw)

    (ori_access,) = _port_accesses(program, "ori_kv")
    (cmp_access,) = _port_accesses(program, "cmp_kv")
    assert ori_access.logical_bytes == 128 * 1024
    assert cmp_access.logical_bytes == 512 * 258
    assert cmp_access.dram_service_bytes == 512 * 512
    assert program.useful_flops.value == (("bf16", 2 * 64 * 640 * (512 + 512)),)

    fetch = _stages(program)["fetch"]
    assert fetch.work.total_aiv_ops == 512 * 512 * 5
    pipe_v_ns = hw.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns").value
    assert fetch.latency_ms == pytest.approx(ceil(ceil(512 / 16) / 2) * 9 * pipe_v_ns / 1_000_000.0)


@pytest.mark.parametrize("sku", (_A3_9382, _A5_9582))
@pytest.mark.parametrize(
    "symbol",
    (
        symbols.KvQuantSparseFlashAttention,
        symbols.KvQuantSparseFlashAttentionV2,
        symbols.KvQuantSparseFlashAttentionVllm,
    ),
)
def test_qsfa_cube_uses_query_dtype_and_err2_never_splits_s2(sku: str, symbol: str) -> None:
    """QSFA/V2/Vllm keeps Cube precision at query_dtype and never splits S2 even if kv_splits > 1."""
    hw = resolve_hardware_env(sku)
    spec = AttentionKernelSpec(
        variant="paged_mla", query_tokens=1, num_q_heads=64, sequences=((1, 4097),),
        kv_dtype=DTypeCode.INT8, query_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16,
        fa_quant_mode="int8_c8", mla=Slot.of(MlaParams(512, qk_rope_head_dim=64)),
        paged=Slot.of(PagedAttentionParams(selected_tokens=Slot.of(2048), kv_splits=8)),
    )
    op = _op(
        symbols.KvQuantSparseFlashAttention, symbol, spec,
        inputs=(_port("query"), _port("kv_cache", dtype=DTypeCode.INT8), _port("sparse_indices")),
    )
    program = PAGED_MLA_LEAF.kernel.build_program(op, hw)
    lower_leaf_program(program, hw)

    assert tuple(dt for dt, _ in program.total_work.aic_flops) == ("bf16",)
    stages = _stages(program)
    assert "split_store" not in stages and "split_merge" not in stages
    assert _active_aics(program) == 1
    (kv_access,) = _port_accesses(program, "kv_cache")
    assert kv_access.logical_bytes == 2048 * 656


def test_a3_qsfa_tq4_row_386_and_burst_amplification() -> None:
    """A3 TQ4 SFA uses 386 B/tok rows amplified to 512 B/tok HBM bursts (~1.33x) with bf16 Cube."""
    hw = resolve_hardware_env(_A3_9362)
    spec = AttentionKernelSpec(
        variant="paged_mla", query_tokens=1, num_q_heads=64, sequences=((1, 4097),),
        kv_dtype=DTypeCode.INT4, query_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16,
        fa_quant_mode="turboquant_sfa", kv_layout="TURBOQUANT_SFA",
        mla=Slot.of(MlaParams(512, qk_rope_head_dim=64)),
        paged=Slot.of(PagedAttentionParams(selected_tokens=Slot.of(2048), kv_splits=4)),
    )
    op = _op(
        symbols.KvQuantSparseFlashAttention, symbols.KvQuantSparseFlashAttention, spec,
        inputs=(_port("query"), _port("kv_cache", dtype=DTypeCode.INT4), _port("sparse_indices")),
    )
    program = PAGED_MLA_LEAF.kernel.build_program(op, hw)
    lower_leaf_program(program, hw)

    assert tuple(dt for dt, _ in program.total_work.aic_flops) == ("bf16",)
    (kv_access,) = _port_accesses(program, "kv_cache")
    assert kv_access.logical_bytes == 2048 * 386
    assert kv_access.dram_service_bytes == 2048 * 512


def test_a5_qsfa_split_g_64_vs_128_v0res_3456_and_mode0_barrier() -> None:
    """A5 QSFA G>64 enables IS_SPLIT_G (min(2*T_q, 32)), v0ResGmBuffers (3,456 B/tok) and mode0 sync."""
    hw = resolve_hardware_env(_A5_9582)

    def _run(heads: int, batch: int) -> LeafExecutionProgram:
        spec = AttentionKernelSpec(
            variant="paged_mla", query_tokens=batch, num_q_heads=heads, sequences=((1, 4097),) * batch,
            kv_dtype=DTypeCode.INT8, query_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16,
            fa_quant_mode="int8_c8", mla=Slot.of(MlaParams(512, qk_rope_head_dim=64)),
            paged=Slot.of(PagedAttentionParams(selected_tokens=Slot.of(2048))),
        )
        op = _op(
            symbols.KvQuantSparseFlashAttention, symbols.KvQuantSparseFlashAttention, spec,
            inputs=(_port("query"), _port("kv_cache", dtype=DTypeCode.INT8), _port("sparse_indices")),
        )
        prog = PAGED_MLA_LEAF.kernel.build_program(op, hw)
        lower_leaf_program(prog, hw)
        return prog

    g64, g128, g128_full = _run(64, 4), _run(128, 4), _run(128, 20)
    assert (_active_aics(g64), _active_aics(g128), _active_aics(g128_full)) == (4, 8, 32)
    g64_stages = _stages(g64)
    assert g64_stages["publish_kv"].work.mte3_bytes == 4 * 2048 * 576 * 2
    assert not g64_stages["qk"].hbm_accesses

    (g128_kv,) = _port_accesses(g128, "kv_cache")
    assert g128_kv.logical_bytes == 4 * 2048 * 656
    g128_stages = _stages(g128)
    v0_w = sum(a.logical_bytes for a in g128_stages["fetch"].hbm_accesses if a.direction == "write")
    v0_r = sum(a.logical_bytes for a in g128_stages["qk"].hbm_accesses if a.direction == "read")
    assert (v0_w, v0_r, v0_w + v0_r) == (4 * 2048 * 1152, 4 * 2048 * 2304, 4 * 2048 * 3456)
    mode0_ns = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value
    assert g128_stages["fetch"].latency_ms == pytest.approx(16 * mode0_ns / 1_000_000.0)


def test_a3_qsfa_5buf_workspace_96mib_and_l2_spill() -> None:
    """A3 QSFA reserves 4.0 MiB/AIC (96 MiB on 24 AICs at G=128) and spills all 5 buffers on L2 overflow."""
    hw = resolve_hardware_env(_A3_9382)
    spec = AttentionKernelSpec(
        variant="paged_mla", query_tokens=24, num_q_heads=128, sequences=((1, 4097),) * 24,
        kv_dtype=DTypeCode.INT8, query_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16,
        fa_quant_mode="int8_c8", mla=Slot.of(MlaParams(512, qk_rope_head_dim=64)),
        paged=Slot.of(PagedAttentionParams(selected_tokens=Slot.of(2048))),
    )
    op = _op(
        symbols.KvQuantSparseFlashAttention, symbols.KvQuantSparseFlashAttention, spec,
        inputs=(_port("query"), _port("kv_cache", dtype=DTypeCode.INT8), _port("sparse_indices")),
    )
    hot = PAGED_MLA_LEAF.kernel.build_program(op, hw)
    constrained = replace(hw, microarch=Slot.of(replace(hw.microarch.value, l2_bytes=64 * 1024 * 1024)))
    spilled = PAGED_MLA_LEAF.kernel.build_program(op, constrained)
    lower_leaf_program(spilled, constrained)

    assert hot.memory_delta.workspace_peak_bytes == 24 * 4 * 1024 * 1024
    assert spilled.memory_delta.workspace_peak_bytes == hot.memory_delta.workspace_peak_bytes
    assert spilled.total_work.total_aic_flops == hot.total_work.total_aic_flops
    assert hot.memory_delta.l2_hit_bytes > 0 and spilled.memory_delta.l2_hit_bytes == 0
    assert spilled.total_work.hbm_read_bytes > hot.total_work.hbm_read_bytes
    assert spilled.total_work.hbm_write_bytes > hot.total_work.hbm_write_bytes


def test_mqsmla_mode1_608_and_a5_v0res_2048_vs_3072() -> None:
    """MQSMLA Mode 1 prices 608 B/tok, D_QK=D_V=512, and A5 v0ResGmBuffers 2,048 (G<=64) vs 3,072 B/tok."""
    hw = resolve_hardware_env(_A5_9582)

    def _run(heads: int) -> LeafExecutionProgram:
        spec = AttentionKernelSpec(
            variant="mqsmla_v41", query_tokens=1, num_q_heads=heads, sequences=((1, 640),),
            kv_dtype=DTypeCode.FP8_E4M3, query_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16,
            fa_quant_mode="fp8", mla=Slot.of(MlaParams(512, qk_rope_head_dim=64)),
            paged=Slot.of(PagedAttentionParams(ori_bank_tokens=128, cmp_bank_tokens=512, cmp_ratio=4)),
        )
        op = _op(
            "cann_mixed_quant_sparse_flash_mla", symbols.MixedQuantSparseFlashMla, spec,
            inputs=(_port("query"), _port("ori_kv", dtype=DTypeCode.FP8_E4M3), _port("cmp_kv", dtype=DTypeCode.FP8_E4M3)),
        )
        prog = PAGED_MLA_LEAF.kernel.build_program(op, hw)
        lower_leaf_program(prog, hw)
        return prog

    g64, g128 = _run(64), _run(128)
    (ori64,), (cmp64,) = _port_accesses(g64, "ori_kv"), _port_accesses(g64, "cmp_kv")
    assert (ori64.logical_bytes, cmp64.logical_bytes) == (128 * 608, 512 * 608)
    assert g64.useful_flops.value == (("bf16", 2 * 64 * 640 * (512 + 512)),)
    for prog, per_tok in ((g64, 2048), (g128, 3072)):
        st = _stages(prog)
        v0_w = sum(a.logical_bytes for a in st["fetch"].hbm_accesses if a.direction == "write")
        v0_r = sum(a.logical_bytes for a in st["qk"].hbm_accesses if a.direction == "read")
        assert v0_w + v0_r == 640 * per_tok


def test_a5_flash_mla_mtp_m96_kv_conservation_fd_pipeline_and_hbm_p01() -> None:
    """A5 FlashMla folds s1*H into M=96 shared KV, keeps _flash_pipeline in FD, and uses P0-1 HBM."""
    hw = resolve_hardware_env(_A5_9582)

    def _run(q_len: int, heads: int, splits: int = 1) -> LeafExecutionProgram:
        spec = AttentionKernelSpec(
            variant="flash_mla", query_tokens=q_len, num_q_heads=heads, sequences=((q_len, 2048),),
            mla=Slot.of(MlaParams(512, qk_rope_head_dim=64)),
            paged=Slot.of(PagedAttentionParams(kv_splits=splits, block_table=(tuple(range(16)),))),
        )
        op = _op(
            "flash_mla_tnd_pa_bbnd_ntd", symbols.FlashMla, spec,
            inputs=(_port("query"), _port("block_table"), _port("kv_cache")),
        )
        prog = PAGED_MLA_LEAF.kernel.build_program(op, hw)
        lower_leaf_program(prog, hw)
        return prog

    q1, mtp5, mtp5_fd, large_m = _run(1, 16), _run(5, 16), _run(5, 16, splits=4), _run(5, 64)
    q1_kv = sum(a.logical_bytes * m for st, m in q1.stage_runs() for a in st.hbm_accesses
                if a.operand_port == Slot.of(PortName("kv_cache")))
    mtp5_kv = sum(a.logical_bytes * m for st, m in mtp5.stage_runs() for a in st.hbm_accesses
                  if a.operand_port == Slot.of(PortName("kv_cache")))
    assert mtp5_kv == q1_kv == 2048 * 576 * 2
    assert mtp5.useful_flops.value[0][1] > 4 * q1.useful_flops.value[0][1]
    assert all(a.l2_bypass for a in _port_accesses(mtp5, "kv_cache"))
    assert all(not a.l2_bypass for a in _port_accesses(large_m, "kv_cache"))

    assert "publish_p" in _stages(mtp5) and mtp5.total_work.mte3_bytes > mtp5.total_work.hbm_write_bytes
    wave = mtp5_fd.tile_waves[0]
    assert tuple(p.phase_id for p in wave.phases) == ("tile_inputs", "kv_tiles", "kv_tail")
    assert wave.drain_phase.present
    assert tuple(s.stage_id for s in wave.drain_phase.value.stages) == ("split_store", "split_merge", "commit")
    assert mtp5_fd.memory_delta.workspace_peak_bytes == 4 * 80 * 528 * 4
    assert hbm_service_time(10.0, 0.0, 1.35) == 10.0
    assert hbm_service_time(10.0, 4.0, 1.35) == pytest.approx(10.0 + 1.35 * 4.0)
