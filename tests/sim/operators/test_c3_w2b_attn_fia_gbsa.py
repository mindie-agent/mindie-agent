# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""White-box physics regression tests for GBSA and FIA Decode fixes (Wave 2B)."""

from __future__ import annotations

from math import ceil

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.roofline import dram_service, kernel_roofline
from mindie_agent.sim.ir import ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.cache_abi import KvChannelQuantization
from mindie_agent.sim.ir.leaf_linkage import StorageFormat, TensorPortContract
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram
from mindie_agent.sim.ir.leaf_specs import (
    GBSA_GQA_IMPLEMENTATION,
    AttentionKernelSpec,
    PagedAttentionParams,
)
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.op_enums import TensorLayout
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalTensorLayout
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.attention.leaf import (
    ATTENTION_LEAF_DESCRIPTOR,
    FIA_ABI,
    GBSA_ABI,
)
from mindie_agent.sim.prediction.operators.attention.tiling import (
    resolve_arch22_fia_gqa_tiling,
    resolve_arch35_fia_gqa_tiling,
)
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program

_A2 = "Ascend910B4"
_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"

pytestmark = pytest.mark.tier0


def _port(
    name: str,
    shape: tuple[int, ...],
    dtype: DTypeCode,
    layout: StorageFormat = "ND",
) -> TensorPortContract:
    elem = 4 if dtype in {DTypeCode.FP32, DTypeCode.INT32} else 1 if dtype in {DTypeCode.INT8, DTypeCode.FP8_E4M3} else 2
    size = elem
    for dim in shape:
        size *= dim
    return TensorPortContract(name, layout, dtype, shape, shape, size, size)


def _layout(port: TensorPortContract) -> PhysicalTensorLayout:
    return PhysicalTensorLayout(
        port.port_name, port.logical_shape, port.physical_shape,
        port.storage_format, port.dtype, port.payload_bytes, port.physical_bytes,
    )


def _eval(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> tuple[LeafExecutionProgram, float, float]:
    program = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(op, hw)
    engine = _typed_engine(hw, (op,))
    done = lower_leaf_program(program, hw).start(engine, op.occurrence_key[-1], engine.submit("ready"))
    engine.advance()
    assert done.time is not None and done.time > 0
    row, _ = kernel_roofline(op, hw, 0.0, done.time * 1000.0, Slot.of(program))
    assert 0 < row.l_star_us <= row.duration_us
    service = dram_service(program)
    assert service.read_bytes == program.memory_delta.hbm_read_bytes
    assert service.write_bytes == program.memory_delta.hbm_write_bytes
    assert service.l2_hit_bytes == program.memory_delta.l2_hit_bytes == program.total_work.l2_bytes
    return program, row.duration_us, row.l_star_us


def _gbsa_op(
    *,
    batch: int,
    kv_len: int,
    selected: int,
    q_len: int = 1,
    num_q_heads: int = 16,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    with_block_table: bool = True,
) -> PhysicalKernelOp:
    page_size = 128
    pages_per_req = ceil(kv_len / page_size)
    block_table = (
        tuple(tuple(range(req * pages_per_req, (req + 1) * pages_per_req)) for req in range(batch))
        if with_block_table else ()
    )
    paged = PagedAttentionParams(
        page_size=page_size,
        selected_tokens=Slot.of(selected),
        block_table=block_table,
    )
    spec = AttentionKernelSpec(
        variant="gqa_decode",
        phase="decode",
        batch_size=batch,
        query_tokens=batch * q_len,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        v_head_dim=head_dim,
        sequences=((q_len, kv_len),) * batch,
        kv_layout="PA_BBND",
        paged=Slot.of(paged),
    )
    abi = ResolvedAbiCapability(
        GBSA_GQA_IMPLEMENTATION, cann_symbols.BlockSparseAttention, True, EMPTY_SLOT,
        "aclnn", "caller", EMPTY_SLOT, abi_id=GBSA_ABI,
    )
    inputs = (
        _port("query", (batch * q_len, num_q_heads, head_dim), DTypeCode.BF16, "TND"),
        _port("sparse_block_idx", (num_kv_heads, batch * q_len, max(1, selected // page_size)), DTypeCode.INT32),
    )
    outputs = (_port("output", (batch * q_len, num_q_heads, head_dim), DTypeCode.BF16, "TND"),)
    return PhysicalKernelOp(
        (0, 0, 0, "gbsa"), ("gbsa",), "attention", abi,
        tuple(_layout(p) for p in inputs), tuple(_layout(p) for p in outputs),
        spec, 0, EMPTY_SLOT, 0, "eager", (), (),
        input_ports=inputs, output_ports=outputs,
        logical_attrs=LogicalOpAttributes(attention_local_pairs=Slot.of(batch * q_len * selected)),
    )


def _fia_op(
    *,
    batch: int = 1,
    q_len: int = 1,
    kv_len: int = 4096,
    num_q_heads: int = 32,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    v_head_dim: int | None = None,
    window_size: int = 0,
    kv_layout: StorageFormat = "PA_BSND",
    kv_dtype: DTypeCode = DTypeCode.BF16,
    query_layout: TensorLayout | None = None,
    native_c8: bool = False,
) -> PhysicalKernelOp:
    dv = head_dim if v_head_dim is None else v_head_dim
    chan_quant: Slot[tuple[KvChannelQuantization, KvChannelQuantization]] = EMPTY_SLOT
    if native_c8:
        kv_layout = "PA_NZ"
        kv_dtype = DTypeCode.INT8
        plane_k = KvChannelQuantization(
            parameter_shape=(num_kv_heads, head_dim), compute_dtype=DTypeCode.BF16,
        )
        plane_v = KvChannelQuantization(
            parameter_shape=(num_kv_heads, dv), compute_dtype=DTypeCode.BF16,
        )
        chan_quant = Slot.of((plane_k, plane_v))
    spec = AttentionKernelSpec(
        variant="gqa_decode",
        phase="decode",
        batch_size=batch,
        query_tokens=batch * q_len,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        v_head_dim=dv,
        sequences=((q_len, kv_len),) * batch,
        causal=True,
        window_size=window_size,
        kv_layout=kv_layout,
        kv_dtype=kv_dtype,
        query_dtype=DTypeCode.BF16,
        output_dtype=DTypeCode.BF16,
        paged=Slot.of(PagedAttentionParams(page_size=128)),
        channel_quantization=chan_quant,
    )
    abi = ResolvedAbiCapability(
        "fused_infer_attention_score", FIA_ABI, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT, abi_id=FIA_ABI,
    )
    q_fmt: StorageFormat = (
        "BNSD" if query_layout == "BNSD" else
        "BSND" if query_layout == "BSND" else
        "TND" if query_layout == "TND" else "ND"
    )
    inputs = (
        _port("query", (batch * q_len, num_q_heads, head_dim), DTypeCode.BF16, q_fmt),
        _port("key_cache", (max(1, batch * ceil(kv_len / 128)), 128, num_kv_heads, head_dim), kv_dtype, kv_layout),
        _port("value_cache", (max(1, batch * ceil(kv_len / 128)), 128, num_kv_heads, dv), kv_dtype, kv_layout),
        _port("block_table", (batch, max(1, ceil(kv_len / 128))), DTypeCode.INT32),
    )
    outputs = (_port("output", (batch * q_len, num_q_heads, dv), DTypeCode.BF16, q_fmt),)
    attrs = LogicalOpAttributes(input_layout=Slot.of(query_layout) if query_layout is not None else EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, "fia"), ("fia",), "attention", abi,
        tuple(_layout(p) for p in inputs), tuple(_layout(p) for p in outputs),
        spec, 0, EMPTY_SLOT, 0, "eager", (), (),
        input_ports=inputs, output_ports=outputs, logical_attrs=attrs,
    )


def _aic_owners(program: LeafExecutionProgram) -> int:
    return max(len(pl.units) for st, _ in program.stage_runs() for pl in st.placement if pl.pipe == "aic")


def test_gbsa_paged_batch_conserves_kv_reads_and_bounds_active_cores() -> None:
    hw_a3 = resolve_hardware_env(_A3)
    hw_a5 = resolve_hardware_env(_A5)
    prog_b1, dur_b1, _ = _eval(_gbsa_op(batch=1, kv_len=8192, selected=1024, num_kv_heads=2), hw_a5)
    prog_b4, _, _ = _eval(_gbsa_op(batch=4, kv_len=8192, selected=1024, num_kv_heads=2), hw_a5)
    prog_b4_no_bt, _, _ = _eval(
        _gbsa_op(batch=4, kv_len=8192, selected=1024, num_kv_heads=2, with_block_table=False), hw_a5,
    )
    # Paged B=4 with block_table must NOT drop (B-1)/B of KV reads.
    assert prog_b4.total_work.hbm_read_bytes == prog_b4_no_bt.total_work.hbm_read_bytes
    expected_kv_b4 = 4 * 1024 * 2 * (128 + 128) * 2
    assert prog_b4.total_work.hbm_read_bytes >= expected_kv_b4
    assert prog_b4.total_work.hbm_read_bytes > 3.5 * prog_b1.total_work.hbm_read_bytes

    # B=1, N_kv=2 must bind only 2 AIC / 4 AIV (not all 32 AIC / 64 AIV).
    assert _aic_owners(prog_b1) == 2
    assert _aic_owners(prog_b4) == 8
    stages_b1 = {s.stage_id: s for s in prog_b1.stages}
    for name in ("load_sparse_operands", "qk", "online_softmax", "pv", "store_output"):
        assert stages_b1[name].placement
    load_caps = [c for c in stages_b1["load_sparse_operands"].caps if c.pipe == "hbm_r"]
    assert len(load_caps) == 1
    assert load_caps[0].max_rate <= hw_a5.cold_aic_hbm_bw(2).value / 1000.0 + 1.0
    assert stages_b1["qk"].work.mte1_bytes > 0
    assert stages_b1["pv"].work.mte1_bytes > 0
    assert any(c.pipe == "fixpipe" for c in stages_b1["qk"].caps)
    assert any(c.pipe == "aiv" for c in stages_b1["online_softmax"].caps)
    assert dur_b1 > 0

    # A3 GM workspace + P13 sync + spill when workspace + KV exceeds A3 L2 (192 MiB).
    prog_a3_small, _, _ = _eval(_gbsa_op(batch=2, kv_len=8192, selected=512, num_kv_heads=2), hw_a3)
    prog_a3_large, _, _ = _eval(
        _gbsa_op(batch=16, kv_len=16384, selected=4096, num_q_heads=32, num_kv_heads=4, head_dim=128), hw_a3,
    )
    a3_stages_small = {s.stage_id: s for s in prog_a3_small.stages}
    assert "gbsa_score_workspace_read" in a3_stages_small
    assert "gbsa_prob_workspace_read" in a3_stages_small
    assert "gbsa_pv_workspace_read" in a3_stages_small
    assert a3_stages_small["qk"].latency_ms > 0
    assert a3_stages_small["online_softmax"].latency_ms > 0
    assert prog_a3_small.memory_delta.workspace_peak_bytes > 0
    assert prog_a3_small.memory_delta.l2_hit_bytes > 0
    # Large A3 GBSA overflows L2 (132 MiB workspace + >128 MiB KV > 192 MiB) -> spills workspace to HBM.
    assert prog_a3_large.memory_delta.l2_hit_bytes == 0
    raw_large_kv = 16 * 4096 * 4 * 256 * 2
    assert prog_a3_large.total_work.hbm_read_bytes > raw_large_kv


def test_arch22_fia_decode_wide_dim_swa_c8_mtp_respect_real_core_limits_and_layout() -> None:
    hw_a3 = resolve_hardware_env(_A3)
    # Arch22 TND D=256 restores legacy FlashDecode S2 512-block core sizing
    # (round(sqrt(totalCost/36)) -> 9 AICs at q=1, 11 AICs at MTP q=12), while
    # D=512, SWA, and C8 PA_NZ on B=1, N_kv=4 stay at 4 AICs (not blindly 24 AICs).
    p_d256, _, _ = _eval(_fia_op(batch=1, kv_len=4096, num_q_heads=32, num_kv_heads=4, head_dim=256), hw_a3)
    p_d512, _, _ = _eval(_fia_op(batch=1, kv_len=4096, num_q_heads=32, num_kv_heads=4, head_dim=512), hw_a3)
    p_swa, _, _ = _eval(_fia_op(batch=1, kv_len=4096, num_q_heads=32, num_kv_heads=4, window_size=512), hw_a3)
    p_c8, _, _ = _eval(_fia_op(batch=1, kv_len=4096, num_q_heads=32, num_kv_heads=4, native_c8=True), hw_a3)
    p_mtp, _, _ = _eval(_fia_op(batch=1, q_len=12, kv_len=4096, num_q_heads=32, num_kv_heads=4, head_dim=256), hw_a3)
    assert _aic_owners(p_d256) == 9
    assert _aic_owners(p_d512) == 4
    assert _aic_owners(p_swa) == 4
    assert _aic_owners(p_c8) == 4
    assert _aic_owners(p_mtp) == 11

    # Explicit BNSD layout activates non-TND s_inner (2048/4096/8192) instead of hardcoded TND.
    t_bnsd = resolve_arch22_fia_gqa_tiling(
        sequences=((1, 4096),), num_heads=32, num_kv_heads=4, block_size=128,
        paged=True, aic_count=24, layout="BNSD", is_decode=True, causal=True,
    )
    t_tnd = resolve_arch22_fia_gqa_tiling(
        sequences=((1, 4096),), num_heads=32, num_kv_heads=4, block_size=128,
        paged=True, aic_count=24, layout="TND", is_decode=True, causal=True,
    )
    assert t_bnsd.s2_tile == 4096 and t_bnsd.used_cores == 4 and not t_bnsd.fd_enabled
    assert t_tnd.s2_tile == 256
    p_bnsd, _, _ = _eval(_fia_op(batch=1, kv_len=4096, query_layout="BNSD"), hw_a3)
    assert _aic_owners(p_bnsd) == 4

    # A5 layout propagation distinguishes BNSD from TND (e.g., merged_layout in tiling.py).
    t_a5_bnsd = resolve_arch35_fia_gqa_tiling(
        sequences=((4, 128),), num_heads=32, num_kv_heads=4, head_dim=128, v_head_dim=128,
        block_size=128, paged=True, aic_count=32, l2_bytes=128 * 1024 * 1024,
        causal=True, window=64, sinks=False, antiquant=False, mxfp8=False,
        qfa_merge=False, dtype="bf16", layout="BNSD", is_decode=True,
    )
    t_a5_tnd = resolve_arch35_fia_gqa_tiling(
        sequences=((4, 128),), num_heads=32, num_kv_heads=4, head_dim=128, v_head_dim=128,
        block_size=128, paged=True, aic_count=32, l2_bytes=128 * 1024 * 1024,
        causal=True, window=64, sinks=False, antiquant=False, mxfp8=False,
        qfa_merge=False, dtype="bf16", layout="TND", is_decode=True,
    )
    assert t_a5_bnsd.s2_tile == 128 and t_a5_tnd.s2_tile == 256


def test_fia_antiquant_keeps_hbm_read_caps_and_decode_schedule() -> None:
    hw_a3 = resolve_hardware_env(_A3)
    hw_a5 = resolve_hardware_env(_A5)
    p_a3_c8, _, _ = _eval(_fia_op(batch=2, kv_len=4096, num_q_heads=32, num_kv_heads=4, native_c8=True), hw_a3)
    p_a5_fp8, _, _ = _eval(
        _fia_op(batch=2, kv_len=4096, num_q_heads=32, num_kv_heads=4, kv_dtype=DTypeCode.FP8_E4M3), hw_a5,
    )
    for prog, hw in ((p_a3_c8, hw_a3), (p_a5_fp8, hw_a5)):
        stages = {s.stage_id: s for s in prog.stages}
        assert "fia_batch_schedule" in stages
        assert "fia_cv_schedule" in stages
        assert "s2_decode_stream" in stages
        stream = stages["s2_decode_stream"]
        hbm_caps = [c for c in stream.caps if c.pipe == "hbm_r"]
        aiv_copy_caps = [c for c in stream.caps if c.pipe == "mte2_aiv"]
        assert len(hbm_caps) == 1
        assert len(aiv_copy_caps) == 1
        owners = _aic_owners(prog)
        assert hbm_caps[0].max_rate <= hw.cold_aic_hbm_bw(owners).value / 1000.0 + 1.0


def test_fia_flashdecode_stage2_active_aivs_l2_flush_and_a3_workspace() -> None:
    hw_a5 = resolve_hardware_env(_A5)
    hw_a3 = resolve_hardware_env(_A3)
    hw_a2 = resolve_hardware_env(_A2)

    # A5 MHA FlashDecode with KV <= L2 (64 MiB <= 128 MiB): 4 reduce AIVs (not 64) and L2-resident partials.
    p_a5_fit, _, _ = _eval(
        _fia_op(batch=1, kv_len=32768, num_q_heads=4, num_kv_heads=4, head_dim=128), hw_a5,
    )
    st_fit = {s.stage_id: s for s in p_a5_fit.stages}
    assert "flashdecode_partials_read" in st_fit and "flashdecode_merge" in st_fit
    fd_read_aivs = next(pl.units for pl in st_fit["flashdecode_partials_read"].placement if pl.pipe == "mte2_aiv")
    fd_merge_aivs = next(pl.units for pl in st_fit["flashdecode_merge"].placement if pl.pipe == "aiv")
    assert len(fd_read_aivs) == 4 and len(fd_merge_aivs) == 4
    assert st_fit["flashdecode_partials_write"].work.hbm_write_bytes == 0
    assert st_fit["flashdecode_partials_read"].work.hbm_read_bytes == 0

    # A5 MHA FlashDecode with Stage-1 KV > L2 (134.2 MiB > 128 MiB): partials must spill to HBM (0 L2 hit).
    p_a5_spill, _, _ = _eval(
        _fia_op(batch=1, kv_len=65536, num_q_heads=4, num_kv_heads=4, head_dim=128), hw_a5,
    )
    st_spill = {s.stage_id: s for s in p_a5_spill.stages}
    assert st_spill["flashdecode_partials_write"].work.hbm_write_bytes > 0
    assert st_spill["flashdecode_partials_read"].work.hbm_read_bytes > 0
    assert any(c.pipe == "hbm_r" for c in st_spill["flashdecode_partials_read"].caps)

    # A3 FlashDecode: active reduce AIVs = 4 (not 48), state_per_row = 64B (not 4B).
    p_a3_fd, _, _ = _eval(
        _fia_op(batch=1, kv_len=4096, num_q_heads=32, num_kv_heads=4, head_dim=128), hw_a3,
    )
    st_a3 = {s.stage_id: s for s in p_a3_fd.stages}
    assert "flashdecode_partials_read" in st_a3
    a3_fd_aivs = next(pl.units for pl in st_a3["flashdecode_merge"].placement if pl.pipe == "aiv")
    assert len(a3_fd_aivs) == 4
    partial_logical = st_a3["flashdecode_partials_write"].hbm_accesses[0].logical_bytes
    assert partial_logical % (128 * 4 + 64) == 0

    # A3/A2 GM workspace reflects 3-slot 512x512 CalcNormalWorkspaceSize (spills on A3 D=512 / A2 D=256).
    p_a3_d512_full, _, _ = _eval(
        _fia_op(batch=6, kv_len=1024, num_q_heads=32, num_kv_heads=4, head_dim=512), hw_a3,
    )
    assert p_a3_d512_full.memory_delta.workspace_peak_bytes > hw_a3.microarch.value.l2_bytes
    s2_a3_d512 = next(s for s in p_a3_d512_full.stages if s.stage_id == "s2_decode_stream")
    assert sum(a.hit_bytes for a in s2_a3_d512.hbm_accesses) == 0
    assert s2_a3_d512.work.hbm_write_bytes > 0
    assert p_a3_d512_full.total_work.hbm_write_bytes > 6 * 32 * 512 * 2

    p_a2_d256_full, _, _ = _eval(
        _fia_op(batch=5, kv_len=1024, num_q_heads=32, num_kv_heads=4, head_dim=256), hw_a2,
    )
    assert p_a2_d256_full.memory_delta.workspace_peak_bytes > hw_a2.microarch.value.l2_bytes
    s2_a2_d256 = next(s for s in p_a2_d256_full.stages if s.stage_id == "s2_decode_stream")
    assert sum(a.hit_bytes for a in s2_a2_d256.hbm_accesses) == 0
    assert s2_a2_d256.work.hbm_write_bytes > 0
    assert p_a2_d256_full.total_work.hbm_write_bytes > 5 * 32 * 256 * 2
