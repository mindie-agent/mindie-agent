# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Package #3 physics tests: Arch22 TND/D=256 legacy FD, 512-block sizing, P01 strided KV rate."""

from __future__ import annotations

from dataclasses import replace
from math import ceil, sqrt

import pytest
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.roofline import dram_service, kernel_roofline
from mindie_agent.sim.ir import DTypeCode, ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.affine_legalize import BitAffineLayout
from mindie_agent.sim.ir.leaf_linkage import (
    ScalePlane,
    ScalePlaneKind,
    StorageFormat,
    StreamOverlapContract,
    TensorPortContract,
)
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, PagedAttentionParams
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.op_enums import TensorLayout
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalTensorLayout
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.attention.leaf import (
    ATTENTION_LEAF_DESCRIPTOR,
    FIA_ABI,
    AttentionContract,
    _strided_kv_rate,
)
from mindie_agent.sim.prediction.operators.attention.tiling import (
    ARCH22_FAI_FD_MAX_CORES,
    ARCH22_FAI_FD_Q_TILE,
    ARCH22_FAI_FD_S2_BLOCK,
    arch22_fai_fd_block_cost,
    plan_arch22_fai_fd,
    resolve_arch22_fia_gqa_tiling,
    resolve_arch35_fia_gqa_tiling,
)
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program

pytestmark = pytest.mark.tier0

_A2 = "Ascend910B4"
_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"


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


def _layout(
    port: TensorPortContract,
    *,
    affine_view: Slot[BitAffineLayout] = EMPTY_SLOT,
) -> PhysicalTensorLayout:
    return PhysicalTensorLayout(
        port.port_name, port.logical_shape, port.physical_shape,
        port.storage_format, port.dtype, port.payload_bytes, port.physical_bytes,
        affine_view=affine_view,
    )


def _fia_op(
    *,
    sequences: tuple[tuple[int, int], ...] = ((1, 4096),),
    num_q_heads: int = 32,
    num_kv_heads: int = 4,
    head_dim: int = 256,
    v_head_dim: int | None = None,
    page_size: int = 128,
    paged: bool = True,
    window_size: int = 0,
    sinks: bool = False,
    causal: bool = True,
    kv_layout: StorageFormat = "PA_BSND",
    kv_dtype: DTypeCode = DTypeCode.BF16,
    query_layout: TensorLayout = "TND",
    sparse_mode: int | None = None,
    has_pse_shift: bool = False,
    rope_head_dim: int = 0,
    aic_partition: tuple[int, ...] = (),
    aiv_partition: tuple[int, ...] = (),
    kv_affine_view: BitAffineLayout | None = None,
    with_e8m0_scales: bool = False,
) -> PhysicalKernelOp:
    dv = head_dim if v_head_dim is None else v_head_dim
    batch = len(sequences)
    total_q = sum(q for q, _ in sequences)
    max_kv = max((kv for _, kv in sequences), default=0)
    blocks_per_req = max(1, ceil(max_kv / page_size)) if paged else 1
    total_blocks = max(1, batch * blocks_per_req)
    paged_slot = (
        Slot.of(PagedAttentionParams(page_size=page_size, has_sinks=sinks))
        if paged else EMPTY_SLOT
    )
    spec = AttentionKernelSpec(
        variant="gqa_decode",
        phase="decode",
        batch_size=batch,
        query_tokens=total_q,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        v_head_dim=dv,
        sequences=sequences,
        causal=causal,
        window_size=window_size,
        kv_layout=kv_layout,
        kv_dtype=kv_dtype,
        query_dtype=DTypeCode.BF16,
        output_dtype=DTypeCode.BF16,
        paged=paged_slot,
    )
    abi = ResolvedAbiCapability(
        "fused_infer_attention_score", FIA_ABI, True, EMPTY_SLOT,
        "aclnn", "caller", EMPTY_SLOT, abi_id=FIA_ABI,
    )
    q_fmt: StorageFormat = (
        "BNSD" if query_layout == "BNSD" else
        "BSND" if query_layout == "BSND" else "TND"
    )
    inputs: list[TensorPortContract] = [
        _port("query", (max(1, total_q), num_q_heads, head_dim), DTypeCode.BF16, q_fmt),
        _port("key_cache", (total_blocks, page_size, num_kv_heads, head_dim), kv_dtype, kv_layout),
        _port("value_cache", (total_blocks, page_size, num_kv_heads, dv), kv_dtype, kv_layout),
    ]
    if paged:
        inputs.append(_port("block_table", (batch, blocks_per_req), DTypeCode.INT32))
    if has_pse_shift:
        inputs.append(_port("pse_shift", (1, num_q_heads, max(1, total_q), max(1, max_kv)), DTypeCode.BF16))
    if rope_head_dim > 0:
        inputs.append(_port("query_rope", (max(1, total_q), num_q_heads, rope_head_dim), DTypeCode.BF16, q_fmt))
        inputs.append(_port("key_rope", (total_blocks, page_size, num_kv_heads, rope_head_dim), kv_dtype, kv_layout))
    if with_e8m0_scales or kv_dtype == DTypeCode.MXFP8:
        scale_shape = (total_blocks, page_size, num_kv_heads, head_dim // 32)
        inputs.extend((
            _port("key_antiquant_scale", scale_shape, DTypeCode.FP8_E8M0, kv_layout,
                  scale_plane="e8m0_block1x32", scale_group=32),
            _port("value_antiquant_scale", scale_shape, DTypeCode.FP8_E8M0, kv_layout,
                  scale_plane="e8m0_block1x32", scale_group=32),
        ))
    outputs = (_port("output", (max(1, total_q), num_q_heads, dv), DTypeCode.BF16, q_fmt),)
    in_tuple = tuple(inputs)
    in_layouts = tuple(
        _layout(
            p,
            affine_view=Slot.of(kv_affine_view)
            if (kv_affine_view is not None and p.port_name in {"key_cache", "value_cache"})
            else EMPTY_SLOT,
        )
        for p in in_tuple
    )
    attrs = LogicalOpAttributes(
        input_layout=Slot.of(query_layout),
        sparse_mode=Slot.of(sparse_mode) if sparse_mode is not None else EMPTY_SLOT,
        qk_rope_head_dim=Slot.of(rope_head_dim) if rope_head_dim > 0 else EMPTY_SLOT,
    )
    stream_slot = (
        Slot.of(StreamOverlapContract(
            0, "compute_main", aic_core_partition=aic_partition, aiv_core_partition=aiv_partition,
        ))
        if (aic_partition or aiv_partition) else EMPTY_SLOT
    )
    return PhysicalKernelOp(
        (0, 0, 0, "fia"), ("fia",), "attention", abi,
        in_layouts, tuple(_layout(p) for p in outputs),
        spec, 0, EMPTY_SLOT, 0, "eager", (), (),
        stream_overlap=stream_slot,
        input_ports=in_tuple, output_ports=outputs, logical_attrs=attrs,
    )


def _eval(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> tuple[LeafExecutionProgram, float, float]:
    prog = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(op, hw)
    engine = _typed_engine(hw, (op,))
    done = lower_leaf_program(prog, hw).start(engine, "fia", engine.submit("ready"))
    engine.advance()
    assert done.time is not None and done.time > 0
    row, _ = kernel_roofline(op, hw, 0.0, done.time * 1000.0, Slot.of(prog))
    assert 0.0 < row.l_star_us <= row.duration_us + 1e-6
    service = dram_service(prog)
    assert service.read_bytes == prog.memory_delta.hbm_read_bytes
    assert service.write_bytes == prog.memory_delta.hbm_write_bytes
    assert service.l2_hit_bytes == prog.memory_delta.l2_hit_bytes == prog.total_work.l2_bytes
    return prog, row.duration_us, row.l_star_us


def _aic_owners(prog: LeafExecutionProgram) -> int:
    return max(len(pl.units) for st, _ in prog.stage_runs() for pl in st.placement if pl.pipe == "aic")


def _kv_hbm_read_bytes(prog: LeafExecutionProgram) -> int:
    return sum(
        access.logical_bytes * repeat
        for stage, repeat in prog.stage_runs()
        for access in stage.hbm_accesses
        if access.direction == "read"
        and access.operand_port.present
        and access.operand_port.value.value in {"key_cache", "value_cache", "key", "value", "kv_cache"}
    )


def _kv_hbm_rate_bps(prog: LeafExecutionProgram) -> float:
    stages = {stage.stage_id: stage for stage, _ in prog.stage_runs()}
    if "s2_decode_stream" in stages:
        caps = [cap.max_rate for cap in stages["s2_decode_stream"].caps if cap.pipe == "hbm_r"]
        assert len(caps) == 1
        return caps[0] * 1000.0
    caps = [
        cap.max_rate
        for name in ("key_load", "value_load")
        if name in stages
        for cap in stages[name].caps
        if cap.pipe == "hbm_r"
    ]
    assert caps
    return min(caps) * 1000.0


def test_arch22_tnd_d256_fd_eligibility_boundaries() -> None:
    """Verify every Arch22 TND/D=256 legacy FD host constraint and veto boundary."""
    base = {
        "sequences": ((1, 4096),),
        "num_heads": 32,
        "num_kv_heads": 4,
        "head_dim": 256,
        "v_head_dim": 256,
        "block_size": 128,
        "paged": True,
        "aic_count": 24,
        "layout": "TND",
        "is_decode": True,
        "causal": True,
        "dtype": "bf16",
    }

    # Exact TND + no-RoPE + D=256 + sparseMode!=1 activates legacy FD (no pfa_merge veto).
    ok = resolve_arch22_fia_gqa_tiling(**base)
    assert ok.fai_fd_plan is not None
    assert ok.fd_enabled is True
    assert ok.pfa_merge is False
    assert ok.m_tile == ARCH22_FAI_FD_Q_TILE
    assert ok.s2_tile == ARCH22_FAI_FD_S2_BLOCK
    assert ok.used_cores == 9

    # L=1023 vs L=1024 threshold (single-head and multi-head).
    l1023 = resolve_arch22_fia_gqa_tiling(**{**base, "sequences": ((1, 1023),), "num_heads": 8, "num_kv_heads": 1})
    l1024 = resolve_arch22_fia_gqa_tiling(**{**base, "sequences": ((1, 1024),), "num_heads": 8, "num_kv_heads": 1})
    assert l1023.fai_fd_plan is None and not l1023.fd_enabled and l1023.used_cores == 1
    assert l1024.fai_fd_plan is not None and l1024.fd_enabled and l1024.used_cores == 2

    # Q=1, Q=16 (Q*G=128) eligible; Q=17 (maxQ>16) and Q=16,G=16 (Q*G>128) ineligible.
    q16_g8 = resolve_arch22_fia_gqa_tiling(**{**base, "sequences": ((16, 4096),)})
    q17_g8 = resolve_arch22_fia_gqa_tiling(**{**base, "sequences": ((17, 4096),)})
    q16_g16 = resolve_arch22_fia_gqa_tiling(**{**base, "sequences": ((16, 4096),), "num_heads": 64})
    q1_g128 = resolve_arch22_fia_gqa_tiling(**{**base, "num_heads": 128, "num_kv_heads": 1})
    q1_g129 = resolve_arch22_fia_gqa_tiling(**{**base, "num_heads": 129, "num_kv_heads": 1})
    assert q16_g8.fai_fd_plan is not None and q16_g8.fd_enabled
    assert q17_g8.fai_fd_plan is None and not q17_g8.fd_enabled
    assert q16_g16.fai_fd_plan is None and not q16_g16.fd_enabled
    assert q1_g128.fai_fd_plan is not None and q1_g128.fd_enabled
    assert q1_g129.fai_fd_plan is None and not q1_g129.fd_enabled

    # All host veto flags: non-PA, full_mask, sparse_mode=1, window, sparse_mode=4,
    # sinks, inner_precise=1, minQ=0, rope_head_dim>0, non-TND layout, D=512, antiquant.
    veto_cases = (
        {"paged": False},
        {"full_mask": True},
        {"sparse_mode": 1},
        {"sparse_mode": 1, "num_heads": 4, "num_kv_heads": 4},
        {"window": 512},
        {"sparse_mode": 4},
        {"sinks": True},
        {"inner_precise": 1},
        {"inner_precise": 1, "num_heads": 4, "num_kv_heads": 4},
        {"min_q_seqlen": 0},
        {"rope_head_dim": 64},
        {"layout": "BNSD"},
        {"layout": "BSND"},
        {"head_dim": 512, "v_head_dim": 512},
        {"antiquant": True},
    )
    for overrides in veto_cases:
        part = resolve_arch22_fia_gqa_tiling(**{**base, **overrides})
        assert part.fai_fd_plan is None, overrides
        assert part.fd_enabled is False, overrides

    # D=128 stays on FIA V3 split_core (NOT legacy FAI FD).
    d128 = resolve_arch22_fia_gqa_tiling(**{**base, "head_dim": 128, "v_head_dim": 128})
    assert d128.legacy is False and d128.fai_fd_plan is None and d128.fd_enabled is True

    # Occupancy branches on A3 (A=24): <=0.4*24=9.6 at L>=1024; <=0.8*24=19.2 at L>=512*24=12288.
    short_ok = resolve_arch22_fia_gqa_tiling(**{
        **base, "sequences": ((1, 1024),) * 9, "num_heads": 8, "num_kv_heads": 1,
    })
    mid_short_no = resolve_arch22_fia_gqa_tiling(**{
        **base, "sequences": ((1, 12287),) * 10, "num_heads": 8, "num_kv_heads": 1,
    })
    mid_long_ok = resolve_arch22_fia_gqa_tiling(**{
        **base, "sequences": ((1, 12288),) * 10, "num_heads": 8, "num_kv_heads": 1,
    })
    hi_long_ok = resolve_arch22_fia_gqa_tiling(**{
        **base, "sequences": ((1, 12288),) * 19, "num_heads": 8, "num_kv_heads": 1,
    })
    over_occ_no = resolve_arch22_fia_gqa_tiling(**{
        **base, "sequences": ((1, 131080),) * 20, "num_heads": 8, "num_kv_heads": 1,
    })
    assert short_ok.fai_fd_plan is not None
    assert mid_short_no.fai_fd_plan is None and not mid_short_no.fd_enabled
    assert mid_long_ok.fai_fd_plan is not None and mid_long_ok.fd_enabled
    assert hi_long_ok.fai_fd_plan is not None and hi_long_ok.fd_enabled
    assert over_occ_no.fai_fd_plan is None and not over_occ_no.fd_enabled

    # Occupancy branches on A2 (A=20): <=0.4*20=8 at L>=1024; <=0.8*20=16 at L>=512*20=10240.
    a2_short_ok = resolve_arch22_fia_gqa_tiling(**{
        **base, "aic_count": 20, "sequences": ((1, 1024),) * 2, "num_heads": 32, "num_kv_heads": 4,
    })
    a2_mid_no = resolve_arch22_fia_gqa_tiling(**{
        **base, "aic_count": 20, "sequences": ((1, 10239),) * 3, "num_heads": 32, "num_kv_heads": 4,
    })
    a2_long_ok = resolve_arch22_fia_gqa_tiling(**{
        **base, "aic_count": 20, "sequences": ((1, 10240),) * 4, "num_heads": 32, "num_kv_heads": 4,
    })
    a2_over_no = resolve_arch22_fia_gqa_tiling(**{
        **base, "aic_count": 20, "sequences": ((1, 131080),) * 5, "num_heads": 32, "num_kv_heads": 4,
    })
    assert a2_short_ok.fai_fd_plan is not None
    assert a2_mid_no.fai_fd_plan is None and not a2_mid_no.fd_enabled
    assert a2_long_ok.fai_fd_plan is not None and a2_long_ok.fd_enabled
    assert a2_over_no.fai_fd_plan is None and not a2_over_no.fd_enabled


def test_arch22_fai_fd_s2_512_block_core_sizing_and_exact_partition() -> None:
    """Verify 512-block work formula, sqrt(totalCost/36) sizing, clamping, and block conservation."""
    # Exact block cost: 10*ceil(m/16) + 10*ceil(s/64).
    assert arch22_fai_fd_block_cost(1, 512) == 90
    assert arch22_fai_fd_block_cost(8, 512) == 90
    assert arch22_fai_fd_block_cost(16, 512) == 90
    assert arch22_fai_fd_block_cost(17, 512) == 100
    assert arch22_fai_fd_block_cost(96, 512) == 140
    assert arch22_fai_fd_block_cost(128, 512) == 160
    assert arch22_fai_fd_block_cost(8, 8) == 20
    assert arch22_fai_fd_block_cost(8, 65) == 30

    # Specific analytical cases for round(sqrt(totalCost/36)) clamped to [1, min(A, total_blocks, 26)].
    cases = (
        (((1, 1024),), 8, 1, 24, 2, 180, 2, 2),
        (((1, 1024),), 16, 2, 24, 4, 360, 3, 3),
        (((1, 1024),), 32, 4, 24, 8, 720, 4, 4),
        (((1, 4096),), 32, 4, 24, 32, 2880, 9, 9),
        (((12, 4096),), 32, 4, 24, 32, 4480, 11, 11),
        (((1, 131080),), 32, 4, 24, 1028, 4 * (256 * 90 + 20), 24, 24),
        (((1, 131080),), 32, 4, 20, 1028, 4 * (256 * 90 + 20), 20, 20),
        (((1, 131080),), 32, 4, 32, 1028, 4 * (256 * 90 + 20), ARCH22_FAI_FD_MAX_CORES, ARCH22_FAI_FD_MAX_CORES),
    )
    for seqs, heads, kv_heads, aic, exp_blocks, exp_cost, exp_init, exp_used in cases:
        plan = plan_arch22_fai_fd(sequences=seqs, num_heads=heads, num_kv_heads=kv_heads, aic_count=aic)
        assert plan.total_blocks == exp_blocks
        assert plan.total_cost == exp_cost
        expected_init = max(1, min(int(sqrt(exp_cost / 36) + 0.5), min(aic, exp_blocks, ARCH22_FAI_FD_MAX_CORES)))
        assert expected_init == exp_init
        assert plan.initial_cores == exp_init
        assert plan.used_cores == exp_used

    # Conservation invariant: every (b, n1, s1, s2) block is owned by exactly one core.
    sweep = (
        (((1, 1024),), 8, 1, 24),
        (((1, 1024),), 16, 2, 24),
        (((1, 1536),), 32, 4, 24),
        (((1, 4096),), 32, 4, 24),
        (((16, 4097),), 32, 4, 24),
        (((1, 131080),), 32, 4, 24),
        (((1, 1024), (1, 8192)), 16, 2, 24),
        (((4, 2048), (8, 6145), (1, 1025)), 16, 2, 20),
        (((11, 4096),), 22, 2, 24),  # qNBlockNumPerGroup == 2 odd-G corner case.
    )
    for seqs, heads, kv_heads, aic in sweep:
        plan = plan_arch22_fai_fd(sequences=seqs, num_heads=heads, num_kv_heads=kv_heads, aic_count=aic)
        group = heads // kv_heads
        seen: list[tuple[int, int, int, int]] = []
        row_owners: dict[tuple[int, int, int], int] = {}
        for span in plan.core_spans:
            for b_idx in range(span.start_batch, span.end_batch + 1):
                q_len, kv_len = seqs[b_idx]
                q_n_tile = max(1, min(((128 // q_len) // 2) * 2, group))
                n1_blocks = ceil(group / q_n_tile) * kv_heads
                k_blocks = ceil(kv_len / ARCH22_FAI_FD_S2_BLOCK)
                c_sn1 = span.start_n1 if b_idx == span.start_batch else 0
                c_en1 = span.end_n1 if b_idx == span.end_batch else n1_blocks - 1
                for n1_idx in range(c_sn1, c_en1 + 1):
                    c_ss2 = span.start_s2 if (b_idx == span.start_batch and n1_idx == span.start_n1) else 0
                    c_es2 = span.end_s2 if (b_idx == span.end_batch and n1_idx == span.end_n1) else k_blocks
                    if c_es2 > c_ss2:
                        row_owners[(b_idx, n1_idx, 0)] = row_owners.get((b_idx, n1_idx, 0), 0) + 1
                    for s2_idx in range(c_ss2, c_es2):
                        seen.append((b_idx, n1_idx, 0, s2_idx))
        assert len(seen) == plan.total_blocks
        assert len(set(seen)) == plan.total_blocks
        assert sum(span.s2_blocks for span in plan.core_spans) == plan.total_blocks
        expected_split_keys = {k for k, cnt in row_owners.items() if cnt > 1}
        actual_split_keys = {(n.batch_idx, n.n1_idx, n.s1_idx) for n in plan.split_nodes}
        assert actual_split_keys == expected_split_keys


@pytest.mark.parametrize("kv_layout", ("PA_BSND", "PA_NZ"))
@pytest.mark.parametrize("group", (1, 2, 4, 8, 16, 32, 64, 128))
def test_arch22_d256_g_sweep_conserves_exact_1x_kv_reads(
    kv_layout: StorageFormat, group: int,
) -> None:
    """Across G=1..128, PA_BSND and PA_NZ read each active K/V span exactly 1x (never Gx)."""
    hw_a3 = resolve_hardware_env(_A3)
    kv_heads = 1 if group >= 32 else 4
    kv_len = 131080 if group in {1, 8, 128} else 4096
    op = _fia_op(
        sequences=((1, kv_len),),
        num_q_heads=group * kv_heads,
        num_kv_heads=kv_heads,
        head_dim=256,
        kv_layout=kv_layout,
    )
    prog, _, _ = _eval(op, hw_a3)
    expected_kv_bytes = kv_len * kv_heads * (256 + 256) * 2
    assert _kv_hbm_read_bytes(prog) == expected_kv_bytes
    assert prog.useful_flops.value == (("bf16", 2 * kv_len * (group * kv_heads) * (256 + 256)),)
    assert _aic_owners(prog) > kv_heads


@pytest.mark.parametrize("q_len,kv_len,expect_fd", (
    (1, 1023, False),
    (1, 1024, True),
    (1, 4097, True),
    (1, 131080, True),
    (16, 4096, True),
    (16, 131080, True),
    (17, 4096, False),
))
def test_arch22_d256_q_and_l_sweep_tail_page_and_1x_kv(
    q_len: int, kv_len: int, expect_fd: bool,
) -> None:
    """Verify Q=1/16/17, L=1023/1024/4097/131080 tail-page reads and FD activation on A3."""
    hw_a3 = resolve_hardware_env(_A3)
    kv_heads, group = 2, 8
    op = _fia_op(
        sequences=((q_len, kv_len),),
        num_q_heads=kv_heads * group,
        num_kv_heads=kv_heads,
        head_dim=256,
        kv_layout="PA_BSND",
    )
    prog, _, _ = _eval(op, hw_a3)
    stages = {st.stage_id for st, _ in prog.stage_runs()}
    assert ("flashdecode_partials_write" in stages) is expect_fd
    assert ("flashdecode_merge" in stages) is expect_fd
    expected_kv_bytes = kv_len * kv_heads * (256 + 256) * 2
    if q_len * group <= ARCH22_FAI_FD_Q_TILE:
        assert _kv_hbm_read_bytes(prog) == expected_kv_bytes
    assert prog.useful_flops.value == (
        ("bf16", 2 * (q_len * (2 * kv_len - q_len + 1) // 2) * (kv_heads * group) * (256 + 256)),
    )


def test_arch22_fai_fd_partial_only_merge_workspace_and_window_sink_veto() -> None:
    """Partial merge + workspace apply ONLY to actually-split rows; window/sink stay non-FD."""
    hw_a3 = resolve_hardware_env(_A3)

    # Case 1: B=1, Nkv=4, L=1024 -> bestCore=4 assigns 1 whole row per core -> 0 split nodes!
    prog_unsplit, _, _ = _eval(
        _fia_op(sequences=((1, 1024),), num_q_heads=32, num_kv_heads=4, head_dim=256), hw_a3,
    )
    unsplit_stages = {st.stage_id for st, _ in prog_unsplit.stage_runs()}
    assert _aic_owners(prog_unsplit) == 4
    assert "flashdecode_partials_write" not in unsplit_stages
    assert "flashdecode_merge" not in unsplit_stages
    assert _kv_hbm_read_bytes(prog_unsplit) == 1024 * 4 * 512 * 2

    # Case 2: B=1, Nkv=2, L=1024 -> 3 cores: N1=0 whole on Core 0, N1=1 split on Cores 1 & 2.
    prog_partial, _, _ = _eval(
        _fia_op(sequences=((1, 1024),), num_q_heads=16, num_kv_heads=2, head_dim=256), hw_a3,
    )
    partial_stages = {st.stage_id: st for st, _ in prog_partial.stage_runs()}
    assert _aic_owners(prog_partial) == 3
    assert "flashdecode_partials_write" in partial_stages
    # Only the 1 split row (8 heads x 2 participating shards = 16 partial rows) writes splitO + splitLse.
    expected_partial_bytes = 16 * (256 + 1) * 4
    assert partial_stages["flashdecode_partials_write"].hbm_accesses[0].logical_bytes == expected_partial_bytes
    merge_aivs = next(pl.units for pl in partial_stages["flashdecode_merge"].placement if pl.pipe == "aiv")
    assert len(merge_aivs) == 2

    # Case 3: Heterogeneous batch ((1, 1024), (1, 8192)) -> only split rows publish partials.
    het_plan = plan_arch22_fai_fd(sequences=((1, 1024), (1, 8192)), num_heads=16, num_kv_heads=2, aic_count=24)
    assert all(node.batch_idx == 1 for node in het_plan.split_nodes)
    assert het_plan.partial_rows < (het_plan.used_cores * 16)

    # Case 4: L=4096 (16 MiB KV <= 192 MiB L2) keeps partials in L2; L=131080 (512 MiB > L2) spills partials
    # while FAInferTiling 128x512 base workspace (~63 MiB) stays L2-resident.
    prog_4k, _, _ = _eval(_fia_op(sequences=((1, 4096),), num_q_heads=32, num_kv_heads=4, head_dim=256), hw_a3)
    st_4k = {st.stage_id: st for st, _ in prog_4k.stage_runs()}
    assert st_4k["flashdecode_partials_write"].work.hbm_write_bytes == 0
    assert st_4k["flashdecode_partials_read"].work.hbm_read_bytes == 0

    prog_128k, _, _ = _eval(_fia_op(sequences=((1, 131080),), num_q_heads=32, num_kv_heads=4, head_dim=256), hw_a3)
    st_128k = {st.stage_id: st for st, _ in prog_128k.stage_runs()}
    assert _aic_owners(prog_128k) == 24
    assert st_128k["flashdecode_partials_write"].work.hbm_write_bytes > 0
    assert st_128k["flashdecode_partials_read"].work.hbm_read_bytes > 0
    assert st_128k["s2_decode_stream"].work.hbm_write_bytes == 0
    assert _kv_hbm_read_bytes(prog_128k) == 131080 * 4 * 512 * 2

    # Case 5: Window, sinks, pse_shift (full mask), sparse_mode=1 all disable FD on D=256.
    for kw in (
        {"window_size": 512},
        {"sinks": True},
        {"has_pse_shift": True},
        {"sparse_mode": 1},
    ):
        prog_v, _, _ = _eval(_fia_op(sequences=((1, 4096),), head_dim=256, **kw), hw_a3)
        st_v = {st.stage_id for st, _ in prog_v.stage_runs()}
        assert "flashdecode_partials_write" not in st_v, kw
        assert _aic_owners(prog_v) == 4, kw
    prog_win, _, _ = _eval(_fia_op(sequences=((1, 4096),), head_dim=256, window_size=512), hw_a3)
    assert _kv_hbm_read_bytes(prog_win) == 512 * 4 * 512 * 2


def test_p01_strided_kv_rate_applies_to_strided_pa_layouts() -> None:
    """Verify sealed P01 strided_cold_surface caps strided PA_BSND/PA_BBND while PA_NZ stays full rate."""
    hw_a3 = resolve_hardware_env(_A3)
    hw_a5 = resolve_hardware_env(_A5)
    for hw, dim in ((hw_a3, 128), (hw_a3, 256), (hw_a5, 128)):
        full_rate = hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value
        row_bytes = dim * 2
        stride_4h = 4 * row_bytes
        strided_p01 = _strided_kv_rate(hw, row_bytes, stride_4h)
        assert strided_p01 is not None
        # Multi-head PA_BSND and PA_BBND obey sealed P01 strided_cold_surface rather than uncalibrated full_rate.
        for strided_layout in ("PA_BSND", "PA_BBND"):
            prog_strided, _, _ = _eval(
                _fia_op(
                    sequences=((1, 16384),), num_q_heads=32, num_kv_heads=4,
                    head_dim=dim, kv_layout=strided_layout,
                ),
                hw,
            )
            owners_strided = _aic_owners(prog_strided)
            expected_strided = min(full_rate, strided_p01, hw.cold_aic_hbm_bw(owners_strided).value)
            assert _kv_hbm_rate_bps(prog_strided) == pytest.approx(expected_strided)
        # Contiguous per-head PA_NZ keeps full P01 read rate bounded by active AIC HBM BW.
        prog_nz, _, _ = _eval(
            _fia_op(sequences=((1, 16384),), num_q_heads=32, num_kv_heads=4, head_dim=dim, kv_layout="PA_NZ"),
            hw,
        )
        owners_nz = _aic_owners(prog_nz)
        expected_full = min(full_rate, hw.cold_aic_hbm_bw(owners_nz).value)
        assert _kv_hbm_rate_bps(prog_nz) == pytest.approx(expected_full)
        assert strided_p01 < expected_full

    # Single-head strided affine view matches P01 strided_cold_surface at (256, 1024).
    single_view = BitAffineLayout("kv_single", 16384 * 1024, 128, 0, (16384, 128), (8192, 16), 16, DTypeCode.BF16)
    prog_single, _, _ = _eval(
        _fia_op(
            sequences=((1, 16384),), num_q_heads=8, num_kv_heads=1, head_dim=128,
            kv_layout="PA_BSND", kv_affine_view=single_view,
        ),
        hw_a3,
    )
    owners_1h = _aic_owners(prog_single)
    p01_256_1024 = _strided_kv_rate(hw_a3, 256, 1024)
    assert p01_256_1024 is not None
    assert _kv_hbm_rate_bps(prog_single) == pytest.approx(
        min(hw_a3.cold_aic_hbm_bw(owners_1h).value, p01_256_1024),
    )

    # Multi-head with explicit inter-head padding (row=256, stride=2048) obeys P01 strided_cold_surface (256, 2048).
    padded_view = BitAffineLayout(
        "kv_pad", 128 * 128 * 2048, 128, 0, (128, 128, 4, 128), (128 * 16384, 16384, 4096, 16), 16, DTypeCode.BF16,
    )
    prog_padded, _, _ = _eval(
        _fia_op(
            sequences=((1, 16384),), num_q_heads=32, num_kv_heads=4, head_dim=128,
            kv_layout="PA_BSND", kv_affine_view=padded_view,
        ),
        hw_a3,
    )
    a3_full = hw_a3.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value
    p01_256_2048 = _strided_kv_rate(hw_a3, 256, 2048)
    assert p01_256_2048 is not None
    assert _kv_hbm_rate_bps(prog_padded) == pytest.approx(
        min(a3_full, p01_256_2048, hw_a3.cold_aic_hbm_bw(_aic_owners(prog_padded)).value),
    )

    # Multi-head restricted to 1 active AIC (owners==1) is bounded by min(1-AIC BW, P01 strided rate).
    prog_1aic, _, _ = _eval(
        _fia_op(
            sequences=((1, 4096),), num_q_heads=32, num_kv_heads=4, head_dim=128,
            kv_layout="PA_BSND", aic_partition=(0,), aiv_partition=(0, 1),
        ),
        hw_a3,
    )
    assert _aic_owners(prog_1aic) == 1
    assert _kv_hbm_rate_bps(prog_1aic) == pytest.approx(
        min(a3_full, p01_256_1024, hw_a3.cold_aic_hbm_bw(1).value),
    )


def test_a5_mxfp8_fp8_sfa_ssa_invariance() -> None:
    """Confirm A5 MXFP8/FP8 KV physics, Arch35 routing, and SSA window semantics remain untouched."""
    hw_a5 = resolve_hardware_env(_A5)
    arch_a5 = hw_a5.microarch.value

    # A5 MXFP8 KV: E8M0 512B burst scale load, antiquant ops, UB peak, SplitDequant FD.
    prog_mx, dur_mx, _ = _eval(
        _fia_op(
            sequences=((1, 4096),), num_q_heads=32, num_kv_heads=4, head_dim=128,
            page_size=64, kv_layout="PA_BSND", kv_dtype=DTypeCode.MXFP8, with_e8m0_scales=True,
        ),
        hw_a5,
    )
    prog_fp8, dur_fp8, _ = _eval(
        _fia_op(
            sequences=((1, 4096),), num_q_heads=32, num_kv_heads=4, head_dim=128,
            page_size=64, kv_layout="PA_BSND", kv_dtype=DTypeCode.FP8_E4M3,
        ),
        hw_a5,
    )
    st_mx = {st.stage_id: st for st, _ in prog_mx.stage_runs()}
    assert _aic_owners(prog_mx) == 32
    assert "key_scale_load" in st_mx and "value_scale_load" in st_mx
    assert "flashdecode_partials_write" in st_mx and "flashdecode_sync" in st_mx
    assert st_mx["key_scale_load"].hbm_accesses[0].sector_bytes == 512
    assert st_mx["key_scale_load"].hbm_accesses[0].aligned_bytes == 2 * (4096 * 4 * 4)
    k_elems = 4096 * 4 * 128
    assert st_mx["key_antiquant"].work.total_aiv_ops == 3 * k_elems + 3 * (k_elems // 32)
    assert 0 < prog_mx.memory_delta.ub_peak_bytes <= arch_a5.ub_bytes
    assert dur_mx > dur_fp8

    # Arch35 D=256 tiling never invokes Arch22 FAI FD plan.
    t_a5_d256 = resolve_arch35_fia_gqa_tiling(
        sequences=((1, 4096),), num_heads=32, num_kv_heads=4, head_dim=256, v_head_dim=256,
        block_size=128, paged=True, aic_count=32, l2_bytes=arch_a5.l2_bytes,
        causal=True, window=0, sinks=False, antiquant=False, mxfp8=False,
        qfa_merge=False, dtype="bf16", layout="TND", is_decode=True,
    )
    assert t_a5_d256.fai_fd_plan is None
    assert t_a5_d256.used_cores == 4 and not t_a5_d256.fd_enabled

    # SSA / SWA window and active-row semantics stay exact.
    contract_swa = AttentionContract(
        query_tokens=8, num_heads=32, num_kv_heads=4, head_dim=256, v_head_dim=256,
        sequences=((8, 4096),), phase="decode", causal=True, window_size=512,
        kv_layout="PA_BLK_BSND",
    )
    assert contract_swa.total_row_counts() == 8 * 512
    assert contract_swa.max_row_count() == 512
    prog_a5_swa, _, _ = _eval(
        _fia_op(sequences=((1, 4096),), num_q_heads=32, num_kv_heads=4, head_dim=128, window_size=512),
        hw_a5,
    )
    assert _aic_owners(prog_a5_swa) == 4
    assert _kv_hbm_read_bytes(prog_a5_swa) == 512 * 4 * 256 * 2
    assert prog_a5_swa.useful_flops.value == (("bf16", 2 * 512 * 32 * 256),)

    # Non-causal SSA symmetric window active-row invariance.
    contract_sym = replace(contract_swa, causal=False, sequences=((4, 100),), query_tokens=4, window_size=10)
    assert list(contract_sym.row_counts()) == [13, 12, 11, 10]
    assert contract_sym.total_row_counts() == 46
