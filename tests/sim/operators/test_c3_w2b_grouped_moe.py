# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 2B whitebox physics tests for grouped MoE MSD, cold AIC BW, P09 cast, FP8 128x128, and panel pipelining."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.lowering.physical_inputs import _arch22_w4a8_grouped_bias_ports
from mindie_agent.sim.ir import DTypeCode, ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_linkage import ScalePlane, TensorPortContract
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram
from mindie_agent.sim.ir.leaf_specs import GroupedMatrixParams, MatrixKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_enums import AccessDirection
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.grouped_moe.leaf import GROUPED_MOE_DESCRIPTOR
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig
from tests.sim._support.modes import ObservedStage

_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"


def _simulate(
    sku: str,
    spec: MatrixKernelSpec,
    rows: tuple[int, ...],
    *,
    ports: tuple[TensorPortContract, ...] = (),
    symbol: str = symbols.GroupedMatmulV4,
    expansion: tuple[str, ...] = ("GroupedMatmul",),
) -> tuple[LeafExecutionProgram, float]:
    bound = replace(spec, m=sum(rows), grouped=Slot.of(GroupedMatrixParams(group_rows=rows)))
    abi = ResolvedAbiCapability(
        "grouped_gemm",
        symbol,
        True,
        EMPTY_SLOT,
        "aclnn",
        "caller",
        EMPTY_SLOT,
        device_kernel_expansion=expansion,
    )
    op = PhysicalKernelOp(
        (0, 0, 0, "gmm"),
        ("gmm",),
        "grouped_moe",
        abi,
        (),
        (),
        bound,
        0,
        EMPTY_SLOT,
        0,
        "eager",
        (),
        (),
        input_ports=ports,
    )
    hw = resolve_hardware_env(sku)
    leaf = GROUPED_MOE_DESCRIPTOR.kernel.build_program(op, hw)
    engine = _typed_engine(hw, (op,))
    done = lower_leaf_program(leaf, hw).start(engine, "grouped", engine.submit("ready"))
    engine.advance()
    assert done.time is not None and done.time > 0.0
    duration_us = done.time * 1_000.0
    assert leaf.lineage.theoretical_bound.l_star_us <= duration_us + 1e-9
    return leaf, duration_us


def test_a3_w4a8_non_fused_gmm2_uses_msd_with_nonempty_bias_and_skips_empty_experts() -> None:
    spec = MatrixKernelSpec(
        variant="grouped_gemm",
        n=7168,
        k=2048,
        dtype_a=DTypeCode.INT8,
        dtype_b=DTypeCode.INT4,
        compute_dtype=DTypeCode.INT8,
        output_dtype=DTypeCode.BF16,
        activation_scale_format=DTypeCode.FP32,
        weight_scale_format=DTypeCode.FP32,
    )
    rows: tuple[int, ...] = (1, 1, *(0 for _ in range(30)))
    bias_port = TensorPortContract("bias", "ND", DTypeCode.FP32, (2, 7168), (32, 7168), 2 * 7168 * 4, 32 * 7168 * 4)
    act_scale_port = TensorPortContract("activation_scales", "ND", DTypeCode.FP32, (2,), (2,), 8, 8)
    msd_leaf, msd_us = _simulate(_A3, spec, rows, ports=(bias_port, act_scale_port))
    unpacked_leaf, unpacked_us = _simulate(_A3, spec, rows)

    msd_ids = [stage.stage_id for stage in msd_leaf.stages]
    assert "split_input" in msd_ids
    assert "unpack_bank" not in msd_ids
    assert ObservedStage.UNPACK_BANK.value in [stage.stage_id for stage in unpacked_leaf.stages]
    # The standalone S8S4 prepass sees the resident tensor. Its successor
    # reads the two live INT8 matrices irrespective of the empty expert count.
    elements = len(rows) * spec.n * spec.k
    unpack = next(s for s in unpacked_leaf.stages if s.stage_id == ObservedStage.UNPACK_BANK.value)
    assert [(a.direction, a.logical_bytes) for a in unpack.hbm_accesses] == [
        (AccessDirection.READ.value, elements // 2), (AccessDirection.WRITE.value, elements),
    ]
    compact, _ = _simulate(_A3, spec, (1, 1))
    extra = 30 * spec.n * spec.k
    # ScaleProcess visits every resident bank. The kernel unpacks UINT64
    # channel scales to BF16 before live experts reload their channels.
    channels = 30 * spec.n
    scales = next(s for s in unpacked_leaf.stages if s.stage_id == ObservedStage.UNPACK_CHANNEL_SCALES.value)
    assert [a.logical_bytes for a in scales.hbm_accesses] == [len(rows) * spec.n * b for b in (8, 2)]
    assert unpacked_leaf.total_work.hbm_read_bytes - compact.total_work.hbm_read_bytes == extra // 2 + 30 * 8 + channels * 8
    assert unpacked_leaf.total_work.hbm_write_bytes - compact.total_work.hbm_write_bytes == extra + channels * 2
    assert unpacked_leaf.total_work.total_aic_flops == compact.total_work.total_aic_flops
    assert msd_leaf.total_work.hbm_read_bytes < unpacked_leaf.total_work.hbm_read_bytes
    assert msd_us < unpacked_us
    # Non-fused A3 MSD reads activation_scales during reload_partials for scale conservation.
    scale_reads = sum(
        access.logical_bytes
        for stage in msd_leaf.stages
        for access in stage.hbm_accesses
        if access.direction == "read"
        and access.operand_port.present
        and access.operand_port.value.value == "activation_scales"
    )
    assert scale_reads == 2 * 4

    # K > 18432 violates Arch22 MSD UB ceiling and must fall back to unpack_bank.
    wide_k_leaf, _ = _simulate(_A3, replace(spec, k=18496), (1, 0), ports=(bias_port,))
    assert "unpack_bank" in [stage.stage_id for stage in wide_k_leaf.stages]

    # Producer emits explicit FP32 bias port for Arch22 W4A8 grouped_gemm and skips A5.
    node = LogicalOpNode(
        op_id="l0.expert_down",
        semantic_kind="grouped_gemm",
        layer_idx=0,
        role="decode",
        logical_inputs=(),
        logical_outputs=(),
        data_deps=(),
        control_deps=(),
        quant_role="moe_routed",
    )
    w_sig = OperandPortSig("w", "int4", "FRACTAL_NZ", True, (32, 7168, 2048), "w4a8_int", (), "fp32", ())
    x_sig = OperandPortSig("x", "int8", "ND", False, (2, 2048), "per_token_int8", (), "fp32", ())
    a3_query = AbiQueryKey(
        soc_arch="A3", sku_id=_A3, abi_id="grouped_gemm", graph_motif="grouped_gemm",
        model_scope="target", draft_quant_mode="", pr_track="shipping", operands=(x_sig, w_sig), outputs=(),
        rank_placement="local", world_size=1, comm_group_id="", comm_domain_width=1, comm_dtype="",
        reduction_kind="", activation_kind="none", activation_params=(), has_bias=False,
        has_active_mask=False, dispatch_quant_mode=0, shared_experts_per_rank=0, top_k=2,
        moe_expert_num=32, qk_rope_head_dim=0, mla_variant="none", sfa_dcp_active=False, pcp_size=1,
        kv_cache_dtype="", has_kpool_indexer=False, dcp_size=1, is_act_and_mul=False,
        enabled_stack_passes=frozenset(), stack_or_cann_version="",
    )
    a5_query = replace(a3_query, soc_arch="A5", sku_id=_A5)
    grouped_spec = replace(spec, m=2, grouped=Slot.of(GroupedMatrixParams(group_rows=rows)))
    a3_ports = _arch22_w4a8_grouped_bias_ports(node, grouped_spec, a3_query)
    assert len(a3_ports) == 1
    assert a3_ports[0].port_name == "bias"
    assert a3_ports[0].dtype == DTypeCode.FP32
    assert a3_ports[0].logical_shape == (32, 7168)
    assert _arch22_w4a8_grouped_bias_ports(node, grouped_spec, a5_query) == ()


def test_aic_cold_hbm_bw_caps_a5_mx_and_a3_partial_core_reads() -> None:
    mx8 = MatrixKernelSpec(
        variant="grouped_gemm",
        n=7168,
        k=2048,
        dtype_a=DTypeCode.FP8_E4M3,
        dtype_b=DTypeCode.FP8_E4M3,
        compute_dtype=DTypeCode.MXFP8,
        output_dtype=DTypeCode.BF16,
        activation_scale_format=DTypeCode.FP8_E8M0,
        weight_scale_format=DTypeCode.FP8_E8M0,
    )
    hw_a5 = resolve_hardware_env(_A5)
    mx8_rows: tuple[int, ...] = (*(1 for _ in range(16)), *(0 for _ in range(16)))
    leaf_a5, us_a5 = _simulate(_A5, mx8, mx8_rows)
    load_a5 = next(stage for stage in leaf_a5.stages if stage.stage_id == "load")
    hbm_caps_a5 = [cap.max_rate for cap in load_a5.caps if cap.pipe == "hbm_r"]
    assert hbm_caps_a5 == [pytest.approx(hw_a5.cold_aic_hbm_bw(32).value / 1_000.0)]
    eff_bw_a5_gbps = leaf_a5.total_work.hbm_read_bytes / us_a5 / 1_000.0
    assert eff_bw_a5_gbps <= hw_a5.cold_aic_hbm_bw(32).value / 1e9 + 5.0

    # A3 partial-core active MoE (4 AICs) must be capped at P01 cold_aic_hbm_bw(4).
    hw_a3 = resolve_hardware_env(_A3)
    bf16 = MatrixKernelSpec(
        variant="grouped_gemm",
        n=1024,
        k=2048,
        dtype_a=DTypeCode.BF16,
        dtype_b=DTypeCode.BF16,
        compute_dtype=DTypeCode.BF16,
        output_dtype=DTypeCode.BF16,
    )
    leaf_a3, us_a3 = _simulate(_A3, bf16, (1,))
    load_a3 = next(stage for stage in leaf_a3.stages if stage.stage_id == "load")
    active_aic = len({u for p in load_a3.placement if p.pipe == "mte2_aic" for u in p.units})
    assert active_aic == 4
    hbm_caps_a3 = [cap.max_rate for cap in load_a3.caps if cap.pipe == "hbm_r"]
    assert hbm_caps_a3 == [pytest.approx(hw_a3.cold_aic_hbm_bw(4).value / 1_000.0)]
    assert us_a3 >= leaf_a3.total_work.hbm_read_bytes / (hw_a3.cold_aic_hbm_bw(4).value / 1e6)


def test_a5_w4a8_mxfp4_unpack_uses_p09_simd_cast_rate() -> None:
    mx8 = MatrixKernelSpec(
        variant="grouped_gemm",
        n=7168,
        k=2048,
        dtype_a=DTypeCode.FP8_E4M3,
        dtype_b=DTypeCode.FP4_E2M1,
        compute_dtype=DTypeCode.MXFP8,
        output_dtype=DTypeCode.BF16,
        activation_scale_format=DTypeCode.FP8_E8M0,
        weight_scale_format=DTypeCode.FP8_E8M0,
    )
    mx4 = replace(mx8, dtype_a=DTypeCode.FP4_E2M1, compute_dtype=DTypeCode.MXFP4)
    rows: tuple[int, ...] = (1, 1, *(0 for _ in range(30)))
    leaf_w4a8, us_w4a8 = _simulate(_A5, mx8, rows)
    leaf_aligned, us_aligned = _simulate(_A5, mx8, rows, expansion=("Aligned",))
    _, us_mx4 = _simulate(_A5, mx4, rows)

    cast_bytes = sum(t.amount for t in leaf_w4a8.total_work.extended if t.pipe == "ub_write_bytes")
    assert cast_bytes == 2 * mx8.n * mx8.k
    # P09 256B/cyc cast keeps unpack hidden behind cold HBM fetch on 64 AIVs.
    assert us_w4a8 < us_mx4 * 1.15
    assert us_aligned < 12.0
    unpack_stage = next(stage for stage in leaf_aligned.stages if stage.stage_id == "unpack_weight")
    assert any(cap.pipe == "ub_write_bytes" for cap in unpack_stage.caps)


def test_a5_fp8_128x128_grouped_emits_pipelined_k_group_dequant_and_full_fixpipe_in() -> None:
    m, n, k, banks = 4096, 7168, 2048, 32
    f8, f32 = DTypeCode.FP8_E4M3, DTypeCode.FP32
    a_scale_bytes = m * (k // 128) * 4
    w_scale_bytes = (n // 128) * (k // 128) * 4
    payload = TensorPortContract(
        "payload", "ND", f8, (m, k), (m, k), m * k, m * k,
        ScalePlane("per_token_fp32", f32, "", (m, k // 128), a_scale_bytes, 128),
    )
    act_scales = TensorPortContract("activation_scales", "ND", f32, (m, k // 128), (m, k // 128), a_scale_bytes, a_scale_bytes)
    weight = TensorPortContract(
        "weight", "ND", f8, (banks, n, k), (banks, n, k), banks * n * k, banks * n * k,
        ScalePlane("per_channel_fp32", f32, "block2d", (banks, n // 128, k // 128), banks * w_scale_bytes, 128),
    )
    spec = MatrixKernelSpec(
        variant="grouped_gemm",
        n=n,
        k=k,
        dtype_a=f8,
        dtype_b=f8,
        compute_dtype=f8,
        output_dtype=DTypeCode.BF16,
        activation_scale_format=f32,
        weight_scale_format=f32,
    )
    leaf, duration_us = _simulate(_A5, spec, (128,) * banks, ports=(payload, act_scales, weight))
    k_groups = k // 128
    assert leaf.total_work.fixpipe_bytes == m * n * 4 * k_groups
    assert leaf.total_work.total_aiv_ops == 2 * m * n * k_groups
    fix_stages = [stage for stage in leaf.stages if stage.stage_id == "fixpipe_to_ub" or stage.stage_id.startswith("fixpipe_to_ub_")]
    assert [stage.stage_id for stage in fix_stages] == ["fixpipe_to_ub", "fixpipe_to_ub_steady", "fixpipe_to_ub_tail"]
    assert sum(repeats for _, repeats in leaf.stage_runs()) <= 24
    hw_a5 = resolve_hardware_env(_A5)
    in_rate = hw_a5.primitive_band("P03_fixpipe", "fixpipe_in_bytes_per_s_per_aic").value
    out_rate = hw_a5.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic").value
    expected_fix_cap = in_rate * 32 / 1_000.0
    assert any(cap.pipe == "fixpipe" and cap.max_rate == pytest.approx(expected_fix_cap) for cap in fix_stages[0].caps)
    assert sum(stage.work.fixpipe_bytes for stage in fix_stages) == pytest.approx(m * n * 4 * k_groups * (out_rate / in_rate))
    assert sum(stage.work.total_aic_flops for stage, reps in leaf.stage_runs() for _ in range(reps)) == leaf.total_work.total_aic_flops
    assert sum(stage.work.total_aiv_ops for stage, reps in leaf.stage_runs() for _ in range(reps)) == leaf.total_work.total_aiv_ops
    assert sum(stage.work.mte1_bytes for stage, reps in leaf.stage_runs() for _ in range(reps)) == leaf.total_work.mte1_bytes
    assert sum(a.miss_bytes for stage in leaf.stages for a in stage.hbm_accesses if a.direction == "read") == leaf.total_work.hbm_read_bytes
    assert sum(a.miss_bytes for stage in leaf.stages for a in stage.hbm_accesses if a.direction == "write") == leaf.total_work.hbm_write_bytes
    # Pipelined overlap with full fixpipe_in rate stays well below serial sum.
    assert 250.0 < duration_us < 400.0


def test_routed_grouped_w8a8_and_a3_bf16_use_panel_pipeline_overlap() -> None:
    w8 = MatrixKernelSpec(
        variant="grouped_gemm",
        n=7168,
        k=2048,
        dtype_a=DTypeCode.INT8,
        dtype_b=DTypeCode.INT8,
        compute_dtype=DTypeCode.INT8,
        output_dtype=DTypeCode.BF16,
        activation_scale_format=DTypeCode.FP32,
        weight_scale_format=DTypeCode.FP32,
    )
    rows = (128,) * 32
    a5_leaf, a5_us = _simulate(_A5, w8, rows)
    a3_leaf, a3_us = _simulate(_A3, w8, rows)
    assert len([s for s in a5_leaf.stages if s.stage_id == "load" or s.stage_id.startswith("load_")]) > 1
    assert len([s for s in a3_leaf.stages if s.stage_id == "load" or s.stage_id.startswith("load_")]) > 1
    # Overlapping load || cube removes the 100% serial penalty (prior A5 ~343us, A3 ~956us).
    assert a5_us < 310.0
    assert a3_us < 840.0

    bf16 = MatrixKernelSpec(
        variant="grouped_gemm",
        n=2048,
        k=2048,
        dtype_a=DTypeCode.BF16,
        dtype_b=DTypeCode.BF16,
        compute_dtype=DTypeCode.BF16,
        output_dtype=DTypeCode.BF16,
    )
    a3_bf16, _ = _simulate(_A3, bf16, (64, 64))
    assert len([s for s in a3_bf16.stages if s.stage_id == "load" or s.stage_id.startswith("load_")]) > 1


def test_s8s4_unpack_charges_int4_and_int8_nz_tails_independently() -> None:
    # [17, 65] spans two 16-row slabs. C0 is 64 packed INT4 values,
    # whereas the unpacked INT8 destination uses C0=32.
    spec = MatrixKernelSpec(
        variant="grouped_gemm", n=17, k=65,
        dtype_a=DTypeCode.INT8, dtype_b=DTypeCode.INT4,
        compute_dtype=DTypeCode.INT8, output_dtype=DTypeCode.BF16,
        layout_b="FRACTAL_NZ", transpose_b=True,
    )
    program, _ = _simulate(_A3, spec, (1, 0))
    unpack = next(s for s in program.stages if s.stage_id == ObservedStage.UNPACK_BANK.value)
    assert [a.logical_bytes for a in unpack.hbm_accesses] == [2 * 32 * 128 // 2, 2 * 32 * 96]
    assert program.memory_delta.workspace_peak_bytes >= 2 * 32 * 96
