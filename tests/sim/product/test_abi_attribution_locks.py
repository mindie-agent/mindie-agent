# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Multi-operand ABI port projection, DSL view semantics, honest provenance, and waterline locks.

[Role] Lock canonical multi-operand ``AbiQueryKey`` port projection across
  ``abi_attribution.py`` and ``framework_solver.py`` via ``ResolvedLayerGeometry``,
  forward native GDN (``project_native_gdn_ports``) and DispatchV2/V3
  (``project_native_dispatch_ports``) projectors, FP4 frontend reshard width
  preservation, tri-state ``RequestView`` / L0 ``commit_tokens_for_view``
  semantics across all 6 DSL region builders, full-occurrence provenance diffing,
  and unconditional waterline validation and conservation.
[Invariants] Zero model-name/SKU literals outside ``tests/_support/axes.py``;
  pure deterministic CPU execution; zero mutation of sealed ABI catalogs.
[Timeouts & Locks] In-memory Tier 0 execution (< 5s); no locks or device contexts.
[Side-Effect Policy] Read-only over packaged ABI catalogs and synthetic scenarios.
"""
from __future__ import annotations

from types import SimpleNamespace
import pytest

from _support.axes import GEN3_SKU, GEN5_DT_SKU
from _support.hardware import machine as ascend_machine
from mindie_agent.sim.backends.abi_registry import ProbedAbiRegistry, _matches_joint_io_signature, default_abi_registry, default_sku_for_arch
from mindie_agent.sim.optimization.abi_attribution import (
    UNRESOLVED_LADDER_TAIL_REGION_ID, WitnessAttributionStep, attribute_ladder_witness_gains,
    attribute_witness_gains, build_abi_query_key_for_boundary, classify_abi_query,
    compute_unmapped_global_residual_ns, verify_attribution_conservation,
)
from mindie_agent.sim.optimization.framework_solver import _admit_framework_fuse_region, _diff_winning_ops
from mindie_agent.sim.optimization.ladder import OrderedTelescopeStep
from mindie_agent.sim.prediction.frontend.body import _derive_pp_link_bytes, _derive_tp_allgather_link_bytes
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    CANN_GDN_ABI, RECURRENT_GDN_ABI, LinearAttentionContract, project_native_gdn_ports,
)
from mindie_agent.sim.prediction.operators.mc2.common import dispatch_row_layout
from mindie_agent.sim.rewrite.schema import Edit, FuseRegion, KernelBoundary, OpRef, RewritePlan, SelectTemplate
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.model import LayerPlan, MlaSpec, ModelSpec
from mindie_agent.sim.schema.operators import KernelBinding, OpSpec, TensorPrecisionABI
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.scenario import DualTrackBoundSummary, resolve_layer_geometry
from mindie_agent.sim.schema.stack import RuntimeQuantPlan
from mindie_agent.sim.schema.step import OperatorSequenceRow, OpOccurrence, StepEvaluation, StepRequest
from mindie_agent.sim.schema.subgraphs import SemanticRegion, StateSlotRef
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.templates.dsl_catalog import (
    build_commit_recurrent_kda_problem_from_region, build_flash_kda_problem_from_region,
    build_mega_recurrent_kda_problem_from_region, build_mla_prolog_problem_from_region,
    build_mqsmla_problem_from_region, build_qsli_problem_from_region, resolve_step_request_views,
)

pytestmark = pytest.mark.tier0

AGMM_M_FULL, AGMM_M_LOCAL, AGMM_K_VALID, AGMM_K_TOO_SMALL, AGMM_N = 64, 32, 512, 128, 1024
TP_WS, EP_WS, MOE_EXPERTS, MOE_TOPK, MOE_HIDDEN, MOE_INTER, MOE_TOKENS = 2, 8, 64, 8, 2048, 1024, 16
MLA_HEADS, MLA_LATENT, MLA_NOPE, MLA_ROPE, LINEAR_HEADS, LINEAR_DIM = 16, 512, 128, 64, 8, 128
VOCAB_SIZE, MEGA_HIDDEN, MEGA_HEADS, MEGA_TP, QSLI_TOPK, ROLLBACK_DEPTH = 32_768, 7168, 96, 4, 128, 4
T_SIM_NS, MID_STAGE_NS, WY_STAGE_NS, UNMERGE_STAGE_NS, U_FUSED_NS, L_GLOBAL_NS = 10_000, 7_500, 6_000, 5_400, 5_000, 4_000
SYN_L_CUR_SHIP_NS, SYN_L_CUR_FUSED_NS, SYN_U_CUR_NS, SYN_U_FUSED_NS, SYN_L_GLOBAL_NS, SYN_T_SIM_NS = 70, 65, 90, 80, 60, 100
WATERLINE_BELOW_NS, SCHED_GAIN_NS, MX_BLOCK, FP8_BLOCK = 90, 10, 32, 128
SEQ_START_0_MS, SEQ_END_0_MS, SEQ_END_1_MS, SEQ_END_2_MS, SEQ_END_3_MS, STEP_SPAN_MS = 0.0, 0.001, 0.007, 0.009, 0.013, 0.01
EXPECTED_MEGAMOE_IN_PORTS, EXPECTED_DISPATCH_OUT_PORTS, EXPECTED_COMBINE_IN_PORTS, EXPECTED_W4_SCALE_IDX = 6, 7, 5, 3
EXPECTED_GDN_CHUNK_IN, EXPECTED_GDN_REC_IN, EXPECTED_DISPATCH_MX_IN = 6, 7, 3
DISPATCH_MODE_INT8, DISPATCH_MODE_MXFP8 = 2, 4


def _make_scenario(
    *, sku: str, arch: str, tp: int = 1, ep: int = 1, dp: int = 1,
    ops: tuple[OpSpec, ...] = (), gdn_state_dtype: str = "fp32",
) -> SimpleNamespace:
    parallel = ParallelSpec(tp=tp, ep=ep, dp=dp, pcp=1, dcp=1)
    runtime = Software(parallel=parallel)
    mla_spec = MlaSpec(
        q_lora_rank=MLA_LATENT, kv_lora_rank=MLA_LATENT, qk_nope_head_dim=MLA_NOPE,
        qk_rope_head_dim=MLA_ROPE, v_head_dim=MLA_NOPE, index_topk=QSLI_TOPK,
        index_head_dim=LINEAR_DIM, index_n_heads=LINEAR_HEADS,
    )
    layers = (
        LayerPlan(
            index=0, attention="mla", ffn="moe", num_heads=MLA_HEADS, num_kv_heads=1,
            head_dim=LINEAR_DIM, q_lora_rank=MLA_LATENT, kv_lora_rank=MLA_LATENT,
            qk_nope_head_dim=MLA_NOPE, qk_rope_head_dim=MLA_ROPE, v_head_dim=MLA_NOPE,
            intermediate_size=MOE_INTER, moe_intermediate_size=MOE_INTER,
            num_experts=MOE_EXPERTS, top_k=MOE_TOPK, num_shared_experts=0,
            index_heads=LINEAR_HEADS, index_dim=LINEAR_DIM, index_topk=QSLI_TOPK,
        ),
        LayerPlan(
            index=1, attention="gdn", ffn="moe", num_heads=MLA_HEADS, num_kv_heads=1,
            head_dim=LINEAR_DIM, intermediate_size=MOE_INTER, moe_intermediate_size=MOE_INTER,
            num_experts=MOE_EXPERTS, top_k=MOE_TOPK, num_shared_experts=0,
            linear_key_heads=LINEAR_HEADS, linear_value_heads=LINEAR_HEADS,
            linear_key_head_dim=LINEAR_DIM, linear_head_dim=LINEAR_DIM,
            recurrent_state_dtype=gdn_state_dtype,
        ),
    )
    model = ModelSpec(
        name="synthetic-hybrid-moe", layers=len(layers), hidden_size=MOE_HIDDEN,
        num_heads=MLA_HEADS, head_dim=LINEAR_DIM, intermediate_size=MOE_INTER,
        vocab_size=VOCAB_SIZE, attention="mla", ffn="moe", num_kv_heads=1,
        num_experts=MOE_EXPERTS, top_k=MOE_TOPK, moe_intermediate_size=MOE_INTER,
        num_shared_experts=0, mla=mla_spec, layer_plans=layers,
    )
    hw = (
        ascend_machine(sku, num_devices=max(1, tp, ep, dp))
        if arch in {"A2", "A3", "A5"}
        else Hardware(name=sku, dies=(), arch_family=arch, ranks_per_node=EP_WS, sku=sku)
    )
    return SimpleNamespace(
        case=SimpleNamespace(machine=hw, model=model, runtime=runtime),
        atomic_step=SimpleNamespace(graph=SimpleNamespace(ranks=(SimpleNamespace(ops=ops),))),
        stack_lowering_plan=None,
    )


def _gemm_op(
    op_id: str, m: int, n: int, k: int, *, dtype: str = "bf16",
    precision_abi: TensorPrecisionABI | None = None, kernel_binding: KernelBinding | None = None,
    family: str = "gemm", layer: int = 0, metadata: tuple[tuple[str, object], ...] = (),
) -> OpSpec:
    return OpSpec(
        op_id, family, "prefill", 0, layer, ("r0",), (m, n, k), (m, n, k), (m, n, k), (m, n, k),
        dtype=dtype, flops=float(2 * m * n * k),
        precision_abi=precision_abi, kernel_binding=kernel_binding, metadata=metadata,
    )


def _dispatch_op(
    op_id: str, *, in_dt: str, payload_dt: str, quant_mode: str,
    input_scale_bytes: int = 0, extra_meta: tuple[tuple[str, object], ...] = (),
) -> OpSpec:
    layout = dispatch_row_layout(
        MOE_HIDDEN, input_dtype=in_dt, payload_dtype=payload_dt,
        quant_mode=quant_mode, input_scale_bytes=input_scale_bytes,
    )
    meta = (("row_layout", layout), ("source_tokens", MOE_TOKENS), ("moe_num_experts", MOE_EXPERTS), ("semantic_effects", ("moe_dispatch",)), *extra_meta)
    sh = (MOE_TOKENS, MOE_HIDDEN)
    return OpSpec(op_id, "moe_dispatch", "decode", 0, 0, ("r0",), sh, sh, sh, sh, dtype=in_dt, link_bytes=float(MOE_TOKENS * layout.packet_bytes), metadata=meta)


def test_multi_operand_collective_gemm_port_projection_and_framework_admission() -> None:
    """Multi-operand projector matches shipping collective/fused ABIs and admits F1 FuseRegions."""
    reg = default_abi_registry()
    ver, sku = reg.get_snapshot("A5").stack_or_cann_version, default_sku_for_arch("A5")
    mm = _gemm_op("mm", AGMM_M_FULL, AGMM_N, AGMM_K_VALID, dtype="bf16")
    scen = _make_scenario(sku=GEN5_DT_SKU, arch="A5", tp=TP_WS, ops=(mm,))
    ship_kb = KernelBinding(kernel_id="aclnnAllGatherMatmulV2", backend="HCCL/MC2", arch_family="A5", readiness="shipping")

    query = build_abi_query_key_for_boundary(
        soc_arch="A5", sku_id=sku, stack_version=ver, abi_id="aclnnAllGatherMatmulV2",
        target_ops=(mm,), scenario=scen, pr_track="shipping",
        enabled_passes=frozenset({"mm_reduce_scatter_fusion", "norm_quant_fusion"}),
    )
    assert len(query.operands) == 2 and len(query.outputs) == 1
    assert query.operands[0].role == "x1" and query.operands[0].shape == (AGMM_M_LOCAL, AGMM_K_VALID)
    assert query.operands[1].role == "x2" and query.operands[1].shape == (AGMM_K_VALID, AGMM_N)
    assert query.outputs[0].role == "y" and query.outputs[0].shape == (AGMM_M_FULL, AGMM_N)
    assert query.world_size == TP_WS and query.comm_group_id == "tp"

    entry = reg.lookup("aclnnAllGatherMatmulV2", "A5")[0]
    assert _matches_joint_io_signature(entry, query.operands, query.outputs) == (True, "")
    cat_bound, _, detail_bound = classify_abi_query(query, abi_registry=reg, shipping_bindings=(ship_kb,))
    assert cat_bound == "tune" and detail_bound.startswith("admitted_shipping_bound:")

    mm_small_k = _gemm_op("mm_small", AGMM_M_FULL, AGMM_N, AGMM_K_TOO_SMALL, dtype="bf16")
    q_small_k = build_abi_query_key_for_boundary(
        soc_arch="A5", sku_id=sku, stack_version=ver, abi_id="aclnnAllGatherMatmulV2",
        target_ops=(mm_small_k,), scenario=scen, pr_track="shipping", enabled_passes=frozenset(),
    )
    cat_ext, _, detail_ext = classify_abi_query(q_small_k, abi_registry=reg, shipping_bindings=(ship_kb,))
    assert cat_ext == "extend_abi" and detail_ext.startswith("rejected_shape_or_align:")

    norm_op = OpSpec("op.norm", "add_rmsnorm", "decode", 0, 0, ("r0",), (MOE_TOKENS, MOE_HIDDEN), (MOE_TOKENS, MOE_HIDDEN), (MOE_TOKENS, MOE_HIDDEN), (MOE_TOKENS, MOE_HIDDEN), dtype="bf16")
    quant_op = OpSpec("op.quant", "quantize", "decode", 0, 0, ("r0",), (MOE_TOKENS, MOE_HIDDEN), (MOE_TOKENS, MOE_HIDDEN), (MOE_TOKENS, MOE_HIDDEN), (MOE_TOKENS, MOE_HIDDEN), dtype="int8")
    act_op = OpSpec("op.act", "swiglu", "decode", 0, 0, ("r0",), (MOE_TOKENS, MOE_INTER * 2), (MOE_TOKENS, MOE_INTER * 2), (MOE_TOKENS, MOE_INTER * 2), (MOE_TOKENS, MOE_INTER * 2), dtype="bf16", metadata=(("group_index", True),))
    attn_op = OpSpec("op.attn", "attention", "decode", 0, 0, ("r0",), (MOE_TOKENS, MLA_LATENT), (MOE_TOKENS, MLA_LATENT), (MOE_TOKENS, MLA_LATENT), (MOE_TOKENS, MLA_LATENT), dtype="bf16")
    gdn_op = OpSpec("op.gdn", "linear_attention", "prefill", 0, 1, ("r0",), (AGMM_M_FULL, LINEAR_DIM), (AGMM_M_FULL, LINEAR_DIM), (AGMM_M_FULL, LINEAR_DIM), (AGMM_M_FULL, LINEAR_DIM), dtype="bf16")
    ops_by_id = {op.op_id: op for op in (mm, norm_op, quant_op, act_op, attn_op, gdn_op)}

    for abi_id, members in (
        ("aclnnAllGatherMatmulV2", (OpRef("atom", "mm"),)),
        ("aclnnMatmulReduceScatterV2", (OpRef("atom", "mm"),)),
        ("aclnnAddRmsNormDynamicQuant", (OpRef("atom", "op.norm"), OpRef("atom", "op.quant"))),
        ("aclnnSwiGluQuant", (OpRef("atom", "op.act"), OpRef("atom", "op.quant"))),
        ("aclnnFlashMla", (OpRef("atom", "op.attn"),)),
        (CANN_GDN_ABI, (OpRef("atom", "op.gdn"),)),
    ):
        region = FuseRegion(members=members, preserve_ports=(), kernel_boundaries=(KernelBoundary(abi_id, members),), fusion_tier="K3_dsl_pipeline")
        admitted = _admit_framework_fuse_region(
            region, scenario=scen, ops_by_id=ops_by_id, soc_arch="A5", sku_id=sku, stack_version=ver,
            eff_track="shipping", allowed_classes=frozenset({"shipping"}),
            enabled_passes=frozenset({"mm_reduce_scatter_fusion", "norm_quant_fusion"}),
            manifest_bindings=(), shipping_bindings=(ship_kb,), abi_registry=reg,
        )
        assert admitted is not None and admitted.fusion_tier == "K1_shipping", f"F1 rejected {abi_id}"


def test_quantized_weight_and_scale_port_projection_distinguishes_precisions() -> None:
    """W8A8, W4A8, MXFP8, and FP8 block-128 project distinct weight/scale ports and match catalogs."""
    reg = default_abi_registry()
    ver, sku = reg.get_snapshot("A5").stack_or_cann_version, default_sku_for_arch("A5")
    scen = _make_scenario(sku=GEN5_DT_SKU, arch="A5")

    w8_pabi = TensorPrecisionABI("w8a8", "int8", "int8", "bf16", weight_layout="int8_per_channel", act_scale_dtype="fp32", weight_scale_dtype="fp32")
    w4_pabi = TensorPrecisionABI("w4a8", "int8", "int4", "bf16", weight_layout="FRACTAL_NZ", act_scale_dtype="fp32", weight_scale_dtype="fp32")
    mx_pabi = TensorPrecisionABI("mx_fp8", "fp8_e4m3fn", "fp8_e4m3fn", "bf16", weight_layout="FRACTAL_NZ", weight_block=(MX_BLOCK,), act_group_size=MX_BLOCK, act_scale_dtype="fp8_e8m0", weight_scale_dtype="fp8_e8m0", activation_quant_mode="dynamic_mx32")
    b128_pabi = TensorPrecisionABI("fp8", "fp8_e4m3fn", "fp8_e4m3fn", "bf16", weight_layout="FRACTAL_NZ", weight_block=(FP8_BLOCK, FP8_BLOCK), act_group_size=FP8_BLOCK, act_scale_dtype="fp32", weight_scale_dtype="fp32")

    op_w8 = _gemm_op("mm_w8", AGMM_M_FULL, AGMM_N, AGMM_K_VALID, dtype="int8", precision_abi=w8_pabi)
    op_w4 = _gemm_op("mm_w4", AGMM_M_FULL, AGMM_N, AGMM_K_VALID, dtype="int8", precision_abi=w4_pabi)
    op_mx = _gemm_op("mm_mx", AGMM_M_FULL, AGMM_N, AGMM_K_VALID, dtype="fp8_e4m3fn", precision_abi=mx_pabi)
    op_b128 = _gemm_op("mm_b128", AGMM_M_FULL, AGMM_N, AGMM_K_VALID, dtype="fp8_e4m3fn", precision_abi=b128_pabi)

    q_w8 = build_abi_query_key_for_boundary(soc_arch="A5", sku_id=sku, stack_version=ver, abi_id="aclnnQuantMatmulV4", target_ops=(op_w8,), scenario=scen, pr_track="shipping", enabled_passes=frozenset())
    q_w4 = build_abi_query_key_for_boundary(soc_arch="A5", sku_id=sku, stack_version=ver, abi_id="aclnnQuantMatmulV4", target_ops=(op_w4,), scenario=scen, pr_track="shipping", enabled_passes=frozenset())
    q_mx = build_abi_query_key_for_boundary(soc_arch="A5", sku_id=sku, stack_version=ver, abi_id="aclnnQuantMatmulV4", target_ops=(op_mx,), scenario=scen, pr_track="shipping", enabled_passes=frozenset())
    q_b128 = build_abi_query_key_for_boundary(soc_arch="A5", sku_id=sku, stack_version=ver, abi_id="aclnnAllGatherMatmulV2", target_ops=(op_b128,), scenario=_make_scenario(sku=GEN5_DT_SKU, arch="A5", tp=TP_WS), pr_track="proposed", enabled_passes=frozenset())

    assert q_w8.operands[1].dtype == "int8" and q_w8.operands[1].quant_mode == "per_channel_int8"
    assert q_w4.operands[1].dtype == "int4" and q_w4.operands[1].quant_mode == "w4a8_int"
    assert q_mx.operands[1].quant_mode == "mx_fp8" and q_mx.operands[1].scale_dtype == "fp8_e8m0" and q_mx.operands[1].group_shape == (MX_BLOCK,)
    assert q_b128.operands[1].quant_mode == "per_block_128" and q_b128.operands[1].group_shape == (FP8_BLOCK,)
    for q_quant in (q_w8, q_w4, q_mx):
        assert reg.verify(q_quant).status == "admitted_shipping"

    v2_w8 = build_abi_query_key_for_boundary(soc_arch="A5", sku_id=sku, stack_version=ver, abi_id="aclnnGroupedMatmulSwigluQuantV2", target_ops=(op_w8,), scenario=scen, pr_track="shipping", enabled_passes=frozenset())
    v2_mx = build_abi_query_key_for_boundary(soc_arch="A5", sku_id=sku, stack_version=ver, abi_id="aclnnGroupedMatmulSwigluQuantV2", target_ops=(op_mx,), scenario=scen, pr_track="shipping", enabled_passes=frozenset())
    assert v2_w8.outputs[1].dtype == "fp32" and v2_mx.outputs[1].dtype == "fp8_e8m0"
    assert reg.verify(v2_w8).status == "admitted_shipping" and reg.verify(v2_mx).status == "admitted_shipping"

    ver_a3, sku_a3 = reg.get_snapshot("A3").stack_or_cann_version, default_sku_for_arch("A3")
    scen_a3 = _make_scenario(sku=GEN3_SKU, arch="A3")
    op_w4_bias = _gemm_op("mm_w4_bias", AGMM_M_FULL, AGMM_N, AGMM_K_VALID, dtype="int8", precision_abi=w4_pabi, metadata=(("has_bias", True),))
    gmm_w8 = build_abi_query_key_for_boundary(soc_arch="A3", sku_id=sku_a3, stack_version=ver_a3, abi_id="aclnnGroupedMatmulSwigluQuant", target_ops=(op_w8,), scenario=scen_a3, pr_track="shipping", enabled_passes=frozenset())
    gmm_w4 = build_abi_query_key_for_boundary(soc_arch="A3", sku_id=sku_a3, stack_version=ver_a3, abi_id="aclnnGroupedMatmulSwigluQuant", target_ops=(op_w4_bias,), scenario=scen_a3, pr_track="shipping", enabled_passes=frozenset())
    assert gmm_w8.operands[2].role == "weight_scale" and gmm_w8.operands[2].dtype == "fp32"
    assert gmm_w4.operands[EXPECTED_W4_SCALE_IDX].role == "weight_scale" and gmm_w4.operands[EXPECTED_W4_SCALE_IDX].dtype == "uint64"
    assert reg.verify(gmm_w8).status == "admitted_shipping" and reg.verify(gmm_w4).status == "admitted_shipping"


def test_native_gdn_and_dispatch_port_projection_and_fp4_width() -> None:
    """Native GDN/DispatchV2 projectors match sealed manifests with zero FP8 coercion and preserve FP4 width."""
    reg = default_abi_registry()
    ver_a3, sku_a3 = reg.get_snapshot("A3").stack_or_cann_version, default_sku_for_arch("A3")
    ver_a5, sku_a5 = reg.get_snapshot("A5").stack_or_cann_version, default_sku_for_arch("A5")
    scen_a3 = _make_scenario(sku=GEN3_SKU, arch="A3", ep=EP_WS, dp=EP_WS, gdn_state_dtype="fp32")
    scen_a5 = _make_scenario(sku=GEN5_DT_SKU, arch="A5", ep=EP_WS, dp=EP_WS, gdn_state_dtype="fp32")

    gdn_sh, rec_sh = (AGMM_M_FULL, LINEAR_DIM), (ROLLBACK_DEPTH, LINEAR_DIM)
    gdn_fp32 = OpSpec("s0.l1.gdn", "linear_attention", "prefill", 0, 1, ("r0",), gdn_sh, gdn_sh, gdn_sh, gdn_sh, dtype="bf16", metadata=(("state_dtype", "fp32"),))
    gdn_bf16 = OpSpec("s0.l1.gdn_bf", "linear_attention", "prefill", 0, 1, ("r0",), gdn_sh, gdn_sh, gdn_sh, gdn_sh, dtype="bf16", metadata=(("state_dtype", "bf16"),))
    gdn_rec = OpSpec("s0.l1.gdn_rec", "linear_attention", "decode", 0, 1, ("r0",), rec_sh, rec_sh, rec_sh, rec_sh, dtype="bf16", metadata=(("state_dtype", "fp32"),))

    c_chunk = LinearAttentionContract("gdn_prefill", (AGMM_M_FULL,), LINEAR_HEADS, LINEAR_HEADS, LINEAR_HEADS, LINEAR_DIM, LINEAR_DIM, dtype="bf16", state_dtype="fp32", beta_dtype="bf16", abi=CANN_GDN_ABI)
    motif, p_ins, p_outs = project_native_gdn_ports(c_chunk, abi_id=CANN_GDN_ABI)
    q_a3_bad = build_abi_query_key_for_boundary(soc_arch="A3", sku_id=sku_a3, stack_version=ver_a3, abi_id=CANN_GDN_ABI, target_ops=(gdn_fp32,), scenario=scen_a3, pr_track="shipping", enabled_passes=frozenset())
    assert (q_a3_bad.graph_motif, q_a3_bad.operands, q_a3_bad.outputs) == (motif, p_ins, p_outs)
    assert len(q_a3_bad.operands) == EXPECTED_GDN_CHUNK_IN and q_a3_bad.operands[4].dtype == "fp32"
    cat_rej, _, det_rej = classify_abi_query(q_a3_bad, abi_registry=reg, shipping_bindings=())
    assert cat_rej == "extend_abi" and det_rej == "rejected_dtype:operand_tuple_mismatch:a3_cann_chunk_gdn"
    gdn_region = FuseRegion((OpRef("atom", gdn_fp32.op_id),), (), (KernelBoundary(CANN_GDN_ABI, (OpRef("atom", gdn_fp32.op_id),)),), fusion_tier="K3_dsl_pipeline")
    assert _admit_framework_fuse_region(
        gdn_region, scenario=scen_a3, ops_by_id={gdn_fp32.op_id: gdn_fp32}, soc_arch="A3", sku_id=sku_a3,
        stack_version=ver_a3, eff_track="shipping", allowed_classes=frozenset({"shipping"}),
        enabled_passes=frozenset(), manifest_bindings=(), shipping_bindings=(), abi_registry=reg,
    ) is None

    for arch_tag, sku_id, ver, scen, abi_id, op, exp_in in (
        ("A3", sku_a3, ver_a3, scen_a3, CANN_GDN_ABI, gdn_bf16, EXPECTED_GDN_CHUNK_IN),
        ("A3", sku_a3, ver_a3, scen_a3, RECURRENT_GDN_ABI, gdn_rec, EXPECTED_GDN_REC_IN),
        ("A5", sku_a5, ver_a5, scen_a5, CANN_GDN_ABI, gdn_fp32, EXPECTED_GDN_CHUNK_IN),
        ("A5", sku_a5, ver_a5, scen_a5, RECURRENT_GDN_ABI, gdn_rec, EXPECTED_GDN_REC_IN),
    ):
        q_ok = build_abi_query_key_for_boundary(soc_arch=arch_tag, sku_id=sku_id, stack_version=ver, abi_id=abi_id, target_ops=(op,), scenario=scen, pr_track="shipping", enabled_passes=frozenset())
        assert len(q_ok.operands) == exp_in and reg.verify(q_ok).status == "admitted_shipping"

    mxfp8_pabi = TensorPrecisionABI("mx_fp8", "bf16", "fp8_e4m3fn", "bf16", weight_layout="FRACTAL_NZ", weight_block=(MX_BLOCK,), act_scale_dtype="fp8_e8m0", weight_scale_dtype="fp8_e8m0")
    moe_a5 = _gemm_op("s0.l0.expert_up", MOE_TOKENS, MOE_INTER * 2, MOE_HIDDEN, dtype="bf16", precision_abi=mxfp8_pabi, family="grouped_gemm")
    w8_pabi = TensorPrecisionABI("w8a8", "bf16", "int8", "bf16", weight_layout="FRACTAL_NZ", act_scale_dtype="fp32", weight_scale_dtype="fp32")
    moe_a3 = _gemm_op("s0.l0.expert_up", MOE_TOKENS, MOE_INTER * 2, MOE_HIDDEN, dtype="bf16", precision_abi=w8_pabi, family="grouped_gemm")
    q_mega = build_abi_query_key_for_boundary(soc_arch="A5", sku_id=sku_a5, stack_version=ver_a5, abi_id="aclnnMegaMoe", target_ops=(moe_a5,), scenario=scen_a5, pr_track="shipping", enabled_passes=frozenset())
    q_comb = build_abi_query_key_for_boundary(soc_arch="A5", sku_id=sku_a5, stack_version=ver_a5, abi_id="aclnnMoeDistributeCombineV2", target_ops=(moe_a5,), scenario=scen_a5, pr_track="shipping", enabled_passes=frozenset())
    q_mega_a3 = build_abi_query_key_for_boundary(soc_arch="A3", sku_id=sku_a3, stack_version=ver_a3, abi_id="aclnnMegaMoe", target_ops=(moe_a3,), scenario=scen_a3, pr_track="shipping", enabled_passes=frozenset())
    assert q_mega.comm_group_id == "ep" and q_mega.world_size == EP_WS and q_mega.moe_expert_num == MOE_EXPERTS and q_mega.top_k == MOE_TOPK
    assert len(q_mega.operands) == EXPECTED_MEGAMOE_IN_PORTS and reg.verify(q_mega, installed_providers=frozenset({"cann_ops_transformer"})).status == "admitted_shipping"
    assert len(q_comb.operands) == EXPECTED_COMBINE_IN_PORTS and reg.verify(q_comb).status == "admitted_shipping"
    assert reg.verify(q_mega_a3, installed_providers=frozenset({"cann_ops_transformer"})).status == "admitted_shipping"

    mx_scales_b = MOE_HIDDEN // MX_BLOCK
    disp_mx_pass = _dispatch_op("s0.l0.disp_mx", in_dt="fp8_e4m3", payload_dt="fp8_e4m3", quant_mode="none", input_scale_bytes=mx_scales_b, extra_meta=(("input_scale_dtype", "fp8_e8m0"),))
    disp_mx_missing = _dispatch_op("s0.l0.disp_no_sc", in_dt="fp8_e4m3", payload_dt="fp8_e4m3", quant_mode="none", input_scale_bytes=0, extra_meta=(("has_input_scales", False),))
    disp_mx_bad_sc = _dispatch_op("s0.l0.disp_bad_sc", in_dt="fp8_e4m3", payload_dt="fp8_e4m3", quant_mode="none", input_scale_bytes=mx_scales_b, extra_meta=(("input_scale_dtype", "fp32"),))
    disp_dense = _dispatch_op("s0.l0.disp_bf16", in_dt="bf16", payload_dt="bf16", quant_mode="none")
    disp_int8 = _dispatch_op("s0.l0.disp_int8", in_dt="bf16", payload_dt="int8", quant_mode="per_token")
    disp_m4 = _dispatch_op("s0.l0.disp_m4", in_dt="bf16", payload_dt="fp8_e4m3", quant_mode="mx")

    q_mx_pass = build_abi_query_key_for_boundary(soc_arch="A5", sku_id=sku_a5, stack_version=ver_a5, abi_id="aclnnMoeDistributeDispatchV2", target_ops=(disp_mx_pass,), scenario=scen_a5, pr_track="shipping", enabled_passes=frozenset())
    assert len(q_mx_pass.operands) == EXPECTED_DISPATCH_MX_IN and len(q_mx_pass.outputs) == EXPECTED_DISPATCH_OUT_PORTS
    assert (q_mx_pass.operands[0].dtype, q_mx_pass.operands[0].quant_mode, q_mx_pass.operands[2].role, q_mx_pass.operands[2].dtype) == ("fp8_e4m3fn", "mx_fp8", "scales", "fp8_e8m0")
    assert q_mx_pass.comm_dtype == "fp8_e4m3fn" and q_mx_pass.dispatch_quant_mode == 0 and reg.verify(q_mx_pass).status == "admitted_shipping"

    for bad_op in (disp_mx_missing, disp_mx_bad_sc):
        q_bad = build_abi_query_key_for_boundary(soc_arch="A5", sku_id=sku_a5, stack_version=ver_a5, abi_id="aclnnMoeDistributeDispatchV2", target_ops=(bad_op,), scenario=scen_a5, pr_track="shipping", enabled_passes=frozenset())
        assert reg.verify(q_bad).status == "rejected_abi"
    for arch_tag, sku_id, ver, scen, op, exp_dqm in (
        ("A5", sku_a5, ver_a5, scen_a5, disp_dense, 0),
        ("A3", sku_a3, ver_a3, scen_a3, disp_dense, 0),
        ("A3", sku_a3, ver_a3, scen_a3, disp_int8, DISPATCH_MODE_INT8),
        ("A5", sku_a5, ver_a5, scen_a5, disp_m4, DISPATCH_MODE_MXFP8),
    ):
        q_d = build_abi_query_key_for_boundary(soc_arch=arch_tag, sku_id=sku_id, stack_version=ver, abi_id="aclnnMoeDistributeDispatchV2", target_ops=(op,), scenario=scen, pr_track="shipping", enabled_passes=frozenset())
        assert len(q_d.operands) == 2 and q_d.dispatch_quant_mode == exp_dqm and reg.verify(q_d).status == "admitted_shipping"

    assert [_derive_pp_link_bytes(role="pipeline_send", rows=1, width=w, elem_bytes=0.5, stage_delta=1) for w in (0, 1, 3)] == [0, 1, 2]
    assert _derive_tp_allgather_link_bytes(role="logits", rows=1, width=6, tp=TP_WS, elem_bytes=0.5) == 2


def test_tri_state_explicit_views_zero_rows_and_commit_advancement() -> None:
    """Tri-state views keep empty/padding batches empty, block out-of-range inheritance, and enforce rollback."""
    pad_view = RequestView("pad0", q_len=ROLLBACK_DEPTH, context=MOE_TOKENS, samples=True, phase="decode", padding=True)
    req_omitted = StepRequest(phase="decode", tokens=ROLLBACK_DEPTH, context=MOE_TOKENS, sequences=1, scope="body")
    req_padding = StepRequest(phase="decode", tokens=ROLLBACK_DEPTH, context=MOE_TOKENS, sequences=1, scope="body", requests=(pad_view,))
    assert resolve_step_request_views(req_omitted, request_views=()) == ()
    assert resolve_step_request_views(req_padding) == ()
    synth = resolve_step_request_views(req_omitted)
    assert len(synth) == 1 and synth[0].request_id == "r0:s0" and synth[0].logical_q_len == ROLLBACK_DEPTH

    req_tuple = StepRequest(phase="decode", tokens=1, context=MOE_TOKENS, sequences=(2, 3), scope="body")
    assert len(resolve_step_request_views(req_tuple, replica=1)) == 3
    assert resolve_step_request_views(req_tuple, replica=2) == ()
    assert resolve_step_request_views(req_tuple, replica=-1) == ()

    dsl_model = ModelSpec(
        "synthetic-dsl", 2, MEGA_HIDDEN, MLA_HEADS, LINEAR_DIM, MOE_INTER, VOCAB_SIZE,
        attention="mla", ffn="dense", num_kv_heads=1,
        layer_plans=(
            LayerPlan(index=0, attention="mla", ffn="dense", num_heads=MLA_HEADS, num_kv_heads=1, head_dim=LINEAR_DIM, q_lora_rank=1536, kv_lora_rank=MLA_LATENT, qk_nope_head_dim=MLA_NOPE, qk_rope_head_dim=MLA_ROPE, v_head_dim=MLA_NOPE, intermediate_size=MOE_INTER, index_heads=LINEAR_HEADS, index_dim=LINEAR_DIM, index_topk=QSLI_TOPK),
            LayerPlan(index=1, attention="kda", ffn="dense", num_heads=MLA_HEADS, num_kv_heads=1, head_dim=LINEAR_DIM, intermediate_size=MOE_INTER, linear_key_heads=MEGA_HEADS, linear_value_heads=MEGA_HEADS, linear_key_head_dim=LINEAR_DIM, linear_head_dim=LINEAR_DIM),
        ),
    )
    par = ParallelSpec(tp=MEGA_TP)
    g_mla, g_kda = resolve_layer_geometry(dsl_model, par, 0), resolve_layer_geometry(dsl_model, par, 1)
    qplan, sh = RuntimeQuantPlan("lock-digest", "lock-stack"), (MOE_TOKENS, MEGA_HIDDEN)
    op_mla = OpSpec("s0.l0.mla", "attention", "decode", 0, 0, ("r0",), sh, sh, sh, sh, dtype="bf16")
    op_kda = OpSpec("s0.l1.kda", "kda", "decode", 0, 1, ("r0",), sh, sh, sh, sh, dtype="bf16")
    ops_map = {op_mla.op_id: op_mla, op_kda.op_id: op_kda}
    r_mla = SemanticRegion("target:s0:l0:mla", "latent_attention", "mla_attention", "target", 0, 0, (op_mla.op_id,))
    r_kda = SemanticRegion("target:s0:l1:kda", "linear_attention", "kda_linear_attn", "target", 0, 1, (op_kda.op_id,), state_slots=(StateSlotRef("l1.ring", "recover_ssm_ring", "target", 1, "target.l1.state", "commit", ROLLBACK_DEPTH),))
    for req_empty, explicit_arg in ((req_omitted, ()), (req_padding, None)):
        for fn, reg_in, geom_in in (
            (build_mla_prolog_problem_from_region, r_mla, g_mla),
            (build_qsli_problem_from_region, r_mla, g_mla),
            (build_mqsmla_problem_from_region, r_mla, g_mla),
            (build_flash_kda_problem_from_region, r_kda, g_kda),
            (build_mega_recurrent_kda_problem_from_region, r_kda, g_kda),
            (build_commit_recurrent_kda_problem_from_region, r_kda, g_kda),
        ):
            assert fn(reg_in, geom_in, qplan, req_empty, ops_map, request_views=explicit_arg) is None

    v_below = RequestView("s0", ROLLBACK_DEPTH - 1, MOE_TOKENS, True, "decode", draft_advanced_tokens=2)
    v_exact = RequestView("s1", ROLLBACK_DEPTH, MOE_TOKENS, True, "decode", draft_advanced_tokens=ROLLBACK_DEPTH - 1)
    v_over = RequestView("s2", ROLLBACK_DEPTH + 1, MOE_TOKENS, True, "decode", draft_advanced_tokens=2)
    v_unres = RequestView("s3", ROLLBACK_DEPTH, MOE_TOKENS, True, "decode", draft_advanced_tokens=0)
    c_below = build_commit_recurrent_kda_problem_from_region(r_kda, g_kda, qplan, req_omitted, ops_map, request_views=(v_below,))
    c_exact = build_commit_recurrent_kda_problem_from_region(r_kda, g_kda, qplan, req_omitted, ops_map, request_views=(v_exact,))
    assert c_below is not None and c_below.accepted == (2,)
    assert c_exact is not None and c_exact.accepted == (ROLLBACK_DEPTH - 1,)
    assert build_commit_recurrent_kda_problem_from_region(r_kda, g_kda, qplan, req_omitted, ops_map, request_views=(v_over,)) is None
    req_over_scalar = StepRequest(phase="decode", tokens=ROLLBACK_DEPTH + 1, context=MOE_TOKENS, sequences=1, scope="body")
    assert build_commit_recurrent_kda_problem_from_region(r_kda, g_kda, qplan, req_over_scalar, ops_map) is None
    with pytest.raises(ModelingError, match="recover_ssm_commit_requires_resolved_integer_advancement"):
        build_commit_recurrent_kda_problem_from_region(r_kda, g_kda, qplan, req_omitted, ops_map, request_views=(v_unres,))
    with pytest.raises(ModelingError, match="recover_ssm_commit_requires_resolved_integer_advancement"):
        build_commit_recurrent_kda_problem_from_region(r_kda, g_kda, qplan, req_omitted, ops_map)
    req_single = StepRequest(phase="decode", tokens=1, context=MOE_TOKENS, sequences=1, scope="body")
    c_single = build_commit_recurrent_kda_problem_from_region(r_kda, g_kda, qplan, req_single, ops_map)
    assert c_single is not None and c_single.accepted == (1,)


def test_direct_stage_provenance_honest_diff_and_wy_unmerge_attribution() -> None:
    """Direct TelescopeStep provenance preserves cross-replica drops and routes scheduling gains to unresolved."""
    reg = default_abi_registry()
    first_kb = KernelBinding(kernel_id="aclnnAddRmsNormDynamicQuant", backend="CANN", arch_family="A5", readiness="shipping")
    agmm_kb = KernelBinding(kernel_id="aclnnAllGatherMatmulV2", backend="HCCL/MC2", arch_family="A5", readiness="shipping")
    down_kb = KernelBinding(kernel_id="aclnnMatmul", backend="CANN", arch_family="A5", readiness="shipping")

    norm0 = OpSpec("s0.l0.norm0", "rmsnorm", "prefill", 0, 0, ("r0",), (AGMM_M_FULL, MOE_HIDDEN), (AGMM_M_FULL, MOE_HIDDEN), (AGMM_M_FULL, MOE_HIDDEN), (AGMM_M_FULL, MOE_HIDDEN), dtype="bf16", kernel_binding=first_kb)
    mm_op = _gemm_op("s0.l0.mm_ag", AGMM_M_FULL, AGMM_N, AGMM_K_VALID, dtype="bf16", kernel_binding=agmm_kb)
    down_op = _gemm_op("s0.l0.down_proj", AGMM_M_FULL, AGMM_N, AGMM_K_VALID, dtype="bf16", kernel_binding=down_kb)
    gdn_op = OpSpec("s0.l1.gdn_core", "linear_attention", "decode", 0, 1, ("r0",), (MOE_TOKENS, LINEAR_DIM), (MOE_TOKENS, LINEAR_DIM), (MOE_TOKENS, LINEAR_DIM), (MOE_TOKENS, LINEAR_DIM), dtype="bf16")
    scen = _make_scenario(sku=GEN5_DT_SKU, arch="A5", tp=TP_WS, ops=(norm0, mm_op, down_op, gdn_op))

    def _row(oid: str, ordinal: int, fam: str, s_ms: float, e_ms: float, kb: KernelBinding | None = None, *, replica: int = 0) -> OperatorSequenceRow:
        return OperatorSequenceRow(
            OpOccurrence(replica, 0, replica, oid), ordinal, fam, fam, (), "main", (AGMM_M_FULL, MOE_HIDDEN), "bf16",
            (), s_ms, s_ms, e_ms, e_ms - s_ms, kernel_binding=kb,
        )

    mainline_step = StepEvaluation(
        "g_prov", StepRequest("prefill", AGMM_M_FULL, 0), "full_hardware", STEP_SPAN_MS,
        (
            _row("s0.l0.norm0", 0, "rmsnorm", SEQ_START_0_MS, SEQ_END_0_MS, first_kb),
            _row("s0.l0.mm_ag", 1, "gemm", SEQ_END_0_MS, SEQ_END_1_MS, agmm_kb),
            _row("s0.l0.down_proj", 2, "gemm", SEQ_END_1_MS, SEQ_END_2_MS, down_kb),
            _row("s0.l1.gdn_core", EXPECTED_W4_SCALE_IDX, "linear_attention", SEQ_END_2_MS, SEQ_END_3_MS),
        ),
        (),
    )
    e_ship = Edit("w_ship_agmm", operation=FuseRegion((OpRef("atom", "s0.l0.mm_ag"),), (), (KernelBoundary("aclnnAllGatherMatmulV2", (OpRef("atom", "s0.l0.mm_ag"),)),), fusion_tier="K1_shipping"))
    e_custom = Edit("w_custom_tpl", operation=SelectTemplate(OpRef("atom", "s0.l1.gdn_core"), "K3", "dsl.custom_unprobed_witness"))
    telescope = (
        OrderedTelescopeStep("R1_multi", T_SIM_NS, MID_STAGE_NS, T_SIM_NS - MID_STAGE_NS, "d1", "d0", "witness_edits", (e_ship, e_custom), ("s0.l0.mm_ag", "s0.l1.gdn_core"), "s0.l0.mm_ag", "aclnnAllGatherMatmulV2"),
        OrderedTelescopeStep("WY_seed", MID_STAGE_NS, WY_STAGE_NS, MID_STAGE_NS - WY_STAGE_NS, "d2", "d1", "wy_cube_verify", (), ("s0.l1.gdn_core",), "s0.l1.gdn_core", "aclnnRecurrentGatedDeltaRuleWyCubeVerify"),
        OrderedTelescopeStep("F0_unmerge_rebase", WY_STAGE_NS, UNMERGE_STAGE_NS, WY_STAGE_NS - UNMERGE_STAGE_NS, "d3", "d2", "unmerge_rebase", (), ("s0.l0.down_proj",), "s0.l0.down_proj"),
        OrderedTelescopeStep("S_no_prov", UNMERGE_STAGE_NS, U_FUSED_NS, UNMERGE_STAGE_NS - U_FUSED_NS, "d4", "d3"),
    )

    recs = attribute_ladder_witness_gains(
        ordered_telescope=telescope, ship_scenario=scen, resolved_scenario=scen, mainline_step=mainline_step,
        framework_plan=RewritePlan(), dsl_plan=RewritePlan(), t_sim_ns=T_SIM_NS, u_fused_ns=U_FUSED_NS, abi_registry=reg,
    )
    assert verify_attribution_conservation(recs, t_sim_ns=T_SIM_NS, u_fused_ns=U_FUSED_NS) == 0
    by_region = {r.region_id: r for r in recs}
    assert by_region["R1_multi:w_ship_agmm"].category == "tune" and by_region["R1_multi:w_custom_tpl"].category == "new_op"
    assert by_region["R1_multi:w_ship_agmm"].attributed_gain_ns + by_region["R1_multi:w_custom_tpl"].attributed_gain_ns == T_SIM_NS - MID_STAGE_NS
    assert by_region["WY_seed"].category == "new_op" and "aclnnRecurrentGatedDeltaRuleWyCubeVerify" in by_region["WY_seed"].abi_query_key
    assert "aclnnAddRmsNormDynamicQuant" not in by_region["WY_seed"].abi_query_key
    assert by_region["F0_unmerge_rebase"].category == "tune" and "aclnnMatmul" in by_region["F0_unmerge_rebase"].abi_query_key
    assert by_region["S_no_prov"].category == "unresolved" and "missing_stage_provenance" in by_region["S_no_prov"].detail

    before_sched = StepEvaluation("g_b", StepRequest("decode", 1, 0), "full_hardware", STEP_SPAN_MS, (_row("s0.l0.norm0", 0, "rmsnorm", SEQ_START_0_MS, SEQ_END_0_MS, first_kb),), ())
    after_sched = StepEvaluation("g_a", StepRequest("decode", 1, 0), "full_hardware", STEP_SPAN_MS - 1e-5, (_row("s0.l0.norm0", 0, "rmsnorm", SEQ_START_0_MS, SEQ_END_0_MS, first_kb),), ())
    assert _diff_winning_ops(before_sched, after_sched) == ()
    sched_recs = attribute_ladder_witness_gains(
        ordered_telescope=(OrderedTelescopeStep("F3_sched", SYN_T_SIM_NS, SYN_T_SIM_NS - SCHED_GAIN_NS, SCHED_GAIN_NS, "d1", "d0", "stream_overlap", (), _diff_winning_ops(before_sched, after_sched)),),
        ship_scenario=scen, resolved_scenario=scen, mainline_step=before_sched,
        framework_plan=RewritePlan(), dsl_plan=RewritePlan(), t_sim_ns=SYN_T_SIM_NS, u_fused_ns=SYN_T_SIM_NS - SCHED_GAIN_NS, abi_registry=reg,
    )
    assert len(sched_recs) == 1 and sched_recs[0].category == "unresolved" and sched_recs[0].attributed_gain_ns == SCHED_GAIN_NS

    swap_before = StepEvaluation("g_sb", StepRequest("decode", 1, 0), "full_hardware", STEP_SPAN_MS, (
        _row("s0.l0.mm_ag", 0, "gemm", SEQ_START_0_MS, SEQ_END_1_MS, agmm_kb, replica=0),
        _row("s0.l0.mm_ag", 1, "gemm", SEQ_START_0_MS, SEQ_END_0_MS, agmm_kb, replica=1),
    ), ())
    swap_after = StepEvaluation("g_sa", StepRequest("decode", 1, 0), "full_hardware", STEP_SPAN_MS, (
        _row("s0.l0.mm_ag", 0, "gemm", SEQ_START_0_MS, SEQ_END_0_MS, agmm_kb, replica=0),
        _row("s0.l0.mm_ag", 1, "gemm", SEQ_START_0_MS, SEQ_END_1_MS, agmm_kb, replica=1),
    ), ())
    assert _diff_winning_ops(swap_before, swap_after) == ("s0.l0.mm_ag",)


def test_unconditional_conservation_and_waterline_validation_across_apis() -> None:
    """Conservation and unconditional waterline validation reject sub-U steps even when T_sim == U_fused."""
    with pytest.raises(ModelingError, match="dual_track_attribution_conservation_violated"):
        DualTrackBoundSummary(SYN_T_SIM_NS, SYN_L_GLOBAL_NS, SYN_L_CUR_SHIP_NS, SYN_L_CUR_FUSED_NS, SYN_U_CUR_NS, SYN_U_FUSED_NS)
    zero_gap = DualTrackBoundSummary(SYN_T_SIM_NS, SYN_L_GLOBAL_NS, SYN_L_CUR_SHIP_NS, SYN_L_CUR_FUSED_NS, SYN_T_SIM_NS, SYN_T_SIM_NS)
    assert zero_gap.attributions == () and zero_gap.gap_witness_fused_ns == 0

    reg = default_abi_registry()
    ver, sku = reg.get_snapshot("A5").stack_or_cann_version, default_sku_for_arch("A5")
    known_scen = _make_scenario(sku=GEN5_DT_SKU, arch="A5", tp=TP_WS)
    generic_scen = _make_scenario(sku="generic_xpu", arch="GENERIC")
    empty_step = StepEvaluation("g_gen", StepRequest("decode", 1, 0), "full_hardware", STEP_SPAN_MS, (), ())
    partial_recs = attribute_ladder_witness_gains(
        ordered_telescope=(OrderedTelescopeStep("S1", T_SIM_NS, MID_STAGE_NS, T_SIM_NS - MID_STAGE_NS, "d1"),),
        ship_scenario=generic_scen, resolved_scenario=generic_scen, mainline_step=empty_step,
        framework_plan=RewritePlan(), dsl_plan=RewritePlan(), t_sim_ns=T_SIM_NS, u_fused_ns=U_FUSED_NS, abi_registry=reg,
    )
    assert verify_attribution_conservation(partial_recs, t_sim_ns=T_SIM_NS, u_fused_ns=U_FUSED_NS) == 0
    assert [r.category for r in partial_recs] == ["unresolved", "unresolved"]
    assert partial_recs[1].region_id == UNRESOLVED_LADDER_TAIL_REGION_ID

    dip_telescope = (
        OrderedTelescopeStep("S_dip", SYN_T_SIM_NS, WATERLINE_BELOW_NS, SYN_T_SIM_NS - WATERLINE_BELOW_NS, "d1"),
        OrderedTelescopeStep("S_rec", WATERLINE_BELOW_NS, SYN_T_SIM_NS, 0, "d2"),
    )
    flat_telescope = (OrderedTelescopeStep("S_flat", SYN_T_SIM_NS, SYN_T_SIM_NS, 0, "d1"),)
    for scen_case in (known_scen, generic_scen):
        with pytest.raises(ModelingError, match="attribution_step_below_u_fused"):
            attribute_ladder_witness_gains(ordered_telescope=dip_telescope, ship_scenario=scen_case, resolved_scenario=scen_case, mainline_step=empty_step, framework_plan=RewritePlan(), dsl_plan=RewritePlan(), t_sim_ns=SYN_T_SIM_NS, u_fused_ns=SYN_T_SIM_NS, abi_registry=reg)
        assert attribute_ladder_witness_gains(ordered_telescope=flat_telescope, ship_scenario=scen_case, resolved_scenario=scen_case, mainline_step=empty_step, framework_plan=RewritePlan(), dsl_plan=RewritePlan(), t_sim_ns=SYN_T_SIM_NS, u_fused_ns=SYN_T_SIM_NS, abi_registry=reg) == ()

    q_a5 = build_abi_query_key_for_boundary(soc_arch="A5", sku_id=sku, stack_version=ver, abi_id="aclnnAllGatherMatmulV2", target_ops=(_gemm_op("mm", AGMM_M_FULL, AGMM_N, AGMM_K_VALID),), scenario=known_scen, pr_track="shipping", enabled_passes=frozenset())
    dip_steps = (WitnessAttributionStep("r_dip", SYN_T_SIM_NS, WATERLINE_BELOW_NS, q_a5), WitnessAttributionStep("r_rec", WATERLINE_BELOW_NS, SYN_T_SIM_NS, q_a5))
    flat_steps = (WitnessAttributionStep("r_flat", SYN_T_SIM_NS, SYN_T_SIM_NS, q_a5),)
    a2_only = ProbedAbiRegistry({"A2": reg.get_snapshot("A2")})
    for reg_case in (reg, a2_only):
        with pytest.raises(ModelingError, match="attribution_step_below_u_fused"):
            attribute_witness_gains(dip_steps, t_sim_ns=SYN_T_SIM_NS, u_fused_ns=SYN_T_SIM_NS, shipping_bindings=(), abi_registry=reg_case)
        assert attribute_witness_gains(flat_steps, t_sim_ns=SYN_T_SIM_NS, u_fused_ns=SYN_T_SIM_NS, shipping_bindings=(), abi_registry=reg_case) == ()

    bad_bool_step = SimpleNamespace(stage_id="S_bool", before_ns=SYN_T_SIM_NS, after_ns=True)
    with pytest.raises(ModelingError, match="ladder_attribution_after_ns_invalid"):
        attribute_ladder_witness_gains(ordered_telescope=(bad_bool_step,), ship_scenario=known_scen, resolved_scenario=known_scen, mainline_step=empty_step, framework_plan=RewritePlan(), dsl_plan=RewritePlan(), t_sim_ns=SYN_T_SIM_NS, u_fused_ns=SYN_T_SIM_NS, abi_registry=reg)  # type: ignore[arg-type]
    with pytest.raises(ModelingError, match="attribution_bounds_inverted"):
        attribute_ladder_witness_gains(ordered_telescope=(), ship_scenario=generic_scen, resolved_scenario=generic_scen, mainline_step=empty_step, framework_plan=RewritePlan(), dsl_plan=RewritePlan(), t_sim_ns=U_FUSED_NS, u_fused_ns=T_SIM_NS, abi_registry=reg)
    assert compute_unmapped_global_residual_ns(u_fused_ns=U_FUSED_NS, l_global_ns=L_GLOBAL_NS) == U_FUSED_NS - L_GLOBAL_NS
    with pytest.raises(ModelingError, match="attribution_l_global_exceeds_u_fused"):
        compute_unmapped_global_residual_ns(u_fused_ns=L_GLOBAL_NS, l_global_ns=U_FUSED_NS)
    with pytest.raises(TypeError):
        attribute_witness_gains((), t_sim_ns=T_SIM_NS, u_fused_ns=T_SIM_NS, shipping_bindings=(), abi_registry=reg, include_global_residual=True)  # type: ignore[call-arg]
