# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock Wave I-1b tests for TurboQuant MLA ABI routing and A5 E8M0 index scale packing."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import pytest
from _support.clean_step import compile_clean_step, compose_clean_case
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.backends.abi_registry import (
    AbiQueryKey,
    OperandPortSig,
    default_abi_registry,
)
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.catalog.cache_format import resolve_layer_cache_abis
from mindie_agent.sim.catalog.cache_index import index_row_parts, index_selection_cost
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver, SourceLogicalAbi
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.quant_resolver import resolve_checkpoint_quant
from mindie_agent.sim.hub.spine import (
    SimulationAdmissionMode,
    StepRequest,
    evaluate_physical_plan,
)
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MlaParams, PagedAttentionParams
from mindie_agent.sim.ir.logical_graph import LogicalOpAttributes, LogicalOpNode
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, tensor_port_scale_demand
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.cache_representation import _region_format_and_parts
from mindie_agent.sim.prediction.operators.paged_mla import PAGED_MLA_LEAF
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.model_types import CacheRegionFormatSpec, LayerCacheRegionEntry
from mindie_agent.sim.schema.parallel import ParallelSpec

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3_9362 = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"
_A5_9582 = "Ascend950DT_9582"


def _compile_and_eval(
    model: str,
    hw: str,
    *,
    tokens: int,
    context: int,
    tp: int,
    dp: int,
    ep: int,
    layers: int,
    quant: str,
    kv_cache_dtype: str | None = None,
    indexer_kv_dtype: str | None = None,
):
    options: dict[str, object] = {
        "admission_mode": _PROBE,
        "tp": tp,
        "dp": dp,
        "ep": ep,
        "layers": layers,
        "quant": quant,
    }
    if kv_cache_dtype is not None:
        options["kv_cache_dtype"] = kv_cache_dtype
    if indexer_kv_dtype is not None:
        options["indexer_kv_dtype"] = indexer_kv_dtype
    case = compose_clean_case(model, hw, options=options)
    step = StepRequest(
        phase="decode",
        tokens=1,
        context=context,
        sequences=tokens,
        scope="model",
        admission_mode=_PROBE,
    )
    _, _, _, plan = compile_clean_step(case, step)
    evaluate_physical_plan(plan)
    return plan


def _query(
    *,
    soc_arch: str,
    abi_id: str,
    operands: tuple[OperandPortSig, ...],
    outputs: tuple[OperandPortSig, ...],
    graph_motif: str = "attention",
    rope_dim: int = 64,
) -> AbiQueryKey:
    sku_id = "ascend950dt_9582" if soc_arch == "A5" else "ascend910_9362"
    return AbiQueryKey.create(
        soc_arch, sku_id, abi_id, graph_motif, "target", "none", "shipping",
        operands, outputs, "local", 1, "none", 1, "none", "none", "none", (),
        False, False, 0, 0, 0, 0, rope_dim, "latent_mla", False, 1, "bf16", False, 1,
        False, frozenset(), "cann-9.3.0+vllm-ascend@0c99d3fc",
    )


@pytest.mark.parametrize("model_id", ["deepseek-v4-pro-0813", "deepseek-v4-flash-0731"])
@pytest.mark.parametrize("bs", [1, 4])
def test_turboquant_v4_routes_to_cann_mqsmla_end_to_end(model_id: str, bs: int) -> None:
    """DeepSeek-V4 TurboQuant 4-bit NC decode binds A3 CANN MixedQuantSparseFlashMla."""
    plan = _compile_and_eval(
        model_id,
        _A3_9382,
        tokens=bs,
        context=4096,
        tp=2,
        dp=2,
        ep=4,
        layers=4,
        quant="w8a8_dynamic",
        kv_cache_dtype="turboquant_4bit_nc",
        indexer_kv_dtype="int8",
    )
    _, kernels = plan.kernels_by_rank[0]
    attn_ops = [op for op in kernels if op.occurrence_key[-1].endswith(".attn")]
    assert [op.occurrence_key[-1] for op in attn_ops] == [f"s0.l{layer}.attn" for layer in range(4)]
    for layer, op in enumerate(attn_ops):
        assert isinstance(op.spec, AttentionKernelSpec)
        # The Flash checkpoint starts with two SWA-only layers. Mode 3
        # compresses only the long KV bank, so these bind BF16 FIA.
        if model_id == "deepseek-v4-flash-0731" and layer < 2:
            assert op.abi_binding.implementation_id == "mla_decode"
            assert op.abi_binding.aclnn_symbol == cann_symbols.FusedInferAttentionScore
            assert op.abi_binding.device_kernel_expansion == ("FusedInferAttentionScore",)
            assert op.spec.variant == "mla_decode" and not op.spec.paged.present
            assert op.spec.fa_quant_mode == "none"
            assert op.spec.kv_dtype is DTypeCode.BF16
            continue
        assert op.abi_binding.implementation_id == "cann_mixed_quant_sparse_flash_mla"
        assert op.abi_binding.aclnn_symbol == cann_symbols.MixedQuantSparseFlashMla
        assert op.abi_binding.device_kernel_expansion == ("MixedQuantSparseFlashMla",)
        assert op.spec.variant == "paged_mla"
        assert op.spec.paged.present
        assert op.spec.fa_quant_mode == "turboquant_v4"
        assert op.spec.kv_dtype is DTypeCode.INT4


@pytest.mark.parametrize("model_id", ["glm-5.2", "deepseek-v3.2"])
@pytest.mark.parametrize("bs", [1, 4])
def test_turboquant_sfa_routes_to_cann_kv_quant_sfa_end_to_end(model_id: str, bs: int) -> None:
    """GLM-5.2 / DS-V3.2 TurboQuant 4-bit NC decode binds CANN KvQuantSparseFlashAttention."""
    plan = _compile_and_eval(
        model_id,
        _A3_9362,
        tokens=bs,
        context=4096,
        tp=2,
        dp=2,
        ep=4,
        layers=4,
        quant="w8a8_dynamic",
        kv_cache_dtype="turboquant_4bit_nc",
    )
    _, kernels = plan.kernels_by_rank[0]
    attn_ops = [op for op in kernels if op.occurrence_key[-1].endswith(".attn")]
    assert len(attn_ops) == 4
    hw = resolve_hardware_env(_A3_9362)
    for op in attn_ops:
        assert op.abi_binding.implementation_id == cann_symbols.KvQuantSparseFlashAttention
        assert op.abi_binding.aclnn_symbol == cann_symbols.KvQuantSparseFlashAttention
        assert op.abi_binding.device_kernel_expansion == ("KvQuantSparseFlashAttention",)
        assert isinstance(op.spec, AttentionKernelSpec)
        assert op.spec.variant == "paged_mla"
        assert op.spec.paged.present
        assert op.spec.fa_quant_mode == "turboquant_sfa"
        assert op.spec.kv_dtype is DTypeCode.INT4
        program = PAGED_MLA_LEAF.kernel.build_program(op, hw)
        assert all(dtype == "bf16" for dtype, _ in program.total_work.aic_flops)


def test_turboquant_abi_and_leaf_guards_stay_fail_closed() -> None:
    """Zero FIA relaxation, A5 rejection, strict TQ4 SFA shape/dtype checks, and A3 MQSMLA guard."""
    reg = default_abi_registry()
    # 1. a3_cann_fia MUST still reject int4 K/V (zero wildcard relaxation).
    fia_q = _query(
        soc_arch="A3",
        abi_id=cann_symbols.FusedInferAttentionScore,
        operands=(
            OperandPortSig.create("q", "bf16", "ND", False, (1, 64, 512), "dense", (), "none", ()),
            OperandPortSig.create("k", "int4", "ND", False, (160, 1, 512), "dense", (), "none", ()),
            OperandPortSig.create("v", "int4", "ND", False, (160, 1, 512), "dense", (), "none", ()),
        ),
        outputs=(OperandPortSig.create("out", "bf16", "ND", False, (1, 64, 512), "none", (), "none", ()),),
    )
    fia_verdict = reg.verify(fia_q)
    assert fia_verdict.status == "rejected_abi"
    assert fia_verdict.rejection_reason == "rejected_dtype:operand_tuple_mismatch:a3_cann_fia"

    # 2. a3_cann_kv_quant_sfa MUST reject wrong head_dim, wrong rope_dim, or non-bf16 Q.
    bad_sfa_q = _query(
        soc_arch="A3",
        abi_id=cann_symbols.KvQuantSparseFlashAttention,
        operands=(
            OperandPortSig.create("query", "bf16", "TND", False, (1, 32, 256), "dense", (), "none", ()),
            OperandPortSig.create("key", "int4", "PA_BBND", False, (160, 1, 256), "tq4_sfa", (), "none", ()),
            OperandPortSig.create("value", "int4", "PA_BBND", False, (160, 1, 256), "tq4_sfa", (), "none", ()),
        ),
        outputs=(OperandPortSig.create("attention_out", "bf16", "TND", False, (1, 32, 256), "none", (), "none", ()),),
        graph_motif="kv_quant_sfa",
    )
    assert reg.verify(bad_sfa_q).status == "rejected_abi"
    bad_rope_q = replace(
        bad_sfa_q,
        operands=(
            OperandPortSig.create("query", "bf16", "TND", False, (1, 32, 512), "dense", (), "none", ()),
            OperandPortSig.create("key", "int4", "PA_BBND", False, (160, 1, 512), "tq4_sfa", (), "none", ()),
            OperandPortSig.create("value", "int4", "PA_BBND", False, (160, 1, 512), "tq4_sfa", (), "none", ()),
        ),
        outputs=(OperandPortSig.create("attention_out", "bf16", "TND", False, (1, 32, 512), "none", (), "none", ()),),
        qk_rope_head_dim=32,
    )
    assert reg.verify(bad_rope_q).status == "rejected_abi"

    # 3. Resolver MUST reject turboquant_v4 / turboquant_sfa on A5.
    raw_a5 = compose_clean_case("deepseek-v4-flash-0731", _A5_9582, options={"admission_mode": _PROBE, "tp": 2, "dp": 1, "ep": 2, "layers": 2, "quant": "w4a8_mxfp4"})
    _, env_a5, _, _ = compile_clean_step(
        raw_a5, StepRequest("decode", 1, 512, 1, scope="model", admission_mode=_PROBE),
    )
    resolver = DefaultAbiCapabilityResolver()
    modes: tuple[Literal["turboquant_v4", "turboquant_sfa"], ...] = ("turboquant_v4", "turboquant_sfa")
    for mode in modes:
        op = LogicalOpNode(
            op_id="s0.l0.latent_attention0",
            semantic_kind="mla",
            layer_idx=0,
            role="decode",
            logical_inputs=(),
            logical_outputs=(),
            data_deps=(),
            control_deps=(),
            quant_role="",
            logical_attrs=LogicalOpAttributes(
                fa_quant_mode=Slot.of(mode),
                kv_dtype=Slot.of(DTypeCode.INT4),
                abi=Slot.of(SourceLogicalAbi(is_mla=Slot.of(True), kv_lora_rank=Slot.of(512))),
            ),
        )
        with pytest.raises(UnmodeledCapabilityError, match=f"{mode}:requires_a2_or_a3"):
            resolver.resolve_abi(
                logical_op=op,
                hw=env_a5.hardware,
                cann_abi_snapshot=env_a5.abi_snapshot,
                stack_policy=env_a5.stack_policy,
                quant_binding=env_a5.checkpoint_quant.layer_bindings[0],
                requested_layout="TURBOQUANT_V4" if mode == "turboquant_v4" else "TURBOQUANT_SFA",
                abi_query=EMPTY_SLOT,
            )

    # 4. PAGED_MLA_LEAF MUST still reject non-turboquant MQSMLA on A3.
    a3_hw = resolve_hardware_env(_A3_9382)
    a3_plan = _compile_and_eval(
        "deepseek-v4-pro-0813", _A3_9382, tokens=1, context=512,
        tp=2, dp=2, ep=4, layers=4, quant="w8a8_dynamic",
        kv_cache_dtype="turboquant_4bit_nc", indexer_kv_dtype="int8",
    )
    tq_op = next(op for op in a3_plan.kernels_by_rank[0][1] if op.occurrence_key[-1].endswith(".attn"))
    non_tq_spec = AttentionKernelSpec(
        variant="paged_mla", phase="decode", batch_size=1, query_tokens=1, num_q_heads=64, num_kv_heads=1,
        head_dim=512, v_head_dim=512, sequences=((1, 512),), kv_dtype=DTypeCode.FP8_E4M3,
        fa_quant_mode="fp8", mla=Slot.of(MlaParams(512)), paged=Slot.of(PagedAttentionParams(page_size=128)),
    )
    non_tq_op = PhysicalKernelOp(
        tq_op.occurrence_key, tq_op.source_logical_ids, tq_op.family, tq_op.abi_binding,
        tq_op.inputs, tq_op.outputs, non_tq_spec, 0, EMPTY_SLOT, tq_op.stream_id,
        tq_op.capture_mode, (), (), (), (), EMPTY_SLOT,
    )
    with pytest.raises(ValueError, match="paged_mla_a5_implementation_required"):
        PAGED_MLA_LEAF.kernel.build_program(non_tq_op, a3_hw)


@pytest.mark.parametrize("model_id", ["deepseek-v4-flash-0731", "deepseek-v4-pro-0813"])
@pytest.mark.parametrize("bs", [1, 4])
def test_a5_mxfp8_index_query_quantize_pair_packs_e8m0_scales(model_id: str, bs: int) -> None:
    """A5 uses paired MX scales for the projection and FP32 descales for its query."""
    plan = _compile_and_eval(
        model_id,
        _A5_9582,
        tokens=bs,
        context=528,
        tp=2,
        dp=1,
        ep=2,
        layers=4,
        quant="mxfp8_mxfp4",
        kv_cache_dtype="bf16",
    )
    _, kernels = plan.kernels_by_rank[0]
    by_id = {op.occurrence_key[-1]: op for op in kernels}
    # Each model has one ratio-4 indexer among its first four layers.
    projection = by_id["s0.l2.index_q"]
    mx = {p.port_name: p for p in projection.input_ports}
    payload, scales = mx["payload"], mx["activation_scales"]
    rank = {"deepseek-v4-flash-0731": 1024, "deepseek-v4-pro-0813": 1536}[model_id]
    assert payload.logical_shape == (bs, rank)
    assert payload.producer_op_id == scales.producer_op_id
    assert payload.dtype is DTypeCode.FP8_E4M3
    assert payload.scale_dtype is scales.dtype is DTypeCode.FP8_E8M0
    assert payload.scale_shape == scales.physical_shape == (bs, rank // 64, 2)
    demand = tensor_port_scale_demand(payload).value
    assert demand.group_size == 32 and demand.pack_multiple == 2
    assert payload.scale_bytes == scales.physical_bytes == demand.required_physical_scale_bytes == bs * (rank // 32)
    # Reading one logical group still transfers a whole two-byte scale pair.
    first_group = tensor_port_scale_demand(payload, box=((0, bs), (0, 32))).value
    assert first_group.required_logical_scale_bytes == bs
    assert first_group.required_physical_scale_bytes == bs * 2

    # Both pinned stacks use A5 DeviceOperator.indexer_quantize_query and
    # prepare_dsa_indexer_query_scale after the projection and basis transform.
    query = {p.port_name: p for p in by_id["s0.l2.index_query_quantize"].output_ports}
    q, descale = query["payload"], query["activation_scales"]
    assert q.dtype is DTypeCode.FP8_E4M3
    assert q.logical_shape == (bs * 64, 128)
    assert q.scale_dtype is descale.dtype is DTypeCode.FP32
    assert descale.logical_shape == descale.physical_shape == (bs * 64, 1)
    assert descale.payload_bytes == descale.physical_bytes == q.scale_bytes == bs * 64 * 4
    assert tensor_port_scale_demand(q).value.required_physical_scale_bytes == descale.physical_bytes


@pytest.mark.parametrize(("transport", "payload", "scale", "packing", "group", "data_bytes", "scale_bytes"), [
    (DTypeCode.MXFP4, DTypeCode.UINT8, DTypeCode.FP8_E8M0, 2, 32, 64, 4),
    (DTypeCode.MXFP8, DTypeCode.FP8_E4M3, DTypeCode.FP8_E8M0, 1, 32, 128, 4),
    (DTypeCode.FP8_E4M3, DTypeCode.FP8_E4M3, DTypeCode.FP32, 1, 128, 128, 4),
    (DTypeCode.INT8, DTypeCode.INT8, DTypeCode.FP16, 1, 128, 128, 2),
])
def test_index_cache_planes_and_incremental_reads_agree(
    transport: DTypeCode, payload: DTypeCode, scale: DTypeCode, packing: int,
    group: int, data_bytes: int, scale_bytes: int,
) -> None:
    source = load_model("deepseek-v4.1-flash")
    quant = replace(source.quant.value, index_dtype=transport.value, index_scale_dtype=scale.value)
    model = replace(source, quant=Slot.of(quant))
    layer = next(p for p in model.layer_plans if p.owns_index_k and p.compress_ratio == 2)
    assert layer.index_dim == 128
    binding = resolve_checkpoint_quant(model, hw_family="a5", index_cache_dtype=transport.value).cache_state_abi
    assert binding.index_cache_dtype == Slot.of(transport)
    assert binding.index_scale_dtype == Slot.of(scale)
    cache, = (
        state for state in resolve_layer_cache_abis(model, layer, ParallelSpec())
        if state.component_role == "index_k"
    )
    data, scales = cache.planes
    assert (data.dtype, data.packed_elements, scales.dtype) == (payload, packing, scale)
    assert (data.exact_bytes(), scales.exact_bytes()) == (data_bytes, scale_bytes)
    assert scales.logical_shape[-1] == 128 // group
    fmt, parts = _region_format_and_parts(model, "index_k", 128, plan=layer)
    assert (fmt.dtype, fmt.scale_dtype, fmt.packed_elements, fmt.group_size) == (
        payload.value, scale.value, packing, group,
    )
    assert parts == (data_bytes, scale_bytes, 0)
    for context, rows, new_rows in ((512, 256, 0), (513, 257, 1)):
        cost = index_selection_cost(model, layer, context_tokens=Slot.of(context), query_tokens=Slot.of(1))
        assert cost.index_read_bytes == rows * (data_bytes + scale_bytes)
        assert cost.cache_write_bytes == new_rows * (data_bytes + scale_bytes)


def test_mx_index_rows_round_each_plane_independently_and_reject_non_exponent_scales() -> None:
    source = load_model("deepseek-v4.1-flash")
    quant = replace(source.quant.value, index_dtype="mx_fp4", index_scale_dtype="none")
    model = replace(source, quant=Slot.of(quant))
    assert index_row_parts(model, 0) == (0, 0, 0)
    assert index_row_parts(model, 31) == (16, 1, 0)
    assert index_row_parts(model, 32) == (16, 1, 0)
    assert index_row_parts(model, 33) == (17, 2, 0)
    invalid = replace(model, quant=Slot.of(replace(quant, index_scale_dtype="fp32")))
    with pytest.raises(ModelingError, match="index_mx_scale_must_be_e8m0"):
        index_row_parts(invalid, 128)


def test_shared_index_cache_uses_the_owners_mx_planes_and_phase_specific_alignment() -> None:
    source = load_model("deepseek-v4.1-flash")
    owner, reader = source.layer_plans[2:4]
    assert reader.index_k_owner_layer_id == owner.index
    declaration = CacheRegionFormatSpec(
        "index_k:decode", dtype="mxfp4", group_size=32, scale_dtype="e8m0", alignment=16,
    )
    policy = replace(source.cache_policy, layer_cache_representations=(
        LayerCacheRegionEntry(owner.index, (declaration,)),
    ))
    model = replace(source, cache_policy=policy)
    for layer in (owner, reader):
        fmt, parts = _region_format_and_parts(model, "index_k", 128, plan=layer, phase="decode")
        assert parts == (64, 4, 12)
        assert (fmt.packed_elements, fmt.group_size, fmt.row_bytes(128)) == (2, 32, 80)
        assert index_row_parts(model, 128, plan=Slot.of(layer), phase="prefill") == index_row_parts(
            source, 128, plan=Slot.of(owner), phase="prefill",
        )
    for conflict in (replace(declaration, group_size=64), replace(declaration, packed_elements=2)):
        bad_policy = replace(policy, layer_cache_representations=(LayerCacheRegionEntry(owner.index, (conflict,)),))
        with pytest.raises(ModelingError, match="index_mx_group_or_packing_invalid"):
            index_row_parts(replace(model, cache_policy=bad_policy), 128, plan=Slot.of(reader), phase="decode")


def test_non_turboquant_mla_and_non_e8m0_scales_unchanged() -> None:
    """BF16 cache paths retain the per-model attention ABI."""
    dsv4_bf16 = _compile_and_eval(
        "deepseek-v4-pro-0813", _A3_9382, tokens=4, context=512,
        tp=2, dp=2, ep=4, layers=4, quant="w8a8_dynamic", kv_cache_dtype="bf16",
    )
    attn_v4 = [op for op in dsv4_bf16.kernels_by_rank[0][1] if op.occurrence_key[-1].endswith(".attn")]
    assert attn_v4 and all(op.abi_binding.aclnn_symbol == cann_symbols.FusedInferAttentionScore for op in attn_v4)

    glm_bf16 = _compile_and_eval(
        "glm-5.2", _A3_9362, tokens=4, context=512,
        tp=2, dp=2, ep=4, layers=4, quant="w8a8_dynamic", kv_cache_dtype="bf16",
    )
    attn_glm = [op for op in glm_bf16.kernels_by_rank[0][1] if op.occurrence_key[-1].endswith(".attn")]
    assert attn_glm and all(op.abi_binding.aclnn_symbol == cann_symbols.SparseFlashAttentionVllm for op in attn_glm)


@pytest.mark.parametrize(("sku", "quant", "payload_dtype", "scale_dtype", "scale_bytes"), [
    (_A3_9382, "w8a8_dynamic", DTypeCode.INT8, DTypeCode.FP16, 128),
    (_A5_9582, "w4a8_mxfp4", DTypeCode.FP8_E4M3, DTypeCode.FP32, 256),
])
def test_v4_query_scale_view_matches_device_operator(
    sku: str, quant: str, payload_dtype: DTypeCode, scale_dtype: DTypeCode, scale_bytes: int,
) -> None:
    # DeviceOperator.indexer_quantize_query casts scales only on the INT8 path.
    plan = _compile_and_eval(
        "deepseek-v4-flash-0731", sku, tokens=1, context=528,
        tp=2, dp=1, ep=2, layers=4, quant=quant,
    )
    by_id = {op.occurrence_key[-1]: op for op in plan.kernels_by_rank[0][1]}
    iq = by_id["s0.l2.index_query_quantize"]
    payload = next(port for port in iq.output_ports if port.port_name == "payload")
    scales = next(port for port in iq.output_ports if port.port_name == "activation_scales")
    # The basis transform flattens the token and head axes for quantization.
    # The QLI V2 tiler requires per-head scales with the final Q axis removed.
    assert payload.logical_shape == payload.physical_shape == (64, 128)
    assert payload.dtype is payload_dtype
    assert scales.dtype is payload.scale_dtype is scale_dtype
    assert scales.logical_shape == scales.physical_shape == (64, 1)
    assert scales.physical_bytes == payload.scale_bytes == scale_bytes
    indexer = by_id["s0.l2.indexer"]
    query = next(port for port in indexer.input_ports if port.port_name == "q")
    q_descale = next(port for port in indexer.input_ports if port.port_name == "q_descale")
    assert query.logical_shape == (1, 64, 128) and query.dtype is payload_dtype
    assert q_descale.logical_shape == q_descale.physical_shape == (1, 64)
    assert q_descale.dtype is scale_dtype and q_descale.physical_bytes == scale_bytes
    assert query.producer_op_id == q_descale.producer_op_id == iq.occurrence_key[-1]
    assert (query.producer_port_name, q_descale.producer_port_name) == ("payload", "activation_scales")
    key, key_scale = (next(p for p in indexer.input_ports if p.port_name == role) for role in ("k", "k_descale"))
    assert key.logical_shape == (529 // 4, 128)
    assert key_scale.logical_shape == (529 // 4,)
    assert key.dtype is payload_dtype and key_scale.dtype is scale_dtype
    assert key.producer_kind == key_scale.producer_kind == "persistent_buffer"


def test_mx_transpose_batchmatmul_rejects_misaligned_or_misordered_scale_planes() -> None:
    """Both input scales must follow the batch and inner axes before perm_y."""
    registry = default_abi_registry()
    make = OperandPortSig.create
    x1 = make("x1", "fp8_e4m3fn", "ND", False, (3, 2, 512), "mx_fp8", (32,), "fp8_e8m0", (3, 2, 8, 2))
    x2 = make("x2", "fp8_e4m3fn", "ND", False, (2, 512, 128), "mx_fp8", (32,), "fp8_e8m0", (2, 8, 128, 2))
    sx = make("x1_scale", "fp8_e8m0", "ND", False, x1.scale_shape, "dense", (), "none", ())
    sw = make("x2_scale", "fp8_e8m0", "ND", False, x2.scale_shape, "dense", (), "none", ())
    query = replace(_query(
        soc_arch="A5", abi_id=cann_symbols.TransposeQuantBatchMatMul,
        operands=(x1, x2, sx, sw), graph_motif="transpose_batchmatmul",
        outputs=(make("y", "bf16", "ND", False, (3, 2, 128), "none", (), "none", ()),),
    ), activation_params=(("perm_x1", 102.0), ("perm_x2", 12.0), ("perm_y", 102.0)))
    assert registry.verify(query).status == "admitted_shipping"
    for bad_sx, bad_sw in (
        (replace(sx, shape=(2, 3, 8, 2)), sw),
        (sx, replace(sw, shape=(2, 128, 8, 2))),
        (sx, replace(sw, shape=(2, 8, 128, 1))),
    ):
        verdict = registry.verify(replace(query, operands=(x1, x2, bad_sx, bad_sw)))
        assert verdict.rejection_reason.startswith("rejected_shape_or_align:tqbmm_mx_scale_mismatch")
    bad_k = (replace(x1, shape=(3, 2, 480)), replace(x2, shape=(2, 480, 128)), sx, sw)
    verdict = registry.verify(replace(query, operands=bad_k))
    assert verdict.rejection_reason.startswith("rejected_shape_or_align:tqbmm_mx_invalid")
