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
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.backends.abi_registry import (
    AbiQueryKey,
    OperandPortSig,
    default_abi_registry,
)
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.compose.case import decode_case
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver, SourceLogicalAbi
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.spine import (
    CanonicalOriginSpine,
    SimulationAdmissionMode,
    StepRequest,
    evaluate_physical_plan,
)
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MlaParams, PagedAttentionParams
from mindie_agent.sim.ir.logical_graph import LogicalOpAttributes, LogicalOpNode
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, tensor_port_scale_demand
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.paged_mla import PAGED_MLA_LEAF
from mindie_agent.sim.schema.common import UnmodeledCapabilityError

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
    raw = compose_case(
        model,
        hw,
        tp=tp,
        dp=dp,
        ep=ep,
        layers=layers,
        quant=quant,
        kv_cache_dtype=kv_cache_dtype,
        indexer_kv_dtype=indexer_kv_dtype,
    )
    case = decode_case(raw)
    step = StepRequest(
        phase="decode",
        tokens=tokens,
        context=context,
        sequences=tokens,
        scope="model",
        admission_mode=_PROBE,
    )
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(step)
    plan = spine.compile_physical_plan(inv.program, inv)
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
    attn_ops = [op for op in kernels if "latent_attention" in op.occurrence_key[-1]]
    assert len(attn_ops) == 4
    for op in attn_ops:
        assert op.abi_binding.implementation_id == "cann_mixed_quant_sparse_flash_mla"
        assert op.abi_binding.aclnn_symbol == cann_symbols.MixedQuantSparseFlashMla
        assert op.abi_binding.device_kernel_expansion == ("MixedQuantSparseFlashMla",)
        assert isinstance(op.spec, AttentionKernelSpec)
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
    attn_ops = [op for op in kernels if "latent_attention" in op.occurrence_key[-1]]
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
    raw_a5 = compose_case("deepseek-v4-flash-0731", _A5_9582, tp=2, dp=1, ep=2, layers=2, quant="w4a8_mxfp4")
    inv_a5 = CanonicalOriginSpine(decode_case(raw_a5)).resolve_invocation(
        StepRequest("decode", 1, 512, 1, scope="model", admission_mode=_PROBE),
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
                hw=inv_a5.environment.hardware,
                cann_abi_snapshot=inv_a5.environment.abi_snapshot,
                stack_policy=inv_a5.environment.stack_policy,
                quant_binding=inv_a5.environment.checkpoint_quant.layer_bindings[0],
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
    tq_op = next(op for op in a3_plan.kernels_by_rank[0][1] if "latent_attention" in op.occurrence_key[-1])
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
    """A5 MXFP8 index_query_quantize pair-packs E8M0 scales to _MX_SCALE_PACK=2 with full conservation."""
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
    iq_ops = [op for op in kernels if op.occurrence_key[-1].endswith(".index_query_quantize")]
    assert iq_ops
    for op in iq_ops:
        payload = next(port for port in op.output_ports if port.port_name == "payload")
        scales = next(port for port in op.output_ports if port.port_name == "index_scales")
        rows = payload.logical_shape[0]
        demand = tensor_port_scale_demand(payload)
        assert demand.present
        assert payload.scale_dtype is DTypeCode.FP8_E8M0
        assert payload.scale_shape == (rows, 2)
        assert payload.scale_bytes == rows * 2 == demand.value.required_physical_scale_bytes
        assert scales.logical_shape == (rows, 1)
        assert scales.physical_shape == (rows, 2)
        assert scales.payload_bytes == rows
        assert scales.physical_bytes == rows * 2


def test_non_turboquant_mla_and_non_e8m0_scales_unchanged() -> None:
    """BF16 MLA and FP16 index scale shapes stay completely untouched."""
    dsv4_bf16 = _compile_and_eval(
        "deepseek-v4-pro-0813", _A3_9382, tokens=4, context=512,
        tp=2, dp=2, ep=4, layers=4, quant="w8a8_dynamic", kv_cache_dtype="bf16",
    )
    attn_v4 = [op for op in dsv4_bf16.kernels_by_rank[0][1] if "latent_attention" in op.occurrence_key[-1]]
    assert attn_v4 and all(op.abi_binding.aclnn_symbol == cann_symbols.FusedInferAttentionScore for op in attn_v4)

    glm_bf16 = _compile_and_eval(
        "glm-5.2", _A3_9362, tokens=4, context=512,
        tp=2, dp=2, ep=4, layers=4, quant="w8a8_dynamic", kv_cache_dtype="bf16",
    )
    attn_glm = [op for op in glm_bf16.kernels_by_rank[0][1] if "latent_attention" in op.occurrence_key[-1]]
    assert attn_glm and all(op.abi_binding.aclnn_symbol == cann_symbols.SparseFlashAttentionVllm for op in attn_glm)

    a5_fp16_idx = _compile_and_eval(
        "deepseek-v4-flash-0731", _A5_9582, tokens=1, context=528,
        tp=2, dp=1, ep=2, layers=4, quant="w4a8_mxfp4",
    )
    iq = next(op for op in a5_fp16_idx.kernels_by_rank[0][1] if op.occurrence_key[-1].endswith(".index_query_quantize"))
    scales = next(port for port in iq.output_ports if port.port_name == "index_scales")
    assert scales.dtype is DTypeCode.FP16
    assert scales.logical_shape == scales.physical_shape == (64, 1)
    assert scales.physical_bytes == 128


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
