# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""DSV4.1 Track A B2 ABI, lowering, L4 seal, and Gate A residual parity tests."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.cann_abi import parse_cann_version
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.backends.abi_registry import default_abi_registry, default_sku_for_arch
from mindie_agent.sim.catalog.checkpoint_reader import read_hf_quantization_config
from mindie_agent.sim.hub.abi_resolver import (
    NEG_ABI_ID,
    DefaultAbiCapabilityResolver,
    SourceLogicalAbi,
    load_cann_abi_snapshot,
    resolve_abi_registry,
)
from mindie_agent.sim.hub.feature_resolver import FeatureRequestOptions
from mindie_agent.sim.hub.lowering.abi_query import bind_vector_native_abi
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, RuntimeEnvSemantics
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.hub_contracts import (
    LayerQuantBinding,
    PrimitiveTableBinding,
    ResolvedHardwareEnv,
    StackBindingPolicy,
)
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.op_semantics import VectorSemantics, VectorTermBinding
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.resolve.stack_rules import TRAIT_IMPLEMENTATION_RULES, resolve_stack_profile
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.step import StepRequest
from tests.sim.hub._fixtures import (
    KV_QUANT_FP8,
    compile_hub_step,
    compose_hub_case,
    resolve_hub_environment,
)

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3_SKU = "Ascend910_9362"
_A5_SKU = "Ascend950DT_9582"
_DSV41 = "deepseek-v4.1-flash"
_LAYERS_THREE, _LAYERS_FOUR, _LAYER_TWO, _SINGLE_RANK = 3, 4, 2, 1
_PREFILL_TOKENS, _DECODE_TOKENS, _CONTEXT_512 = 16, 1, 512
_HEADS_64, _HEADS_32, _HEAD_DIM_512, _ROPE_DIM_64 = 64, 32, 512, 64
_TOPK_128, _TOPK_6, _EXPERTS_384, _BLOCK_128, _ROW_544 = 128, 6, 384, 128, 544
_ROW_320, _ROW_608, _META_2048 = 320, 608, 2048
_FP8_GRP_32, _FP4_GRP_16, _CANN_GRP_64 = 32, 16, 64
_FP32_BYTES, _HBM_CAP_SHIFT, _HBM_UTIL = 4, 36, 0.9
_QUANT_BF16 = LayerQuantBinding(0, "bf16", "bf16", "bf16", "bf16", DTypeCode.BF16, "stack_default")


def _hw(arch: str, *, providers: tuple[str, ...] = ()) -> ResolvedHardwareEnv:
    sku = default_sku_for_arch(arch)
    base = ResolvedHardwareEnv(
        sku, arch, _SINGLE_RANK, _SINGLE_RANK << _HBM_CAP_SHIFT, _HBM_UTIL, (), (), _SINGLE_RANK, (),
        PrimitiveTableBinding("disabled", sku, "", (), ()),
    )
    if not providers:
        return base
    env = RuntimeEnvSemantics(parse_cann_version("9.3.0"), installed_providers=frozenset(providers))
    return replace(base, runtime_env=Slot.of(env))


def _query(
    arch: str, abi_id: str, motif: str,
    operands: tuple[OperandPortSig, ...], outputs: tuple[OperandPortSig, ...],
    *, has_bias: bool = False, top_k: int = 0, moe_experts: int = 0,
) -> AbiQueryKey:
    return AbiQueryKey.create(
        soc_arch=arch, sku_id=_A5_SKU if arch == "A5" else _A3_SKU,
        abi_id=abi_id, graph_motif=motif, model_scope="target", draft_quant_mode="none",
        pr_track="shipping", operands=operands, outputs=outputs, rank_placement="local",
        world_size=_SINGLE_RANK, comm_group_id="none", comm_domain_width=_SINGLE_RANK,
        comm_dtype="none", reduction_kind="none", activation_kind="none", activation_params=(),
        has_bias=has_bias, has_active_mask=False, dispatch_quant_mode=-1,
        shared_experts_per_rank=0, top_k=top_k, moe_expert_num=moe_experts,
        qk_rope_head_dim=0, mla_variant="none", sfa_dcp_active=False, pcp_size=_SINGLE_RANK,
        kv_cache_dtype="none", has_kpool_indexer=False, dcp_size=_SINGLE_RANK,
        is_act_and_mul=False, enabled_stack_passes=frozenset(), stack_or_cann_version="9.3.0",
    )


def _mqsmla_query(
    *,
    soc_arch: str = "A5",
    sku_id: str = _A5_SKU,
    pr_track: str = "shipping",
    quant_mode: str | None = KV_QUANT_FP8,
    active_q: int = _DECODE_TOKENS,
    heads: int = _HEADS_64,
    batch: int = _SINGLE_RANK,
    compressed_cache: bool = True,
    topk_present: bool = False,
    topk: int = 0,
) -> AbiQueryKey:
    is_dsl = quant_mode is None
    abi_id = "tilelang_dsl.mixed_quant_sparse_flash_mla" if is_dsl else cann_symbols.MixedQuantSparseFlashMla
    motif = "mixed_quant_sparse_flash_mla_dsl" if is_dsl else "mixed_quant_sparse_flash_mla"
    if is_dsl:
        ori = OperandPortSig.create("ori_kv", "fp8_e4m3fn", "PA_BBND", False, (_SINGLE_RANK, _BLOCK_128, _SINGLE_RANK, _ROW_544), "per_group_fp8", (_FP8_GRP_32,), "bf16", ())
        cmp_kv = OperandPortSig.create("cmp_kv", "fp4_e2m1", "PA_BBND", False, (_SINGLE_RANK, _BLOCK_128, _SINGLE_RANK, _ROW_320), "per_group_fp4", (_FP4_GRP_16,), "bf16", ())
    else:
        ori = OperandPortSig.create("ori_kv", "fp8_e4m3fn", "PA_BBND", False, (_SINGLE_RANK, _BLOCK_128, _SINGLE_RANK, _ROW_608), "packed_kv_608", (_CANN_GRP_64,), "bf16", ())
        cmp_kv = OperandPortSig.create("cmp_kv", "fp8_e4m3fn", "PA_BBND", False, (_SINGLE_RANK, _BLOCK_128, _SINGLE_RANK, _ROW_608), "packed_kv_608", (_CANN_GRP_64,), "bf16", ())
    q_port = OperandPortSig.create("q", "bf16", "ND", False, (active_q, heads, _HEAD_DIM_512), "dense", (), "none", ())
    bt = OperandPortSig.create("ori_block_table", "int32", "ND", False, (batch, _SINGLE_RANK), "none", (), "none", ())
    cuq = OperandPortSig.create("cu_seqlens_q", "int32", "ND", False, (batch + _SINGLE_RANK,), "none", (), "none", ())
    sqo = OperandPortSig.create("seqused_ori_kv", "int32", "ND", False, (batch,), "none", (), "none", ())
    snk = OperandPortSig.create("sinks", "fp32", "ND", False, (heads,), "dense", (), "none", ())
    meta = OperandPortSig.create("metadata", "int32", "ND", False, (_META_2048,), "none", (), "none", ())
    operands: list[OperandPortSig] = [q_port, ori]
    if compressed_cache:
        operands.append(cmp_kv)
        if topk_present:
            operands.append(OperandPortSig.create("cmp_sparse_indices", "int32", "ND", False, (active_q, _SINGLE_RANK, max(_SINGLE_RANK, topk)), "none", (), "none", ()))
        operands.extend((
            bt,
            OperandPortSig.create("cmp_block_table", "int32", "ND", False, (batch, _SINGLE_RANK), "none", (), "none", ()),
            cuq,
            sqo,
            OperandPortSig.create("seqused_cmp_kv", "int32", "ND", False, (batch,), "none", (), "none", ()),
            snk,
            meta,
        ))
    else:
        operands.extend((bt, cuq, sqo, snk, meta))
    outputs = (OperandPortSig.create("attn_out", "bf16", "ND", False, (active_q, heads, _HEAD_DIM_512), "dense", (), "none", ()),)
    snap = resolve_abi_registry().get_snapshot(soc_arch)
    return AbiQueryKey.create(
        soc_arch=soc_arch, sku_id=sku_id, abi_id=abi_id, graph_motif=motif, model_scope="target",
        draft_quant_mode="none", pr_track=pr_track, operands=tuple(operands), outputs=outputs,
        rank_placement="local", world_size=_SINGLE_RANK, comm_group_id="none", comm_domain_width=_SINGLE_RANK,
        comm_dtype="none", reduction_kind="none", activation_kind="none", activation_params=(),
        has_bias=False, has_active_mask=False, dispatch_quant_mode=-1, shared_experts_per_rank=0,
        top_k=max(0, topk), moe_expert_num=0, qk_rope_head_dim=_ROPE_DIM_64, mla_variant="latent_mla",
        sfa_dcp_active=False, pcp_size=_SINGLE_RANK, kv_cache_dtype="fp8_e4m3fn", has_kpool_indexer=False,
        dcp_size=_SINGLE_RANK, is_act_and_mul=False, enabled_stack_passes=frozenset(),
        stack_or_cann_version=snap.stack_or_cann_version,
    )


def _compile_kernels(
    model: str, sku: str, *, quant: str, kv_cache_dtype: str, phase: str,
    layers: int = _LAYERS_THREE, enable_mlapo: bool | None = None,
) -> tuple[dict[str, object], object]:
    opts: dict[str, object] = {
        "layers": layers, "tp": _SINGLE_RANK, "dp": _SINGLE_RANK, "ep": _SINGLE_RANK,
        "quant": quant, "kv_cache_dtype": kv_cache_dtype, "admission_mode": _PROBE,
    }
    case = compose_hub_case(model, sku, options=opts)
    tokens = _PREFILL_TOKENS if phase == "prefill" else _DECODE_TOKENS
    context = 0 if phase == "prefill" else _CONTEXT_512
    step = StepRequest(phase, tokens=tokens, context=context, scope="model", admission_mode=_PROBE)
    features = EMPTY_SLOT if enable_mlapo is None else Slot.of(FeatureRequestOptions(enable_mlapo=Override.of(enable_mlapo)))
    _, env, _, plan = compile_hub_step(case, step, feature_options=features)
    return {k.occurrence_key[-1]: k for k in plan.kernels_by_rank[0][1]}, env


def test_d2_moe_gating_topk_hash_sqrtsoftplus_and_glm_regression() -> None:
    a3_kernels, _ = _compile_kernels(_DSV41, _A3_SKU, quant="w4a8_dynamic", kv_cache_dtype="bf16", phase="decode")
    a5_kernels, _ = _compile_kernels(_DSV41, _A5_SKU, quant="w8a8_dynamic", kv_cache_dtype="auto", phase="prefill")
    for kernels in (a3_kernels, a5_kernels):
        gating = kernels["s0.l2.moe_gating_topk"]
        assert gating.abi_binding.abi_id == cann_symbols.MoeGatingTopKHash
        assert gating.abi_binding.device_kernel_expansion == ("MoeGatingTopKHash",)

    registry = resolve_abi_registry()
    for arch in ("A3", "A5"):
        for dtype in ("bf16", "fp32", "fp16"):
            x_port = OperandPortSig.create("x", dtype, "ND", False, (_PREFILL_TOKENS, _EXPERTS_384), "dense", (), "none", ())
            bias_port = OperandPortSig.create("bias", dtype, "ND", False, (_EXPERTS_384,), "dense", (), "none", ())
            outs = (
                OperandPortSig.create("y", dtype, "ND", False, (_PREFILL_TOKENS, _TOPK_6), "dense", (), "none", ()),
                OperandPortSig.create("expert_idx", "int32", "ND", False, (_PREFILL_TOKENS, _TOPK_6), "none", (), "none", ()),
                OperandPortSig.create("out", "fp32", "ND", False, (_PREFILL_TOKENS, _EXPERTS_384), "dense", (), "none", ()),
            )
            for operands, has_bias in (((x_port,), False), ((x_port, bias_port), True)):
                q = _query(arch, cann_symbols.MoeGatingTopKHash, "moe_gating_topk", operands, outs,
                           has_bias=has_bias, top_k=_TOPK_6, moe_experts=_EXPERTS_384)
                assert registry.verify(q).status == "admitted_shipping"

    glm_kernels, _ = _compile_kernels(
        "glm-5.3-flash", _A3_SKU, quant="w8a8_dynamic", kv_cache_dtype="bf16", phase="decode", layers=_LAYERS_FOUR,
    )
    glm_gating = next(k for op_id, k in glm_kernels.items() if op_id.endswith(".moe_gating_topk"))
    assert glm_gating.abi_binding.abi_id == cann_symbols.MoeGatingTopK


def test_d3_mqsmla_dsl_promoted_ngp_guard_and_a3_rc1_vs_nightly() -> None:
    profile = resolve_stack_profile("vllm-ascend", "v0.34.0-rc1")
    assert profile.stack_id == "vllm_ascend"
    assert TRAIT_IMPLEMENTATION_RULES

    (dsl_row,) = default_abi_registry().lookup("tilelang_dsl.mixed_quant_sparse_flash_mla", "A5")
    assert (dsl_row.upstream_track, dsl_row.device_kernel_expansion) == ("merged", ("MqsmlaKernel",))
    assert (dsl_row.optional_provider_pkg, dsl_row.required_mechanism_id) == (Slot.of("tilelang"), "mqsmla_dsl_544_320")

    resolver = DefaultAbiCapabilityResolver()
    a5_snap = load_cann_abi_snapshot("A5", installed_providers=frozenset({"tilelang"}))
    policy = StackBindingPolicy("vllm-ascend", "decode", "colocated")
    q_ok = _mqsmla_query(
        soc_arch="A5", sku_id=_A5_SKU, pr_track="shipping", quant_mode=None,
        active_q=_DECODE_TOKENS, heads=_HEADS_64, batch=_SINGLE_RANK,
        compressed_cache=True, topk_present=True, topk=_TOPK_128,
    )
    op_ok = LogicalOpNode(
        "s0.l2.mqsmla", "mla", _LAYER_TWO, "decode", (), (), (), (), "mla",
        logical_attrs=LogicalOpAttributes(
            local_q_heads=Slot.of(_HEADS_64), head_dim=Slot.of(_HEAD_DIM_512),
            native_kind=Slot.of(SymbolName("tilelang_dsl.mixed_quant_sparse_flash_mla")),
        ),
    )
    bound_a5 = resolver.resolve_abi(
        logical_op=op_ok, hw=_hw("A5", providers=("tilelang",)), cann_abi_snapshot=a5_snap,
        stack_policy=policy, quant_binding=_QUANT_BF16, requested_layout="MIXED_FP8_FP4_544_320",
        abi_query=Slot.of(q_ok),
    )
    assert (bound_a5.abi_id, bound_a5.device_kernel_expansion) == ("tilelang_dsl.mixed_quant_sparse_flash_mla", ("MqsmlaKernel",))

    q_bad = _mqsmla_query(
        soc_arch="A5", sku_id=_A5_SKU, pr_track="shipping", quant_mode=None,
        active_q=_DECODE_TOKENS, heads=_HEADS_32, batch=_SINGLE_RANK,
        compressed_cache=True, topk_present=True, topk=_TOPK_128,
    )
    op_bad = replace(op_ok, logical_attrs=replace(op_ok.logical_attrs, local_q_heads=Slot.of(_HEADS_32)))
    with pytest.raises(UnmodeledCapabilityError, match="mqsmla_local_q_heads=32:requires_n1_ge_64_aligned_16"):
        resolver.resolve_abi(
            logical_op=op_bad, hw=_hw("A5", providers=("tilelang",)), cann_abi_snapshot=a5_snap,
            stack_policy=policy, quant_binding=_QUANT_BF16, requested_layout="MIXED_FP8_FP4_544_320",
            abi_query=Slot.of(q_bad),
        )

    a3_snap = load_cann_abi_snapshot("A3")
    q_port = OperandPortSig.create("output", "bf16", "ND", False, (_DECODE_TOKENS, _HEADS_32, _HEAD_DIM_512), "none", (), "none", ())
    ori_kv = OperandPortSig.create("var", "bf16", "ND", False, (_DECODE_TOKENS, _HEAD_DIM_512), "none", (), "none", ())
    cmp_kv = OperandPortSig.create("var", "bf16", "ND", False, (0, _HEAD_DIM_512), "none", (), "none", ())
    idx_port = OperandPortSig.create("output", "int32", "ND", False, (_DECODE_TOKENS, _HEAD_DIM_512), "none", (), "none", ())
    out_port = OperandPortSig.create("attn_out", "bf16", "ND", False, (_DECODE_TOKENS, _HEADS_32, _HEAD_DIM_512), "dense", (), "none", ())
    for operands in ((q_port, ori_kv), (q_port, ori_kv, cmp_kv, idx_port)):
        a3_q = replace(q_ok, soc_arch="A3", sku_id=_A3_SKU, abi_id=cann_symbols.SparseFlashMla,
                       graph_motif="sparse_flash_mla", operands=operands, outputs=(out_port,))
        for kernel_name, exp in (("SparseFlashMla", ("SparseFlashMla",)), ("SparseFlashMlaVllm", ("SparseFlashMlaVllm",))):
            a3_op = LogicalOpNode(
                "s0.l2.sparse_flash_mla", "mla", _LAYER_TWO, "decode", (), (), (), (), "mla",
                logical_attrs=LogicalOpAttributes(
                    native_kind=Slot.of(SymbolName(cann_symbols.SparseFlashMla)),
                    abi=Slot.of(SourceLogicalAbi(kernel=Slot.of(kernel_name))),
                ),
            )
            bound_a3 = resolver.resolve_abi(
                logical_op=a3_op, hw=_hw("A3"), cann_abi_snapshot=a3_snap, stack_policy=policy,
                quant_binding=_QUANT_BF16, requested_layout="ND", abi_query=Slot.of(a3_q),
            )
            assert (bound_a3.abi_id, bound_a3.aclnn_symbol, bound_a3.device_kernel_expansion) == (
                "SparseFlashMla", cann_symbols.SparseFlashMla, exp,
            )


def test_d4_scatter_nd_sk_and_a5_kv_compress_epilog_v2() -> None:
    a3_kernels, _ = _compile_kernels(_DSV41, _A3_SKU, quant="w4a8_dynamic", kv_cache_dtype="bf16", phase="decode")
    scale_store = a3_kernels["s0.l2.index_scale_store"]
    assert (scale_store.abi_binding.abi_id, scale_store.abi_binding.device_kernel_expansion) == (
        "ScatterNdUpdateSk", ("ScatterNdUpdateSk",),
    )

    resolver = DefaultAbiCapabilityResolver()
    a5_snap = load_cann_abi_snapshot("A5")
    policy = StackBindingPolicy("vllm-ascend", "decode", "colocated")
    base_q = _mqsmla_query(
        quant_mode=KV_QUANT_FP8, active_q=_DECODE_TOKENS, heads=_HEADS_64,
        batch=_SINGLE_RANK, compressed_cache=True, topk_present=True, topk=_TOPK_128,
    )
    cache = OperandPortSig.create("cache", "uint8", "ND", False, (_SINGLE_RANK, _BLOCK_128, _SINGLE_RANK, _ROW_544), "none", (), "none", ())
    values = OperandPortSig.create("x", "bf16", "ND", False, (_DECODE_TOKENS, _HEAD_DIM_512), "dense", (), "none", ())
    slots = OperandPortSig.create("slot_mapping", "int32", "ND", False, (_DECODE_TOKENS,), "none", (), "none", ())
    query = replace(base_q, abi_id=cann_symbols.KvCompressEpilog, graph_motif="kv_compress_epilog",
                    operands=(cache, values, slots), outputs=(cache,), has_kpool_indexer=False)
    v2_op = LogicalOpNode(
        "s0.l2.kv_store", "kv_compress_epilog", _LAYER_TWO, "decode", (), (), (), (), "kv_compress_epilog",
        logical_attrs=LogicalOpAttributes(abi=Slot.of(SourceLogicalAbi(native_quantize_and_scatter=Slot.of(True)))),
    )
    bound_v2 = resolver.resolve_abi(logical_op=v2_op, hw=_hw("A5"), cann_abi_snapshot=a5_snap, stack_policy=policy,
                                    quant_binding=_QUANT_BF16, requested_layout="ND", abi_query=Slot.of(query))
    assert (bound_v2.abi_id, bound_v2.device_kernel_expansion) == ("KvCompressEpilogV2", ("KvCompressEpilogV2",))

    var_p = OperandPortSig.create("var", "bf16", "ND", False, (_SINGLE_RANK, _BLOCK_128, _SINGLE_RANK, _HEAD_DIM_512), "dense", (), "none", ())
    idx64 = OperandPortSig.create("indices", "int64", "ND", False, (_DECODE_TOKENS, _LAYER_TWO), "dense", (), "none", ())
    upd_p = OperandPortSig.create("updates", "bf16", "ND", False, (_DECODE_TOKENS, _HEAD_DIM_512), "dense", (), "none", ())
    s_op = LogicalOpNode("s0.l2.kv_store", "cache_store", _LAYER_TWO, "decode", (), (), (), (), "cache_store",
                         logical_attrs=LogicalOpAttributes(native_kind=Slot.of(SymbolName("ScatterNdUpdate"))))
    s_q = _query("A5", cann_symbols.ScatterNdUpdate, "state_scatter", (var_p, idx64, upd_p), (var_p,))
    bound_s = resolver.resolve_abi(logical_op=s_op, hw=_hw("A5"), cann_abi_snapshot=a5_snap, stack_policy=policy,
                                   quant_binding=_QUANT_BF16, requested_layout="ND", abi_query=Slot.of(s_q))
    assert (bound_s.abi_id, bound_s.implementation_id, bound_s.device_kernel_expansion) == (
        cann_symbols.ScatterNdUpdate, "index_scale_scatter", ("ScatterNdUpdate",),
    )

    kp_q = replace(_query("A3", cann_symbols.ScatterNdUpdate, "cache_store", (
        OperandPortSig.create("key_cache", "fp16", "ND", False, (_BLOCK_128, _SINGLE_RANK), "none", (), "none", ()),
        OperandPortSig.create("slot_mapping", "int64", "ND", False, (_DECODE_TOKENS, _SINGLE_RANK), "none", (), "none", ()),
        OperandPortSig.create("updates", "fp16", "ND", False, (_DECODE_TOKENS, _SINGLE_RANK), "dense", (), "none", ()),
    ), (OperandPortSig.create("key_cache", "fp16", "ND", False, (_BLOCK_128, _SINGLE_RANK), "none", (), "none", ()),)),
                   has_kpool_indexer=True)
    kp_op = LogicalOpNode("s0.l0.index_scale_store", "cache_store", 0, "decode", (), (), (), (), "cache_store",
                          logical_attrs=LogicalOpAttributes(cache_kind=Slot.of("index_scale_store"), kv_plane_count=Slot.of(_SINGLE_RANK)))
    bound_kp = resolver.resolve_abi(logical_op=kp_op, hw=_hw("A3"), cann_abi_snapshot=load_cann_abi_snapshot("A3"),
                                    stack_policy=policy, quant_binding=_QUANT_BF16, requested_layout="ND", abi_query=Slot.of(kp_q))
    assert (bound_kp.abi_id, bound_kp.device_kernel_expansion) == (cann_symbols.ScatterNdUpdate, ("ScatterNdUpdate",))


def test_d5_d7_and_d1c_dynamic_quant_grouped_swiglu_and_aclnn_neg() -> None:
    registry = resolve_abi_registry()
    assert registry.device_kernel_expansion("torch_npu.npu_dynamic_quant", "A5", version="9.3.0") == ("DynamicQuantV2",)
    assert registry.device_kernel_expansion("torch_npu.npu_dynamic_quant", "A3", version="9.3.0") == ("DynamicQuant",)

    w4_kernels, _ = _compile_kernels(_DSV41, _A3_SKU, quant="w4a8_dynamic", kv_cache_dtype="bf16", phase="decode")
    w8_kernels, _ = _compile_kernels(_DSV41, _A3_SKU, quant="w8a8_dynamic", kv_cache_dtype="bf16", phase="decode")
    w4_abi = w4_kernels["s0.l2.expert_down_quant"].abi_binding
    w8_abi = w8_kernels["s0.l2.expert_down_quant"].abi_binding
    assert (w4_abi.abi_id, w4_abi.device_kernel_expansion) == (cann_symbols.GroupedMatmulSwigluQuantV2, ("GroupedMatmulSwigluQuantV2",))
    assert (w8_abi.abi_id, w8_abi.device_kernel_expansion) == (cann_symbols.GroupedMatmulSwigluQuant, ("GroupedMatmulSwigluQuant",))

    neg_shape = (_PREFILL_TOKENS, _ROPE_DIM_64)
    neg_bytes = _PREFILL_TOKENS * _ROPE_DIM_64 * _FP32_BYTES
    for arch in ("A3", "A5"):
        snap = load_cann_abi_snapshot(arch)
        neg_in = OperandPortSig.create("self", "fp32", "ND", False, neg_shape, "dense", (), "none", ())
        neg_out = OperandPortSig.create("out", "fp32", "ND", False, neg_shape, "dense", (), "none", ())
        neg_q = _query(arch, NEG_ABI_ID, "neg", (neg_in,), (neg_out,))
        bound = bind_vector_native_abi(neg_q, snap, _hw(arch))
        assert (bound.abi_id, bound.device_kernel_expansion) == (NEG_ABI_ID, ("Neg",))

        in_p = TensorPortContract("self", "ND", DTypeCode.FP32, neg_shape, neg_shape, neg_bytes, neg_bytes)
        out_p = TensorPortContract("out", "ND", DTypeCode.FP32, neg_shape, neg_shape, neg_bytes, neg_bytes)
        vec_sem = VectorSemantics(
            ((PortName("self"), in_p),),
            (VectorTermBinding("out", "unary", "neg", ("self",), neg_shape, DTypeCode.FP32),),
            ((PortName("out"), out_p),),
        )
        neg_node = LogicalOpNode("s0.l2.inv_rope_neg", "elementwise", _LAYER_TWO, "decode", (), (), (), (), "elementwise", semantics=Slot.of(vec_sem))
        resolved = DefaultAbiCapabilityResolver().resolve_abi(
            logical_op=neg_node, hw=_hw(arch), cann_abi_snapshot=snap,
            stack_policy=StackBindingPolicy("vllm-ascend", "decode", "colocated"),
            quant_binding=_QUANT_BF16, requested_layout="ND", abi_query=Slot.of(neg_q),
        )
        assert (resolved.abi_id, resolved.device_kernel_expansion) == (NEG_ABI_ID, ("Neg",))


def test_gate_a_checkpoint_kv_a5_auto_kv_and_mlapo_eligibility() -> None:
    for unquant in (None, "bfloat16", "torch.bfloat16", "float16", "fp32", "auto"):
        qcfg: dict[str, object] = {"quant_method": "quarot_msmodelslim_mxfp8_mxfp4"}
        if unquant is not None:
            qcfg["kv_cache_dtype"] = unquant
        qmap = read_hf_quantization_config({"torch_dtype": "bfloat16", "quantization_config": qcfg}, checkpoint_id="local/v41")
        assert qmap.cache_rule.kv_tag == ""
    for tag, expected in (("fp8_e4m3fn", "FP8_DYNAMIC"), ("c8", "C8")):
        qmap = read_hf_quantization_config(
            {"torch_dtype": "bfloat16", "quantization_config": {"quant_method": "quarot_msmodelslim_mxfp8_mxfp4", "kv_cache_dtype": tag}},
            checkpoint_id=f"local/v41-{tag}",
        )
        assert qmap.cache_rule.kv_tag == expected
    with pytest.raises(ModelingError, match="unknown_checkpoint_quant_tag:kv_cache_dtype:typo_kv"):
        read_hf_quantization_config(
            {"torch_dtype": "bfloat16", "quantization_config": {"quant_method": "quarot_msmodelslim_mxfp8_mxfp4", "kv_cache_dtype": "typo_kv"}},
            checkpoint_id="local/v41-bad",
        )

    base_opts = {"layers": _LAYERS_THREE, "tp": _SINGLE_RANK, "ep": _SINGLE_RANK, "admission_mode": _PROBE}
    assert compose_hub_case(_DSV41, _A5_SKU, options={**base_opts, "quant": "w8a8_dynamic"}).model.quant.value.kv_dtype == "fp8_e4m3"
    assert compose_hub_case(_DSV41, _A5_SKU, options={**base_opts, "quant": "w8a8_dynamic", "kv_cache_dtype": "auto"}).model.quant.value.kv_dtype == "fp8_e4m3"
    assert compose_hub_case(_DSV41, _A5_SKU, options={**base_opts, "quant": "w8a8_dynamic", "kv_cache_dtype": "bf16"}).model.quant.value.kv_dtype == "bf16"
    assert compose_hub_case(_DSV41, _A5_SKU, options={**base_opts, "quant": "bf16"}).model.quant.value.kv_dtype == "bf16"
    assert compose_hub_case("deepseek-v3.2", _A5_SKU, options={**base_opts, "quant": "w8a8_dynamic"}).model.quant.value.kv_dtype == "bf16"
    assert compose_hub_case("deepseek-v4-flash-0731", _A5_SKU, options={**base_opts, "quant": "fp8"}).model.quant.value.kv_dtype == "bf16"
    assert compose_hub_case("kimi-k3.1", _A5_SKU, options={**base_opts, "quant": "w8a8_dynamic"}).model.quant.value.kv_dtype == "bf16"

    _, env = _compile_kernels(_DSV41, _A3_SKU, quant="w4a8_dynamic", kv_cache_dtype="bf16", phase="decode", enable_mlapo=True)
    assert env.feature_plan.fusions.mla_prolog_enabled is False
    assert any(d.rule == "MX-06" for d in env.feature_plan.diagnostics)

    qwen_case = compose_hub_case("qwen3-8b", _A3_SKU, options={
        "layers": _SINGLE_RANK, "tp": _SINGLE_RANK, "admission_mode": _PROBE,
    })
    with pytest.raises(ModelingError, match="MX-06"):
        resolve_hub_environment(
            qwen_case,
            StepRequest("decode", tokens=_DECODE_TOKENS, context=_CONTEXT_512, scope="model", admission_mode=_PROBE),
            feature_options=Slot.of(FeatureRequestOptions(enable_mlapo=Override.of(True))),
        )
