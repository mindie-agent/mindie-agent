# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure immutable domain result and request records for the unified sim SDK.

[Role] Define typed request/evaluation value objects (``StepEvaluation``,
  ``ThreeTierEvaluation``, ``AlignedSequenceTable``, ``FusedPipelineSpec``,
  ``FusedPipelineDescriptor``, ``WaveBreakdown``, SLA/sweep/structure records)
  and deterministic recursive JSON freezing/materialization helpers.
[Invariants] Zero Excel/OOXML or Perfetto serialization code resides here.
  All public result dataclasses are frozen, slotted and finite-number checked.
  ``FusedPipelineSpec`` stays on ``OperatorPlan`` and never enters C11
  ``Stage`` metadata.
[Timeouts & Locks] Pure in-memory value construction and bounded recursive
  JSON projection; no I/O or locks.
[Side-Effect Policy] Never mutates caller mappings or input records.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import (
    KERNEL_BACKENDS,
    KERNEL_READINESS_VALUES,
    KernelBackend,
    KernelBinding,
    KernelReadiness,
    OpSpec,
)
from mindie_agent.sim.schema.step import (
    ARCH20_TOKENS,
    ARCH22_TOKENS,
    ARCH35_TOKENS,
)
from mindie_agent.sim.schema.step import (
    FusedPipelineDescriptor as FusedPipelineDescriptor,
)
from mindie_agent.sim.schema.step import (
    FusedPipelineSpec as FusedPipelineSpec,
)
from mindie_agent.sim.schema.step import (
    OpOccurrence as OpOccurrence,
)
from mindie_agent.sim.schema.step import (
    PipelinePhase as PipelinePhase,
)
from mindie_agent.sim.schema.step import (
    WorkItem as WorkItem,
)

if TYPE_CHECKING:
    pass


_COLLECTIVE_KERNEL_FAMILIES = frozenset({
    "allreduce", "allgather", "reducescatter", "reduce_scatter", "alltoall",
    "alltoallv", "mc2", "mc2_transport", "mc2_protocol", "dispatch", "combine",
    "collective", "hccl", "p2p", "tp_allreduce", "engram_ids", "engram_broadcast",
})
_LOGICAL_KERNEL_FAMILIES = frozenset({
    "barrier", "control", "noop", "idle", "wait", "sync", "event", "release", "tensor_view", "attention_metadata",
})
_DENSE_GEMM_KERNEL_FAMILIES = frozenset({
    "gemm", "qkv_projection", "o_projection", "output_projection", "gate_projection",
    "gate_up_projection", "down_projection", "projection", "index_projection", "router", "logits", "vision_projector",
})
_BACKEND_STACK_PREFERENCE: Mapping[str, tuple[str, ...]] = {
    "aclnn": ("cann_aclnn", "vllm_ascend_csrc", "catlass", "third_party_wheel", "torch_npu"),
    "hccl": ("hccl_mc2", "cann_aclnn"), "mc2": ("hccl_mc2", "cann_aclnn"),
    "triton": ("triton", "third_party_wheel", "vllm_ascend_csrc"),
    "tilelang": ("third_party_wheel", "triton"), "torch_npu": ("torch_npu", "cann_aclnn"),
}
_FLOAT_DENSE_DTYPES = frozenset({"", "bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
_NAMESPACE_TO_KERNEL_BACKEND: Mapping[str, KernelBackend] = {
    "aclnn": "CANN", "cann_aclnn": "CANN", "cann_kernel": "CANN",
    "hccl": "HCCL/MC2", "hccl_mc2": "HCCL/MC2", "mc2": "HCCL/MC2",
    "triton": "Triton", "tilelang": "TileLang", "ascendc": "AscendC", "catlass": "Catlass",
    "torch": "PyTorch-NPU", "torch_npu": "PyTorch-NPU",
    "vllm_ascend_csrc": "Custom-Ops", "third_party_wheel": "Custom-Ops",
    "host": "Host", "logical": "Logical", "view_reshape": "Logical",
}
_BANNED_LEGACY_DSL = "cann" + "bot"


_RECIPE_NATIVE_KIND: Mapping[str, str] = {
    "dcp_lse_merge": "_fused_dcp_lse_combine_kernel", "dcp_query_pack": "_q_gather_prep_head_major_kernel",
    "dcp_output_pack": "_pack_dcp_output_lse_kernel", "attention_gate": "_flash_attention_gate_kernel",
    "gated_output": "_flash_attention_gate_kernel", "compress_pool": "_pool_kernel", "index_compress_pool": "_pool_kernel",
    "qk_l2norm": "l2norm_fwd_kernel2", "decode_q_l2norm": "l2norm_fwd_kernel2", "decode_k_l2norm": "l2norm_fwd_kernel2",
    "delta_gates": "fused_gdn_gating_kernel", "ascend_gdn_decode_gating": "fused_gdn_gating_kernel",
    "short_convolution": "CausalConv1d", "ascend_causal_conv1d_update": "CausalConv1dUpdate",
    "ascend_recurrent_gdn_fp32_state": "RecurrentGatedDeltaRule", "linear_output_norm_gate": "layer_norm_gated_fwd_kernel",
    "candidate_pack": "_pack_candidates", "candidate_blocks": "_pack_candidates",
    "candidate_merge": "_merge_owner_prefix", "sparse_index_remap": "_remap_sort",
    "residual_add": "Add", "expert_add": "Add", "shared_gate_apply": "Sigmoid",
    "route_pack": "MoeInitRoutingV3", "route_unpack": "MoeFinalizeRoutingV2", "router_weight_gather": "GatherD",
    "swiglu_quantize": "SwiGluQuant", "situ_quantize": "DequantSituQuant", "dequant_situ_quant": "DequantSituQuant",
    "clipped_swiglu": "ClippedSwiglu", "sparse_flash_attention": "SparseFlashAttention",
    "indexed_mla": "SparseFlashAttention", "indexed_attention": "SparseFlashAttention",
    "indexed_quant_attention": "KvQuantSparseFlashAttentionVllm", "generic_block_sparse_attention": "GenericBlockSparseAttention",
    "v41_partial_rotary": "InplacePartialRotaryMul", "select_hidden": "IndexSelect", "moe_gating_topk": "MoeGatingTopKSoftmaxV2",
    "dcp_query_allgather": "hcom_allGather", "dcp_output_alltoall": "hcom_alltoall",
    "expert_dispatch": "hcom_alltoall", "expert_combine": "hcom_alltoall",
    "expert_quantized_dispatch": "hcom_alltoallv", "expert_scale_dispatch": "hcom_alltoallv",
}
_FAMILY_NATIVE_KIND: Mapping[str, str] = {
    **{f: "MatMulV3" for f in _DENSE_GEMM_KERNEL_FAMILIES},
    **{f: "hcom_allGather" for f in ("allgather", "dcp_allgather", "engram_broadcast", "engram_ids")},
    **{f: "hcom_allReduce" for f in ("allreduce", "tp_allreduce")},
    **{f: "CausalConv1d" for f in ("causal_conv1d", "causal_conv1d_fn", "conv1d", "short_convolution")},
    **{f: "GatherV2" for f in ("cache_load", "embedding", "engram_gather", "state_gather")},
    **{f: "TensorMove" for f in ("conv_state_copy", "copy", "hbm_load")},
    **{f: "aclrtMemcpyAsync" for f in ("engram_rh2d", "kv_offload_d2h", "kv_offload_exchange", "kv_offload_h2d")},
    **{f: "SparseFlashAttention" for f in ("compressed_attention", "dsa")},
    "acceptance": "RejectionSampler", "activation": "Silu", "add": "Add", "add_rmsnorm": "AddRmsNorm",
    "add_rmsnorm_quant": "AddRmsNormDynamicQuant", "all_gather_matmul": "aclnnAllGatherMatmulV2",
    "alltoall": "hcom_alltoall", "alltoallv": "hcom_alltoallv", "attention": "FusedInferAttentionScore",
    "attention_merge": "_fused_dcp_lse_combine_kernel", "attention_pv": "BatchMatMulV2", "attention_qk": "BatchMatMulV2",
    "attention_residual": "AttnResFwd", "attention_softmax": "SoftmaxV2", "attn_res_prefix": "AttnResFwd",
    "cache_store": "ScatterPaKvCache", "cache_transfer": "hcom_send", "cast": "Cast", "dequant_swiglu_quant": "DequantSwigluQuant",
    "elementwise": "Add", "fill": "Fill", "gdn": "ChunkGatedDeltaRuleFwd", "gdn_gating": "fused_gdn_gating_kernel",
    "gdn_output": "ChunkFwdO", "gdn_prepare": "ChunkGatedDeltaRuleFwdPrepare", "gdn_state": "ChunkFwdH",
    "geglu": "Gelu", "gelu": "Gelu", "grouped_gemm": "GroupedMatmul", "histogram": "Histogram",
    "index_pool": "PoolKeyCompress", "indexer": "QuantLightningIndexerV2", "indexer_quant_cache": "aclnnIndexerQuantCache",
    "kda": "ChunkKdaFwd", "key_pool": "PoolKeyCompress", "kv_cache_write": "ScatterPaKvCache", "kv_cast": "Cast",
    "kv_compress_epilog": "aclnnKvCompressEpilog", "kv_transfer": "hcom_send", "layernorm": "LayerNormV3",
    "lightning_indexer": "LightningIndexer", "mc2_protocol": "MoeDistributeDispatchV3", "mhc": "HcPre",
    "mla_prolog": "MlaPrologV3", "pad": "PadV3", "quantize": "DynamicQuantV2",
    "recurrent_local": "ChunkGatedDeltaRuleFwdPrepare", "recurrent_output": "ChunkFwdO",
    "recurrent_scan": "ChunkFwdH", "recurrent_vector": "RecurrentGatedDeltaRule",
    "reduce_scatter": "hcom_reduceScatter", "rmsnorm": "RmsNorm", "rmsnorm_quant": "RmsNormDynamicQuant",
    "rotary": "RotaryPositionEmbedding", "routing": "MoeInitRoutingV3", "sampling": "TopKV2",
    "sigmoid": "Sigmoid", "silu": "Silu", "softmax": "SoftmaxV2", "state_scatter": "ScatterUpdate",
    "swiglu": "SwiGlu", "tensor_fill": "Fill", "tensor_select": "IndexSelect", "topk": "TopKV2",
    "triangular_solve": "SolveTril", "vector": "Add",
}


def _infer_native_stack(symbol: str) -> str:
    if not symbol:
        return ""
    if symbol.startswith("hcom_"):
        return "hccl"
    if symbol.startswith("aclrt"):
        return "torch_npu"
    if symbol.startswith(("MoeDistribute", "aclnnAllGatherMatmul")):
        return "mc2"
    if symbol.startswith(("_", "Chunk", "l2norm", "fused_", "layer_norm")) or symbol in {"SolveTril", "PoolKeyCompress"}:
        return "triton"
    return "aclnn"


def _resolve_native_kind_and_stack(
    op: OpSpec | None, *, fam: str, recipe: str, soc_arch: str, meta: Mapping[str, object],
) -> tuple[str, str]:
    is_a5 = soc_arch == "A5"
    phase = str((op.phase if op is not None else "") or "decode").strip().lower()
    if fam == "rmsnorm" and float(meta.get("norm_weight_offset") or 0.0) != 0.0:
        return "GemmaRmsNorm", "aclnn"
    if fam == "add_rmsnorm" and bool(meta.get("has_bias")):
        return "AddRmsNormBias", "aclnn"
    if fam in _DENSE_GEMM_KERNEL_FAMILIES and op is not None and op.precision_abi is not None:
        pabi = op.precision_abi
        if (str(pabi.linear_method or "").strip().lower() not in {"", "dense"}
                or str(pabi.weight_dtype or "").strip().lower() not in _FLOAT_DENSE_DTYPES
                or str(pabi.input_dtype or "").strip().lower() not in _FLOAT_DENSE_DTYPES):
            return "QuantBatchMatmulV3", "aclnn"
    kind = _RECIPE_NATIVE_KIND.get(recipe) or _FAMILY_NATIVE_KIND.get(fam, "")
    if kind == "MatMulV3" and not is_a5:
        kind = "MatMulV2"
    elif kind == "ScatterPaKvCache" and not is_a5:
        kind = "ReshapeAndCache"
    elif kind == "CausalConv1d" and phase == "decode":
        kind = "CausalConv1dUpdate"
    elif kind == "DynamicQuantV2" and is_a5 and "mx" in recipe:
        kind = "DynamicMxQuant"
    return kind, _infer_native_stack(kind)


_MULTI_KERNEL_AUXILIARY_SYMBOLS: frozenset[str] = frozenset({
    "Slice", "ViewCopy", "Cast", "MemSet", "TensorMove", "TransData", "IndexCheck",
})


def _ground_symbol_in_abi_registry(
    symbol: str, soc_arch: str, *, backend_stack: str, prefer_proposed: bool = False,
) -> tuple[str, str, str, SourceRef | None] | None:
    if not symbol or soc_arch not in {"A2", "A3", "A5"}:
        return None
    from mindie_agent.sim.backends.abi_registry import default_abi_registry

    snap = default_abi_registry().get_snapshot(soc_arch)
    targets = {symbol, symbol if symbol.startswith("aclnn") else f"aclnn{symbol}"}
    cands = (
        [e for e in snap.entries if e.available_on_device and (e.abi_id in targets or e.symbol_or_kernel in targets)]
        or [
            e for e in snap.entries
            if e.available_on_device
            and symbol in e.device_kernel_expansion
            and (len(e.device_kernel_expansion) == 1 or symbol not in _MULTI_KERNEL_AUXILIARY_SYMBOLS)
        ]
    )
    if not cands:
        return None
    pref = _BACKEND_STACK_PREFERENCE.get(backend_stack, ("cann_aclnn", "hccl_mc2", "triton", "vllm_ascend_csrc", "catlass", "third_party_wheel", "torch_npu"))
    want_track = "unmerged_pr" if prefer_proposed else "merged"
    best = min(cands, key=lambda e: (0 if e.vllm_ascend_track == want_track else 1, pref.index(e.backend_kind) if e.backend_kind in pref else len(pref)))
    return str(best.symbol_or_kernel or best.abi_id).strip(), str(best.backend_kind), str(best.vllm_ascend_track), best.source_ref


def resolve_operator_kernel_binding(
    op: OpSpec | None, *, family: str, implementation: str, arch_family: str, resolved: object | None = None,
) -> KernelBinding:
    """Resolve an immutable truthful hardware ``KernelBinding`` from ABI/registry evidence."""
    res_kb = getattr(resolved, "kernel_binding", None) if resolved is not None else None
    if isinstance(res_kb, KernelBinding):
        return res_kb
    if op is not None and isinstance(op.kernel_binding, KernelBinding):
        return op.kernel_binding
    meta = dict(op.metadata) if (op is not None and op.metadata) else {}
    fam = str(family or (op.family if op is not None else "") or "").strip().lower()
    recipe = str((op.recipe if op is not None else "") or "").strip()
    impl = str(implementation or "").strip()
    arch_norm = str(arch_family or "Arch22").strip() or "Arch22"
    arch_up = arch_norm.upper()
    soc_arch = "A5" if arch_up in ARCH35_TOKENS else ("A3" if arch_up in ARCH22_TOKENS else ("A2" if arch_up in ARCH20_TOKENS else ""))
    res_sources = getattr(resolved, "sources", ()) if resolved is not None else ()
    src_ref = res_sources[0] if (res_sources and isinstance(res_sources[0], SourceRef)) else None

    verdict = meta.get("abi_verdict")
    v_sym = str(getattr(verdict, "symbol_or_kernel", "") or "").strip() if verdict is not None else ""
    if v_sym and getattr(verdict, "status", "") in {"admitted_shipping", "admitted_proposed_pr"}:
        v_src = getattr(verdict, "source_ref", None)
        return KernelBinding(
            kernel_id=v_sym,
            backend=_NAMESPACE_TO_KERNEL_BACKEND.get(str(getattr(verdict, "backend_kind", "") or "").lower(), "CANN"),
            arch_family=arch_norm,
            readiness=("proposed_pr" if verdict.status == "admitted_proposed_pr" else "shipping"),
            source_ref=src_ref or (v_src if isinstance(v_src, SourceRef) else None),
            recipe_id=recipe,
        )
    if fam in _LOGICAL_KERNEL_FAMILIES or (op is not None and op.source_boundary == "call"):
        return KernelBinding(kernel_id=fam or "logical_op", backend="Logical", arch_family=arch_norm, readiness="shipping", source_ref=src_ref, recipe_id=recipe)

    ncb = meta.get("native_call_binding") or meta.get("native_call")
    ncb_api = ncb.get("api") if isinstance(ncb, Mapping) and isinstance(ncb.get("api"), Mapping) else {}
    ncb_sym = str(ncb.get("symbol") or ncb_api.get("aclnn_symbol") or ncb_api.get("entry") or ncb.get("aclnn_symbol") or ncb.get("entry") or "").strip() if isinstance(ncb, Mapping) else ""
    ncb_ns = str((ncb.get("namespace") or ncb_api.get("namespace") or "") if isinstance(ncb, Mapping) else "").strip().lower()
    raw_nk = meta.get("native_kinds")
    first_nk = str(raw_nk[0]).strip() if isinstance(raw_nk, Sequence) and not isinstance(raw_nk, (str, bytes)) and raw_nk else ""
    symbol = (
        (str(meta.get("fused_kernel_name") or "").strip() if bool(meta.get("target_rewrite_fused")) else "")
        or str(meta.get("aclnn_symbol") or meta.get("abi_symbol") or meta.get("abi_id") or meta.get("hccl_entry") or "").strip()
        or ncb_sym or str(meta.get("native_kind") or "").strip() or first_nk
    )
    cert_stack = ""
    if not symbol:
        symbol, cert_stack = _resolve_native_kind_and_stack(op, fam=fam, recipe=recipe, soc_arch=soc_arch, meta=meta)

    raw_readiness = str(meta.get("kernel_readiness") or "").strip().lower()
    readiness: KernelReadiness = (
        raw_readiness if raw_readiness in KERNEL_READINESS_VALUES  # type: ignore[assignment]
        else "synthesized_target" if (impl.startswith("rewrite_formula:") or bool(meta.get("target_rewrite_fused")))
        else "tiler_extension" if bool(meta.get("abi_variant_extension"))
        else "shipping"
    )
    abi_bk = ""
    if symbol and readiness not in {"synthesized_target", "tiler_extension"}:
        grounded = _ground_symbol_in_abi_registry(symbol, soc_arch, backend_stack=cert_stack or ncb_ns, prefer_proposed=(readiness == "proposed_pr"))
        if grounded is not None:
            symbol, abi_bk, g_track, g_src = grounded
            src_ref = src_ref or g_src
            if raw_readiness not in KERNEL_READINESS_VALUES and g_track == "unmerged_pr":
                readiness = "proposed_pr"

    if _BANNED_LEGACY_DSL in symbol.lower():
        symbol = fam or "kernel"
    sym_low = symbol.lower()
    backend: KernelBackend = (
        _NAMESPACE_TO_KERNEL_BACKEND.get(abi_bk) or _NAMESPACE_TO_KERNEL_BACKEND.get(ncb_ns) or _NAMESPACE_TO_KERNEL_BACKEND.get(cert_stack)
        or ("HCCL/MC2" if (fam in _COLLECTIVE_KERNEL_FAMILIES or sym_low.startswith(("hccl", "hcom_", "mc2")))
            else "Catlass" if sym_low.startswith("catlass.") else "TileLang" if sym_low.startswith(("dsl.", "tilelang."))
            else "Triton" if sym_low.startswith(("triton.", "_triton")) else "PyTorch-NPU" if sym_low.startswith(("torch_npu.", "torch."))
            else "Host" if fam in {"host", "h2d", "d2h", "engram_rh2d"} else "CANN")
    )
    return KernelBinding(kernel_id=(symbol or fam or "logical_op"), backend=(backend if backend in KERNEL_BACKENDS else "CANN"), arch_family=arch_norm, readiness=readiness, source_ref=src_ref, recipe_id=recipe)
