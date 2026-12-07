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

from collections.abc import Hashable, Mapping, Sequence
from types import MappingProxyType
from typing import NotRequired, Protocol, TypedDict, runtime_checkable

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.symbols import (
    CANN_API_BACKEND,
    CANN_CALL_NAMESPACE,
    CANN_ENTRY_PREFIX,
)
from mindie_agent.sim.ir.bindings import ResolvedAbiCapability, validate_executable_abi
from mindie_agent.sim.ir.op_domain_contracts import NativeCallDeclaration
from mindie_agent.sim.ir.op_execution_contracts import OpLoweringContract
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.abi import ProbedAbiEntry
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import PlainJsonValue
from mindie_agent.sim.schema.operators import (
    KERNEL_BACKENDS,
    KernelBackend,
    KernelBinding,
    KernelReadiness,
    OpSpec,
)
from mindie_agent.sim.schema.stack import StackValue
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

from .program.binding import _MetadataValue

_TransportValue = (
    None | bool | int | float | str
    | tuple["_TransportValue", ...] | list["_TransportValue"]
    | dict[Hashable, "_TransportValue"]
)
_TransportRecord = dict[str, _TransportValue]


class _TransportReceiptFields(TypedDict, total=False):
    transport_obligations: _TransportRecord
    transport_bound_ms: float
    evaluated_group_ranks: list[list[int]] | None


_OperatorPayload = Mapping[str, "StackValue | Mapping[str, StackValue]"]
_PreparedMetaDiff = tuple[dict[str, "StackValue"], tuple[str, ...]]


class _OperatorCostRow(_TransportReceiptFields):
    physical_id: str
    operator: _OperatorPayload
    occurrences: int
    program: str
    declared_service: dict[str, float]
    service_delta: dict[str, float]
    duration_ms: float
    total_ms: float
    input_ready_ms: float
    service_before_input: dict[str, float]
    serviced: dict[str, float]
    peak_buffers: dict[str, float]
    peak_buffers_per_unit: dict[str, float]
    remaining_buffers: dict[str, float]
    live_tasks: int
    basis: dict[str, _MetadataValue]
    replica: NotRequired[int]
    cohort_id: NotRequired[str]
    warm_duration_ms: NotRequired[float]
    joint_native_service: NotRequired[dict[str, _MetadataValue]]
    analytical_reference_work: NotRequired[dict[str, float]]
    work_basis: NotRequired[str]
    service_regime: NotRequired[dict[str, _MetadataValue]]
    diagnostic_primitive: NotRequired[dict[str, PlainJsonValue]]
    communication: NotRequired[_MetadataValue]
    isolation_boundary: NotRequired[str]
    cohort_replicas: NotRequired[list[int]]
    cohort_duration_ms: NotRequired[float]
    service_attribution: NotRequired[str]
    local_copy_bytes: NotRequired[list[int]]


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
_BACKEND_STACK_PREFERENCE: Mapping[str, tuple[str, ...]] = MappingProxyType({
    CANN_CALL_NAMESPACE: (CANN_API_BACKEND, "ascend_custom_ops", "catlass", "third_party_wheel", "torch_npu"),
    "hccl": ("hccl_mc2", CANN_API_BACKEND), "mc2": ("hccl_mc2", CANN_API_BACKEND),
    "triton": ("triton", "third_party_wheel", "ascend_custom_ops"),
    "tilelang": ("third_party_wheel", "triton"), "torch_npu": ("torch_npu", CANN_API_BACKEND),
})
_FLOAT_DENSE_DTYPES = frozenset({"", "bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
_NAMESPACE_TO_KERNEL_BACKEND: Mapping[str, KernelBackend] = MappingProxyType({
    CANN_CALL_NAMESPACE: "CANN", CANN_API_BACKEND: "CANN", "cann_kernel": "CANN",
    "hccl": "HCCL/MC2", "hccl_mc2": "HCCL/MC2", "mc2": "HCCL/MC2",
    "triton": "Triton", "tilelang": "TileLang", "ascendc": "AscendC", "catlass": "Catlass",
    "torch": "PyTorch-NPU", "torch_npu": "PyTorch-NPU",
    "ascend_custom_ops": "Custom-Ops", "third_party_wheel": "Custom-Ops",
    "host": "Host", "logical": "Logical", "view_reshape": "Logical",
})
_BANNED_LEGACY_DSL = "cann" + "bot"


_RECIPE_NATIVE_KIND: Mapping[str, str] = MappingProxyType({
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
})
_FAMILY_NATIVE_KIND: Mapping[str, str] = MappingProxyType({
    **{f: "MatMulV3" for f in _DENSE_GEMM_KERNEL_FAMILIES},
    **{f: "hcom_allGather" for f in ("allgather", "dcp_allgather", "engram_broadcast", "engram_ids")},
    **{f: "hcom_allReduce" for f in ("allreduce", "tp_allreduce")},
    **{f: "CausalConv1d" for f in ("causal_conv1d", "causal_conv1d_fn", "conv1d", "short_convolution")},
    **{f: "GatherV2" for f in ("cache_load", "embedding", "engram_gather", "state_gather")},
    **{f: "TensorMove" for f in ("conv_state_copy", "copy", "hbm_load")},
    **{f: "aclrtMemcpyAsync" for f in ("engram_rh2d", "kv_offload_d2h", "kv_offload_exchange", "kv_offload_h2d")},
    **{f: "SparseFlashAttention" for f in ("compressed_attention", "dsa")},
    "acceptance": "RejectionSampler", "activation": "Silu", "add": "Add", "add_rmsnorm": "AddRmsNorm",
    "add_rmsnorm_quant": "AddRmsNormDynamicQuant", "all_gather_matmul": cann_symbols.AllGatherMatmulV2,
    "alltoall": "hcom_alltoall", "alltoallv": "hcom_alltoallv", "attention": "FusedInferAttentionScore",
    "attention_merge": "_fused_dcp_lse_combine_kernel", "attention_pv": "BatchMatMulV2", "attention_qk": "BatchMatMulV2",
    "attention_residual": "AttnResFwd", "attention_softmax": "SoftmaxV2", "attn_res_prefix": "AttnResFwd",
    "cache_store": "ScatterPaKvCache", "cache_transfer": "hcom_send", "cast": "Cast", "dequant_swiglu_quant": "DequantSwigluQuant",
    "elementwise": "Add", "fill": "Fill", "gdn": "ChunkGatedDeltaRuleFwd", "gdn_gating": "fused_gdn_gating_kernel",
    "gdn_output": "ChunkFwdO", "gdn_prepare": "ChunkGatedDeltaRuleFwdPrepare", "gdn_state": "ChunkFwdH",
    "geglu": "Gelu", "gelu": "Gelu", "grouped_gemm": "GroupedMatmul", "histogram": "Histogram",
    "index_pool": "PoolKeyCompress", "indexer": "QuantLightningIndexerV2", "indexer_quant_cache": cann_symbols.IndexerQuantCache,
    "kda": "ChunkKdaFwd", "key_pool": "PoolKeyCompress", "kv_cache_write": "ScatterPaKvCache", "kv_cast": "Cast",
    "kv_compress_epilog": cann_symbols.KvCompressEpilog, "kv_transfer": "hcom_send", "layernorm": "LayerNormV3",
    "lightning_indexer": "LightningIndexer", "mc2_protocol": "MoeDistributeDispatchV3", "mhc": "HcPre",
    "mla_prolog": "MlaPrologV3", "pad": "PadV3", "quantize": "DynamicQuantV2",
    "recurrent_local": "ChunkGatedDeltaRuleFwdPrepare", "recurrent_output": "ChunkFwdO",
    "recurrent_scan": "ChunkFwdH", "recurrent_vector": "RecurrentGatedDeltaRule",
    "reduce_scatter": "hcom_reduceScatter", "rmsnorm": "RmsNorm", "rmsnorm_quant": "RmsNormDynamicQuant",
    "rotary": "RotaryPositionEmbedding", "routing": "MoeInitRoutingV3", "sampling": "TopKV2",
    "sigmoid": "Sigmoid", "silu": "Silu", "softmax": "SoftmaxV2", "state_scatter": "ScatterUpdate",
    "swiglu": "SwiGlu", "tensor_fill": "Fill", "tensor_select": "IndexSelect", "topk": "TopKV2",
    "triangular_solve": "SolveTril", "vector": "Add",
})


def _infer_native_stack(symbol: str) -> str:
    if not symbol:
        return ""
    if symbol.startswith("hcom_"):
        return "hccl"
    if symbol.startswith("aclrt"):
        return "torch_npu"
    if symbol.startswith(("MoeDistribute", cann_symbols.AllGatherMatmul)):
        return "mc2"
    if symbol.startswith(("_", "Chunk", "l2norm", "fused_", "layer_norm")) or symbol in {"SolveTril", "PoolKeyCompress"}:
        return "triton"
    return CANN_CALL_NAMESPACE


def _resolve_native_kind_and_stack(
    op: OpSpec | None, *, fam: str, recipe: str, soc_arch: str,
) -> tuple[str, str]:
    is_a5 = soc_arch == "A5"
    phase = str((op.phase if op is not None else "") or "decode").strip().lower()
    if fam == "rmsnorm":
        declared_offset = op.execution.pointwise.norm_weight_offset if op is not None else Slot()
        offset = declared_offset.value_or(0.0)
        if offset:
            if not isinstance(offset, (str, int, float)):
                raise TypeError(f"invalid_norm_weight_offset:{offset!r}")
            if float(offset) != 0.0:
                return "GemmaRmsNorm", CANN_CALL_NAMESPACE
    declared_bias = op.execution.pointwise.norm_has_bias if op is not None else Slot()
    if fam == "add_rmsnorm" and declared_bias.value_or(False):
        return "AddRmsNormBias", CANN_CALL_NAMESPACE
    if fam in _DENSE_GEMM_KERNEL_FAMILIES and op is not None and op.precision_abi.present:
        pabi = op.precision_abi.value
        if (str(pabi.linear_method).strip().lower() not in {"", "dense"}
                or str(pabi.weight_dtype or "").strip().lower() not in _FLOAT_DENSE_DTYPES
                or str(pabi.input_dtype or "").strip().lower() not in _FLOAT_DENSE_DTYPES):
            return "QuantBatchMatmulV3", CANN_CALL_NAMESPACE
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
    from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry

    registry = resolve_abi_registry()
    if not symbol or soc_arch not in registry.archs:
        return None
    snap = registry.get_snapshot(soc_arch)
    targets = {symbol, symbol if symbol.startswith(CANN_ENTRY_PREFIX) else f"{CANN_ENTRY_PREFIX}{symbol}"}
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
    pref = _BACKEND_STACK_PREFERENCE.get(backend_stack, (CANN_API_BACKEND, "hccl_mc2", "triton", "ascend_custom_ops", "catlass", "third_party_wheel", "torch_npu"))
    want_track = "unmerged_pr" if prefer_proposed else "merged"

    def preference(entry: ProbedAbiEntry) -> tuple[int, int]:
        return (0 if entry.upstream_track == want_track else 1,
                pref.index(entry.backend_kind) if entry.backend_kind in pref else len(pref))

    best = min(cands, key=preference)
    return str(best.symbol_or_kernel or best.abi_id).strip(), str(best.backend_kind), str(best.upstream_track), best.source_ref


@runtime_checkable
class _ResolvedKernelBinding(Protocol):
    @property
    def kernel_binding(self) -> KernelBinding | None: ...


@runtime_checkable
class _ResolvedSources(Protocol):
    @property
    def sources(self) -> Sequence[SourceRef]: ...


def resolve_operator_kernel_binding(
    op: OpSpec | None, *, family: str, implementation: str, arch_family: str,
    resolved: _ResolvedKernelBinding | _ResolvedSources | None = None, abi: ResolvedAbiCapability | None = None,
    require_executable: bool = False,
) -> KernelBinding | None:
    """Resolve an immutable truthful hardware ``KernelBinding`` from ABI/registry evidence."""
    if abi is not None:
        try:
            binding = validate_executable_abi(abi)
        except ValueError as exc:
            if require_executable:
                raise ModelingError(f"unresolved_executable_kernel_binding:{abi.implementation_id}") from exc
            return None
        if binding.abi_verification_basis in {"caller_unverified", "composite_fallback"}:
            if require_executable:
                raise ModelingError(f"unverified_executable_kernel_binding:{binding.implementation_id}")
            return None
        return KernelBinding(
            kernel_id=binding.aclnn_symbol,
            backend=_NAMESPACE_TO_KERNEL_BACKEND.get(binding.launch_path, "Custom-Ops"),
            arch_family=arch_family,
            readiness="proposed_pr" if binding.abi_verification_basis == "proposed_pr" else "shipping",
            recipe_id=binding.implementation_id,
        )
    if require_executable:
        raise ModelingError(f"canonical_executable_abi_required:{implementation}")
    if isinstance(resolved, _ResolvedKernelBinding) and isinstance(resolved_binding := resolved.kernel_binding, KernelBinding):
        return resolved_binding
    if op is not None and op.kernel_binding.present:
        return op.kernel_binding.value
    fam = str(family or (op.family if op is not None else "") or "").strip().lower()
    recipe = str((op.recipe if op is not None else "") or "").strip()
    impl = str(implementation or "").strip()
    arch_norm = str(arch_family or "Arch22").strip() or "Arch22"
    arch_up = arch_norm.upper()
    soc_arch = "A5" if arch_up in ARCH35_TOKENS else ("A3" if arch_up in ARCH22_TOKENS else ("A2" if arch_up in ARCH20_TOKENS else arch_up))
    res_sources = resolved.sources if isinstance(resolved, _ResolvedSources) else ()
    src_ref = res_sources[0] if (res_sources and isinstance(res_sources[0], SourceRef)) else None

    if fam in _LOGICAL_KERNEL_FAMILIES or (op is not None and op.source_boundary == "call"):
        return KernelBinding(kernel_id=fam or "logical_op", backend="Logical", arch_family=arch_norm, readiness="shipping", source_ref=Slot.of(src_ref) if src_ref is not None else Slot(), recipe_id=recipe)

    lowering = op.execution.lowering if op is not None else OpLoweringContract()
    call = lowering.native_call.value_or(NativeCallDeclaration())
    call_kind = call.native_kinds[0] if call.native_kinds else ""
    first_kind = lowering.native_kinds[0].value if lowering.native_kinds else ""
    symbol = (
        (lowering.aclnn_symbol.value.value if lowering.aclnn_symbol.present else "")
        or lowering.abi_id.value_or("") or call.abi_id.value_or("")
        or (lowering.native_kind.value.value if lowering.native_kind.present else "")
        or first_kind or call_kind
    )
    cert_stack = ""
    if not symbol:
        symbol, cert_stack = _resolve_native_kind_and_stack(op, fam=fam, recipe=recipe, soc_arch=soc_arch)
    readiness: KernelReadiness = (
        "synthesized_target" if impl.startswith("rewrite_formula:") else "shipping"
    )
    abi_bk = ""
    if symbol and readiness not in {"synthesized_target", "tiler_extension"}:
        grounded = _ground_symbol_in_abi_registry(symbol, soc_arch, backend_stack=cert_stack, prefer_proposed=(readiness == "proposed_pr"))
        if grounded is None:
            return None
        symbol, abi_bk, g_track, g_src = grounded
        src_ref = src_ref or g_src
        readiness = "proposed_pr" if g_track == "unmerged_pr" else "shipping"

    if not symbol or _BANNED_LEGACY_DSL in symbol.lower():
        return None
    sym_low = symbol.lower()
    backend: KernelBackend = (
        _NAMESPACE_TO_KERNEL_BACKEND.get(abi_bk) or _NAMESPACE_TO_KERNEL_BACKEND.get(cert_stack)
        or ("HCCL/MC2" if (fam in _COLLECTIVE_KERNEL_FAMILIES or sym_low.startswith(("hccl", "hcom_", "mc2")))
            else "Catlass" if sym_low.startswith("catlass.") else "TileLang" if sym_low.startswith(("dsl.", "tilelang."))
            else "Triton" if sym_low.startswith(("triton.", "_triton")) else "PyTorch-NPU" if sym_low.startswith(("torch_npu.", "torch."))
            else "Host" if fam in {"host", "h2d", "d2h", "engram_rh2d"} else "CANN")
    )
    return KernelBinding(kernel_id=symbol, backend=(backend if backend in KERNEL_BACKENDS else "CANN"), arch_family=arch_norm, readiness=readiness, source_ref=Slot.of(src_ref) if src_ref is not None else Slot(), recipe_id=recipe)
