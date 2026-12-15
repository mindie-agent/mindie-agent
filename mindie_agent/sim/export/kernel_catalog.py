# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Domain-standard Ascend submodule, macro-module, and kernel catalog classifier.

[Role] Map lowered ``mindie_sim`` operators into:
  (1) domain-standard Ascend submodules (zero ``Other``),
  (2) architectural macro-modules for Sheet 1 executive duration & share % tables,
  (3) single-source architecture-aware Ascend kernel identities projected from
      ``NativeCallBinding`` / ``export_op_structure`` / typed operator family
      capabilities, with honest empty ``ascend_kernel`` for logical-only rows
      and zero guessed source file paths.
[Invariants] Zero banned internal Python simulator recipe names, internal stage
  names (``step5_*``), cross-generation aliases (A5 MLA ``FusedInferAttentionScore``,
  A5 ``dispatch_ffn_combine``, or cross-gen executor tags), or generic fallback
  strings escape into ``ascend_kernel``. Every operator classifies into a valid
  non-``Other`` submodule and one macro-module.
[Timeouts & Locks] Pure deterministic in-memory lookup; no I/O, locks, or device
  contexts.
[Side-Effect Policy] Read-only over ``LogicalOpNode``, ``PhysicalKernelOp``,
  ``NativeCallBinding``, and ``Case`` metadata.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Protocol, SupportsIndex, SupportsInt, TypeAlias, TypeGuard, runtime_checkable

from mindie_agent.contracts.abi_registry.symbols import (
    CANN_API_BACKEND,
    CANN_ASCENDC_BACKEND_LABEL,
    CANN_CALL_NAMESPACE,
)
from mindie_agent.sim.catalog.implementation_evidence import operator_contract_wire
from mindie_agent.sim.catalog.quant import projection_quant
from mindie_agent.sim.ir.bindings import domain_id_text
from mindie_agent.sim.ir.cache_abi import KvChannelQuantization
from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.leaf_linkage import TokenRouteWitness
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    MatrixKernelSpec,
    RecurrentKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import OpShardingContract
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import JsonNull
from mindie_agent.sim.schema.abi import AbiQueryKey, AbiSupportVerdict
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model_types import LayerPlan
from mindie_agent.sim.schema.operators import (
    KernelBinding,
    TensorPrecisionABI,
)
from mindie_agent.sim.schema.parallel import local_kv_heads
from mindie_agent.sim.schema.report import (
    ATTN_4D_RANK,
    ATTN_5D_RANK,
    BACKEND_ASCENDC,
    BACKEND_CANN,
    BACKEND_CATLASS,
    BACKEND_HCCL_MC2,
    BACKEND_TILELANG,
    BACKEND_TORCH_NPU,
    BACKEND_TRITON,
    BANNED_IMPLEMENTATION_NAMES,
    COLLECTIVE_FAMILIES,
    GEMM_SHAPE_RANK,
    KERNEL_STATUS_EXISTING,
    KERNEL_STATUS_EXTEND_TILING,
    KERNEL_STATUS_FRAMEWORK,
    KERNEL_STATUS_NEW_OP,
    MACRO_MOD_COLLECTIVES,
    MACRO_MOD_DENSE_FFN,
    MACRO_MOD_DRAFT_LAYERS,
    MACRO_MOD_DSA_LI,
    MACRO_MOD_ENGRAM,
    MACRO_MOD_GATED_O_PROJ,
    MACRO_MOD_KDA_GDN,
    MACRO_MOD_LATENT_ATTN,
    MACRO_MOD_MLA_PROLOG,
    MACRO_MOD_MOE_ROUTED,
    MACRO_MOD_MOE_ROUTER,
    MACRO_MOD_MOE_SHARED,
    MACRO_MOD_RESIDUAL_NORM,
    MACRO_MOD_VERIFY_HEAD,
    MACRO_MOD_VISION,
    MATRIX_2D_RANK,
    MAX_SOURCE_REF_SUMMARY_LEN,
    SUB_ATTN_RES,
    SUB_DENSE_FFN,
    SUB_DSA_LI,
    SUB_EMBED_TAIL,
    SUB_ENGRAM_PLE,
    SUB_GATED_MLA_O,
    SUB_GDN,
    SUB_KDA,
    SUB_LATENT_ATTN,
    SUB_MLA_PROLOG,
    SUB_MOE_ROUTED,
    SUB_MOE_ROUTER,
    SUB_MOE_SHARED,
    SUB_STD_ATTN,
    SUB_VISION,
    AscendKernelDescriptor,
    OperatorExportRow,
)
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.structure_native import WireFields

_LAYER_PATTERN = re.compile(r"(?:^|\.)l(\d+)(?:\.|$)")
_CONTEXT_KV_PATTERN = re.compile(r"context_kv(\d+)(?:\.|$)")
_MOE_EP_COMM_FAMILIES = frozenset({
    "dispatch", "combine", "mc2", "mc2_protocol", "mc2_transport",
})
_DTYPE_UPPER_MAP: Mapping[str, str] = MappingProxyType({
    "bf16": "BF16", "bfloat16": "BF16", "fp16": "FP16", "float16": "FP16",
    "fp32": "FP32", "float32": "FP32", "fp8": "FP8", "fp8_e4m3": "FP8",
    "fp8_e5m2": "FP8", "mxfp4": "MXFP4", "mx_fp4": "MXFP4", "fp4": "MXFP4",
    "fp4_e2m1": "MXFP4", "mxfp8": "MXFP8", "mx_fp8": "MXFP8",
    "int8": "INT8", "int4": "INT4", "int32": "INT32", "int64": "INT64",
})
_MXFP4_DTYPE_TOKENS = frozenset({"mxfp4", "mx_fp4", "mxfp4_e2m1", "fp4", "fp4_e2m1"})
_SCOPE_ATOM_PREFIXES = ("attention.", "ffn.", "shared.", "final.")


# Export callers can supply legacy attribute records with only some of these fields.
@runtime_checkable
class _HasRepository(Protocol):
    @property
    def repository(self) -> str | None: ...


@runtime_checkable
class _HasRelativePath(Protocol):
    @property
    def relative_path(self) -> str | None: ...


@runtime_checkable
class _HasPath(Protocol):
    @property
    def path(self) -> str | None: ...


@runtime_checkable
class _HasAclnnSymbol(Protocol):
    @property
    def aclnn_symbol(self) -> str | None: ...


@runtime_checkable
class _HasEntry(Protocol):
    @property
    def entry(self) -> str | None: ...


@runtime_checkable
class _HasSymbol(Protocol):
    @property
    def symbol(self) -> str | None: ...


@runtime_checkable
class _HasKernelId(Protocol):
    @property
    def kernel_id(self) -> str | None: ...


@runtime_checkable
class _HasNamespace(Protocol):
    @property
    def namespace(self) -> str | None: ...


@runtime_checkable
class _HasBackend(Protocol):
    @property
    def backend(self) -> str | None: ...


@runtime_checkable
class _HasSource(Protocol):
    @property
    def source(self) -> _ProjectionValue: ...


@runtime_checkable
class _HasReadiness(Protocol):
    @property
    def readiness(self) -> str | None: ...


_ExportOp: TypeAlias = LogicalOpNode | PhysicalKernelOp
_SourceAttributes: TypeAlias = _HasRepository | _HasRelativePath | _HasPath
_ProjectionValue: TypeAlias = (
    "JsonNull | bool | int | float | str | KvChannelQuantization | TokenRouteWitness | AbiQueryKey | AbiSupportVerdict | CaptureSegmentKey | _SourceAttributes"
    " | bytes | bytearray | memoryview | None | Iterable[_ProjectionValue] | Mapping[str, _ProjectionValue]"
)
_ProjectionRecord: TypeAlias = Mapping[str, _ProjectionValue]
_NativeBinding: TypeAlias = (
    _ProjectionRecord | _HasAclnnSymbol | _HasEntry | _HasSymbol | _HasKernelId
    | _HasNamespace | _HasBackend | _HasSource | _HasReadiness
)


def _field(fields: _ProjectionRecord, key: str) -> _ProjectionValue:
    """Read a declared field while preserving its wire value and absence."""
    return fields.get(key)


def _is_record(value: _ProjectionValue) -> TypeGuard[_ProjectionRecord]:
    return isinstance(value, Mapping)


def _is_sequence(value: _ProjectionValue) -> TypeGuard[Sequence[_ProjectionValue]]:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _is_array(value: _ProjectionValue) -> TypeGuard[Sequence[_ProjectionValue]]:
    return isinstance(value, (list, tuple))


def _is_iterable(value: _ProjectionValue) -> TypeGuard[Iterable[_ProjectionValue]]:
    return isinstance(value, Iterable)


def _record_field(value: _ProjectionValue, key: str) -> _ProjectionValue:
    return _field(value, key) if _is_record(value) else None


def _int_value(value: _ProjectionValue) -> int:
    if isinstance(value, (str, bytes, bytearray, memoryview, float, SupportsInt, SupportsIndex)):
        return int(value)
    raise TypeError(f"int() argument must be a string, a bytes-like object or a real number, not '{type(value).__name__}'")


def export_op_contract_wire(spec: _ExportOp | None) -> WireFields:
    """Single-point read-only contract projection over ``LogicalOpNode`` / ``PhysicalKernelOp``."""
    if spec is None:
        return {}
    sem = spec.semantics
    match spec:
        case LogicalOpNode():
            return operator_contract_wire(spec)
        case PhysicalKernelOp():
            wire: WireFields = {
                "aclnn_symbol": spec.abi_binding.aclnn_symbol,
                "graph_captured": spec.capture_mode != "eager",
            }
            if spec.hccl_group.present:
                wire["group_ranks"] = spec.hccl_group.value.ranks
            if sem.present and isinstance(sem.value, CollectiveSemantics):
                wire["comm_axis"] = sem.value.comm_domain
            if spec.fused_expert_geometry.present and spec.fused_expert_geometry.value.abi_variant_extension:
                wire["abi_variant_extension"] = True
            match spec.spec:
                case MatrixKernelSpec() as mspec:
                    wire["input_format"] = mspec.dtype_a.value
                    wire["weight_format"] = mspec.dtype_b.value
                    wire["weight_dtype"] = mspec.dtype_b.value
                    wire["output_format"] = mspec.output_dtype.value
                    wire["weight_layout"] = mspec.layout_b
                    if mspec.weight_scale_format:
                        wire["weight_scale_format"] = mspec.weight_scale_format.value
                    if mspec.activation_scale_format:
                        wire["activation_scale_format"] = mspec.activation_scale_format.value
                    if mspec.grouped.present and (groups := len(mspec.grouped.value.group_rows) or len(mspec.grouped.value.group_list)):
                        wire["matrix_groups"] = groups
                case AttentionKernelSpec() as aspec:
                    wire["head_dim"] = aspec.head_dim
                    wire["v_head_dim"] = aspec.v_head_dim
                    wire["kv_heads"] = aspec.num_kv_heads
                    wire["cache_layout"] = aspec.kv_layout
                case RecurrentKernelSpec() as rspec:
                    wire["state_dtype"] = rspec.state_dtype.value
                case _:
                    pass
            return wire


def extract_layer_index(op_id: str, op_layer: int | None = None) -> int | None:
    """Resolve integer decoder layer index from ``LogicalOpNode.layer_idx`` or ``op_id``."""
    if op_layer is not None and op_layer >= 0:
        return int(op_layer)
    match = _LAYER_PATTERN.search(op_id)
    if match is not None:
        return int(op_id[match.start(1):match.end(1)])
    ctx_match = _CONTEXT_KV_PATTERN.search(op_id)
    return int(op_id[ctx_match.start(1):ctx_match.end(1)]) if ctx_match is not None else None


def strip_op_prefix(op_id: str) -> str:
    """Return layer-relative suffix (e.g. ``s0.l3.index_q`` -> ``index_q``)."""
    text = str(op_id) if op_id else ""
    text = re.sub(r"^draft\d+\.", "", text)
    text = re.sub(r"^context_kv\d+\.", "", text)
    text = re.sub(r"^s\d+\.l\d+\.", "", text)
    text = re.sub(r"^l\d+\.", "", text)
    return text


def classify_submodule(
    op_id: str,
    family: str,
    recipe: str = "",
    *,
    layer_attention: str = "",
    layer_ffn: str = "",
) -> str:
    """Classify an operator into a domain-standard Ascend stage (ZERO ``Other``)."""
    oid = str(op_id).lower() if op_id else ""
    suffix = strip_op_prefix(op_id).lower()
    fam = str(family or "").strip().lower()
    rec = str(recipe or "").strip().lower()
    attn = str(layer_attention or "").strip().lower()
    ffn = str(layer_ffn or "").strip().lower()

    if _is_embed_or_tail_op(oid, suffix, fam, rec):
        return SUB_EMBED_TAIL
    if any(tok in suffix or tok in rec for tok in ("vision", "aligner", "projector")):
        return SUB_VISION
    if any(tok in suffix or tok in fam or tok in rec for tok in ("engram", "ple_")):
        return SUB_ENGRAM_PLE
    if _is_shared_expert_op(suffix, rec):
        return SUB_MOE_SHARED
    if _is_attn_res_or_norm_op(suffix, fam, rec):
        return SUB_ATTN_RES
    if _is_dsa_indexer_op(suffix, fam, rec):
        return SUB_DSA_LI
    if _is_mla_prolog_op(suffix, fam, rec, attn):
        return SUB_MLA_PROLOG
    if _is_latent_attn_op(suffix, fam, rec, attn):
        return SUB_LATENT_ATTN
    if _is_gated_mla_output_op(suffix, fam, rec, attn):
        return SUB_GATED_MLA_O
    if _is_linear_attn_op(suffix, fam, rec, attn):
        return SUB_GDN if _is_gdn_op(suffix, fam, rec, attn) else SUB_KDA
    if "megamoe" in rec or "dispatch_ffn_combine" in rec:
        return SUB_MOE_ROUTED
    if _is_moe_router_dispatch_op(suffix, fam, rec):
        return SUB_MOE_ROUTER
    if _is_moe_routed_op(suffix, fam, rec):
        return SUB_MOE_ROUTED
    if _is_dense_ffn_op(suffix, fam, rec, ffn):
        return SUB_DENSE_FFN
    if _is_std_attn_op(suffix, fam, rec, attn):
        return SUB_STD_ATTN
    if "ffn" in suffix:
        return SUB_MOE_ROUTED if ffn == "moe" else SUB_DENSE_FFN
    if attn == "kda":
        return SUB_KDA
    if attn == "gdn":
        return SUB_GDN
    if attn in {"mla", "mla_dsa", "dsa"}:
        return SUB_LATENT_ATTN
    return SUB_ATTN_RES


def classify_macro_module(op: OperatorExportRow) -> str:
    """Assign an operator to its single executive L2 architectural macro-module."""
    if op.model_scope == "draft":
        return MACRO_MOD_DRAFT_LAYERS
    sub = op.submodule
    if sub == SUB_ENGRAM_PLE:
        return MACRO_MOD_ENGRAM
    if sub == SUB_VISION:
        return MACRO_MOD_VISION
    if sub == SUB_MOE_SHARED:
        return MACRO_MOD_MOE_SHARED
    suffix = strip_op_prefix(op.op_id).lower()
    fam = str(op.family or "").strip().lower()
    rec = (op.implementation or op.recipe).strip().lower()
    kern_l = str(op.ascend_kernel or "").strip().lower()
    if fam == "moe_ffn" or any(tok in s for tok in ("megamoe", "dispatch_ffn_combine") for s in (kern_l, rec)):
        return MACRO_MOD_MOE_ROUTED
    is_moe_ep_comm = sub in {SUB_MOE_ROUTER, SUB_MOE_ROUTED} and (
        suffix in {"dispatch", "unpack", "combine"}
        or "dispatch" in rec or "combine" in rec or fam in _MOE_EP_COMM_FAMILIES
    )
    if sub == SUB_MOE_ROUTER or is_moe_ep_comm:
        return MACRO_MOD_MOE_ROUTER
    if op.task_type == "HCCL" or fam in COLLECTIVE_FAMILIES:
        return MACRO_MOD_COLLECTIVES
    sub_map = {
        SUB_EMBED_TAIL: MACRO_MOD_VERIFY_HEAD,
        SUB_KDA: MACRO_MOD_KDA_GDN,
        SUB_GDN: MACRO_MOD_KDA_GDN,
        SUB_MLA_PROLOG: MACRO_MOD_MLA_PROLOG,
        SUB_DSA_LI: MACRO_MOD_DSA_LI,
        SUB_LATENT_ATTN: MACRO_MOD_LATENT_ATTN,
        SUB_STD_ATTN: MACRO_MOD_LATENT_ATTN,
        SUB_GATED_MLA_O: MACRO_MOD_GATED_O_PROJ,
        SUB_MOE_ROUTED: MACRO_MOD_MOE_ROUTED,
        SUB_DENSE_FFN: MACRO_MOD_DENSE_FFN,
    }
    return hit if (hit := sub_map.get(sub)) is not None else MACRO_MOD_RESIDUAL_NORM


def _is_embed_or_tail_op(oid: str, suffix: str, fam: str, rec: str) -> bool:
    return (
        fam in {"embedding", "logits", "acceptance"}
        or oid.startswith("final.") or suffix.startswith(("final_", "logits", "embedding"))
        or suffix in {
            "sp_shard", "sp_output_gather", "accept", "features", "features_gather",
            "context_norm", "query_embedding", "markov_lookup", "markov", "markov_bias",
        }
        or any(tok in rec for tok in (
            "draft_features", "draft_context_norm", "draft_query_embedding",
            "markov", "vocab_logits", "speculative_acceptance", "hc_lowrank_head",
        ))
    )


def _is_shared_expert_op(suffix: str, rec: str) -> bool:
    return suffix.startswith(("shared.", "shared_gate")) or "shared_gate" in rec


def _is_attn_res_or_norm_op(suffix: str, fam: str, rec: str) -> bool:
    return (
        fam in {"attn_res_prefix", "mhc"} or "attn_res" in suffix or ".hc_" in f".{suffix}"
        or suffix in {
            "norm1", "norm2", "input_layernorm", "post_attention_layernorm",
            "attention.residual", "ffn.residual", "residual",
        }
        or (rec.endswith("_rmsnorm") and "grouped" in rec)
        or rec in {
            "rmsnorm", "add_rmsnorm", "residual_add", "hc_silu", "hc_values_fp32",
            "hc_projection", "hc_lowrank_down_inject", "hc_lowrank_up",
        }
    )


def _is_dsa_indexer_op(suffix: str, fam: str, rec: str) -> bool:
    return (
        fam in {"indexer", "index_projection", "key_pool", "indexer_quant_cache"}
        or suffix.startswith(("index_", "candidate_", "cann_keypool", "cann_key_pool", "cann_pool_key"))
        or any(tok in rec for tok in (
            "lightning_indexer", "index_scores", "index_topk", "candidate_", "keypool", "key_pool", "csa_summary",
        ))
    )


def _is_mla_prolog_op(suffix: str, fam: str, rec: str, attn: str) -> bool:
    del fam
    return (
        "mla_prolog" in suffix or "mla_prolog" in rec
        or suffix in {
            "q_a", "q_a.quantize", "kv_a", "kv_a.quantize", "qkv_a", "qkv_a.quantize",
            "q_norm", "q_b", "q_b.quantize", "kv_norm", "q_rotary", "kv_rotary", "kv_store", "kv_scatter", "q_absorb",
        }
        or (suffix == "rotary" and attn in {"mla", "mla_dsa", "dsa", ""})
        or (suffix == "attention.sp_gather" and attn in {"mla", "mla_dsa", "dsa"})
    )


def _is_latent_attn_op(suffix: str, fam: str, rec: str, attn: str) -> bool:
    del rec
    return (
        suffix in {
            "dcp_query_pack", "dcp_query_allgather", "latent_attention_batch", "mqsmla",
            "dcp_output_pack", "dcp_output_alltoall", "dcp_lse_merge", "v_expand", "output_inverse_rotary",
        }
        or (fam in {"attention", "attention_merge"} and attn in {"mla", "mla_dsa", "dsa"})
    )


def _is_gated_mla_output_op(suffix: str, fam: str, rec: str, attn: str) -> bool:
    del fam, rec
    return (
        suffix in {"gated_output", "grouped_output_a", "grouped_output_a.quantize", "grouped_output_b", "grouped_output_b.quantize"}
        or (attn in {"mla", "mla_dsa", "dsa"} and (
            suffix in {
                "output_gate", "output", "output.quantize", "output_reduce",
                "output_reduce.reduce_scatter", "output_reduce.reduce_scatter.pad", "tp_attn", "tp_attn.reduce_scatter",
            } or suffix.startswith("output_reduce.")
        ))
    )


def _is_gdn_op(suffix: str, fam: str, rec: str, attn: str) -> bool:
    return attn == "gdn" or any(tok in f"{suffix} {fam} {rec}" for tok in (
        "gdn", "linear_qkvz", "linear_beta_alpha", "decode_recurrent_scan",
        "alpha_contiguous", "beta_contiguous", "z_norm_materialize",
    ))


def _is_linear_attn_op(suffix: str, fam: str, rec: str, attn: str) -> bool:
    return (
        (attn in {"kda", "gdn"} and suffix == "attention.sp_gather")
        or fam in {
            "recurrent_scan", "recurrent_vector", "gdn_gating", "gdn_prepare",
            "gdn_state", "gdn_output", "short_convolution", "causal_conv1d_fn",
        }
        or suffix.startswith((
            "linear_", "recurrent_", "chunk_kda", "recover_ssm", "short_conv",
            "decode_q_l2norm", "decode_k_l2norm", "decode_recurrent", "delta_gates",
            "qk_l2norm", "core_output_", "beta_contiguous", "alpha_contiguous",
            "convolution_input_", "q_flat", "k_flat", "v_flat", "qkv_concatenate", "z_norm_materialize",
        ))
        or any(tok in rec for tok in ("kda", "gdn", "recover_ssm", "short_conv", "causal_conv"))
    )


def _is_moe_router_dispatch_op(suffix: str, fam: str, rec: str) -> bool:
    return (
        fam in {"router", "moe_init_routing"}
        or suffix in {"router", "moe_gating_topk", "latent_down", "dispatch", "dispatch.received_quantize", "route_pack"}
        or rec in {"router", "moe_gating_topk", "route_pack"} or suffix.startswith("dispatch.")
    )


def _is_moe_routed_op(suffix: str, fam: str, rec: str) -> bool:
    return (
        fam in {"grouped_gemm", "grouped_moe", "moe_ffn"}
        or suffix in {
            "expert_up", "expert_act", "expert_down", "expert_down.quantize",
            "unpack", "combine", "latent_norm", "latent_up", "join", "route_unpack",
        }
        or any(tok in rec for tok in (
            "grouped_gate_up", "grouped_down", "grouped_situ",
            "grouped_swiglu", "megamoe", "dispatch_ffn_combine", "expert_add", "route_unpack",
        ))
    )


def _is_dense_ffn_op(suffix: str, fam: str, rec: str, ffn: str) -> bool:
    return (
        fam in {"gate_up_projection", "down_projection", "swiglu", "situ"}
        or suffix in {
            "ffn.sp_gather", "gate_up", "gate_up.quantize", "swiglu", "situ",
            "down", "down.quantize", "tp", "tp.reduce_scatter",
        }
        or rec in {"dense_gate_up", "dense_down"} or (ffn == "dense" and "ffn" in suffix)
    )


def _is_std_attn_op(suffix: str, fam: str, rec: str, attn: str) -> bool:
    del rec, attn
    return fam in {"qkv_projection", "output_projection", "attention", "rotary", "cache_store"} or suffix in {
        "attention.sp_gather", "qkv", "qkv.quantize", "qk_norm", "qkv.value", "qkv.gate",
        "rope", "rotary", "cache", "attention", "output_gate", "output", "output.quantize",
        "tp_attn", "tp_attn.reduce_scatter", "output_reduce", "output_reduce.reduce_scatter",
    }


_AUX_STREAM_INDEX = MappingProxyType({
    name: index for index, name in enumerate(
        ("gdn_proj_aux", "mhc_aux", "ep_alltoall_comm_stream", "offload"), start=3,
    )
})


def classify_stream_index(stream_name: str, family: str, op_id: str) -> int:
    """Resolve physical Ascend stream bucket (0=Compute, 1=MSO Aux, 2=HCCL/Comm)."""
    lower = str(stream_name or "").strip().lower()
    fam = str(family or "").strip().lower()
    if lower in _AUX_STREAM_INDEX:
        return _AUX_STREAM_INDEX[lower]
    if lower in {"shared_stream", "aux", "mso", "shared", "stream1", "1"} or lower.startswith("shared."):
        return 1
    if lower in {"comm", "hccl", "csa", "stream2", "2", "cp_decode_comm_stream"} or fam in COLLECTIVE_FAMILIES:
        return 2
    if lower not in {"main", ""} and (
        "shared_expert" in op_id.lower() or strip_op_prefix(op_id).lower().startswith("shared.")
    ):
        return 1
    index = lower.removeprefix("stream")
    return int(index) if index.isdecimal() else 0


def classify_task_type(
    family: str, flops: float, vector_ops: float, link_bytes: float,
) -> str:
    """Classify task core type (``HCCL``, ``MIX_AIC``, ``AI_CORE``, ``AI_VECTOR_CORE``)."""
    is_collective = str(family or "").strip().lower() in COLLECTIVE_FAMILIES
    if flops > 0.0 and vector_ops > 0.0:
        return "MIX_AIC"
    if flops > 0.0:
        return "AI_CORE"
    if is_collective or link_bytes > 0.0:
        return "HCCL"
    return "AI_VECTOR_CORE"


def _format_dtype_upper(raw: str) -> str:
    tok = str(raw or "").strip().lower()
    if not tok:
        raise ModelingError("missing_operator_dtype_for_display")
    return _DTYPE_UPPER_MAP.get(tok, tok.upper())


def resolve_comm_domain_tag(
    op_id: str, family: str, recipe: str, meta: _ProjectionRecord | None, case: Case,
    *, sharding: OpShardingContract | None = None,
) -> str:
    """Resolve the exact active collective communication domain tag."""
    suffix = strip_op_prefix(op_id).lower()
    fam = str(family or "").strip().lower()
    rec = str(recipe or "").strip().lower()
    if sharding is not None:
        axis = (domain_id_text(sharding.comm_axis) or domain_id_text(sharding.group_axis)).strip().lower()
        explicit_group = int(sharding.comm_group_size.value_or(0))
    elif meta is not None:
        axis = str(_field(meta, "comm_axis") or _field(meta, "group_axis") or "").strip().lower()
        explicit_group = _int_value(_field(meta, "comm_group_size") or 0)
    else:
        axis, explicit_group = "", 0
    p = case.runtime.parallel
    tp = explicit_group if (explicit_group > 0 and axis == "tp") else max(1, int(p.tp))
    ep = explicit_group if (explicit_group > 0 and axis == "ep") else max(1, int(p.ep))
    dcp = explicit_group if (explicit_group > 0 and axis in {"dcp", "cp"}) else max(1, int(p.cp))
    pcp = explicit_group if (explicit_group > 0 and axis == "pcp") else max(1, int(p.pcp))
    pp = explicit_group if (explicit_group > 0 and axis == "pp") else max(1, int(p.pp))
    is_comm = (
        fam in COLLECTIVE_FAMILIES
        or fam in {"all_gather_matmul", "matmul_reduce_scatter"}
        or "megamoe" in rec or "dispatch_ffn_combine" in rec
        or suffix.startswith(("dcp_", "pcp_", "sp_"))
        or any(tok in suffix for tok in ("sp_gather", "sp_scatter", "reduce_scatter"))
        or any(tok in rec for tok in ("allgather", "allreduce", "alltoall"))
    )
    if not is_comm:
        return ""
    if (axis == "ep" or fam in _MOE_EP_COMM_FAMILIES
            or suffix in {"dispatch", "unpack", "combine"}
            or any(tok in rec for tok in ("dispatch", "combine", "megamoe"))):
        return f"EP={ep}"
    if axis in {"dcp", "cp"} or suffix.startswith("dcp_") or "dcp_" in rec or "candidate_gather" in suffix:
        return f"DCP={dcp}"
    if axis == "pcp" or suffix.startswith("pcp_"):
        return f"PCP={pcp}"
    if axis == "pp" or fam == "p2p":
        return f"PP={pp}"
    if (any(tok in suffix for tok in ("sp_gather", "sp_scatter", "sp_output", "reduce_scatter"))
            or fam in {"reduce_scatter", "reducescatter", "all_gather_matmul", "matmul_reduce_scatter"}):
        return f"TP={tp} (SP)"
    return f"TP={tp}"


def _atom_scope_prefix(suffix: str) -> str:
    return next((pfx for pfx in _SCOPE_ATOM_PREFIXES if suffix.startswith(pfx)), "")


def _canonicalize_single_atom(
    raw_suffix: str, fam: str, rec: str, meta: _ProjectionRecord | None = None,
    *, has_comm_axis: bool = False,
) -> tuple[str, ...]:
    suf = strip_op_prefix(raw_suffix).lower()
    if not suf or (meta and (_field(meta, "is_glue") or _field(meta, "view_only"))):
        return ()
    has_comm_axis = has_comm_axis or bool(meta and (_field(meta, "comm_axis") or _field(meta, "group_axis")))
    if has_comm_axis and fam not in {
        "all_gather_matmul", "matmul_reduce_scatter", "dispatch", "combine", "mc2",
    } and suf not in {"dispatch", "unpack", "combine"}:
        return ()
    scope = _atom_scope_prefix(suf)
    if "mla_prolog" in suf or "mla_prolog" in rec:
        return ("q_a", "kv_a", "q_norm", "q_b", "kv_norm", "q_rotary", "kv_rotary", "rotary", "kv_store", "q_absorb")
    if "megamoe" in rec or "dispatch_ffn_combine" in rec or "dispatch_ffn_combine" in suf:
        return ("moe_dispatch", "expert_up", "expert_act", "expert_down", "moe_combine")
    if suf == "dispatch" or fam == "dispatch":
        return ("moe_dispatch",)
    if suf in {"unpack", "combine"} or fam == "combine":
        return ("moe_combine",)
    if suf == "qkv_a":
        return ("q_a", "kv_a")
    if suf in {"q_rotary", "kv_rotary"}:
        return (suf,)
    if suf in {"rotary", "rope"}:
        return ("rotary",)
    if suf in {"kv_scatter", "kv_store", "cache"}:
        return ("kv_store",)
    if fam == "mhc" or ".hc_" in f".{suf}":
        return (f"{scope}mhc_combine",) if ("hc_post" in suf or "hc_combine" in rec) else (f"{scope}mhc_mix",)
    if "attn_res" in suf or fam == "attn_res_prefix":
        return (f"{scope}attn_res",)
    if suf in {"norm1", "input_layernorm"}:
        return ("pre_attn_norm",)
    if suf in {"norm2", "post_attention_layernorm"}:
        return ("pre_moe_norm",)
    if suf in {"quant_lightning_indexer", "index_scores"} or fam == "indexer":
        return ("index_scores",)
    if suf in {"latent_attention_batch", "mqsmla", "attention"} or fam == "attention":
        return ("core_attention",)
    if suf == "dcp_lse_merge" or fam == "attention_merge":
        return ("dcp_lse_merge",)
    if suf in {"output", "o_proj"}:
        return ("attn_output",)
    if suf == "linear_output":
        return ("linear_output",)
    if suf in {"linear_output_norm_gate", "fused_linear_output_epilogue"}:
        return ("linear_output_norm_gate",)
    if suf.startswith("recurrent_scan") or suf == "decode_recurrent_scan" or fam in {"recurrent_scan", "recurrent_vector"}:
        return ("recurrent_state_scan",)
    if "recover_ssm" in suf:
        return ("recover_ssm",)
    if suf == "short_convolution" or fam in {"short_convolution", "causal_conv1d_fn"}:
        return ("short_convolution",)
    return (suf,)


def extract_semantic_atoms(
    op_id: str,
    family: str,
    recipe: str = "",
    absorbed_source_ops: Sequence[str] = (),
    metadata: _ProjectionRecord | None = None,
    *,
    sharding: OpShardingContract | None = None,
) -> tuple[str, ...]:
    """Extract canonical unlowered semantic atoms."""
    fam = str(family or "").strip().lower()
    rec = str(recipe or "").strip().lower()
    meta = metadata if isinstance(metadata, Mapping) else None
    atoms: list[str] = []
    if meta is not None:
        for key in ("semantic_atoms", "absorbed_atoms"):
            explicit = _field(meta, key)
            if _is_array(explicit):
                for item in explicit:
                    tok = str(item or "").strip().lower()
                    if tok and tok not in atoms:
                        atoms.append(tok)
    if atoms:
        return tuple(atoms)
    for src in absorbed_source_ops or ():
        for atom in _canonicalize_single_atom(str(src), "", ""):
            if atom not in atoms:
                atoms.append(atom)
    collective_matmul = fam in {"all_gather_matmul", "matmul_reduce_scatter"}
    if collective_matmul or not atoms:
        has_comm_axis = sharding is not None and (sharding.comm_axis.present or sharding.group_axis.present)
        for atom in _canonicalize_single_atom(
            op_id, "gemm" if collective_matmul else fam, rec, meta, has_comm_axis=has_comm_axis,
        ):
            if atom not in atoms:
                atoms.append(atom)
    return tuple(atoms)


def _declared_expert_weight_format(
    spec: _ExportOp | None, precision_abi: TensorPrecisionABI | None = None,
) -> str:
    if precision_abi is not None:
        if (w_dt := precision_abi.weight_dtype.strip().lower()):
            return w_dt
        if precision_abi.linear_method.strip().lower() in _MXFP4_DTYPE_TOKENS:
            return "mxfp4"
    if spec is None:
        return ""
    if isinstance(spec, PhysicalKernelOp):
        if isinstance(spec.spec, MatrixKernelSpec):
            return "mxfp4" if spec.spec.variant == "mxfp4_gemm" else spec.spec.dtype_b.value.strip().lower()
        return ""
    quant = spec.quant
    w_fmt = str(quant.weight_format.text_or() or quant.weight_dtype.text_or()).strip().lower()
    if w_fmt:
        return w_fmt
    return "mxfp4" if quant.linear_method.text_or().strip().lower() in _MXFP4_DTYPE_TOKENS else ""


def _model_expert_weight_format(case: Case, layer_plan: LayerPlan | None) -> str:
    quant = case.model.quant
    if quant.present:
        model_quant = quant.value
        pq = projection_quant(model_quant, layer_plan) if layer_plan is not None else model_quant
        exp_w = str(pq.expert_weight_format or "").strip().lower()
        if exp_w:
            return exp_w
    return ""


def _is_megamoe_op(spec: _ExportOp | None, recipe: str = "") -> bool:
    rec = str(recipe or "").strip().lower()
    if "megamoe" in rec or "dispatch_ffn_combine" in rec:
        return True
    match spec:
        case LogicalOpNode():
            sym = spec.execution.lowering.aclnn_symbol.value.value.lower() if spec.execution.lowering.aclnn_symbol.present else ""
            return spec.semantic_kind == "moe_ffn" or spec.execution.moe.megamoe_geometry.present or "megamoe" in sym or "dispatch_ffn_combine" in sym
        case PhysicalKernelOp():
            sym = spec.abi_binding.aclnn_symbol.lower()
            return spec.family == "moe_ffn" or spec.fused_expert_geometry.present or "megamoe" in sym or "dispatch_ffn_combine" in sym
        case _:
            return False


def _is_expert_matrix_op(op_id: str, family: str, recipe: str, spec: _ExportOp | None = None) -> bool:
    suffix = strip_op_prefix(op_id).lower()
    fam = str(family or "").strip().lower()
    return fam in {"grouped_gemm", "grouped_moe", "moe_ffn"} or suffix in {"expert_up", "expert_down"} or _is_megamoe_op(spec, recipe)


def _is_expert_matrix_physical(kernel: PhysicalKernelOp) -> bool:
    is_grp = isinstance(kernel.spec, MatrixKernelSpec) and kernel.spec.grouped.present
    return is_grp or _is_expert_matrix_op(kernel.occurrence_key[-1], kernel.family, "", kernel)


def _is_expert_matrix_node(spec: _ExportOp) -> bool:
    if isinstance(spec, PhysicalKernelOp):
        return _is_expert_matrix_physical(spec)
    return _is_expert_matrix_op(spec.op_id, spec.semantic_kind, "", spec)


def _megamoe_compute_dtype(spec: _ExportOp) -> str:
    if isinstance(spec, PhysicalKernelOp):
        if spec.fused_expert_compute_dtypes[0]:
            return spec.fused_expert_compute_dtypes[0].value.strip().lower()
        return spec.spec.compute_dtype.value.strip().lower() if isinstance(spec.spec, MatrixKernelSpec) else ""
    return str(spec.quant.compute_dtype.text_or() or spec.quant.compute_format.text_or()).strip().lower()


def resolve_operator_display_dtype(
    op_id: str,
    spec: _ExportOp | None,
    family: str,
    recipe: str,
    raw_dtype: str,
    case: Case,
    layer_plan: LayerPlan | None = None,
    *,
    absorbed_source_ops: Sequence[str] = (),
    op_spec_by_key: Mapping[tuple[int, str], _ExportOp] | None = None,
    replica: int = 0,
    precision_abi: TensorPrecisionABI | None = None,
) -> str:
    """Resolve public display ``dtype`` surfacing ``mxfp4`` on MXFP4 expert operators."""
    base_dt = str(raw_dtype or "").strip()
    if not base_dt:
        raise ModelingError(f"missing_operator_display_dtype:{op_id}")
    direct_w = _declared_expert_weight_format(spec, precision_abi)
    if direct_w in _MXFP4_DTYPE_TOKENS:
        return "mxfp4"
    if _is_expert_matrix_op(op_id, family, recipe, spec):
        if not direct_w and _model_expert_weight_format(case, layer_plan) in _MXFP4_DTYPE_TOKENS:
            return "mxfp4"
        if spec is not None and _is_megamoe_op(spec, recipe):
            comp_dt = _megamoe_compute_dtype(spec)
            if comp_dt in {"fp8_e4m3", "fp8_e5m2", "int8", "fp8", "mxfp8"}:
                return comp_dt
    if absorbed_source_ops and op_spec_by_key:
        for src_id in absorbed_source_ops:
            src_spec = op_spec_by_key.get((int(replica), str(src_id)))
            if src_spec is None:
                continue
            src_w = _declared_expert_weight_format(src_spec)
            if not src_w and _is_expert_matrix_node(src_spec):
                src_w = _model_expert_weight_format(case, layer_plan)
            if src_w in _MXFP4_DTYPE_TOKENS:
                return "mxfp4"
    return base_dt


def _resolve_local_kv_heads(
    op_id: str, meta: _ProjectionRecord, case: Case, layer_plan: LayerPlan | None, local_q_heads: int,
) -> int:
    """Resolve rank-local KV head count for 4D GQA/MHA/MQA attention contracts."""
    explicit = _int_value(_field(meta, "local_kv_heads") or 0)
    if explicit > 0:
        return explicit
    for view_key in ("attention_tensor_view", "attention_view"):
        attn_view = _field(meta, view_key)
        if _is_record(attn_view):
            view_kv = _int_value(attn_view.get("local_kv_heads") or 0)
            if view_kv > 0:
                return view_kv
    draft_spec = None
    auxiliary = case.model.auxiliary
    if layer_plan is None and op_id.lower().startswith("draft") and auxiliary.present:
        draft = auxiliary.value.enabled_draft("draft")
        if draft.present:
            draft_spec = draft.value
    raw_kv = (
        int(layer_plan.num_kv_heads or 0)
        if layer_plan is not None
        else int(draft_spec.num_kv_heads or 0) if draft_spec is not None else 0
    )
    if raw_kv <= 0:
        return max(1, int(local_q_heads))
    attn_tp = max(1, int(case.runtime.parallel.tp))
    raw_q = (
        int(layer_plan.num_heads or 0)
        if layer_plan is not None
        else int(draft_spec.num_heads or 0) if draft_spec is not None else 0
    )
    if raw_q > 0 and local_q_heads > 0 and raw_q % local_q_heads == 0:
        attn_tp = max(1, raw_q // local_q_heads)
    if (raw_kv >= attn_tp and raw_kv % attn_tp == 0) or (raw_kv < attn_tp and attn_tp % raw_kv == 0):
        return local_kv_heads(raw_kv, attn_tp)
    return max(1, raw_kv // attn_tp)


def _resolve_local_bmm_heads(
    meta: _ProjectionRecord,
    case: Case,
    layer_plan: LayerPlan | None,
) -> int:
    """Resolve the rank-local head batch dimension for MLA ``q_absorb``/``v_expand`` BMM ops."""
    ntv = _field(meta, "native_tensor_view")
    if _is_record(ntv):
        batch = _int_value(ntv.get("batch") or 0)
        if batch > 0:
            return batch
        w_shape = ntv.get("weight_shape")
        if _is_sequence(w_shape) and len(w_shape) >= GEMM_SHAPE_RANK:
            b0 = _int_value(w_shape[0] or 0)
            if b0 > 0:
                return b0
    for key in ("matrix_groups", "local_heads", "num_heads_local"):
        val = _int_value(_field(meta, key) or 0)
        if val > 0:
            return val
    total_h = int(layer_plan.num_heads if layer_plan is not None else 0)
    tp = max(1, int(case.runtime.parallel.tp))
    return max(1, total_h // tp) if total_h > 0 else 0


def _resolve_attention_output_head_dim(
    op_id: str,
    meta: _ProjectionRecord,
    case: Case,
    layer_plan: LayerPlan | None,
    default_dim: int,
) -> int:
    """Resolve the attention output head dimension (distinguishing MLA ``dv=kv_lora_rank`` from ``dqk``)."""
    del case
    atv = _field(meta, "attention_tensor_view")
    if _is_record(atv):
        out_shape = atv.get("output_shape")
        if _is_sequence(out_shape) and out_shape:
            dv_view = _int_value(out_shape[-1] or 0)
            if dv_view > 0:
                return dv_view
    low_op = str(op_id).lower() if op_id else ""
    attn_fam = str(_field(meta, "attention_family") or "").lower()
    if "latent" in low_op or "mla" in attn_fam or bool(_field(meta, "kv_lora_rank")):
        kv_rank = _int_value(_field(meta, "kv_lora_rank") or (layer_plan.kv_lora_rank if layer_plan is not None else 0) or 0)
        if kv_rank > 0:
            return kv_rank
    v_hd = _int_value(_field(meta, "v_head_dim") or (layer_plan.v_head_dim if layer_plan is not None else 0) or 0)
    return v_hd if v_hd > 0 else int(default_dim)


def _fmt_tensor_dims(shape: _ProjectionValue) -> str:
    if _is_sequence(shape) and shape:
        return ",".join(str(_int_value(d)) for d in shape)
    return ""


def _format_tensor_contract(
    op_id: str, family: str, recipe: str, shape: Sequence[int],
    dtype: str, meta: _ProjectionRecord, case: Case, layer_plan: LayerPlan | None,
) -> str:
    """Format a readable rank-local tensor contract."""
    suffix = strip_op_prefix(op_id).lower()
    fam = str(family or "").lower()
    rec = str(recipe or "").lower()
    act_dt = _format_dtype_upper(str(_field(meta, "activation_format") or _field(meta, "input_format") or dtype or ""))
    w_dt = _format_dtype_upper(str(_field(meta, "weight_format") or dtype or ""))
    out_dt = _format_dtype_upper(str(_field(meta, "output_format") or dtype or ""))
    dims = tuple(int(d) for d in shape)
    domain_tag = resolve_comm_domain_tag(op_id, fam, recipe, meta, case)
    if fam == "grouped_gemm" and len(dims) == GEMM_SHAPE_RANK:
        m_dim, n_dim, k_dim = dims
        e_local = _int_value(_field(meta, "matrix_weight_bank_groups") or _field(meta, "local_experts") or 0)
        if e_local <= 0 and layer_plan is not None:
            ep = max(1, int(case.runtime.parallel.ep))
            e_local = max(1, int(layer_plan.num_experts or 0) // ep)
        w_shape = f"[{e_local},{n_dim},{k_dim}]" if e_local > 0 else f"[{n_dim},{k_dim}]"
        return f"x:[{m_dim},{k_dim}] {act_dt} × W:{w_shape} {w_dt} -> y:[{m_dim},{n_dim}] {out_dt}"
    if "megamoe" in rec or "dispatch_ffn_combine" in rec:
        exp_w = (str(_field(meta, "weight_format") or _field(meta, "weight_dtype") or "").strip().lower()
                 or _model_expert_weight_format(case, layer_plan))
        w_label = _format_dtype_upper(exp_w or dtype or "")
        act_label = _format_dtype_upper(
            str(_field(meta, "activation_format") or _field(meta, "input_format") or _field(meta, "compute_format") or dtype or "")
        )
        tag = domain_tag or f"EP={max(1, int(case.runtime.parallel.ep))}"
        sh_txt = ",".join(str(d) for d in dims) if dims else "tokens"
        return f"x:[{sh_txt}] {act_label} × W:{w_label} -> y:[{sh_txt}] {out_dt} ({tag})"
    if len(dims) == GEMM_SHAPE_RANK and (
        fam in {
            "gemm", "projection", "gate_up_projection", "down_projection",
            "qkv_projection", "output_projection", "router", "logits", "index_projection",
            "all_gather_matmul", "matmul_reduce_scatter",
        }
        or _field(meta, "program_kind") == "matmul"
    ):
        m_dim, n_dim, k_dim = dims
        if suffix in {"q_absorb", "v_expand"}:
            ntv = _field(meta, "native_tensor_view")
            if _is_record(ntv):
                in_sh = _fmt_tensor_dims(ntv.get("input_shape"))
                w_sh = _fmt_tensor_dims(ntv.get("weight_shape"))
                out_sh = _fmt_tensor_dims(ntv.get("output_shape"))
                if in_sh and w_sh and out_sh:
                    return f"x:[{in_sh}] {act_dt} × W_bmm:[{w_sh}] {w_dt} -> y:[{out_sh}] {out_dt}"
            b_heads = _resolve_local_bmm_heads(meta, case, layer_plan)
            if b_heads > 0 and m_dim % b_heads == 0:
                b_tok = m_dim // b_heads
                return f"x:[{b_heads},{b_tok},{k_dim}] {act_dt} × W_bmm:[{b_heads},{k_dim},{n_dim}] {w_dt} -> y:[{b_heads},{b_tok},{n_dim}] {out_dt}"
            w_shape = f"[{b_heads},{k_dim},{n_dim}]" if b_heads > 0 else f"[{k_dim},{n_dim}]"
            return f"x:[{m_dim},{k_dim}] {act_dt} × W_bmm:{w_shape} {w_dt} -> y:[{m_dim},{n_dim}] {out_dt}"
        comm_sfx = f" ({domain_tag})" if domain_tag else ""
        return f"x:[{m_dim},{k_dim}] {act_dt} × W:[{n_dim},{k_dim}] {w_dt} -> y:[{m_dim},{n_dim}] {out_dt}{comm_sfx}"
    if fam == "attention":
        if len(dims) == ATTN_5D_RANK:
            q_tok, ctx, nh, dqk, dv = dims
            return f"Q:[{q_tok},{nh},{dqk}] {act_dt} × KV:[{ctx},1,{dqk}] -> O:[{q_tok},{nh},{dv}] {out_dt}"
        if len(dims) == ATTN_4D_RANK:
            q_tok, ctx, nh, hd = dims
            n_kv = _resolve_local_kv_heads(op_id, meta, case, layer_plan, nh)
            v_hd = _int_value(_field(meta, "v_head_dim") or (layer_plan.v_head_dim if layer_plan is not None else 0) or hd)
            return f"Q:[{q_tok},{nh},{hd}] {act_dt} × KV:[{ctx},{n_kv},{hd}] -> O:[{q_tok},{nh},{v_hd}] {out_dt}"
        if len(dims) == GEMM_SHAPE_RANK:
            q_tok, nh, dqk = dims
            dv = _resolve_attention_output_head_dim(op_id, meta, case, layer_plan, dqk)
            topk = int(layer_plan.index_topk or 0) if layer_plan is not None else 0
            kv_txt = f"SparseKV(topk={topk})" if topk > 0 else "PagedKV"
            atv = _field(meta, "attention_tensor_view")
            if _is_record(atv):
                q_sh = _fmt_tensor_dims(atv.get("query_shape"))
                o_sh = _fmt_tensor_dims(atv.get("output_shape"))
                if q_sh and o_sh:
                    return f"Q:[{q_sh}] {act_dt} × {kv_txt} -> O:[{o_sh}] {out_dt}"
            return f"Q:[{q_tok},{nh},{dqk}] {act_dt} × {kv_txt} -> O:[{q_tok},{nh},{dv}] {out_dt}"
    if fam in COLLECTIVE_FAMILIES or domain_tag:
        tag = domain_tag or f"TP={max(1, int(case.runtime.parallel.tp))}"
        if len(dims) >= MATRIX_2D_RANK:
            return f"comm:[{','.join(str(d) for d in dims)}] {act_dt} ({tag})"
        if len(dims) == 1:
            rows = _int_value(_field(meta, "graph_active_query_rows") or 0)
            if rows > 0 and dims[0] % rows == 0:
                return f"comm:[{rows},{dims[0] // rows}] {act_dt} ({tag})"
            return f"comm:[{dims[0]}] {act_dt} ({tag})"
    if len(dims) == 1 and dims[0] > 0:
        rows = _int_value(_field(meta, "graph_active_query_rows") or 0)
        hidden = int(case.model.hidden_size or 0)
        if rows > 0 and dims[0] % rows == 0:
            return f"x:[{rows},{dims[0] // rows}] {act_dt} -> y:[{rows},{dims[0] // rows}] {out_dt}"
        if hidden > 0 and dims[0] % hidden == 0:
            return f"x:[{dims[0] // hidden},{hidden}] {act_dt} -> y:[{dims[0] // hidden},{hidden}] {out_dt}"
        return f"x:[{dims[0]}] {act_dt}"
    if dims:
        sh_txt = ",".join(str(d) for d in dims)
        return f"x:[{sh_txt}] {act_dt} -> y:[{sh_txt}] {out_dt}"
    return f"scalar {act_dt}"


_RETIRED_DSL_TOKEN = "cann" + "bot"
_CANONICAL_BACKEND_MAP: Mapping[str, str] = MappingProxyType({
    "cann": BACKEND_CANN,
    CANN_CALL_NAMESPACE: BACKEND_CANN,
    CANN_API_BACKEND: BACKEND_CANN,
    CANN_ASCENDC_BACKEND_LABEL: BACKEND_CANN,
    "ascendc": BACKEND_ASCENDC,
    "tilelang": BACKEND_TILELANG,
    "tilelang_pto": BACKEND_TILELANG,
    "catlass": BACKEND_CATLASS,
    "triton": BACKEND_TRITON,
    "triton_ascend": BACKEND_TRITON,
    "triton-ascend": BACKEND_TRITON,
    "torch_npu": BACKEND_TORCH_NPU,
    "torch": BACKEND_TORCH_NPU,
    "pytorch-npu": BACKEND_TORCH_NPU,
    "torch_npu custom op": BACKEND_TORCH_NPU,
    "third_party_wheel": BACKEND_TORCH_NPU,
    "host": BACKEND_TORCH_NPU,
    "hccl": BACKEND_HCCL_MC2,
    "mc2": BACKEND_HCCL_MC2,
    "hccl/mc2": BACKEND_HCCL_MC2,
    "hccl / mc2": BACKEND_HCCL_MC2,
    "hccl_mc2": BACKEND_HCCL_MC2,
    "comm_fabric_offload": BACKEND_HCCL_MC2,
    "custom-ops": BACKEND_ASCENDC,
    "custom_ops": BACKEND_ASCENDC,
    "view_reshape": BACKEND_CANN,
    "logical": BACKEND_CANN,
})
_SOURCE_REPO_BACKEND_MAP: Mapping[str, str] = MappingProxyType({
    "ascend/tilelang-ascend": BACKEND_TILELANG,
    "ascend/catlass": BACKEND_CATLASS,
    "ascend/triton-ascend": BACKEND_TRITON,
})
_BIRTH_READINESS_MAP: Mapping[str, tuple[str, bool]] = MappingProxyType({
    "shipping": (KERNEL_STATUS_EXISTING, False),
    "proposed_pr": (KERNEL_STATUS_FRAMEWORK, False),
    "synthesized_target": (KERNEL_STATUS_NEW_OP, True),
    "tiler_extension": (KERNEL_STATUS_EXTEND_TILING, True),
})


def _clean_native_symbol(raw: _ProjectionValue) -> str:
    text = str(raw or "").strip()
    if not text or text in BANNED_IMPLEMENTATION_NAMES:
        return ""
    if _RETIRED_DSL_TOKEN in text.lower():
        raise ModelingError(f"banned_legacy_dsl_kernel_symbol:{text!r}")
    return text


def _map_canonical_backend(raw: _ProjectionValue, *, family: str = "") -> str:
    tok = str(raw or "").strip().lower()
    if tok:
        if _RETIRED_DSL_TOKEN in tok:
            raise ModelingError(f"banned_legacy_dsl_backend:{raw!r}")
        if tok.endswith("_csrc"):
            return BACKEND_ASCENDC
        mapped = _CANONICAL_BACKEND_MAP.get(tok)
        if mapped:
            return mapped
    if str(family or "").strip().lower() in COLLECTIVE_FAMILIES:
        return BACKEND_HCCL_MC2
    return BACKEND_CANN


def _format_source_entry(src: _ProjectionValue) -> str:
    if src is None:
        return ""
    if isinstance(src, str):
        return src.strip()
    if _is_record(src):
        repo = str(src.get("repository") or "").strip()
        rel = str(src.get("relative_path") or src.get("path") or "").strip()
        sym = str(src.get("symbol") or "").strip()
        if repo and rel:
            return f"{repo}:{rel}" + (f"#{sym}" if sym else "")
        return rel or repo
    repo = ""
    relative_path = None
    match src:
        case _HasRepository(repository=repository):
            repo = str(repository or "").strip()
    match src:
        case _HasRelativePath(relative_path=path):
            relative_path = path
    if not relative_path:
        match src:
            case _HasPath(path=path):
                relative_path = path
    rel = str(relative_path or "").strip()
    if repo and rel:
        return f"{repo}:{rel}"
    return rel or repo


def _collect_source_ref(
    resolved_sources: Sequence[_ProjectionValue],
    *explicit_sources: _ProjectionValue,
) -> str:
    seen: list[str] = []
    for item in (*explicit_sources, *(resolved_sources or ())):
        txt = _format_source_entry(item)
        if txt and txt not in seen:
            seen.append(txt)
    joined = "; ".join(seen)
    ellipsis = "..."
    if len(joined) > MAX_SOURCE_REF_SUMMARY_LEN:
        return joined[: MAX_SOURCE_REF_SUMMARY_LEN - len(ellipsis)] + ellipsis
    return joined


def _binding_items(value: _ProjectionValue) -> Iterable[_ProjectionValue]:
    if not value:
        return ()
    if _is_iterable(value):
        return value
    raise TypeError(f"'{type(value).__name__}' object is not iterable")


def _extract_native_binding_fields(raw_binding: _NativeBinding | None) -> tuple[str, str, str, str]:
    """Read ``(symbol, backend_token, source_ref, readiness)`` strictly from a structured native call."""
    if raw_binding is None:
        return "", "", "", ""
    if isinstance(raw_binding, Mapping):
        api = raw_binding.get("api")
        sym = (
            _clean_native_symbol(_record_field(api, "aclnn_symbol"))
            or _clean_native_symbol(_record_field(api, "entry"))
            or _clean_native_symbol(raw_binding.get("aclnn_symbol"))
            or _clean_native_symbol(raw_binding.get("entry"))
            or _clean_native_symbol(raw_binding.get("symbol"))
            or _clean_native_symbol(raw_binding.get("kernel_id"))
        )
        if not sym:
            for item in _binding_items(raw_binding.get("kernels")):
                if _is_record(item):
                    sym = _clean_native_symbol(item.get("name") or item.get("symbol"))
                    if sym:
                        break
        if not sym:
            for cand in _binding_items(_record_field(api, "candidates")):
                sym = _clean_native_symbol(cand)
                if sym:
                    break
        backend = str(_record_field(api, "namespace") or raw_binding.get("backend") or "").strip()
        source = _format_source_entry(raw_binding.get("source"))
        readiness = str(raw_binding.get("readiness") or "").strip().lower()
        return sym, backend, source, readiness
    symbol = ""
    match raw_binding:
        case _HasAclnnSymbol(aclnn_symbol=value) if (symbol := _clean_native_symbol(value)):
            pass
        case _HasEntry(entry=value) if (symbol := _clean_native_symbol(value)):
            pass
        case _HasSymbol(symbol=value) if (symbol := _clean_native_symbol(value)):
            pass
        case _HasKernelId(kernel_id=value):
            symbol = _clean_native_symbol(value)
    backend = source = readiness = ""
    match raw_binding:
        case _HasNamespace(namespace=namespace) if namespace:
            backend = namespace.strip()
        case _HasBackend(backend=backend_token):
            backend = str(backend_token or "").strip()
    match raw_binding:
        case _HasSource(source=source_ref):
            source = _format_source_entry(source_ref)
    match raw_binding:
        case _HasReadiness(readiness=raw_readiness):
            readiness = str(raw_readiness or "").strip().lower()
    return symbol, backend, source, readiness


def _resolve_binding_origin(case: Case, op_id: str, family: str, recipe: str) -> str:
    entries = case.runtime.execution_overrides.recipe_binding_origins
    if not entries:
        return ""
    origins = {entry.binding_key: entry.origin for entry in entries}
    suffix = strip_op_prefix(op_id)
    for key in (op_id, suffix, f"{family}:{recipe}", recipe, family, "stack"):
        if key and key in origins:
            return origins[key]
    return ""


def _project_from_abi_verdict(
    verdict: AbiSupportVerdict,
    *,
    logical_role: str,
    tensor_contract: str,
    canonical_op_key: str,
    binding_origin: str,
    resolved_sources: Sequence[_ProjectionValue],
    extra_sources: Sequence[_ProjectionValue],
) -> AscendKernelDescriptor:
    admitted = verdict.status in {"admitted_shipping", "admitted_proposed_pr"}
    is_shipping = verdict.status == "admitted_shipping" and verdict.available_on_device
    if is_shipping:
        status, needs_new, new_spec = KERNEL_STATUS_EXISTING, False, ""
    elif verdict.status == "admitted_proposed_pr":
        status, needs_new, new_spec = KERNEL_STATUS_FRAMEWORK, False, verdict.proposed_pr_ref
    else:
        reason = verdict.rejection_reason or f"abi_rejected:{verdict.abi_id}"
        status, needs_new, new_spec = f"{KERNEL_STATUS_NEW_OP} ({reason})", True, reason
    kernel = _clean_native_symbol(verdict.symbol_or_kernel) if admitted else ""
    backend = _map_canonical_backend(verdict.backend_kind)
    src = _collect_source_ref(resolved_sources, *verdict.source_ref.entries, *extra_sources)
    return AscendKernelDescriptor(
        logical_role=logical_role, ascend_kernel=kernel, kernel_backend=backend, kernel_status=status,
        source_ref=src, tensor_contract=tensor_contract, needs_new_kernel=needs_new, new_kernel_spec=new_spec,
        canonical_op_key=canonical_op_key, is_shipping_abi=is_shipping, abi_entry_id=verdict.matched_entry_id,
        binding_origin=binding_origin,
    )


def _extract_birth_binding_fields(
    spec: _ExportOp | None, kernel_binding: KernelBinding | None = None,
) -> tuple[bool, str, str, str, str, str, SourceRef | None]:
    """Return ``(has_birth, sym, backend, readiness, source_str, role, source_ref)`` from evaluated ``KernelBinding``."""
    kb = kernel_binding if isinstance(kernel_binding, KernelBinding) else None
    if isinstance(kb, KernelBinding):
        backend = kb.backend.strip()
        sym = "" if backend.lower() == "logical" else _clean_native_symbol(kb.kernel_id)
        if backend.lower() in {"", "custom-ops", "custom_ops"} and kb.source_ref.present:
            repo_key = str(kb.source_ref.value.repository or "").strip().lower()
            if repo_key in _SOURCE_REPO_BACKEND_MAP:
                backend = _SOURCE_REPO_BACKEND_MAP[repo_key]
        source = kb.source_ref.value if kb.source_ref.present else None
        return True, sym, backend, kb.readiness.strip().lower(), _format_source_entry(source), str(kb.submodule or "").strip(), source
    match spec:
        case PhysicalKernelOp():
            abi = spec.abi_binding
            sym = _clean_native_symbol(abi.aclnn_symbol)
            readiness = "shipping" if abi.binding_origin != "ideal_hardware_primitive" else ""
            return bool(sym), sym, abi.l1_backend.value.strip(), readiness, "", "", None
        case LogicalOpNode():
            low = spec.execution.lowering
            sym_slot = low.aclnn_symbol if low.aclnn_symbol.present else (low.kernel if low.kernel.present else low.native_kind)
            sym = _clean_native_symbol(sym_slot.value.value) if sym_slot.present else ""
            if not sym:
                return False, "", "", "", "", "", None
            readiness = "shipping" if low.binding_state.present and low.binding_state.value in {"bound_measured", "bound_implementation"} else ""
            return True, sym, "", readiness, "", low.structure_role.text_or("").strip(), None
        case _:
            return False, "", "", "", "", "", None


def _resolve_abi_readiness_state(
    spec: _ExportOp | None, *, eff_readiness: str, is_target_fused: bool,
    meta: _ProjectionRecord, subgraph_info: _ProjectionRecord | None,
) -> tuple[str, bool, str, bool, str, str]:
    """Read the evaluated binding. A missing verdict cannot prove shipping availability."""
    abi_entry_id = abi_source = new_spec = ""
    if eff_readiness in _BIRTH_READINESS_MAP:
        status, needs_new = _BIRTH_READINESS_MAP[eff_readiness]
    else:
        # No verdict establishes either shipping support or a need to
        # implement a new kernel. Keep the absence visible to the reader.
        status, needs_new = "ABI unverified", False
    is_shipping_abi = eff_readiness == "shipping"
    if isinstance(spec, PhysicalKernelOp):
        abi = spec.abi_binding
        abi_entry_id, abi_source = abi.abi_id, abi.upstream_source_ref
        is_shipping_abi = (
            abi.abi_available and abi.abi_verification_basis in {"verified_shipping", "range_inferred_shipping"}
            and abi.binding_origin != "ideal_hardware_primitive"
        )
        if is_shipping_abi:
            status, needs_new = KERNEL_STATUS_EXISTING, False
        elif not abi.abi_available or abi.binding_origin == "ideal_hardware_primitive":
            needs_new = True
            new_spec = abi.fallback_reason.value_or("") or abi.abi_verification_basis
            status = f"{KERNEL_STATUS_NEW_OP} ({new_spec})"
        elif abi.abi_verification_basis == "proposed_pr":
            status, needs_new = KERNEL_STATUS_FRAMEWORK, False
        elif status == KERNEL_STATUS_EXISTING:
            status = "ABI unverified"

    is_abi_ext = bool(_field(meta, "abi_variant_extension"))
    if is_target_fused or is_abi_ext:
        is_shipping_abi = False
        needs_new = True
        status = KERNEL_STATUS_NEW_OP if is_target_fused else f"{KERNEL_STATUS_NEW_OP} (abi_variant_extension)"
        new_spec = new_spec or str(
            _field(meta, "fusion_reason")
            or _field(meta, "fused_kernel_name")
            or ("abi_variant_extension" if is_abi_ext else "")
        ).strip()

    if isinstance(subgraph_info, Mapping):
        f_status = str(subgraph_info.get("fusion_status") or "").strip().lower()
        if f_status == "fused_new_kernel_required" and not needs_new:
            reason = str(subgraph_info.get("reason") or "").strip()
            needs_new = True
            is_shipping_abi = False
            new_spec = new_spec or reason
            status = f"{KERNEL_STATUS_NEW_OP} {reason}".strip()
        elif f_status == "fused_framework_enable" and status == KERNEL_STATUS_EXISTING:
            status = KERNEL_STATUS_FRAMEWORK
            is_shipping_abi = False

    return status, needs_new, new_spec, is_shipping_abi, abi_entry_id, abi_source


def resolve_ascend_kernel_identity(
    op_id: str,
    spec: _ExportOp | None,
    family: str,
    recipe: str,
    shape: Sequence[int],
    dtype: str,
    case: Case,
    layer_plan: LayerPlan | None,
    resolved_sources: Sequence[_ProjectionValue],
    struct_node: _ProjectionRecord | None = None,
    subgraph_info: _ProjectionRecord | None = None,
    *,
    native_binding: _NativeBinding | None = None,
    kernel_binding: KernelBinding | None = None,
    precision_abi: TensorPrecisionABI | None = None,
) -> AscendKernelDescriptor:
    """Pure read-only single-source projection from evaluated ``KernelBinding`` and ``AbiSupportVerdict``."""
    meta = export_op_contract_wire(spec)
    fam = str(family or "").strip()
    rec = str(recipe or "").strip()
    suffix = strip_op_prefix(op_id)
    binding_origin = _resolve_binding_origin(case, op_id, fam, rec)
    if not dtype and precision_abi is not None:
        dtype = precision_abi.input_dtype
    contract_txt = _format_tensor_contract(op_id, fam, rec, shape, dtype, meta, case, layer_plan)
    canon_key = f"{fam or 'op'}:{rec or suffix}"

    has_birth, birth_sym, birth_backend, birth_readiness, birth_source, birth_role, _ = (
        _extract_birth_binding_fields(spec, kernel_binding)
    )
    nb_sym, nb_backend, nb_source, nb_readiness = _extract_native_binding_fields(native_binding)
    st_role = str(struct_node.get("submodule") or "").strip() if isinstance(struct_node, Mapping) else ""
    role = birth_role or st_role or (f"{fam}:{rec}" if rec else (fam or suffix))

    verdict = _field(meta, "abi_verdict")
    if isinstance(verdict, AbiSupportVerdict):
        return _project_from_abi_verdict(
            verdict, logical_role=role, tensor_contract=contract_txt, canonical_op_key=canon_key,
            binding_origin=binding_origin, resolved_sources=resolved_sources, extra_sources=(birth_source, nb_source),
        )

    if has_birth and birth_backend.lower() == "logical":
        return AscendKernelDescriptor(
            logical_role=role, ascend_kernel="", kernel_backend=_map_canonical_backend(birth_backend, family=fam),
            kernel_status=KERNEL_STATUS_EXISTING, source_ref=_collect_source_ref(resolved_sources, birth_source),
            tensor_contract=contract_txt, needs_new_kernel=False, new_kernel_spec="", canonical_op_key=canon_key,
            is_shipping_abi=True, abi_entry_id="", binding_origin=binding_origin,
        )

    is_target_fused = bool(_field(meta, "target_rewrite_fused"))
    fused_sym = _clean_native_symbol(_field(meta, "fused_kernel_name")) if is_target_fused else ""
    kernel = fused_sym or birth_sym or nb_sym
    backend_raw = birth_backend or nb_backend
    if isinstance(spec, PhysicalKernelOp) and not is_target_fused:
        kernel = _clean_native_symbol(spec.abi_binding.aclnn_symbol) or kernel
        backend_raw = spec.abi_binding.l1_backend.value
    status, needs_new, new_spec, is_shipping_abi, abi_entry_id, abi_source = _resolve_abi_readiness_state(
        spec, eff_readiness=birth_readiness or nb_readiness, is_target_fused=is_target_fused,
        meta=meta, subgraph_info=subgraph_info,
    )
    return AscendKernelDescriptor(
        logical_role=role, ascend_kernel=kernel, kernel_backend=_map_canonical_backend(backend_raw, family=fam),
        kernel_status=status, source_ref=_collect_source_ref(resolved_sources, birth_source, abi_source, nb_source),
        tensor_contract=contract_txt, needs_new_kernel=needs_new, new_kernel_spec=new_spec,
        canonical_op_key=canon_key, is_shipping_abi=is_shipping_abi, abi_entry_id=abi_entry_id,
        binding_origin=binding_origin,
    )
