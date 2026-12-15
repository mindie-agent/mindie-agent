# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical clean-sheet L5 GQA/MHA/SWA/SharedKV/QFA attention micro-capsule.

[Role] Emit typed SSA ``LogicalOpNode`` graphs strictly from structural traits
  covering ``gqa_dense``, ``minimax``, ``gemma4``, ``swa_csa2``, and ``stepfun``.
[Invariants] Strictly L5 (no L6/L7 imports); zero model-name branching (AG014);
  zero hand-emitted Slice/ViewCopy/TensorMove (AG023); never self-certifies
  obligations; 4-layer KV geometry clamps SWA reads to ``min(seq_len, window)``.
[Timeouts & Locks] Pure in-memory SSA graph emission; no I/O or locks.
[Side-Effect Policy] Appends detached explain records to ``ExplainAccumulator``.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import ceil
from typing import Literal, TypeAlias

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.catalog.checkpoint_reader import (
    curated_default_rows,
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
)
from mindie_agent.sim.catalog.quant import (
    apply_layer_quant_override,
    lookup_quant_recipe,
    projection_quant,
)
from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
from mindie_agent.sim.ir.bindings import BufferName, DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.comm_group_algebra import RankLatticeSpec
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    TRITON_QK_NORM_ROPE_CACHE_ABI,
    AttentionKernelSpec,
    PagedAttentionParams,
    SparseIndexerKernelSpec,
    int8_dequant_ops_per_output,
)
from mindie_agent.sim.ir.logical_graph import (
    LogicalOpNode,
    LogicalRole,
    PortFourLayerGeometry,
    StateAliasSpec,
    StateHandleId,
    TensorSpec,
)
from mindie_agent.sim.ir.op_contracts import (
    IntSpan,
    KvPortGeometry,
    OpQuantContract,
    PackedProjectionSlice,
    PhysicalCaptureDeclaration,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    MatrixEpilogueContract,
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_enums import StateObligationPlane
from mindie_agent.sim.ir.op_enums import TensorLayout as OpTensorLayout
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeAttentionContract,
    OpAttentionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.op_semantics import (
    RotaryPositionalSemantics,
    TensorPortContract,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.tensor_geometry import (
    paged_kv_four_layer_geometry,
    rotary_sincos_four_layer_geometry,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa.infer import build_affine_realization
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.checkpoint import CheckpointQuantMap
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.spec.overrides import is_set

from .common import (
    ExplainAccumulator,
    LayerBuildContext,
    ReplicaBuildContext,
    build_capture_declaration,
    make_op_family,
    patch_node_in_list,
    stage_for_layer,
)
from .norm_residual import (
    NormResidualContext,
    NormTraits,
    QuantActivationPolicy,
    apply_norm_patches,
    emit_gamma_shift,
    emit_pre_norm,
    emit_qk_norm,
    emit_quant_activation,
    emit_v_norm,
    make_norm_context,
    resolve_norm_traits,
)
from .spmd_cp import emit_pcp_kv_allgather, plan_context_parallel

GqaFamilyKind: TypeAlias = Literal["gqa_dense", "minimax", "gemma4", "swa_csa2", "stepfun"]
GqaIndexerMode: TypeAlias = Literal["none", "block_msa", "region_csa", "csa2", "qsa_pooled"]
GqaFaQuantMode: TypeAlias = Literal["none", "int8_c8", "mxfp8_qfa"]
GqaKvStoreLayout: TypeAlias = Literal["ND", "PA_NZ"]
GqaKvAttnLayout: TypeAlias = Literal["TND", "PA_BBND", "PA_NZ"]

_GBSA_METADATA_WORDS = 1024
_GBSA_METADATA_BYTES = _GBSA_METADATA_WORDS * 4
_QSA_FIA_MAX_LOGICAL_KV_LENGTH = 24 * 1024
_FLOAT_FORMATS = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
_MXFP8_QFA_TOKENS = frozenset({"mxfp8", "mx_fp8", "mxfp8_e4m3", "qfa", "mxfp8_qfa"})
_MXFP8_KV_TAG = "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL"
_GLOBAL_RMSNORM_ROPE_KERNEL = "_apply_global_rmsnorm_kernel"
_TRITON_ROPE_KERNEL = "_triton_rope"
_SPLIT_QKV_1D_KERNEL = "split_qkv_rmsnorm_rope_kernel"
_SPLIT_QKV_SIMT_KERNEL = "split_qkv_rmsnorm_rope_simt_kernel"
_SPLIT_QKV_192_KERNEL = "_split_qkv_norm_rope_192_kernel"
_SPLIT_QKV_MROPE_KERNEL = "split_qkv_rmsnorm_mrope_kernel"
_PACK_QSA_INDICES_KERNEL = "_pack_qsa_group_indices_kernel"
_MXFP8_K_SCALE_SCATTER_ABI = "_C_ascend.npu_scatter_nd_update_sk"
_MXFP8_K_SCALE_SCATTER_KERNEL = "ScatterNdUpdateSk"
_MXFP8_GROUP_SIZE = 32
_MXFP8_PACK_PAIR = 2
_QFA_K_SCALE_FRAG_SIZE = 16
_REGION_SUMMARY_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="405617bae227fe5b097ff163efaa60bb7f22c698",
    relative_path="vllm_ascend/models/step5/sparse_attention.py",
    source_sha256="3fabfbd4f115f296472d9c567fec4d243587611dc503cdad2e32b819f4aef4a6",
).to_declaration("cache_write")
_MINIMAX_SPARSE_PREPARE = TRITON_QK_NORM_ROPE_CACHE_ABI
_MINIMAX_SPARSE_PREPARE_MAX_ROWS = 262144
_MINIMAX_SPARSE_HEAD_DIM = 128
_MINIMAX_SPARSE_PREPARE_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="f76408ca5744871adfe43a15a31a458d973b45fd",
    relative_path="vllm_ascend/ops/triton/msa/minimax_qknorm_rope_cache.py",
    source_sha256="4eb04eab6f9aef96d9b4bf28f443d424fe8eda6d3056584e8a88718485d46c70",
).to_declaration(_MINIMAX_SPARSE_PREPARE)
_MSA_METADATA_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="f76408ca5744871adfe43a15a31a458d973b45fd",
    relative_path="vllm_ascend/models/minimax_m3/ops/msa_m3_npu.py",
    source_sha256="7c9f5a12ef951ef05a0df99997b7949296e0838467abd9cc5c00019e83884383",
).to_declaration("_build_generic_block_sparse_attention_metadata")
_W8A8_QUANT_TOKENS = frozenset({
    "w8a8", "w8a8_dynamic", "w8a8_static", "w8a8_int8", "w8a8c8", "w8a8s",
    "w8a8_pertoken", "w8a8_mix", "w8a8_pdmix", "w8a8+w8a8_dynamic",
    "w8a8_dynamic+w4a8_dynamic", "int8",
})
_CURATED_MATCHABLE_QUANTS = frozenset({
    "w8a8", "w8a8_dynamic", "w8a8_mxfp8", "mxfp8", "w4a4_mxfp4", "mxfp4",
    "w4a8_dynamic", "w4a8", "w4a8_mxfp",
})


@dataclass(frozen=True, slots=True)
class SharedKvSource:
    """Owner-layer KV pool and SSA handle consumed by a Shared-KV GQA layer."""

    owner_layer_idx: int
    k_pool_id: BufferName
    v_pool_id: BufferName
    k_state_id: StateHandleId
    v_state_id: StateHandleId
    kv_handle: Slot[TensorValue] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class GqaLayerTraits:
    """Orthogonal GQA/SWA/SharedKV/QFA layer structure resolved without model names (AG014)."""

    family: GqaFamilyKind
    num_heads: int
    num_kv_heads: int
    head_dim: int
    v_head_dim: int
    rope_dim: int
    local_q_heads: int
    local_kv_heads: int
    q_cols: int
    k_cols: int
    v_cols: int
    sliding_window: int
    has_qk_norm: bool
    has_v_norm: bool
    k_eq_v: bool
    has_sandwich_norm: bool
    shared_kv_owner_layer: int
    has_q_output_gate: bool
    q_gate_separate: bool
    q_gate_headwise: bool
    has_indexer: bool
    indexer_mode: GqaIndexerMode
    index_heads: int
    index_dim: int
    index_topk: int
    candidate_block_size: int
    index_kpool: int
    index_kpool_compress: bool
    fa_quant_mode: GqaFaQuantMode
    kv_store_layout: GqaKvStoreLayout
    kv_attn_layout: GqaKvAttnLayout
    kv_dtype: DTypeCode = DTypeCode.BF16

    @property
    def is_shared_kv_consumer(self) -> bool:
        return self.shared_kv_owner_layer >= 0

    @property
    def has_sliding_window(self) -> bool:
        return self.sliding_window > 0


@dataclass(frozen=True, slots=True)
class _IndexerResult:
    sparse_indices: TensorValue
    score_op_id: str
    store_op_id: str
    store_planes: tuple[StateObligationPlane, ...]
    metadata_handle: TensorValue | None = None
    metadata_op_id: str | None = None
    metadata_call: NativeCallDeclaration | None = None
    sel_topk: int = 0
    region_dtype: DTypeCode = DTypeCode.BF16
    store_summary_rows: int = 0
    store_tail_rows: int = 0
    pack_op_id: str | None = None
    compress_ratio: int = 1


@dataclass(frozen=True, slots=True)
class _PhaseAttnPatch:
    op_id: str
    role: LogicalRole
    requests: tuple[str, ...]
    effective_seq_pairs: tuple[SequenceLengthPair, ...]
    local_pairs: int | None = None


@dataclass(frozen=True, slots=True)
class _AttnLinearQuant:
    weight_dtype: DTypeCode
    act_quant_kind: Literal["none", "dynamic_quant", "dynamic_mx_quant"]
    quant_act_dtype: DTypeCode
    act_scale_dtype: Slot[DTypeCode]
    weight_scale_dtype: Slot[DTypeCode]
    weight_layout: OpTensorLayout
    linear_method: Literal["dense", "w8a8", "w4a8", "fp8", "mx_fp8", "mx_fp4"]
    int8_meta: Literal["scale_only", "scale_offset"] = "scale_only"


def _attn_quant_from_token(token: str, *, act_dtype: DTypeCode, arch: str) -> _AttnLinearQuant:
    key = token.strip().lower().replace("-", "_")
    if key in {"mxfp8", "mx_fp8", "w8a8_mxfp8", "w8a8_mxfp"} and arch == "A5":
        return _AttnLinearQuant(DTypeCode.FP8_E4M3, "dynamic_mx_quant", DTypeCode.FP8_E4M3, Slot.of(DTypeCode.FP8_E8M0), Slot.of(DTypeCode.FP8_E8M0), "NZ", "mx_fp8")
    if key == "w4a4_mxfp4" and arch == "A5":
        return _AttnLinearQuant(DTypeCode.FP4_E2M1, "dynamic_mx_quant", DTypeCode.FP4_E2M1, Slot.of(DTypeCode.FP8_E8M0), Slot.of(DTypeCode.FP8_E8M0), "ND", "mx_fp4")
    if key in {"mxfp4", "mx_fp4", "fp4_e2m1", "fp4", "w4a8_mxfp4", "w4a8_mxfp"} and arch == "A5":
        return _AttnLinearQuant(DTypeCode.FP4_E2M1, "dynamic_mx_quant", DTypeCode.FP8_E4M3, Slot.of(DTypeCode.FP8_E8M0), Slot.of(DTypeCode.FP8_E8M0), "NZ", "mx_fp4")
    if key in {"w4a8", "w4a8_dynamic"}:
        return _AttnLinearQuant(DTypeCode.INT4, "dynamic_quant", DTypeCode.INT8, Slot.of(DTypeCode.FP32), Slot.of(DTypeCode.FP32), "NZ", "w4a8")
    if key in _W8A8_QUANT_TOKENS:
        return _AttnLinearQuant(DTypeCode.INT8, "dynamic_quant", DTypeCode.INT8, Slot.of(DTypeCode.FP32), Slot.of(act_dtype), "ND", "w8a8", "scale_only")
    if key in {"fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_dynamic", "hf_fp8_block"} and arch == "A5":
        return _AttnLinearQuant(DTypeCode.FP8_E4M3, "dynamic_quant", DTypeCode.FP8_E4M3, Slot.of(DTypeCode.FP32), Slot.of(DTypeCode.FP32), "NZ", "fp8")
    return _AttnLinearQuant(act_dtype, "none", act_dtype, EMPTY_SLOT, EMPTY_SLOT, "ND", "dense")


def _curated_matches_explicit_quant(qmap: CheckpointQuantMap, raw_q_str: str, *, declared_preset: str) -> bool:
    mqt = qmap.model_quant_type.strip().lower()
    tags = frozenset(r.raw_tag.strip().lower() for r in qmap.rules if r.raw_tag.strip().lower() not in {"", "float"})
    if not tags:
        return False
    if raw_q_str in {"w8a8", "w8a8_dynamic"}:
        return mqt == "w8a8_dynamic" and tags <= {"w8a8_dynamic"}
    if raw_q_str in {"w8a8_mxfp8", "mxfp8"}:
        return mqt == "w8a8_mxfp8" and tags <= {"w8a8_mxfp8"}
    if raw_q_str in {"w4a4_mxfp4", "mxfp4"}:
        return mqt == "w4a4_mxfp4" and "w4a4_mxfp4" in tags and tags <= {"w4a4_mxfp4", "w8a8_mxfp8"}
    if raw_q_str in {"w4a8_dynamic", "w4a8"}:
        return mqt in {"w4a8_dynamic", "w4a8"} and "w4a8_dynamic" in tags and not (tags & {"w4a8_mxfp", "w8a8_mxfp8", "w4a4_mxfp4"})
    if raw_q_str == "w4a8_mxfp":
        return (mqt == "w4a8_mxfp" or declared_preset == "w4a8_mxfp") and any("mxfp" in t or "w4a8" in t for t in tags)
    return False


def _match_curated_quant_spec(model_name: str, raw_q_str: str, *, hw_family: str) -> Slot[QuantSpec]:
    canon_low, raw_low, hw_low = model_name.strip().lower(), raw_q_str.strip().lower(), hw_family.strip().lower()
    if not canon_low or raw_low not in _CURATED_MATCHABLE_QUANTS:
        return EMPTY_SLOT
    rows = [
        (hardware.strip().lower(), repo, preset.strip().lower(), opts)
        for model, hardware, repo, preset, opts in curated_default_rows()
        if model.strip().lower() == canon_low
    ]
    if not rows:
        return EMPTY_SLOT
    ordered = [r for r in rows if r[0] == hw_low] + [r for r in rows if r[0] != hw_low]
    seen: set[str] = set()
    for _, repo, preset, opts in ordered:
        cands: list[tuple[str, str]] = [(repo, preset)]
        for key in ("w8a8_repo_id", "w4a8_repo_id"):
            alt_repo = opts.get(key)
            if isinstance(alt_repo, str) and alt_repo:
                cands.append((alt_repo, ""))
        raw_alts = opts.get("alternatives")
        if isinstance(raw_alts, (list, tuple)):
            for alt_repo in raw_alts:
                if isinstance(alt_repo, str) and alt_repo:
                    cands.append((alt_repo, ""))
        for cand_repo, decl_preset in cands:
            if cand_repo in seen:
                continue
            seen.add(cand_repo)
            qmap = lookup_curated_checkpoint(cand_repo)
            if not qmap.present:
                continue
            qm = qmap.value
            if qm.source_format == "unquantized_native" or not (qm.rules or qm.layer_exceptions):
                continue
            if qm.cache_rule.kv_tag or qm.cache_rule.index_tag:
                continue
            if _curated_matches_explicit_quant(qm, raw_low, declared_preset=decl_preset):
                return Slot.of(quant_spec_from_checkpoint_map(qm))
    return EMPTY_SLOT


def _attn_quant_from_qspec(
    qspec: QuantSpec, plan: LayerPlan, *, category: str, act_dtype: DTypeCode, arch: str,
) -> _AttnLinearQuant:
    layer_q = projection_quant(qspec, plan)
    cat_q = layer_q.for_category(category)
    w_fmt, a_fmt = layer_q.format_for(category).strip().lower(), cat_q.activation_format.strip().lower()
    if w_fmt in _FLOAT_FORMATS:
        return _attn_quant_from_token(act_dtype.value, act_dtype=act_dtype, arch=arch)
    s_fmt = cat_q.execution_weight_scale_format().strip().lower()
    is_e8m0 = s_fmt in {"e8m0", "fp8_e8m0", "ue8m0"}
    if w_fmt in {"mxfp4", "mx_fp4", "fp4_e2m1", "fp4"}:
        if arch != "A5":
            return _attn_quant_from_token(act_dtype.value, act_dtype=act_dtype, arch=arch)
        a_dt = DTypeCode.FP4_E2M1 if a_fmt in {"fp4_e2m1", "mxfp4", "mx_fp4", "fp4"} else DTypeCode.FP8_E4M3
        return _AttnLinearQuant(DTypeCode.FP4_E2M1, "dynamic_mx_quant", a_dt, Slot.of(DTypeCode.FP8_E8M0), Slot.of(DTypeCode.FP8_E8M0), "ND" if a_dt == DTypeCode.FP4_E2M1 else "NZ", "mx_fp4")
    if w_fmt in {"mxfp8", "mx_fp8"} or (w_fmt in {"fp8", "fp8_e4m3", "fp8_e4m3fn"} and is_e8m0):
        return _attn_quant_from_token("mxfp8", act_dtype=act_dtype, arch=arch)
    if w_fmt in _W8A8_QUANT_TOKENS and a_fmt in (_W8A8_QUANT_TOKENS | {""}):
        meta: Literal["scale_only", "scale_offset"] = "scale_only" if cat_q.execution_int8_weight_metadata() == "scale_only" else "scale_offset"
        ws_dt = DTypeCode.FP16 if s_fmt in {"fp16", "float16"} else (DTypeCode.FP32 if s_fmt in {"fp32", "float32"} else act_dtype)
        return _AttnLinearQuant(DTypeCode.INT8, "dynamic_quant", DTypeCode.INT8, Slot.of(DTypeCode.FP32), Slot.of(ws_dt), "ND", "w8a8", meta)
    if w_fmt in {"int4", "w4a8"} and a_fmt in {"int8", "w4a8"}:
        return _attn_quant_from_token("w4a8", act_dtype=act_dtype, arch=arch)
    if w_fmt in {"fp8", "fp8_e4m3", "fp8_e4m3fn"} and a_fmt in {"fp8", "fp8_e4m3", "fp8_e4m3fn", ""}:
        return _attn_quant_from_token("fp8", act_dtype=act_dtype, arch=arch)
    return _attn_quant_from_token(act_dtype.value, act_dtype=act_dtype, arch=arch)


def _has_explicit_category_rule(qspec: QuantSpec, plan: LayerPlan, category: str) -> bool:
    parent = category.split(".", 1)[0]
    if category in qspec.exclusions or parent in qspec.exclusions:
        return True
    if any(str(k) in {category, parent} for k, _ in qspec.category_overrides):
        return True
    return projection_quant(qspec, plan).format_for(category).strip().lower() != qspec.weight_format.strip().lower()


def _resolve_attn_quant(rctx: ReplicaBuildContext, plan: LayerPlan, category: str = "attn.qkv") -> _AttnLinearQuant:
    arch = rctx.scenario.hardware.arch_family
    opt_method = rctx.scenario.quant.quant_method.strip().lower()
    if is_set(rctx.scenario.spec.opt.quant) and opt_method in _FLOAT_FORMATS:
        return _attn_quant_from_token(rctx.act_dtype.value, act_dtype=rctx.act_dtype, arch=arch)
    if rctx.scenario.model_spec.quant.present and _has_explicit_category_rule(
        rctx.scenario.model_spec.quant.value, plan, category,
    ):
        return _attn_quant_from_qspec(
            rctx.scenario.model_spec.quant.value, plan, category=category, act_dtype=rctx.act_dtype, arch=arch,
        )
    if rctx.model.quant.present and _has_explicit_category_rule(rctx.model.quant.value, plan, category):
        return _attn_quant_from_qspec(
            rctx.model.quant.value, plan, category=category, act_dtype=rctx.act_dtype, arch=arch,
        )
    if is_set(rctx.scenario.spec.opt.quant) and opt_method not in {"", "none", "auto"}:
        curated = _match_curated_quant_spec(rctx.model.name, opt_method, hw_family=arch)
        if curated.present:
            return _attn_quant_from_qspec(curated.value, plan, category=category, act_dtype=rctx.act_dtype, arch=arch)
        rec = lookup_quant_recipe(opt_method, native_dtype=rctx.act_dtype.value)
        if rec.found:
            return _attn_quant_from_qspec(rec.value.spec, plan, category=category, act_dtype=rctx.act_dtype, arch=arch)
        return _attn_quant_from_token(opt_method, act_dtype=rctx.act_dtype, arch=arch)
    if rctx.model.quant.present:
        return _attn_quant_from_qspec(rctx.model.quant.value, plan, category=category, act_dtype=rctx.act_dtype, arch=arch)
    if rctx.scenario.model_spec.quant.present:
        return _attn_quant_from_qspec(
            rctx.scenario.model_spec.quant.value, plan, category=category, act_dtype=rctx.act_dtype, arch=arch,
        )
    if opt_method not in {"", "none", "auto"}:
        return _attn_quant_from_token(opt_method, act_dtype=rctx.act_dtype, arch=arch)
    return _attn_quant_from_token(rctx.act_dtype.value, act_dtype=rctx.act_dtype, arch=arch)


def _resolve_gqa_kv_quant(rctx: ReplicaBuildContext, plan: LayerPlan) -> tuple[GqaFaQuantMode, DTypeCode]:
    scen_kv = rctx.scenario.quant.kv_cache_dtype.strip().lower()
    if scen_kv in _MXFP8_QFA_TOKENS:
        return "mxfp8_qfa", DTypeCode.FP8_E4M3
    if not is_set(rctx.scenario.spec.opt.kv_cache_dtype) or scen_kv in {"", "none", "auto", "fp8", "fp8_e4m3", "fp8_e4m3fn"}:
        for qslot in (rctx.model.quant, rctx.scenario.model_spec.quant):
            if not qslot.present:
                continue
            qspec = qslot.value
            kv_tag = next((v for k, v in reversed(qspec.source) if k == "kv_cache_tag"), "")
            layer_kv = apply_layer_quant_override(qspec, plan).kv_dtype.strip().lower()
            if kv_tag == _MXFP8_KV_TAG or layer_kv in _MXFP8_QFA_TOKENS:
                return "mxfp8_qfa", DTypeCode.FP8_E4M3
            if (not is_set(rctx.scenario.spec.opt.kv_cache_dtype) or scen_kv in {"", "none", "auto"}) and layer_kv in {"int8", "c8"}:
                return "int8_c8", DTypeCode.INT8
    if rctx.kv_dtype == DTypeCode.INT8 or scen_kv in {"int8", "c8"}:
        return "int8_c8", DTypeCode.INT8
    return "none", rctx.kv_dtype


def _build_attn_quant_contract(qplan: _AttnLinearQuant, output_dtype: DTypeCode, rows: int, cols: int) -> OpQuantContract:
    sig = f"{qplan.linear_method}:{qplan.quant_act_dtype.value}x{qplan.weight_dtype.value}->{output_dtype.value}"
    epilogue: Slot[MatrixEpilogueContract] = EMPTY_SLOT
    int8_meta: Slot[Literal["scale_only", "scale_offset"]] = EMPTY_SLOT
    if qplan.linear_method == "w8a8" and output_dtype in {DTypeCode.BF16, DTypeCode.FP16}:
        int8_meta = Slot.of(qplan.int8_meta)
        meta_cols = 1 if qplan.int8_meta == "scale_only" else 2
        ws_dt = qplan.weight_scale_dtype.value if qplan.weight_scale_dtype.present else output_dtype
        epilogue = Slot.of(MatrixEpilogueContract(
            row_scale_bytes=float(rows * 4), column_scale_bytes=float(cols * meta_cols * dtype_bytes(ws_dt.value)),
            operations_per_output=int8_dequant_ops_per_output(output_dtype.value),
        ))
    return OpQuantContract(
        weight_dtype=Slot.of(qplan.weight_dtype), weight_format=Slot.of(qplan.weight_dtype),
        input_format=Slot.of(qplan.quant_act_dtype), output_format=Slot.of(output_dtype),
        compute_dtype=Slot.of(qplan.quant_act_dtype), compute_format=Slot.of(qplan.quant_act_dtype),
        weight_scale_format=Slot.of(qplan.weight_scale_dtype.value) if qplan.weight_scale_dtype.present else EMPTY_SLOT,
        activation_scale_format=Slot.of(qplan.act_scale_dtype.value) if qplan.act_scale_dtype.present else EMPTY_SLOT,
        weight_layout=Slot.of(qplan.weight_layout), linear_method=Slot.of(qplan.linear_method),
        precision_abi_signature=Slot.of(sig), int8_weight_metadata=int8_meta, matrix_epilogue=epilogue,
    )


def _emit_attn_linear(
    builder: LogicalGraphBuilder, x: TensorValue, *, weight_shape: tuple[int, int], qplan: _AttnLinearQuant,
    output_dtype: DTypeCode, name: str, prefix: str, capture: Slot[PhysicalCaptureDeclaration],
    quant_op_ids: list[str], matrix_quants: dict[str, tuple[_AttnLinearQuant, int, int]],
) -> TensorValue:
    if qplan.act_quant_kind == "none":
        return builder.matmul(x, weight_shape=weight_shape, transpose_b=True, name=name, capture=capture)
    q_name = f"{name}_quant"
    q_pair = (
        builder.dynamic_mx_quant(x, dtype=qplan.quant_act_dtype, scale_dtype=DTypeCode.FP8_E8M0, name=q_name)
        if qplan.act_quant_kind == "dynamic_mx_quant"
        else builder.dynamic_quant(x, dtype=qplan.quant_act_dtype, scale_dtype=qplan.act_scale_dtype.value, name=q_name)
    )
    quant_op_ids.append(f"{prefix}.{q_name}")
    out = builder.matmul(
        q_pair.payload, weight_shape=weight_shape, transpose_b=True, output_dtype=Slot.of(output_dtype),
        weight_dtype=Slot.of(qplan.weight_dtype), compute_dtype=Slot.of(qplan.quant_act_dtype), name=name, capture=capture,
    )
    matrix_quants[f"{prefix}.{name}"] = (qplan, x.layout.shape[0], weight_shape[0])
    return out


def effective_attention_kv_lens(seq_lens: tuple[int, ...], *, sliding_window: int = 0, index_topk: int = 0) -> tuple[int, ...]:
    """Compute per-sequence active KV window bounded by SWA ``sliding_window`` and ``index_topk``."""
    return tuple(
        min(active, index_topk) if index_topk > 0 else active
        for length in seq_lens for active in (min(length, sliding_window) if sliding_window > 0 else length,)
    )


def resolve_gqa_traits(ctx: LayerBuildContext, *, norm_traits: NormTraits | None = None) -> GqaLayerTraits:
    """Derive orthogonal GQA/SWA/SharedKV/QFA traits strictly from ``LayerPlan`` & ``ResolvedScenario``."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    nt = norm_traits if norm_traits is not None else resolve_norm_traits(plan, rctx.model)
    tp = rctx.scenario.parallel.tp

    num_heads = plan.num_heads or rctx.model.num_heads
    num_kv_heads = plan.num_kv_heads or rctx.model.num_kv_heads or num_heads
    head_dim = plan.head_dim or rctx.model.head_dim
    v_head_dim = plan.v_head_dim if plan.v_head_dim > 0 else head_dim
    rope_dim = plan.qk_rope_head_dim if plan.qk_rope_head_dim > 0 else head_dim
    local_q_heads = max(1, num_heads // tp)
    local_kv_heads = max(1, num_kv_heads // tp) if num_kv_heads >= tp else 1

    owner_id = plan.kv_owner_layer_id if 0 <= plan.kv_owner_layer_id < ctx.layer_idx else -1
    q_gate_sep = bool(plan.q_output_gate and plan.q_gate_projection == "separate")
    q_gate_hw = bool(plan.q_output_gate and plan.q_output_gate_kind == "headwise")

    fa_quant_mode, eff_kv_dtype = _resolve_gqa_kv_quant(rctx, plan)
    is_fresh_prefill = rctx.step.phase == "prefill" and all(c == 0 for c in rctx.context_lens)
    kv_store_layout: GqaKvStoreLayout = "PA_NZ" if fa_quant_mode == "int8_c8" else "ND"
    kv_attn_layout: GqaKvAttnLayout = (
        "TND" if is_fresh_prefill and fa_quant_mode != "mxfp8_qfa"
        else "PA_NZ" if fa_quant_mode in {"int8_c8", "mxfp8_qfa"}
        else "PA_BBND"
    )

    indexer_mode: GqaIndexerMode = "none"
    if plan.indexer:
        is_region = (
            plan.indexer_kind == "region_csa"
            or (
                plan.index_kpool_compress and plan.index_kpool > 1
                and plan.candidate_block_size == plan.index_kpool
                and plan.candidate_topk_blocks > 0
                and (plan.index_topk <= 0 or plan.candidate_topk_blocks * plan.candidate_block_size == plan.index_topk)
            )
        )
        if is_region:
            indexer_mode = "region_csa"
        elif plan.index_kpool_compress and plan.index_kpool > 1:
            indexer_mode = "qsa_pooled"
        elif (
            plan.candidate_block_size > 0 and plan.candidate_topk_blocks > 0
            and not plan.index_kpool_compress
            and (plan.index_topk <= 0 or plan.candidate_topk_blocks < plan.index_topk)
        ):
            indexer_mode = "block_msa"
        else:
            indexer_mode = "csa2"

    raw_index_heads = plan.index_heads or max(1, local_kv_heads)
    eff_index_heads = (
        (max(1, raw_index_heads // tp) if raw_index_heads >= tp else 1)
        if indexer_mode == "block_msa"
        else raw_index_heads
    )
    family: GqaFamilyKind = (
        "stepfun" if q_gate_sep or indexer_mode == "region_csa" or fa_quant_mode == "mxfp8_qfa"
        else "swa_csa2" if plan.window > 0 and plan.indexer
        else "gemma4" if nt.has_sandwich_norm or plan.k_eq_v or nt.has_v_norm or owner_id >= 0
        else "minimax" if nt.qk_norm_full_hidden or indexer_mode == "block_msa"
        else "gqa_dense"
    )
    return GqaLayerTraits(
        family=family, num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
        v_head_dim=v_head_dim, rope_dim=rope_dim, local_q_heads=local_q_heads,
        local_kv_heads=local_kv_heads, q_cols=local_q_heads * head_dim, k_cols=local_kv_heads * head_dim,
        v_cols=local_kv_heads * v_head_dim, sliding_window=plan.window, has_qk_norm=bool(plan.qk_norm),
        has_v_norm=nt.has_v_norm, k_eq_v=bool(plan.k_eq_v), has_sandwich_norm=nt.has_sandwich_norm,
        shared_kv_owner_layer=owner_id, has_q_output_gate=bool(plan.q_output_gate),
        q_gate_separate=q_gate_sep, q_gate_headwise=q_gate_hw, has_indexer=bool(plan.indexer),
        indexer_mode=indexer_mode, index_heads=eff_index_heads,
        index_dim=plan.index_dim or head_dim, index_topk=plan.index_topk,
        candidate_block_size=max(1, plan.candidate_block_size), index_kpool=plan.index_kpool,
        index_kpool_compress=bool(plan.index_kpool_compress), fa_quant_mode=fa_quant_mode,
        kv_store_layout=kv_store_layout, kv_attn_layout=kv_attn_layout, kv_dtype=eff_kv_dtype,
    )


def _resolve_rope_inputs(
    builder: LogicalGraphBuilder, ctx: LayerBuildContext, *,
    rope_sincos: tuple[TensorValue, TensorValue] | None, positions: TensorValue | None,
) -> tuple[tuple[PortName, TensorValue], ...]:
    """Bind real SSA RoPE position / sin-cos inputs without emitting spurious per-layer kernels."""
    extras: list[tuple[PortName, TensorValue]] = []
    if rope_sincos is not None:
        extras.extend(((PortName("cos"), rope_sincos[0]), (PortName("sin"), rope_sincos[1])))
    pos_val = positions if positions is not None else builder.input("positions", (ctx.replica_ctx.active_tokens,), DTypeCode.INT64)
    extras.append((PortName("positions"), pos_val))
    return tuple(extras)


def _uses_gemma_swigluoai_norm(model: ModelSpec, plan: LayerPlan) -> bool:
    """Recognize unit-offset Gemma norm paired with SwiGLU-OAI activation."""
    if plan.ffn_activation != "swigluoai":
        return False
    for key, value in reversed(model.catalog_facts):
        if key == "normalization":
            return (
                isinstance(value, Mapping)
                and value.get("norm_weight_offset") == 1.0
                and value.get("norm_multiply_before_output_cast") is True
            )
    return False


def _uses_minimax_sparse_prepare(ctx: LayerBuildContext, traits: GqaLayerTraits) -> bool:
    """Return True when block-MSA QK-Norm + RoPE + KV/Index cache fuse into ``_minimax_qknorm_rope_cache_kernel``."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    rows = rctx.active_tokens
    return (
        traits.indexer_mode == "block_msa"
        and _uses_gemma_swigluoai_norm(rctx.model, plan)
        and not traits.is_shared_kv_consumer
        and rctx.scenario.parallel.dcp == 1
        and rctx.scenario.parallel.pcp == 1
        and rctx.scenario.hardware.arch_family in {"A3", "A5"}
        and traits.has_qk_norm
        and not traits.has_q_output_gate
        and traits.index_dim == traits.head_dim == _MINIMAX_SPARSE_HEAD_DIM
        and 0 < rows <= _MINIMAX_SPARSE_PREPARE_MAX_ROWS
        and 0 < traits.rope_dim <= traits.head_dim
        and traits.rope_dim % 2 == 0
        and rctx.act_dtype == DTypeCode.BF16
        and traits.kv_dtype == DTypeCode.BF16
        and rctx.index_dtype == DTypeCode.BF16
    )


def _uses_mrope_qkv_kernel(model: ModelSpec, plan: LayerPlan) -> bool:
    """Return True when the layer uses AscendMRotaryEmbedding (``split_qkv_rmsnorm_mrope_kernel``)."""
    if plan.q_output_gate and plan.q_gate_projection != "separate":
        return True
    facts = dict(model.catalog_facts or ())
    if facts.get("vision_config") or facts.get("has_vision_tower"):
        return True
    rope_params = facts.get("rope_parameters")
    return isinstance(rope_params, Mapping) and bool(
        rope_params.get("mrope_section") or rope_params.get("mrope_interleaved")
    )


def _mrope_section_dims(model: ModelSpec) -> tuple[int, ...]:
    facts = dict(model.catalog_facts or ())
    rope_params = facts.get("rope_parameters")
    raw = rope_params.get("mrope_section") if isinstance(rope_params, Mapping) else facts.get("mrope_section")
    if isinstance(raw, (list, tuple)):
        return tuple(int(v) for v in raw if isinstance(v, int) and v > 0)
    return ()


def _is_nightly_unfused_full_rope_gqa(rctx: ReplicaBuildContext) -> bool:
    """NIGHTLY vllm-ascend keeps QK-norm + RoPE unfused (``_triton_rope``) on pure full-RoPE GQA."""
    track = rctx.scenario.stack_profile.track.strip().lower()
    if "nightly" not in track:
        return False
    facts = dict(rctx.model.catalog_facts or ())
    norm_facts = facts.get("normalization")
    if isinstance(norm_facts, Mapping) and norm_facts.get("v_norm"):
        return False
    plans = rctx.model.layer_plans
    return bool(plans) and all(
        p.attention == "gqa"
        and p.qk_norm
        and not p.v_norm
        and not p.q_output_gate
        and int(p.qk_nope_head_dim or 0) == 0
        and int(p.qk_rope_head_dim or 0) > 0
        for p in plans
    )


def _uses_split_qkv_mrope(ctx: LayerBuildContext, traits: GqaLayerTraits, norm_traits: NormTraits) -> bool:
    """Return True when MRoPE/packed-gate Q/K RMSNorm + RoPE + split fuses into ``split_qkv_rmsnorm_mrope_kernel``."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    if (
        not traits.has_qk_norm or traits.is_shared_kv_consumer or traits.k_eq_v or traits.has_v_norm
        or norm_traits.qk_norm_full_hidden or _uses_gemma_swigluoai_norm(rctx.model, plan)
    ):
        return False
    if (
        rctx.scenario.spec.env.stack == "raw-eager"
        or rctx.bundle.case.runtime.stack_context.raw_eager
        or rctx.scenario.stack_profile.stack_id in {"ideal_target", "ideal-target"}
    ):
        return False
    if rctx.scenario.hardware.arch_family not in {"A2", "A3", "A5"} or not rctx.scenario.capture.torch_compile:
        return False
    return _uses_mrope_qkv_kernel(rctx.model, plan)


def _uses_split_qkv_rope(ctx: LayerBuildContext, traits: GqaLayerTraits, norm_traits: NormTraits) -> bool:
    """Return True when ordinary 1D Q/K RMSNorm + RoPE + QKV split fuses into ``split_qkv_rmsnorm_rope_*``."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    if (
        not traits.has_qk_norm or traits.is_shared_kv_consumer or traits.k_eq_v or traits.has_v_norm
        or norm_traits.qk_norm_full_hidden or _uses_gemma_swigluoai_norm(rctx.model, plan)
        or _uses_mrope_qkv_kernel(rctx.model, plan) or _is_nightly_unfused_full_rope_gqa(rctx)
    ):
        return False
    if (
        rctx.scenario.spec.env.stack == "raw-eager"
        or rctx.bundle.case.runtime.stack_context.raw_eager
        or rctx.scenario.stack_profile.stack_id in {"ideal_target", "ideal-target"}
    ):
        return False
    arch = rctx.scenario.hardware.arch_family
    if not rctx.scenario.capture.torch_compile:
        return False
    return arch in {"A2", "A3", "A5"}


def _uses_gbsa_attention(ctx: LayerBuildContext, traits: GqaLayerTraits) -> bool:
    """Return True when sparse GQA dispatches ``aclnnGenericBlockSparseAttention``."""
    if not traits.has_indexer or traits.index_topk <= 0 or traits.fa_quant_mode == "mxfp8_qfa":
        return False
    if traits.indexer_mode in {"block_msa", "region_csa"}:
        return True
    if traits.indexer_mode == "qsa_pooled":
        rctx = ctx.replica_ctx
        if rctx.step.phase != "prefill":
            return True
        return any(
            kv > _QSA_FIA_MAX_LOGICAL_KV_LENGTH and (kv - q) >= _QSA_FIA_MAX_LOGICAL_KV_LENGTH
            for q, kv in zip(rctx.q_lens, rctx.seq_lens, strict=True)
        )
    return False


def _is_block_msa_plan(plan: LayerPlan) -> bool:
    return (
        plan.attention == "gqa"
        and plan.indexer
        and plan.candidate_block_size > 0
        and plan.candidate_topk_blocks > 0
        and not plan.index_kpool_compress
        and (plan.index_topk <= 0 or plan.candidate_topk_blocks < plan.index_topk)
    )


def _has_earlier_reusable_block_msa(ctx: LayerBuildContext) -> bool:
    """Return True when an earlier same-stage ``block_msa`` layer already published GBSA metadata."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    partition = rctx.scenario.parallel.pp_layer_partition
    key = (plan.num_heads, plan.num_kv_heads, plan.head_dim, plan.candidate_topk_blocks, plan.index_topk)
    for earlier_idx in range(ctx.layer_idx):
        if earlier_idx >= len(rctx.model.layer_plans):
            break
        if stage_for_layer(earlier_idx, partition) != ctx.stage:
            continue
        prev = rctx.model.layer_plans[earlier_idx]
        if _is_block_msa_plan(prev) and (
            prev.num_heads, prev.num_kv_heads, prev.head_dim, prev.candidate_topk_blocks, prev.index_topk,
        ) == key:
            return True
    return False


def _needs_gbsa_metadata(ctx: LayerBuildContext, traits: GqaLayerTraits) -> bool:
    """Return True when sparse GQA requires per-layer AI_CPU ``GenericBlockSparseAttentionMetadata``."""
    if not traits.has_indexer or traits.fa_quant_mode == "mxfp8_qfa" or traits.index_topk <= 0:
        return False
    rctx = ctx.replica_ctx
    phase = rctx.step.phase
    if traits.indexer_mode == "region_csa":
        return True
    if traits.indexer_mode == "block_msa":
        can_reuse = (
            rctx.scenario.hardware.arch_family in {"A3", "A5"}
            and phase == "decode"
            and len(set(rctx.q_lens)) <= 1
        )
        return not (can_reuse and _has_earlier_reusable_block_msa(ctx))
    if traits.indexer_mode != "qsa_pooled":
        return False
    if phase == "prefill":
        return any(
            kv > _QSA_FIA_MAX_LOGICAL_KV_LENGTH and (kv - q) >= _QSA_FIA_MAX_LOGICAL_KV_LENGTH
            for q, kv in zip(rctx.q_lens, rctx.seq_lens, strict=True)
        )
    is_raw_eager_stack = (
        rctx.scenario.spec.env.stack == "raw-eager"
        or rctx.bundle.case.runtime.stack_context.stack_id == "raw-eager"
    )
    is_uniform_qsa_decode = (
        not is_raw_eager_stack
        and phase in {"decode", "draft_decode", "verify"}
        and len(set(rctx.q_lens)) <= 1
    )
    return not is_uniform_qsa_decode


def _emit_gbsa_metadata(
    builder: LogicalGraphBuilder, ctx: LayerBuildContext, traits: GqaLayerTraits,
    sparse_indices: TensorValue, score_op_id: str, *, tokens: int, sel_topk: int, explain: ExplainAccumulator,
) -> tuple[TensorValue, str, NativeCallDeclaration]:
    rctx = ctx.replica_ctx
    cap = build_capture_declaration(rctx.step, tokens, ctx.layer_idx)
    symbol = SymbolName(cann_symbols.GenericBlockSparseAttentionMetadata)
    is_region = traits.indexer_mode == "region_csa"
    is_block_msa = traits.indexer_mode == "block_msa"
    index_width = max(1, sel_topk) + (1 if is_region else 0)
    count_shape = (traits.local_kv_heads, tokens)
    out_geom = TensorGeometry(
        PortName("metadata"), dtype=Slot.of(DTypeCode.INT32),
        shape=Slot.of((_GBSA_METADATA_WORDS,)), storage_bytes=Slot.of(_GBSA_METADATA_BYTES),
    )
    in_geoms = (
        TensorGeometry(PortName("sparse_block_idx"), dtype=Slot.of(DTypeCode.INT32), shape=Slot.of((*count_shape, index_width))),
        TensorGeometry(PortName("sparse_block_count"), dtype=Slot.of(DTypeCode.INT32), shape=Slot.of(count_shape)),
    )
    call = NativeCallDeclaration(
        abi_id=Slot.of(symbol.value),
        source=Slot.of(_MSA_METADATA_SOURCE) if is_block_msa else EMPTY_SLOT,
        caller=Slot.of(symbol.value),
        batch=Slot.of(max(1, len(rctx.q_lens))), query_rows=Slot.of(tokens),
        kv_rows=Slot.of(max(rctx.seq_lens, default=0)), native_kinds=(symbol.value,),
        inputs=in_geoms, outputs=(out_geom,),
    )
    ssa_inputs = tuple((g.port, builder.input(g.port.value, g.shape.value, g.dtype.value)) for g in in_geoms)
    (meta_val,) = builder.attention_metadata(
        ssa_inputs, metadata_call=call, heads=traits.local_q_heads, head_dim=traits.head_dim,
        sel_topk=sel_topk, region_csa=False, extra_deps=(NodeId(score_op_id),),
        name="gbsa_metadata", capture=cap,
    )
    meta_id = f"{ctx.prefix}.gbsa_metadata"
    explain.add_node(f"op:{meta_id}", "logical_op", f"L{ctx.layer_idx} AI_CPU GBSA metadata", (("index_topk", str(sel_topk)),))
    explain.link("policy:model_structure", f"op:{meta_id}", "emits_gbsa_metadata")
    return meta_val, meta_id, call


def _emit_sparse_indexer(
    builder: LogicalGraphBuilder, ctx: LayerBuildContext, traits: GqaLayerTraits, normed: TensorValue, *,
    tokens: int, positions: TensorValue | None, explain: ExplainAccumulator,
    quant_op_ids: list[str], matrix_quants: dict[str, tuple[_AttnLinearQuant, int, int]],
    pre_idx_q: TensorValue | None = None, pre_idx_k: TensorValue | None = None,
    pre_store_dep: TensorValue | None = None,
) -> _IndexerResult:
    """[Cohesive-Pipeline] Emit orthogonal sparse indexer subgraph (``block_msa``, ``csa2``, ``qsa_pooled``, or ``region_csa``)."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    hidden = rctx.model.hidden_size
    cap = build_capture_declaration(rctx.step, tokens, ctx.layer_idx)
    idx_h, idx_d = traits.index_heads, traits.index_dim
    is_region = traits.indexer_mode == "region_csa"
    is_block_msa = traits.indexer_mode == "block_msa"
    is_qsa = traits.indexer_mode == "qsa_pooled"

    extra_score_inputs: list[tuple[PortName, TensorValue]] = []
    idx_z_dep: TensorValue | None = None
    idx_stored: TensorValue | None = None
    store_planes: tuple[StateObligationPlane, ...] = ()
    region_dt = (
        DTypeCode.FP8_E4M3
        if is_region and rctx.scenario.hardware.arch_family == "A5"
        else rctx.index_dtype
    )
    region_summary_rows = 0
    region_tail_rows = 0
    if pre_idx_q is not None and pre_idx_k is not None:
        idx_q_in, idx_k_in = pre_idx_q, pre_idx_k
        store_extra_inputs: tuple[tuple[PortName, TensorValue], ...] = ()
    else:
        wq_qplan = _resolve_attn_quant(rctx, plan, "indexer" if is_block_msa else "indexer.wq")
        wk_qplan = wq_qplan if is_block_msa else _resolve_attn_quant(rctx, plan, "indexer.wk")
        shared_idx_q_pair = None
        if is_region and wq_qplan.act_quant_kind != "none":
            q_name = "index_wq_quant"
            shared_idx_q_pair = (
                builder.dynamic_mx_quant(normed, dtype=wq_qplan.quant_act_dtype, scale_dtype=DTypeCode.FP8_E8M0, name=q_name)
                if wq_qplan.act_quant_kind == "dynamic_mx_quant"
                else builder.dynamic_quant(normed, dtype=wq_qplan.quant_act_dtype, scale_dtype=wq_qplan.act_scale_dtype.value, name=q_name)
            )
            quant_op_ids.append(f"{ctx.prefix}.{q_name}")

        def _emit_idx_proj(cols: int, proj_name: str, qplan: _AttnLinearQuant) -> TensorValue:
            if shared_idx_q_pair is not None and qplan == wq_qplan:
                out = builder.matmul(
                    shared_idx_q_pair.payload, weight_shape=(cols, hidden), transpose_b=True,
                    output_dtype=Slot.of(rctx.act_dtype), weight_dtype=Slot.of(qplan.weight_dtype),
                    compute_dtype=Slot.of(qplan.quant_act_dtype), name=proj_name, capture=cap,
                )
                matrix_quants[f"{ctx.prefix}.{proj_name}"] = (qplan, tokens, cols)
                return out
            return _emit_attn_linear(
                builder, normed, weight_shape=(cols, hidden), qplan=qplan, output_dtype=rctx.act_dtype,
                name=proj_name, prefix=ctx.prefix, capture=cap, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants,
            )

        if is_qsa:
            idx_qk = _emit_idx_proj((idx_h + 1) * idx_d, "index_wq", wq_qplan)
            idx_q_flat = builder.narrow(idx_qk, axis=1, start=0, length=idx_h * idx_d)
            (idx_q_in,) = builder.native_vector(
                ((PortName("x"), idx_q_flat),),
                family=make_op_family("view"),
                output_dtype=Slot.of(idx_q_flat.dtype),
                output_layout=Slot.of(TensorLayout.contiguous((tokens, idx_h, idx_d))),
                name="index_q_view",
                accepts_strided=True,
            )
            idx_k_in = builder.narrow(idx_qk, axis=1, start=idx_h * idx_d, length=idx_d)
        else:
            idx_q_in = _emit_idx_proj(idx_h * idx_d, "index_wq", wq_qplan)
            idx_k_in = _emit_idx_proj(idx_d, "index_wk", wk_qplan)

        store_extra_inputs = ()
        is_a5_region = is_region and rctx.scenario.hardware.arch_family == "A5"
        if is_region:
            w_qplan = _resolve_attn_quant(rctx, plan, "indexer.weights")
            idx_z = _emit_idx_proj(idx_d, "index_wz", wq_qplan)
            idx_w = _emit_idx_proj(idx_h, "index_weights", w_qplan)
            idx_q_norm = builder.norm(builder.reshape(idx_q_in, (tokens, idx_h, idx_d)), kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="index_q_norm", accepts_strided=True).normed
            idx_k_norm = builder.norm(idx_k_in, kind="layernorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, has_norm_bias=True, name="index_k_norm").normed
            idx_rope_dim = min(traits.rope_dim, idx_d)
            idx_rope_extra = _resolve_rope_inputs(builder, ctx, rope_sincos=None, positions=positions)
            idx_sincos_geom = rotary_sincos_four_layer_geometry(
                tokens=tokens, rope_dim=idx_rope_dim, dtype=rctx.act_dtype,
                max_positions=Slot.of(rctx.scenario.capacity.max_model_len),
                pool_id=Slot.of(BufferName(f"{ctx.prefix}.index_rope_sincos_pool")),
            )
            idx_q_rot, idx_k_rot = builder.rotary(
                idx_q_norm, idx_k_norm, mode="apply_qk", rope_dim=idx_rope_dim, extra_inputs=idx_rope_extra,
                port_geometries=(PortFourLayerGeometry(PortName("cos"), "input", idx_sincos_geom), PortFourLayerGeometry(PortName("sin"), "input", idx_sincos_geom)),
                name="index_qk_rope",
            )
            if is_a5_region:
                (idx_w_fp32,) = builder.native_vector(
                    ((PortName("x"), idx_w),), family=make_op_family("cast"),
                    output_dtype=Slot.of(DTypeCode.FP32), name="index_weights_fp32", capture=cap,
                )
                if region_dt != rctx.act_dtype:
                    (idx_q_in,) = builder.native_vector(
                        ((PortName("x"), idx_q_rot),), family=make_op_family("quantize"),
                        output_dtype=Slot.of(region_dt), name="index_q_quant",
                        accepts_strided=True, capture=cap,
                    )
                    quant_op_ids.append(f"{ctx.prefix}.index_q_quant")
                else:
                    idx_q_in = idx_q_rot
                idx_k_in, idx_z_dep = idx_k_rot, None
                store_extra_inputs = ((PortName("z"), idx_z),)
                extra_score_inputs.append((PortName("weights"), idx_w_fp32))
            else:
                idx_q_in, idx_k_in, idx_z_dep = builder.reshape(idx_q_rot, (tokens, idx_h * idx_d)), idx_k_rot, idx_z
                extra_score_inputs.append((PortName("weights"), idx_w))
            region_sz = max(1, traits.index_kpool)
            region_summary_rows = max(1, ceil(tokens / region_sz))
            region_tail_rows = min(tokens, max(1, len(rctx.q_lens)) * region_sz)

    if pre_store_dep is not None and pre_idx_k is not None:
        idx_stored, store_op_id = pre_idx_k, ""
    else:
        dsa_state_id = StateHandleId(f"{ctx.prefix}.dsa_index")
        builder.declare_state(dsa_state_id, "dsa_index", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
        idx_pool_id = BufferName(f"{ctx.prefix}.dsa_index_pool")
        aliases = [builder.advance_state_alias(dsa_state_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(idx_pool_id))]
        store_planes_list: list[StateObligationPlane] = ["dsa_index"]
        if traits.index_kpool > 1 and traits.index_kpool_compress:
            conv_state_id = StateHandleId(f"{ctx.prefix}.index_pool_tail")
            builder.declare_state(conv_state_id, "conv", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
            aliases.append(builder.advance_state_alias(conv_state_id, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(BufferName(f"{ctx.prefix}.index_pool_tail"))))
            store_planes_list.append("conv")

        idx_write_geom = paged_kv_four_layer_geometry(
            seq_lens=rctx.q_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.kernel_block_size,
            kv_heads=1, head_dim=idx_d, dtype=region_dt if is_region else rctx.index_dtype,
            access_mode="write", pool_id=Slot.of(idx_pool_id),
        )
        idx_stored = builder.cache_store(
            idx_k_in, kind="cache_store", cache_kind=Slot.of("index_store"), kv_plane_count=Slot.of(1), kv_layout="ND",
            extra_inputs=store_extra_inputs,
            port_geometries=(PortFourLayerGeometry(PortName("index_cache"), "inout", idx_write_geom),),
            state_aliases=tuple(aliases), name="index_cache_store", accepts_strided=True, capture=cap,
        )
        store_op_id = f"{ctx.prefix}.index_cache_store"
        store_planes = tuple(store_planes_list)

    idx_spans = tuple((q, c) for q, c in zip(rctx.q_lens, rctx.seq_lens, strict=True))
    idx_ratio = max(1, int(plan.compress_ratio or 1), int(traits.index_kpool or 1))
    if is_block_msa and plan.candidate_topk_blocks > 0:
        sel_topk = plan.candidate_topk_blocks
    elif traits.index_topk > 0:
        sel_topk = max(1, traits.index_topk // idx_ratio) if idx_ratio > 1 else traits.index_topk
    else:
        sel_topk = max(rctx.seq_lens, default=1)
    scanned_rows = max(rctx.seq_lens, default=0)
    idx_q_dt = region_dt if is_region else (rctx.index_dtype if is_qsa else rctx.act_dtype)
    idx_c_dt = region_dt if is_region else rctx.index_dtype
    idx_w_dt = DTypeCode.FP32 if (is_region or is_qsa) else rctx.act_dtype
    idx_spec = SparseIndexerKernelSpec(
        variant="minimax_indexer" if is_block_msa else "lightning_indexer_fused_topk",
        batch_size=len(idx_spans), query_tokens=tokens, scanned_rows=scanned_rows,
        index_heads=idx_h, index_dim=idx_d, block_size=traits.candidate_block_size,
        page_size=rctx.kernel_block_size, manager_block_size=rctx.block_size,
        topk_items=sel_topk, fused_topk=True,
        has_head_weights=is_region, compress_ratio=max(1, traits.index_kpool) if (is_region or is_qsa) else 1,
        causal=not plan.noncausal_attention, request_spans=idx_spans,
        selection_scan_rows=Slot.of(scanned_rows) if (is_qsa or is_region) else EMPTY_SLOT,
        query_dtype=idx_q_dt, cache_dtype=idx_c_dt, head_weight_dtype=idx_w_dt,
        output_dtype=DTypeCode.FP32 if is_block_msa else DTypeCode.INT32,
    )
    score_stem = "index_scores" if traits.indexer_mode in {"region_csa", "block_msa", "qsa_pooled"} else "indexer"
    score_q_in = (
        builder.reshape(idx_q_in, (tokens, idx_h, idx_d))
        if is_block_msa and len(idx_q_in.layout.shape) == 2
        else idx_q_in
    )
    sparse_indices = builder.sparse_indexer(
        score_q_in, idx_stored, kind="indexer", spec=idx_spec, output_dtype=Slot.of(DTypeCode.INT32),
        msa_head_major=is_block_msa, extra_inputs=tuple(extra_score_inputs),
        name=score_stem, accepts_strided=True, capture=cap,
    )
    if idx_z_dep is not None:
        builder.add_control_dep(sparse_indices, idx_z_dep)
    if pre_store_dep is not None:
        builder.add_control_dep(sparse_indices, pre_store_dep)
    score_op_id = f"{ctx.prefix}.{score_stem}"
    explain.add_node(f"op:{score_op_id}", "logical_op", f"L{ctx.layer_idx} sparse indexer ({traits.indexer_mode})", (("indexer_mode", traits.indexer_mode), ("index_topk", str(sel_topk)), ("index_heads", str(idx_h))))
    explain.link("policy:model_structure", f"op:{score_op_id}", "emits_sparse_indexer")

    pack_op_id: str | None = None
    if is_qsa:
        packed_width = sel_topk + max(1, idx_ratio) - 1
        pack_call = NativeCallDeclaration(
            native_kinds=(_PACK_QSA_INDICES_KERNEL,),
            outputs=(
                TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of((tokens, packed_width))),
            ),
        )
        (sparse_indices,) = builder.native_vector(
            ((PortName("indices"), sparse_indices),),
            family=make_op_family("elementwise"),
            output_dtype=Slot.of(DTypeCode.INT32),
            native_call=Slot.of(pack_call),
            name="index_pack",
            accepts_strided=True,
            capture=cap,
        )
        pack_op_id = f"{ctx.prefix}.index_pack"

    meta_val: TensorValue | None = None
    meta_id: str | None = None
    meta_call: NativeCallDeclaration | None = None
    if _needs_gbsa_metadata(ctx, traits):
        meta_val, meta_id, meta_call = _emit_gbsa_metadata(
            builder, ctx, traits, sparse_indices, pack_op_id or score_op_id, tokens=tokens, sel_topk=sel_topk, explain=explain,
        )
    return _IndexerResult(
        sparse_indices, score_op_id, store_op_id, store_planes,
        meta_val, meta_id, meta_call, sel_topk,
        region_dtype=region_dt, store_summary_rows=region_summary_rows, store_tail_rows=region_tail_rows,
        pack_op_id=pack_op_id, compress_ratio=idx_ratio,
    )


def _emit_q_output_gate(
    builder: LogicalGraphBuilder, ctx: LayerBuildContext, traits: GqaLayerTraits, attn_out_2d: TensorValue, *,
    tokens: int, normed: TensorValue, packed_gate_flat: TensorValue | None, explain: ExplainAccumulator,
    gate_qplan: _AttnLinearQuant, quant_op_ids: list[str],
    matrix_quants: dict[str, tuple[_AttnLinearQuant, int, int]],
) -> TensorValue:
    """Emit separate headwise (``g_proj``) or packed-Q output gate before ``o_proj``."""
    rctx, hidden = ctx.replica_ctx, ctx.replica_ctx.model.hidden_size
    cap, act_dt = build_capture_declaration(rctx.step, tokens, ctx.layer_idx), attn_out_2d.dtype
    if traits.q_gate_separate:
        gate_cols = traits.local_q_heads if traits.q_gate_headwise else traits.q_cols
        g_proj = _emit_attn_linear(
            builder, normed, weight_shape=(gate_cols, hidden), qplan=gate_qplan, output_dtype=rctx.act_dtype,
            name="g_proj", prefix=ctx.prefix, capture=cap, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants,
        )
        g_sig = builder.vector_ssa(terms=(VectorTermBinding("gate_sig", "unary", "sigmoid", ("x",), (tokens, gate_cols), g_proj.dtype),), inputs=((PortName("x"), g_proj),), family=make_op_family("sigmoid"), name="g_sigmoid", capture=cap)
        mul_shape: tuple[int, ...] = (tokens, traits.local_q_heads, traits.v_head_dim) if traits.q_gate_headwise else attn_out_2d.layout.shape
        gate_in_shape: tuple[int, ...] = (tokens, traits.local_q_heads, 1) if traits.q_gate_headwise else attn_out_2d.layout.shape
        mul_call = NativeCallDeclaration(
            abi_id=Slot.of(cann_symbols.Mul), native_kinds=("Mul",),
            inputs=(TensorGeometry(PortName("x1"), Slot.of(act_dt), Slot.of(mul_shape)), TensorGeometry(PortName("x2"), Slot.of(act_dt), Slot.of(gate_in_shape))),
            outputs=(TensorGeometry(PortName("y"), Slot.of(act_dt), Slot.of(mul_shape)),),
        )
        (gated_raw,) = builder.native_vector(((PortName("x1"), attn_out_2d), (PortName("x2"), g_sig)), family=make_op_family("multiply"), output_dtype=Slot.of(act_dt), native_call=Slot.of(mul_call), name="output_gate", accepts_strided=True, capture=cap)
        gated = builder.reshape(gated_raw, attn_out_2d.layout.shape) if gated_raw.layout.shape != attn_out_2d.layout.shape else gated_raw
        gate_op_id = f"{ctx.prefix}.g_proj"
        explain.add_node(f"op:{gate_op_id}", "logical_op", f"L{ctx.layer_idx} separate Q output gate ({'headwise' if traits.q_gate_headwise else 'channelwise'})", (("gate_cols", str(gate_cols)),))
        explain.link("policy:model_structure", f"op:{gate_op_id}", "emits_q_output_gate")
        return gated

    assert packed_gate_flat is not None
    g_sig = builder.vector_ssa(terms=(VectorTermBinding("gate_sig", "unary", "sigmoid", ("x",), packed_gate_flat.layout.shape, packed_gate_flat.dtype),), inputs=((PortName("x"), packed_gate_flat),), family=make_op_family("sigmoid"), name="output_gate_sigmoid", capture=cap)
    mul_call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.Mul), native_kinds=("Mul",),
        inputs=(TensorGeometry(PortName("x1"), Slot.of(act_dt), Slot.of(attn_out_2d.layout.shape)), TensorGeometry(PortName("x2"), Slot.of(act_dt), Slot.of(attn_out_2d.layout.shape))),
        outputs=(TensorGeometry(PortName("y"), Slot.of(act_dt), Slot.of(attn_out_2d.layout.shape)),),
    )
    (gated,) = builder.native_vector(((PortName("x1"), attn_out_2d), (PortName("x2"), g_sig)), family=make_op_family("multiply"), output_dtype=Slot.of(act_dt), native_call=Slot.of(mul_call), name="output_gate", accepts_strided=True, capture=cap)
    return gated


def _patch_kv_store_and_attn(
    nodes: list[LogicalOpNode], ctx: LayerBuildContext, traits: GqaLayerTraits, *,
    tokens: int,
    effective_seq_pairs: tuple[SequenceLengthPair, ...], indexer_res: _IndexerResult | None,
    fused_global_rope: bool, fused_split_qkv_rope: bool, fused_split_qkv_mrope: bool,
    minimax_prepare_call: NativeCallDeclaration | None,
    use_gbsa: bool, triton_text_rope: bool,
    attn_local_pairs: int | None = None,
    rope_port_geometries: tuple[PortFourLayerGeometry, ...] = (),
    rope_state_aliases: tuple[StateAliasSpec, ...] = (),
    rope_control_deps: tuple[str, ...] = (),
    quant_op_ids: tuple[str, ...] = (),
    matrix_quants: Mapping[str, tuple[_AttnLinearQuant, int, int]] | None = None,
    qkv_packed_slices: tuple[PackedProjectionSlice, ...] = (),
    unfused_qk_realizations: Mapping[str, AffinePortRealization] | None = None,
    v_store_realization: AffinePortRealization | None = None,
    phase_attn_patches: tuple[_PhaseAttnPatch, ...] = (),
) -> None:
    """[Cohesive-Pipeline] Attach lowering, KV/indexer/MXFP8 contracts, and capture declarations."""
    rctx = ctx.replica_ctx
    cap = build_capture_declaration(rctx.step, tokens, ctx.layer_idx)

    if quant_op_ids or matrix_quants:
        q_id_set = frozenset(quant_op_ids)
        for idx, node in enumerate(nodes):
            if node.op_id in q_id_set and cap.present:
                nodes[idx] = replace(node, capture=cap)
            elif matrix_quants and (mq := matrix_quants.get(node.op_id)) is not None:
                qplan, rows, cols = mq
                nodes[idx] = replace(
                    node, quant=_build_attn_quant_contract(qplan, rctx.act_dtype, rows, cols),
                    logical_attrs=replace(node.logical_attrs, weight_dtype=Slot.of(qplan.weight_dtype)),
                )

    qkv_id = f"{ctx.prefix}.q_proj" if traits.is_shared_kv_consumer else f"{ctx.prefix}.qkv"
    o_proj_id = f"{ctx.prefix}.o_proj"
    patch_node_in_list(nodes, qkv_id, linear_role=Slot.of(OpFamilyId("gqa.qkv")), capture=cap)
    patch_node_in_list(nodes, o_proj_id, linear_role=Slot.of(OpFamilyId("gqa.output")), capture=cap)
    if qkv_packed_slices:
        idx_alias_ids = {f"{ctx.prefix}.index_wq", f"{ctx.prefix}.index_wk"}
        for idx, node in enumerate(nodes):
            if node.op_id == qkv_id:
                nodes[idx] = replace(
                    node,
                    ports=replace(
                        node.ports,
                        packed_projection_slices=(*node.ports.packed_projection_slices, *qkv_packed_slices),
                    ),
                )
            elif node.op_id in idx_alias_ids and node.semantic_kind == "view":
                nodes[idx] = replace(
                    node,
                    ports=replace(node.ports, alias_of=Slot.of(NodeId(qkv_id)), materialized=Slot.of(False)),
                )
    for idx, node in enumerate(nodes):
        if node.semantic_kind == "gemm" and node.ports.affine_realizations:
            in_names = {g.port.value for g in node.ports.tensor_inputs}
            fixed_reals = tuple(
                replace(r, operand_port="") if r.operand_port and r.port_name in in_names else r
                for r in node.ports.affine_realizations
            )
            if fixed_reals != node.ports.affine_realizations:
                nodes[idx] = replace(node, ports=replace(node.ports, affine_realizations=fixed_reals))

    if unfused_qk_realizations:
        for idx, node in enumerate(nodes):
            if (real := unfused_qk_realizations.get(node.op_id)) is None:
                continue
            ports = replace(node.ports, affine_realizations=(real,)) if not node.ports.affine_realizations else node.ports
            low, lat = node.execution.lowering, node.logical_attrs
            if not low.native_kind.present:
                rms_sym = Slot.of(SymbolName("RmsNorm"))
                low = replace(low, native_kind=rms_sym)
                lat = replace(lat, native_kind=rms_sym)
            nodes[idx] = replace(node, ports=ports, logical_attrs=lat, execution=replace(node.execution, lowering=low))

    rope_id = f"{ctx.prefix}.rope"
    partial_vnorm_triton_rope = bool(traits.has_v_norm and traits.rope_dim < traits.head_dim)
    if fused_global_rope or fused_split_qkv_rope or fused_split_qkv_mrope or minimax_prepare_call is not None or partial_vnorm_triton_rope or triton_text_rope:
        for idx, node in enumerate(nodes):
            if node.op_id != rope_id:
                continue
            if minimax_prepare_call is not None:
                sym = SymbolName(_MINIMAX_SPARSE_PREPARE)
                low = replace(
                    node.execution.lowering, kernel=Slot.of(sym), native_kind=Slot.of(sym),
                    native_implementation=Slot.of(minimax_prepare_call),
                )
                at = replace(node.execution.attention, rotary_dim=Slot.of(traits.rope_dim), head_dim=Slot.of(traits.head_dim))
                lat = replace(
                    node.logical_attrs, head_dim=Slot.of(traits.head_dim), qk_rope_head_dim=Slot.of(traits.rope_dim),
                    native_kind=Slot.of(sym), state_obligation_planes=("kv_k", "kv_v", "dsa_index"),
                )
                sem = Slot.of(RotaryPositionalSemantics("neox_1d", traits.rope_dim, (), "cached_cos_sin_index"))
                nodes[idx] = replace(
                    node, semantic_kind="rotary", logical_attrs=lat, semantics=sem,
                    port_geometries=rope_port_geometries, state_aliases=rope_state_aliases,
                    execution=replace(node.execution, lowering=low, attention=at),
                )
            elif fused_split_qkv_rope or fused_split_qkv_mrope:
                sym = SymbolName(
                    _SPLIT_QKV_MROPE_KERNEL
                    if fused_split_qkv_mrope
                    else (_SPLIT_QKV_SIMT_KERNEL if rctx.scenario.hardware.arch_family == "A5" else _SPLIT_QKV_1D_KERNEL)
                )
                low = replace(node.execution.lowering, kernel=Slot.of(sym), native_kind=Slot.of(sym))
                pw = replace(node.execution.pointwise, norm_eps=Slot.of(rctx.model.norm_eps), reduction_width=Slot.of(traits.head_dim), norm_has_weight=Slot.of(True))
                at = replace(node.execution.attention, rotary_dim=Slot.of(traits.rope_dim), head_dim=Slot.of(traits.head_dim))
                lat = replace(node.logical_attrs, head_dim=Slot.of(traits.head_dim), qk_rope_head_dim=Slot.of(traits.rope_dim))
                sem = Slot.of(
                    RotaryPositionalSemantics("mrope_3d", traits.rope_dim, _mrope_section_dims(rctx.model), "cached_cos_sin_index")
                    if fused_split_qkv_mrope
                    else RotaryPositionalSemantics("neox_1d", traits.rope_dim, (), "cached_cos_sin_index")
                )
                cdeps = (*node.control_deps, *(c for c in rope_control_deps if c not in node.control_deps))
                nodes[idx] = replace(
                    node, semantic_kind="rotary", logical_attrs=lat, semantics=sem,
                    control_deps=cdeps, port_geometries=rope_port_geometries,
                    execution=replace(node.execution, lowering=low, pointwise=pw, attention=at),
                )
            elif fused_global_rope:
                sym = SymbolName(_GLOBAL_RMSNORM_ROPE_KERNEL)
                low = replace(node.execution.lowering, kernel=Slot.of(sym), native_kind=Slot.of(sym))
                pw = replace(node.execution.pointwise, norm_eps=Slot.of(rctx.model.norm_eps))
                at = replace(node.execution.attention, rotary_dim=Slot.of(traits.rope_dim), head_dim=Slot.of(traits.head_dim))
                lat = replace(node.logical_attrs, qk_rope_head_dim=Slot.of(traits.rope_dim))
                nodes[idx] = replace(node, logical_attrs=lat, execution=replace(node.execution, lowering=low, pointwise=pw, attention=at))
            else:
                sym = SymbolName(_TRITON_ROPE_KERNEL)
                low = replace(node.execution.lowering, kernel=Slot.of(sym), native_kind=Slot.of(sym))
                at = replace(node.execution.attention, rotary_dim=Slot.of(traits.rope_dim), head_dim=Slot.of(traits.head_dim))
                lat = replace(node.logical_attrs, head_dim=Slot.of(traits.head_dim), qk_rope_head_dim=Slot.of(traits.rope_dim))
                sem = Slot.of(RotaryPositionalSemantics("neox_1d", traits.rope_dim, (), "cached_cos_sin_index"))
                nodes[idx] = replace(
                    node, semantic_kind="rotary", logical_attrs=lat, semantics=sem,
                    port_geometries=rope_port_geometries or node.port_geometries,
                    execution=replace(node.execution, lowering=low, attention=at),
                )
            break

    if not traits.is_shared_kv_consumer and minimax_prepare_call is None:
        store_id = f"{ctx.prefix}.kv_cache_store"
        patch_node_in_list(nodes, store_id, state_obligation_planes=("kv_k", "kv_v"), capture=cap)
        kv_ports = (
            KvPortGeometry(PortName("key"), traits.local_kv_heads, traits.head_dim, traits.kv_dtype),
            KvPortGeometry(PortName("value"), traits.local_kv_heads, traits.v_head_dim, traits.kv_dtype),
        )
        is_qsa_bf16_store = (
            traits.indexer_mode == "qsa_pooled"
            and traits.kv_dtype == DTypeCode.BF16
            and rctx.act_dtype == DTypeCode.BF16
            and traits.fa_quant_mode != "mxfp8_qfa"
        )
        qsa_split_stores = (
            is_qsa_bf16_store
            and not rctx.bundle.case.runtime.stack_context.raw_eager
            and rctx.scenario.stack_profile.track in {"rc1", "nightly", StackReleasePin.ASCEND_QWEN4_PREVIEW.value}
        )
        qsa_store_sym = SymbolName("_store_qsa_rows_kernel")
        for idx, node in enumerate(nodes):
            if node.op_id != store_id:
                continue
            ex = node.execution
            lat = node.logical_attrs
            if traits.fa_quant_mode in {"int8_c8", "mxfp8_qfa"}:
                ex = replace(ex, memory=replace(ex.memory, cache_source_residency=Slot.of("unresolved")))
            elif is_qsa_bf16_store:
                ex = replace(ex, lowering=replace(ex.lowering, native_kind=Slot.of(qsa_store_sym)))
                lat = replace(lat, native_kind=Slot.of(qsa_store_sym))
            store_ports = replace(node.ports, kv_ports=kv_ports)
            if v_store_realization is not None and not store_ports.affine_realizations:
                store_ports = replace(store_ports, affine_realizations=(v_store_realization,))
            patched_store = replace(node, logical_attrs=lat, ports=store_ports, execution=ex)
            if qsa_split_stores:
                k_shape = (max(1, tokens), traits.local_kv_heads, traits.head_dim)
                v_shape = (max(1, tokens), traits.local_kv_heads, traits.v_head_dim)
                k_bytes = k_shape[0] * k_shape[1] * k_shape[2] * 2
                v_bytes = v_shape[0] * v_shape[1] * v_shape[2] * 2
                k_id = f"{ctx.prefix}.kv_cache_store_k"
                k_aliases = tuple(a for a in patched_store.state_aliases if a.output_state.plane == "kv_k")
                v_aliases = tuple(a for a in patched_store.state_aliases if a.output_state.plane == "kv_v")
                k_geoms = tuple(g for g in patched_store.port_geometries if g.port.value == "key_cache")
                v_geoms = tuple(g for g in patched_store.port_geometries if g.port.value == "value_cache")
                k_dep = patched_store.data_deps[:1]
                v_dep = patched_store.data_deps[1:2] or patched_store.data_deps[:1]
                k_in_spec = patched_store.logical_inputs[:1]
                v_in_spec = patched_store.logical_inputs[1:2] or patched_store.logical_inputs[:1]
                k_in_prod = tuple((0, pid, pname) for i, pid, pname in patched_store.input_producers if i == 0)
                v_in_prod = tuple((0, pid, pname) for i, pid, pname in patched_store.input_producers if i == 1) or k_in_prod
                k_reals = tuple(r for r in patched_store.ports.affine_realizations if r.port_name != "value")
                v_reals = tuple(r for r in patched_store.ports.affine_realizations if r.port_name == "value")
                k_node = replace(
                    patched_store,
                    op_id=k_id,
                    logical_inputs=k_in_spec,
                    logical_outputs=(TensorSpec("output", k_shape, DTypeCode.BF16, k_bytes),),
                    data_deps=k_dep,
                    input_producers=k_in_prod,
                    state_aliases=k_aliases,
                    port_geometries=k_geoms,
                    logical_attrs=replace(patched_store.logical_attrs, state_obligation_planes=("kv_k",)),
                    ports=replace(patched_store.ports, kv_ports=(kv_ports[0],), affine_realizations=k_reals),
                )
                v_node = replace(
                    patched_store,
                    logical_inputs=v_in_spec,
                    logical_outputs=(TensorSpec("output", v_shape, DTypeCode.BF16, v_bytes),),
                    data_deps=v_dep,
                    control_deps=(*patched_store.control_deps, k_id),
                    input_producers=v_in_prod,
                    state_aliases=v_aliases,
                    port_geometries=v_geoms,
                    logical_attrs=replace(patched_store.logical_attrs, state_obligation_planes=("kv_v",)),
                    ports=replace(patched_store.ports, kv_ports=(kv_ports[1],), affine_realizations=v_reals),
                )
                nodes[idx : idx + 1] = [k_node, v_node]
            else:
                nodes[idx] = patched_store
            break

    if traits.fa_quant_mode == "mxfp8_qfa" and not traits.is_shared_kv_consumer and minimax_prepare_call is None:
        ksc_id = f"{ctx.prefix}.k_scale_scatter"
        for idx, node in enumerate(nodes):
            if node.op_id != ksc_id:
                continue
            sc_shape = node.logical_outputs[0].shape if node.logical_outputs else (rctx.active_tokens, traits.local_kv_heads, max(1, traits.head_dim // _MXFP8_GROUP_SIZE))
            sc_bytes = node.logical_outputs[0].logical_bytes if node.logical_outputs else max(1, rctx.active_tokens)
            idx_rows = max(1, rctx.active_tokens)
            upd_port = TensorPortContract("updates", "ND", DTypeCode.UINT8, sc_shape, sc_shape, sc_bytes, sc_bytes)
            var_port = TensorPortContract("var", "ND", DTypeCode.UINT8, sc_shape, sc_shape, sc_bytes, sc_bytes)
            idx_port = TensorPortContract("indices", "ND", DTypeCode.INT64, (idx_rows,), (idx_rows,), idx_rows * 8, idx_rows * 8)
            vec_sem = VectorSemantics(
                inputs=((PortName("updates"), upd_port), (PortName("indices"), idx_port)),
                terms=(VectorTermBinding("var", "indexed_move", "scatter", ("updates", "indices"), sc_shape, DTypeCode.UINT8),),
                outputs=((PortName("var"), var_port),),
                independent_rows=idx_rows,
            )
            low = replace(
                node.execution.lowering,
                native_kind=Slot.of(SymbolName(_MXFP8_K_SCALE_SCATTER_KERNEL)),
                implementation=Slot.of(_MXFP8_K_SCALE_SCATTER_KERNEL),
            )
            call_slot = node.execution.lowering.native_implementation
            ports = (
                replace(node.ports, tensor_inputs=call_slot.value.inputs, tensor_outputs=call_slot.value.outputs)
                if call_slot.present else node.ports
            )
            nodes[idx] = replace(node, semantics=Slot.of(vec_sem), ports=ports, execution=replace(node.execution, lowering=low))
            break

    if traits.has_q_output_gate:
        gate_id = f"{ctx.prefix}.output_gate"
        for idx, node in enumerate(nodes):
            if node.op_id != gate_id:
                continue
            low = replace(node.execution.lowering, aclnn_symbol=Slot.of(SymbolName(cann_symbols.Mul)), native_kinds=(SymbolName("Mul"),))
            nodes[idx] = replace(node, execution=replace(node.execution, lowering=low))
            break

    if indexer_res is not None:
        if indexer_res.store_op_id:
            patch_node_in_list(nodes, indexer_res.store_op_id, state_obligation_planes=indexer_res.store_planes, capture=cap)
            if (
                traits.indexer_mode == "qsa_pooled"
                and traits.kv_dtype == DTypeCode.BF16
                and rctx.act_dtype == DTypeCode.BF16
                and traits.fa_quant_mode != "mxfp8_qfa"
            ):
                qsa_idx_sym = SymbolName("_store_qsa_rows_kernel")
                qsa_split_idx = (
                    not rctx.bundle.case.runtime.stack_context.raw_eager
                    and rctx.scenario.stack_profile.track in {"rc1", "nightly", StackReleasePin.ASCEND_QWEN4_PREVIEW.value}
                )
                ratio = max(1, int(ctx.plan.compress_ratio or 4))
                idx_w = max(1, traits.index_dim)
                live_views = tuple(v for v in rctx.views if not v.padding)
                raw_rows = max(1, sum(min(max(0, int(v.q_len)), 2 * ratio) for v in live_views)) if live_views else max(1, tokens)
                comp_rows = sum(max(0, (int(v.context) + max(0, int(v.q_len))) // ratio - int(v.context) // ratio) for v in live_views)
                for s_idx, s_node in enumerate(nodes):
                    if s_node.op_id != indexer_res.store_op_id:
                        continue
                    s_ex = replace(
                        s_node.execution,
                        lowering=replace(s_node.execution.lowering, native_kind=Slot.of(qsa_idx_sym)),
                        attention=replace(
                            s_node.execution.attention,
                            cache_kind=EMPTY_SLOT,
                            kv_plane_count=EMPTY_SLOT,
                            compress_ratio=Slot.of(ratio),
                            tail_rows=Slot.of(raw_rows),
                            valid_store_rows=Slot.of(comp_rows),
                        ),
                    )
                    s_patched = replace(
                        s_node,
                        semantic_kind="kv_cache_write",
                        logical_attrs=replace(s_node.logical_attrs, native_kind=Slot.of(qsa_idx_sym), cache_kind=EMPTY_SLOT),
                        execution=s_ex,
                    )
                    if qsa_split_idx:
                        raw_id = f"{indexer_res.store_op_id}_raw"
                        raw_shape = (raw_rows, 1, idx_w)
                        comp_shape = (max(tokens, comp_rows, 1), 1, idx_w)
                        raw_aliases = tuple(a for a in s_patched.state_aliases if a.output_state.plane == "conv")
                        idx_aliases = tuple(a for a in s_patched.state_aliases if a.output_state.plane != "conv")
                        raw_planes: tuple[StateObligationPlane, ...] = ("conv",) if raw_aliases else ()
                        idx_planes: tuple[StateObligationPlane, ...] = tuple(p for p in indexer_res.store_planes if p != "conv") or indexer_res.store_planes
                        raw_node = replace(
                            s_patched,
                            op_id=raw_id,
                            logical_outputs=(TensorSpec("output", raw_shape, DTypeCode.BF16, raw_rows * idx_w * 2),),
                            state_aliases=raw_aliases,
                            port_geometries=(),
                            logical_attrs=replace(s_patched.logical_attrs, state_obligation_planes=raw_planes),
                        )
                        comp_node = replace(
                            s_patched,
                            logical_outputs=(TensorSpec("output", comp_shape, DTypeCode.BF16, comp_shape[0] * idx_w * 2),),
                            control_deps=(*s_patched.control_deps, raw_id),
                            state_aliases=idx_aliases,
                            logical_attrs=replace(s_patched.logical_attrs, state_obligation_planes=idx_planes),
                        )
                        nodes[s_idx : s_idx + 1] = [raw_node, comp_node]
                    else:
                        nodes[s_idx] = s_patched
                    break
        for idx, node in enumerate(nodes):
            if node.op_id == indexer_res.score_op_id:
                base_k = node.execution.kernels.value if node.execution.kernels.present else KernelExecutionDeclarations()
                if traits.indexer_mode == "block_msa":
                    sel_k = indexer_res.sel_topk or traits.index_topk
                    idx_dt = Slot.of(rctx.index_dtype)
                    msa_call = NativeCallDeclaration(
                        abi_id=Slot.of(cann_symbols.MsaIndexScore),
                        native_kinds=(cann_symbols.MsaIndexScore,),
                        inputs=(
                            TensorGeometry(PortName("q"), idx_dt, Slot.of((tokens, traits.index_heads, traits.index_dim))),
                            TensorGeometry(PortName("k"), idx_dt, Slot.of((tokens, 1, traits.index_dim))),
                        ),
                        outputs=(
                            TensorGeometry(PortName("scores"), Slot.of(DTypeCode.INT32), Slot.of((traits.index_heads, tokens, sel_k))),
                        ),
                    )
                    low = replace(
                        node.execution.lowering, native_kind=Slot.of(SymbolName(cann_symbols.MsaIndexScore)),
                        implementation=Slot.of("ascendc"), native_implementation=Slot.of(msa_call),
                    )
                    k_decl = replace(base_k, indexer_kind=Slot.of("msa_block_score"), score_dtype=Slot.of(DTypeCode.FP32))
                    q_c = replace(node.quant, output_dtype=Slot.of(DTypeCode.INT32), selection_output_dtype=Slot.of(DTypeCode.INT32))
                    nodes[idx] = replace(node, quant=q_c, execution=replace(node.execution, lowering=low, kernels=Slot.of(k_decl)))
                elif traits.indexer_mode == "qsa_pooled":
                    sel_k = indexer_res.sel_topk or traits.index_topk
                    q_sh = (tokens, traits.index_heads, traits.index_dim)
                    q_lay = TensorLayoutDeclaration(shape=Slot.of(q_sh), storage_shape=Slot.of(q_sh), format="ND")
                    q_in_ports = (
                        (replace(node.ports.tensor_inputs[0], shape=Slot.of(q_sh), layout=Slot.of(q_lay)), *node.ports.tensor_inputs[1:])
                        if node.ports.tensor_inputs else node.ports.tensor_inputs
                    )
                    low = replace(
                        node.execution.lowering,
                        native_kind=Slot.of(SymbolName(cann_symbols.LightningIndexerV2)),
                    )
                    at = replace(
                        node.execution.attention,
                        sel_topk=Slot.of(sel_k),
                        compress_ratio=Slot.of(max(1, traits.index_kpool)),
                        query_rows=Slot.of(tokens),
                        heads=Slot.of(traits.index_heads),
                        head_dim=Slot.of(traits.index_dim),
                    )
                    k_decl = replace(base_k, indexer_kind=Slot.of("qsa_lightning_indexer_v2"))
                    q_c = replace(node.quant, selection_output_dtype=Slot.of(DTypeCode.INT32))
                    nodes[idx] = replace(
                        node, quant=q_c,
                        ports=replace(node.ports, tensor_inputs=q_in_ports),
                        logical_attrs=replace(node.logical_attrs, source_views=()),
                        execution=replace(node.execution, lowering=low, attention=at, kernels=Slot.of(k_decl)),
                    )
                elif traits.indexer_mode == "region_csa":
                    sel_k = indexer_res.sel_topk or traits.index_topk
                    native_region_ok = rctx.scenario.hardware.arch_family == "A5"
                    reg_dt = indexer_res.region_dtype
                    low = replace(
                        node.execution.lowering,
                        native_kind=Slot.of(SymbolName("npu_indexer_region_score")) if native_region_ok else EMPTY_SLOT,
                    )
                    at = replace(
                        node.execution.attention,
                        region_csa=Slot.of(True),
                        sel_topk=Slot.of(sel_k),
                        query_rows=Slot.of(tokens),
                        heads=Slot.of(traits.index_heads),
                        head_dim=Slot.of(traits.index_dim),
                    )
                    k_decl = replace(base_k, indexer_kind=Slot.of("region_csa_score"))
                    q_c = replace(
                        node.quant,
                        selection_output_dtype=Slot.of(DTypeCode.INT32),
                        output_format=Slot.of(DTypeCode.INT32) if native_region_ok else node.quant.output_format,
                    )
                    log_ins = tuple(
                        replace(t, dtype=reg_dt, logical_bytes=int(round(t.logical_bytes * dtype_bytes(reg_dt.value) / max(1e-9, dtype_bytes(t.dtype.value)))))
                        if i == 1 and native_region_ok else t
                        for i, t in enumerate(node.logical_inputs)
                    )
                    p_ins = tuple(
                        replace(g, dtype=Slot.of(reg_dt)) if i == 1 and native_region_ok else g
                        for i, g in enumerate(node.ports.tensor_inputs)
                    )
                    deps, prods = node.data_deps, node.input_producers
                    if native_region_ok and len(log_ins) == 3 and len(deps) == 3:
                        # aclnnIndexerRegionScore ABI expects (query, weights:fp32, key_summary:fp8)
                        log_ins = (log_ins[0], log_ins[2], log_ins[1])
                        deps = (deps[0], deps[2], deps[1])
                        if len(p_ins) == 3:
                            p_ins = (p_ins[0], p_ins[2], p_ins[1])
                        if len(prods) == 3:
                            prods = (prods[0], (1, prods[2][1], prods[2][2]), (2, prods[1][1], prods[1][2]))
                    nodes[idx] = replace(
                        node, quant=q_c, data_deps=deps, input_producers=prods, logical_inputs=log_ins,
                        ports=replace(node.ports, tensor_inputs=p_ins),
                        execution=replace(node.execution, lowering=low, attention=at, kernels=Slot.of(k_decl)),
                    )
            elif (
                traits.indexer_mode == "region_csa"
                and indexer_res.store_op_id
                and node.op_id == indexer_res.store_op_id
                and rctx.scenario.hardware.arch_family == "A5"
            ):
                region_sz = max(1, traits.index_kpool)
                reg_dt = indexer_res.region_dtype
                low = replace(
                    node.execution.lowering,
                    semantic_family=Slot.of(OpFamilyId("indexer_quant_cache")),
                    native_kind=EMPTY_SLOT,
                    native_source=Slot.of(_REGION_SUMMARY_SOURCE),
                )
                at = replace(
                    node.execution.attention,
                    region_csa=Slot.of(True),
                    kv_block_size=Slot.of(region_sz),
                    valid_store_rows=Slot.of(indexer_res.store_summary_rows),
                    tail_rows=Slot.of(indexer_res.store_tail_rows),
                )
                mem = OpMemoryContract(
                    read_pipe=Slot.of("aiv"),
                    slot_table_bytes=Slot.of(float(indexer_res.store_summary_rows * 8)),
                )
                q_c = replace(
                    node.quant,
                    input_format=Slot.of(rctx.act_dtype),
                    output_format=Slot.of(reg_dt),
                    payload_dtype=Slot.of(reg_dt),
                )
                log_outs = tuple(
                    replace(t, dtype=reg_dt, logical_bytes=int(round(t.logical_bytes * dtype_bytes(reg_dt.value) / max(1e-9, dtype_bytes(t.dtype.value)))))
                    for t in node.logical_outputs
                )
                p_outs = tuple(replace(g, dtype=Slot.of(reg_dt)) for g in node.ports.tensor_outputs)
                lat = replace(node.logical_attrs, cache_store_kind=Slot.of("region_summary_dual"))
                nodes[idx] = replace(
                    node, semantic_kind="indexer_quant_cache", quant=q_c,
                    logical_attrs=lat, logical_outputs=log_outs,
                    ports=replace(node.ports, kv_ports=(), tensor_outputs=p_outs),
                    execution=replace(node.execution, lowering=low, attention=at, memory=mem),
                )
            elif indexer_res.pack_op_id and node.op_id == indexer_res.pack_op_id:
                pack_sym = SymbolName(_PACK_QSA_INDICES_KERNEL)
                low = replace(
                    node.execution.lowering,
                    semantic_family=Slot.of(OpFamilyId("elementwise")),
                    native_kind=Slot.of(pack_sym),
                )
                ex_at = replace(
                    node.execution.attention,
                    compress_ratio=Slot.of(indexer_res.compress_ratio),
                    sel_topk=Slot.of(indexer_res.sel_topk or traits.index_topk),
                )
                q_c = replace(
                    node.quant,
                    input_format=Slot.of(DTypeCode.INT32),
                    output_format=Slot.of(DTypeCode.INT32),
                    selection_output_dtype=Slot.of(DTypeCode.INT32),
                )
                nodes[idx] = replace(
                    node, quant=q_c,
                    logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(pack_sym)),
                    execution=replace(node.execution, lowering=low, attention=ex_at),
                )
            elif indexer_res.metadata_op_id and node.op_id == indexer_res.metadata_op_id and indexer_res.metadata_call is not None:
                sym = SymbolName(cann_symbols.GenericBlockSparseAttentionMetadata)
                low = OpLoweringContract(
                    kernel=Slot.of(sym), native_kind=Slot.of(sym), execution_core=Slot.of("aicpu"),
                    invocation_class=Slot.of("aicpu"), metadata_call=Slot.of(indexer_res.metadata_call),
                    metadata_batch=Slot.of(max(1, len(rctx.q_lens))),
                )
                ex_at = OpAttentionContract(
                    heads=Slot.of(traits.local_q_heads), head_dim=Slot.of(traits.head_dim),
                    sel_topk=Slot.of(indexer_res.sel_topk or traits.index_topk), region_csa=Slot.of(False),
                )
                nodes[idx] = replace(node, execution=replace(node.execution, lowering=low, attention=ex_at))

    attn_page_size = max(512, ((rctx.kernel_block_size + 511) // 512) * 512) if traits.fa_quant_mode == "mxfp8_qfa" else rctx.block_size
    attn_patches = phase_attn_patches or (
        _PhaseAttnPatch(
            op_id=f"{ctx.prefix}.attn",
            role=rctx.role,
            requests=rctx.request_ids,
            effective_seq_pairs=effective_seq_pairs,
            local_pairs=attn_local_pairs,
        ),
    )
    is_split_attn = len(attn_patches) > 1
    patch_by_id = {patch.op_id: patch for patch in attn_patches}
    for patch in attn_patches:
        patch_node_in_list(
            nodes, patch.op_id, attention_sequences=patch.effective_seq_pairs,
            kv_heads=Slot.of(traits.local_kv_heads), page_size=Slot.of(attn_page_size),
            rotary_dim=Slot.of(traits.rope_dim), capture=cap,
        )
    for idx, node in enumerate(nodes):
        if node.op_id not in patch_by_id:
            continue
        patch = patch_by_id[node.op_id]
        attrs, ex_attn, q_attn, ex_low = node.logical_attrs, node.execution.attention, node.quant, node.execution.lowering
        if traits.fa_quant_mode != "none":
            attrs = replace(attrs, fa_quant_mode=Slot.of(traits.fa_quant_mode))
        if traits.fa_quant_mode == "mxfp8_qfa":
            q_attn = replace(
                q_attn,
                query_dtype=Slot.of(DTypeCode.FP8_E4M3),
                kv_cache_dtype=Slot.of(traits.kv_dtype),
                compute_dtype=Slot.of(DTypeCode.FP8_E4M3),
            )
        ex_attn = replace(ex_attn, kv_lens=tuple(pair.context for pair in patch.effective_seq_pairs))
        if traits.has_indexer and traits.index_topk > 0:
            attn_sel_k = (
                indexer_res.sel_topk
                if indexer_res is not None and indexer_res.sel_topk > 0
                else traits.index_topk
            )
            ex_attn = replace(ex_attn, sel_topk=Slot.of(attn_sel_k))
            attrs = replace(attrs, top_k=Slot.of(traits.index_topk))
        if patch.local_pairs is not None:
            ex_attn = replace(ex_attn, local_pairs=Slot.of(patch.local_pairs))
        if use_gbsa:
            gbsa_sym = SymbolName(cann_symbols.GenericBlockSparseAttention)
            ex_low = replace(ex_low, native_kind=Slot.of(gbsa_sym))
            attrs = replace(attrs, native_kind=Slot.of(gbsa_sym))
        nodes[idx] = replace(
            node,
            semantic_kind="gqa",
            role=patch.role if is_split_attn else node.role,
            requests=patch.requests if is_split_attn else node.requests,
            logical_attrs=attrs,
            quant=q_attn,
            execution=replace(node.execution, lowering=ex_low, attention=ex_attn),
        )
    if is_split_attn:
        phase_ids = tuple(patch.op_id for patch in attn_patches)
        primary_id = phase_ids[0]
        for idx, node in enumerate(nodes):
            if primary_id in node.data_deps:
                new_deps = tuple(dict.fromkeys(
                    dep for d in node.data_deps for dep in (phase_ids if d == primary_id else (d,))
                ))
                nodes[idx] = replace(node, data_deps=new_deps)


def build_gqa_attention_layer(
    ctx: LayerBuildContext, hidden_in: TensorValue, explain: ExplainAccumulator, *,
    shared_kv_sources: Mapping[int, SharedKvSource] | None = None,
    rope_sincos: tuple[TensorValue, TensorValue] | None = None,
    positions: TensorValue | None = None, emit_post_attn_norm: bool = True,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """[Cohesive-Pipeline] Build one clean-sheet GQA/MHA/SWA/SharedKV/QFA attention block with 4-layer tensor geometry."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    tp, hidden = rctx.scenario.parallel.tp, rctx.model.hidden_size
    tokens = hidden_in.layout.shape[0] if hidden_in.layout.shape else rctx.active_tokens
    cap = build_capture_declaration(rctx.step, tokens, ctx.layer_idx)

    builder = LogicalGraphBuilder(
        prefix=ctx.prefix, layer_idx=ctx.layer_idx, role=rctx.role, stage=ctx.stage,
        requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent),
    )
    norm_ctx: NormResidualContext = make_norm_context(builder, ctx, explain)
    traits = resolve_gqa_traits(ctx, norm_traits=norm_ctx.traits)
    if traits.indexer_mode == "region_csa" and traits.index_topk > 0 and traits.local_kv_heads != 1:
        raise ModelingError(
            f"step5_region_csa_requires_single_local_kv_head:"
            f"num_kv_heads={traits.num_kv_heads}:tp={tp}:local={traits.local_kv_heads}"
        )
    normed = emit_pre_norm(norm_ctx, hidden_in, layer_idx=ctx.layer_idx, role="attention", prefix=ctx.prefix)

    qkv_qplan = _resolve_attn_quant(rctx, plan, "attn.qkv")
    o_qplan = _resolve_attn_quant(rctx, plan, "attn.o")
    gate_qplan = _resolve_attn_quant(rctx, plan, "attn.gate")
    quant_op_ids: list[str] = []
    matrix_quants: dict[str, tuple[_AttnLinearQuant, int, int]] = {}
    packed_gate_mult = 2 if (traits.has_q_output_gate and not traits.q_gate_separate) else 1
    packed_gate_flat: TensorValue | None = None
    q_flat: TensorValue | None = None
    k_flat: TensorValue | None = None
    q_3d: TensorValue | None = None
    k_3d: TensorValue | None = None
    v_3d: TensorValue | None = None
    qkv_packed: TensorValue | None = None
    qkv_slice_views: dict[str, TensorValue] | None = None
    v_slice_view: TensorValue | None = None
    v_store_realization: AffinePortRealization | None = None

    use_minimax_prepare = _uses_minimax_sparse_prepare(ctx, traits)
    fused_global_rope = bool(norm_ctx.traits.qk_norm_full_hidden and not traits.is_shared_kv_consumer)
    fused_split_qkv_mrope = not use_minimax_prepare and _uses_split_qkv_mrope(ctx, traits, norm_ctx.traits)
    fused_split_qkv_rope = not use_minimax_prepare and not fused_split_qkv_mrope and _uses_split_qkv_rope(ctx, traits, norm_ctx.traits)
    triton_text_rope = bool(
        traits.has_qk_norm
        and not traits.has_v_norm
        and not use_minimax_prepare and not fused_split_qkv_rope and not fused_split_qkv_mrope and not fused_global_rope
        and not _uses_mrope_qkv_kernel(rctx.model, plan)
    )
    use_gbsa = _uses_gbsa_attention(ctx, traits)

    qkv_packed_slices: tuple[PackedProjectionSlice, ...] = ()
    fused_idx_q_alias: TensorValue | None = None
    fused_idx_k_alias: TensorValue | None = None
    block_msa_idx_qplan = (
        _resolve_attn_quant(rctx, plan, "indexer")
        if traits.indexer_mode == "block_msa"
        else None
    )
    fuse_block_msa_idx = bool(
        block_msa_idx_qplan is not None
        and not traits.is_shared_kv_consumer
        and block_msa_idx_qplan == qkv_qplan
    )

    if traits.is_shared_kv_consumer:
        q_proj_out = _emit_attn_linear(builder, normed, weight_shape=(traits.q_cols * packed_gate_mult, hidden), qplan=qkv_qplan, output_dtype=rctx.act_dtype, name="q_proj", prefix=ctx.prefix, capture=cap, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants)
        q_flat = builder.narrow(q_proj_out, axis=1, start=0, length=traits.q_cols) if packed_gate_mult > 1 else q_proj_out
        if packed_gate_mult > 1:
            packed_gate_flat = builder.narrow(q_proj_out, axis=1, start=traits.q_cols, length=traits.q_cols)
        q_3d = builder.reshape(q_flat, (tokens, traits.local_q_heads, traits.head_dim))
    else:
        base_qkv_cols = traits.q_cols * packed_gate_mult + traits.k_cols + (0 if traits.k_eq_v else traits.v_cols)
        idx_q_cols = traits.index_heads * traits.index_dim if fuse_block_msa_idx else 0
        idx_k_cols = traits.index_dim if fuse_block_msa_idx else 0
        qkv_cols = base_qkv_cols + idx_q_cols + idx_k_cols
        qkv = _emit_attn_linear(builder, normed, weight_shape=(qkv_cols, hidden), qplan=qkv_qplan, output_dtype=rctx.act_dtype, name="qkv", prefix=ctx.prefix, capture=cap, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants)
        qkv_packed = qkv
        if fuse_block_msa_idx:
            qkv_packed_slices = (
                PackedProjectionSlice(PortName("index_query"), IntSpan(0, tokens), IntSpan(base_qkv_cols, base_qkv_cols + idx_q_cols)),
                PackedProjectionSlice(PortName("index_key"), IntSpan(0, tokens), IntSpan(base_qkv_cols + idx_q_cols, qkv_cols)),
            )
            idx_q_narrow = builder.narrow(qkv, axis=1, start=base_qkv_cols, length=idx_q_cols)
            idx_k_narrow = builder.narrow(qkv, axis=1, start=base_qkv_cols + idx_q_cols, length=idx_k_cols)
            (fused_idx_q_alias,) = builder.native_vector(
                ((PortName("x"), idx_q_narrow),),
                family=make_op_family("view"),
                output_dtype=Slot.of(qkv.dtype),
                output_layout=Slot.of(TensorLayout.contiguous((tokens, traits.index_heads, traits.index_dim))),
                name="index_wq",
                accepts_strided=True,
            )
            (fused_idx_k_alias,) = builder.native_vector(
                ((PortName("x"), idx_k_narrow),),
                family=make_op_family("view"),
                output_dtype=Slot.of(qkv.dtype),
                output_layout=Slot.of(TensorLayout.contiguous((tokens, traits.index_dim))),
                name="index_wk",
                accepts_strided=True,
            )
        q_flat = builder.narrow(qkv, axis=1, start=0, length=traits.q_cols)
        if packed_gate_mult > 1:
            packed_gate_flat = builder.narrow(qkv, axis=1, start=traits.q_cols, length=traits.q_cols)
        k_start = traits.q_cols * packed_gate_mult
        k_flat = builder.narrow(qkv, axis=1, start=k_start, length=traits.k_cols)
        q_3d = builder.reshape(q_flat, (tokens, traits.local_q_heads, traits.head_dim))
        k_3d = builder.reshape(k_flat, (tokens, traits.local_kv_heads, traits.head_dim))
        if traits.k_eq_v:
            v_flat, v_3d = k_flat, k_3d
        else:
            v_flat = builder.narrow(qkv, axis=1, start=k_start + traits.k_cols, length=traits.v_cols)
            v_3d = builder.reshape(v_flat, (tokens, traits.local_kv_heads, traits.v_head_dim))
        if traits.has_v_norm:
            qkv_slice_views = {"query": q_flat, "key": k_flat, "value": v_flat}
            v_slice_view = v_flat

    minimax_prepare_call: NativeCallDeclaration | None = None
    rope_port_geoms: tuple[PortFourLayerGeometry, ...] = ()
    rope_state_aliases: tuple[StateAliasSpec, ...] = ()
    rope_control_deps: tuple[str, ...] = ()
    kv_stored: TensorValue | None = None
    pre_idx_q: TensorValue | None = fused_idx_q_alias
    pre_idx_k: TensorValue | None = fused_idx_k_alias
    pre_idx_stored: TensorValue | None = None
    k_rot: TensorValue | None = None
    v_normed: TensorValue | None = v_3d

    if use_minimax_prepare:
        assert qkv_packed is not None
        idx_h, idx_d = traits.index_heads, traits.index_dim
        if pre_idx_q is not None and pre_idx_k is not None:
            idx_k = pre_idx_k
        else:
            wq_qplan = block_msa_idx_qplan if block_msa_idx_qplan is not None else _resolve_attn_quant(rctx, plan, "indexer")
            wk_qplan = wq_qplan
            pre_idx_q = _emit_attn_linear(
                builder, normed, weight_shape=(idx_h * idx_d, hidden), qplan=wq_qplan, output_dtype=rctx.act_dtype,
                name="index_wq", prefix=ctx.prefix, capture=cap, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants,
            )
            idx_k = _emit_attn_linear(
                builder, normed, weight_shape=(idx_d, hidden), qplan=wk_qplan, output_dtype=rctx.act_dtype,
                name="index_wk", prefix=ctx.prefix, capture=cap, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants,
            )
        kv_k_id, kv_v_id = StateHandleId(f"{ctx.prefix}.kv_k"), StateHandleId(f"{ctx.prefix}.kv_v")
        dsa_id = StateHandleId(f"{ctx.prefix}.dsa_index")
        builder.declare_state(kv_k_id, "kv_k", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
        builder.declare_state(kv_v_id, "kv_v", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
        builder.declare_state(dsa_id, "dsa_index", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
        k_pool_name, v_pool_name = BufferName(f"{ctx.prefix}.kv_k_pool"), BufferName(f"{ctx.prefix}.kv_v_pool")
        idx_pool_name = BufferName(f"{ctx.prefix}.dsa_index_pool")
        k_alias = builder.advance_state_alias(kv_k_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(k_pool_name))
        v_alias = builder.advance_state_alias(kv_v_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(v_pool_name))
        dsa_alias = builder.advance_state_alias(dsa_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(idx_pool_name))
        kv_write_k = paged_kv_four_layer_geometry(seq_lens=rctx.q_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, kv_heads=traits.local_kv_heads, head_dim=traits.head_dim, dtype=rctx.kv_dtype, access_mode="write", pool_id=Slot.of(k_pool_name))
        kv_write_v = paged_kv_four_layer_geometry(seq_lens=rctx.q_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, kv_heads=traits.local_kv_heads, head_dim=traits.v_head_dim, dtype=rctx.kv_dtype, access_mode="write", pool_id=Slot.of(v_pool_name))
        idx_write_geom = paged_kv_four_layer_geometry(seq_lens=rctx.q_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.kernel_block_size, kv_heads=1, head_dim=idx_d, dtype=rctx.index_dtype, access_mode="write", pool_id=Slot.of(idx_pool_name))
        sincos_geom = rotary_sincos_four_layer_geometry(
            tokens=tokens, rope_dim=traits.rope_dim, dtype=rctx.act_dtype,
            max_positions=Slot.of(rctx.scenario.capacity.max_model_len),
            pool_id=Slot.of(BufferName(f"{ctx.prefix}.rope_sincos_pool")),
        )
        bf16 = DTypeCode.BF16
        packed_width = qkv_packed.layout.shape[-1]
        minimax_prepare_call = NativeCallDeclaration(
            abi_id=Slot.of(_MINIMAX_SPARSE_PREPARE), source=Slot.of(_MINIMAX_SPARSE_PREPARE_SOURCE),
            native_kinds=(_MINIMAX_SPARSE_PREPARE,), query_rows=Slot.of(tokens),
            inputs=(
                TensorGeometry(PortName("packed"), dtype=Slot.of(bf16), shape=Slot.of((tokens, packed_width)), producer=Slot.of(NodeId(qkv_packed.producer))),
                TensorGeometry(PortName("cos_sin"), dtype=Slot.of(bf16), shape=Slot.of((tokens, traits.rope_dim))),
                TensorGeometry(PortName("positions"), dtype=Slot.of(DTypeCode.INT64), shape=Slot.of((tokens,))),
                TensorGeometry(PortName("q_weight"), dtype=Slot.of(bf16), shape=Slot.of((traits.head_dim,))),
                TensorGeometry(PortName("k_weight"), dtype=Slot.of(bf16), shape=Slot.of((traits.head_dim,))),
            ),
            outputs=(
                TensorGeometry(PortName("query"), dtype=Slot.of(bf16), shape=Slot.of((tokens, traits.local_q_heads, traits.head_dim))),
                TensorGeometry(PortName("key_cache"), dtype=Slot.of(bf16), shape=Slot.of((tokens, traits.local_kv_heads, traits.head_dim))),
                TensorGeometry(PortName("value_cache"), dtype=Slot.of(bf16), shape=Slot.of((tokens, traits.local_kv_heads, traits.v_head_dim))),
            ),
        )
        rope_port_geoms = (
            PortFourLayerGeometry(PortName("cos"), "input", sincos_geom),
            PortFourLayerGeometry(PortName("sin"), "input", sincos_geom),
            PortFourLayerGeometry(PortName("kv_cache_k"), "inout", kv_write_k),
            PortFourLayerGeometry(PortName("kv_cache_v"), "inout", kv_write_v),
            PortFourLayerGeometry(PortName("index_cache"), "inout", idx_write_geom),
        )
        rope_state_aliases = (k_alias, v_alias, dsa_alias)
        prep_outs = builder.native_vector(
            ((PortName("packed"), qkv_packed), (PortName("index_key"), idx_k)),
            family=make_op_family("rotary"), output_dtype=Slot.of(bf16),
            native_call=Slot.of(minimax_prepare_call),
            name="rope", accepts_strided=True, capture=cap,
        )
        q_rot, kv_stored, pre_idx_k, pre_idx_stored = prep_outs[0], None, idx_k, prep_outs[1]
        k_rot, v_normed = None, None
    elif fused_split_qkv_rope or fused_split_qkv_mrope:
        assert qkv_packed is not None
        gamma_ctrls: list[str] = []
        if norm_ctx.traits.is_gemma_unit_offset and norm_ctx.traits.standalone_gemma_rmsnorm:
            for sfx in ("q", "k"):
                shift_id, _ = emit_gamma_shift(norm_ctx, traits.head_dim, rctx.act_dtype, stem=f"rope.{sfx}_norm", prefix=ctx.prefix, capture=cap)
                gamma_ctrls.append(shift_id)
        rope_control_deps = tuple(gamma_ctrls)
        sincos_geom = rotary_sincos_four_layer_geometry(
            tokens=tokens, rope_dim=traits.rope_dim, dtype=rctx.act_dtype,
            max_positions=Slot.of(rctx.scenario.capacity.max_model_len),
            pool_id=Slot.of(BufferName(f"{ctx.prefix}.rope_sincos_pool")),
        )
        split_sym = (
            _SPLIT_QKV_MROPE_KERNEL
            if fused_split_qkv_mrope
            else (_SPLIT_QKV_SIMT_KERNEL if rctx.scenario.hardware.arch_family == "A5" else _SPLIT_QKV_1D_KERNEL)
        )
        act_dt = rctx.act_dtype
        split_call = NativeCallDeclaration(
            native_kinds=(split_sym,),
            outputs=(
                TensorGeometry(PortName("query"), Slot.of(act_dt), Slot.of((tokens, traits.local_q_heads, traits.head_dim))),
                TensorGeometry(PortName("key"), Slot.of(act_dt), Slot.of((tokens, traits.local_kv_heads, traits.head_dim))),
                TensorGeometry(PortName("value"), Slot.of(act_dt), Slot.of((tokens, traits.local_kv_heads, traits.v_head_dim))),
            ),
        )
        rope_port_geoms = (
            PortFourLayerGeometry(PortName("cos"), "input", sincos_geom),
            PortFourLayerGeometry(PortName("sin"), "input", sincos_geom),
        )
        q_rot, k_rot, v_normed = builder.native_vector(
            ((PortName("in_qkv"), qkv_packed),),
            family=make_op_family("rotary"), output_dtype=Slot.of(act_dt),
            native_call=Slot.of(split_call),
            name="rope", accepts_strided=True, capture=cap,
        )
    else:
        defer_v_norm = bool(traits.has_v_norm and not traits.is_shared_kv_consumer and v_3d is not None)
        q_normed, k_normed, v_normed = emit_qk_norm(
            norm_ctx, q_3d, k_3d, layer_idx=ctx.layer_idx, prefix=ctx.prefix, v_3d=v_3d,
            qkv_packed=qkv_packed, shared_kv=traits.is_shared_kv_consumer,
            emit_v_norm_op=not defer_v_norm, fuse_full_hidden_into_rope=fused_global_rope,
            qkv_slice_views=qkv_slice_views,
        )
        if fused_global_rope and norm_ctx.qk_local_stats.present and norm_ctx.qk_stats_ready.present:
            assert k_normed is not None
            rope_in = (
                (PortName("query"), q_normed),
                (PortName("key"), k_normed),
                (PortName("stats"), norm_ctx.qk_stats_ready.value),
            )
            rope_call = NativeCallDeclaration(
                native_kinds=(_GLOBAL_RMSNORM_ROPE_KERNEL,),
                outputs=(TensorGeometry(PortName("query"), Slot.of(q_normed.dtype), Slot.of(q_normed.layout.shape)),),
            )
            q_rot, k_rot = builder.native_vector(
                rope_in, family=make_op_family("elementwise"), output_dtype=Slot.of(q_normed.dtype),
                native_call=Slot.of(rope_call),
                extra_outputs=(TensorGeometry(PortName("key"), Slot.of(k_normed.dtype), Slot.of(k_normed.layout.shape)),),
                name="rope", accepts_strided=True, capture=cap,
            )
        else:
            sincos_geom = rotary_sincos_four_layer_geometry(
                tokens=tokens, rope_dim=traits.rope_dim, dtype=rctx.act_dtype,
                max_positions=Slot.of(rctx.scenario.capacity.max_model_len),
                pool_id=Slot.of(BufferName(f"{ctx.prefix}.rope_sincos_pool")),
            )
            rope_ports = (PortFourLayerGeometry(PortName("cos"), "input", sincos_geom), PortFourLayerGeometry(PortName("sin"), "input", sincos_geom))
            if traits.is_shared_kv_consumer or k_normed is None:
                rope_extra = _resolve_rope_inputs(builder, ctx, rope_sincos=rope_sincos, positions=positions)
                (q_rot,) = builder.rotary(q_normed, mode="apply_qk", rope_dim=traits.rope_dim, extra_inputs=rope_extra, port_geometries=rope_ports, name="rope")
                k_rot = None
            elif triton_text_rope or (traits.has_v_norm and traits.rope_dim < traits.head_dim):
                rope_port_geoms = rope_ports
                triton_call = NativeCallDeclaration(
                    native_kinds=(_TRITON_ROPE_KERNEL,),
                    outputs=(
                        TensorGeometry(PortName("query"), Slot.of(q_normed.dtype), Slot.of(q_normed.layout.shape)),
                        TensorGeometry(PortName("key"), Slot.of(k_normed.dtype), Slot.of(k_normed.layout.shape)),
                    ),
                )
                q_rot, k_rot = builder.native_vector(
                    ((PortName("query"), q_normed), (PortName("key"), k_normed)),
                    family=make_op_family("rotary"), output_dtype=Slot.of(q_normed.dtype),
                    native_call=Slot.of(triton_call),
                    name="rope", accepts_strided=True, capture=cap,
                )
            else:
                rope_extra = _resolve_rope_inputs(builder, ctx, rope_sincos=rope_sincos, positions=positions)
                q_rot, k_rot = builder.rotary(q_normed, k_normed, mode="apply_qk", rope_dim=traits.rope_dim, extra_inputs=rope_extra, port_geometries=rope_ports, name="rope")

        if defer_v_norm and v_3d is not None:
            v_normed = emit_v_norm(norm_ctx, v_3d, layer_idx=ctx.layer_idx, prefix=ctx.prefix, slice_view=v_slice_view)

    k_scale_scatter_val: TensorValue | None = None
    pcp_kv_gather_nodes: list[LogicalOpNode] = []
    if use_minimax_prepare:
        pass
    elif traits.is_shared_kv_consumer:
        owner = traits.shared_kv_owner_layer
        shared_src = shared_kv_sources.get(owner) if shared_kv_sources is not None else None
        k_pool_name = shared_src.k_pool_id if shared_src is not None else BufferName(f"s{ctx.stage}.l{owner}.kv_k_pool")
        v_pool_name = shared_src.v_pool_id if shared_src is not None else BufferName(f"s{ctx.stage}.l{owner}.kv_v_pool")
        if shared_src is not None and shared_src.kv_handle.present:
            kv_stored = shared_src.kv_handle.value
    else:
        assert k_rot is not None and v_normed is not None
        k_store_in, v_store_in = k_rot, v_normed
        par = rctx.scenario.parallel
        if par.pcp > 1:
            cp_plan = plan_context_parallel(
                rctx.step,
                RankLatticeSpec(par.tp, par.dp, par.pp, par.pcp, par.dcp, par.ep, par.etp),
            )
            if cp_plan.runs_kv_allgather:
                k_ag_nodes, k_store_in = emit_pcp_kv_allgather(
                    k_store_in, cp_plan=cp_plan, layer_idx=ctx.layer_idx, prefix=ctx.prefix,
                    stage=ctx.stage, role=rctx.role, requests=rctx.request_ids, replica=rctx.replica,
                    capture_intent=rctx.capture_intent, capture=cap, name="kv_gather", explain=explain,
                )
                pcp_kv_gather_nodes.extend(k_ag_nodes)
                if not traits.k_eq_v:
                    v_ag_nodes, v_store_in = emit_pcp_kv_allgather(
                        v_store_in, cp_plan=cp_plan, layer_idx=ctx.layer_idx, prefix=ctx.prefix,
                        stage=ctx.stage, role=rctx.role, requests=rctx.request_ids, replica=rctx.replica,
                        capture_intent=rctx.capture_intent, capture=cap, name="value_gather", explain=explain,
                    )
                    pcp_kv_gather_nodes.extend(v_ag_nodes)
        k_mx_scale: TensorValue | None = None
        if traits.fa_quant_mode == "mxfp8_qfa":
            k_pair = emit_quant_activation(
                norm_ctx, k_store_in, layer_idx=ctx.layer_idx, role="k_mxfp8_quant",
                prefix=ctx.prefix, policy=QuantActivationPolicy.dynamic_mxfp8(),
            )
            k_store_in, k_mx_scale = k_pair.payload, k_pair.scale
            v_inv_call = NativeCallDeclaration(
                abi_id=Slot.of(cann_symbols.Mul), native_kinds=("Mul",),
                inputs=(
                    TensorGeometry(PortName("x1"), Slot.of(v_store_in.dtype), Slot.of(v_store_in.layout.shape)),
                    TensorGeometry(PortName("x2"), Slot.of(v_store_in.dtype), Slot.of((1,))),
                ),
                outputs=(TensorGeometry(PortName("y"), Slot.of(v_store_in.dtype), Slot.of(v_store_in.layout.shape)),),
            )
            (v_scaled,) = builder.native_vector(
                ((PortName("x1"), v_store_in),), family=make_op_family("mul"),
                output_dtype=Slot.of(v_store_in.dtype), native_call=Slot.of(v_inv_call),
                name="v_mxfp8_inv_scale", accepts_strided=True, capture=cap,
            )
            (v_store_in,) = builder.native_vector(
                ((PortName("x"), v_scaled),), family=make_op_family("cast"),
                output_dtype=Slot.of(DTypeCode.FP8_E4M3), name="v_mxfp8_quant",
                accepts_strided=True, capture=cap,
            )
        kv_k_id, kv_v_id = StateHandleId(f"{ctx.prefix}.kv_k"), StateHandleId(f"{ctx.prefix}.kv_v")
        builder.declare_state(kv_k_id, "kv_k", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
        builder.declare_state(kv_v_id, "kv_v", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
        k_pool_name, v_pool_name = BufferName(f"{ctx.prefix}.kv_k_pool"), BufferName(f"{ctx.prefix}.kv_v_pool")
        k_alias = builder.advance_state_alias(kv_k_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(k_pool_name))
        v_alias = builder.advance_state_alias(kv_v_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(v_pool_name))
        kv_write_k = paged_kv_four_layer_geometry(seq_lens=rctx.q_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, kv_heads=traits.local_kv_heads, head_dim=traits.head_dim, dtype=traits.kv_dtype, access_mode="write", pool_id=Slot.of(k_pool_name))
        kv_write_v = paged_kv_four_layer_geometry(seq_lens=rctx.q_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, kv_heads=traits.local_kv_heads, head_dim=traits.v_head_dim, dtype=traits.kv_dtype, access_mode="write", pool_id=Slot.of(v_pool_name))
        if not traits.k_eq_v and not v_store_in.layout.is_contiguous and v_store_in.layout.elements > 0:
            v_store_realization = build_affine_realization(v_store_in, PortName("value"))
        kv_stored = builder.cache_store(
            k_store_in, kind="cache_store", cache_kind=Slot.of("gqa"), kv_plane_count=Slot.of(2), kv_layout=traits.kv_store_layout,
            extra_inputs=((PortName("value"), v_store_in),),
            port_geometries=(PortFourLayerGeometry(PortName("kv_cache_k"), "inout", kv_write_k), PortFourLayerGeometry(PortName("kv_cache_v"), "inout", kv_write_v)),
            state_aliases=(k_alias, v_alias), name="kv_cache_store", accepts_strided=True, capture=cap,
        )
        if k_mx_scale is not None:
            sc_shape = k_mx_scale.layout.shape
            k_sc_call = NativeCallDeclaration(
                abi_id=Slot.of(_MXFP8_K_SCALE_SCATTER_ABI), kv_rows=Slot.of(tokens),
                block_size=Slot.of(max(512, ((rctx.kernel_block_size + 511) // 512) * 512)),
                native_kinds=(_MXFP8_K_SCALE_SCATTER_KERNEL,),
                inputs=(
                    TensorGeometry(PortName("var"), Slot.of(DTypeCode.UINT8), Slot.of(sc_shape)),
                    TensorGeometry(PortName("indices"), Slot.of(DTypeCode.INT64), Slot.of((max(1, tokens),))),
                    TensorGeometry(PortName("updates"), Slot.of(DTypeCode.UINT8), Slot.of(sc_shape), producer=Slot.of(NodeId(k_mx_scale.producer)), producer_port=Slot.of(PortName(str(k_mx_scale.output)))),
                ),
                outputs=(TensorGeometry(PortName("var"), Slot.of(DTypeCode.UINT8), Slot.of(sc_shape)),),
            )
            (k_scale_scatter_val,) = builder.native_vector(
                ((PortName("updates"), k_mx_scale),), family=make_op_family("tensor_copy"),
                output_dtype=Slot.of(DTypeCode.UINT8), native_call=Slot.of(k_sc_call),
                name="k_scale_scatter", accepts_strided=True, capture=cap,
            )

    indexer_res = (
        _emit_sparse_indexer(
            builder, ctx, traits, normed, tokens=tokens, positions=positions, explain=explain,
            quant_op_ids=quant_op_ids, matrix_quants=matrix_quants,
            pre_idx_q=pre_idx_q, pre_idx_k=pre_idx_k, pre_store_dep=pre_idx_stored,
        )
        if traits.has_indexer else None
    )

    q_attn_in = q_rot
    attn_extra_inputs: list[tuple[PortName, TensorValue]] = []
    if kv_stored is not None:
        attn_extra_inputs.append((PortName("kv_cache"), kv_stored))
    if indexer_res is not None:
        attn_extra_inputs.append((PortName("sparse_indices"), indexer_res.sparse_indices))
        if indexer_res.metadata_handle is not None:
            attn_extra_inputs.append((PortName("metadata"), indexer_res.metadata_handle))

    if traits.fa_quant_mode == "mxfp8_qfa":
        q_pair = emit_quant_activation(norm_ctx, q_rot, layer_idx=ctx.layer_idx, role="q_qfa", prefix=ctx.prefix, policy=QuantActivationPolicy.dynamic_mxfp8())
        q_attn_in = q_pair.payload
        attn_extra_inputs.append((PortName("q_scale"), q_pair.scale))
        if k_scale_scatter_val is not None:
            attn_extra_inputs.append((PortName("k_scale"), k_scale_scatter_val))

    eff_topk = traits.index_topk if traits.has_indexer else 0
    eff_kv_lens = effective_attention_kv_lens(rctx.seq_lens, sliding_window=traits.sliding_window, index_topk=eff_topk)
    attn_seq_kv_lens = tuple(
        max(q, c) if not plan.noncausal_attention else c
        for q, c in zip(rctx.q_lens, eff_kv_lens, strict=True)
    )
    eff_seq_pairs = tuple(SequenceLengthPair(query=q, context=c) for q, c in zip(rctx.q_lens, attn_seq_kv_lens, strict=True))
    attn_page_size = max(512, ((rctx.kernel_block_size + 511) // 512) * 512) if traits.fa_quant_mode == "mxfp8_qfa" else rctx.block_size
    eff_kv_attn_layout: GqaKvAttnLayout = "PA_BBND" if use_gbsa else traits.kv_attn_layout
    # When KV cache is stored in paged buffers, bind only the kv_cache port (not raw rope key/value)
    # so paged history reads resolve against kv_cache rather than aliasing rope outputs.
    k_attn_in = None if kv_stored is not None else k_rot
    v_attn_in = None if kv_stored is not None else v_normed

    split_fia_phases = (
        rctx.role == "mixed"
        and plan.cache_kind != "none"
        and eff_topk <= 0
        and traits.fa_quant_mode != "mxfp8_qfa"
        and rctx.scenario.hardware.arch_family == "A5"
        and rctx.bundle.case.runtime.effective_capture_scope("mixed") == "none"
    )
    phase_groups: tuple[tuple[str, tuple[int, ...]], ...] = ()
    if split_fia_phases:
        buckets: dict[str, list[int]] = {}
        for view_idx, view in enumerate(rctx.views):
            buckets.setdefault(view.phase, []).append(view_idx)
        if len(buckets) > 1:
            phase_groups = tuple((phase, tuple(idxs)) for phase, idxs in buckets.items())

    phase_attn_patches: list[_PhaseAttnPatch] = []
    attn_local_pairs: int | None
    if phase_groups:
        grp_offset = 0
        first_attn_out: TensorValue | None = None
        for grp_idx, (grp_phase, grp_indices) in enumerate(phase_groups):
            grp_q_lens = tuple(rctx.q_lens[i] for i in grp_indices)
            grp_ctx_lens = tuple(rctx.context_lens[i] for i in grp_indices)
            grp_seq_lens = tuple(rctx.seq_lens[i] for i in grp_indices)
            grp_reqs = tuple(rctx.request_ids[i] for i in grp_indices)
            grp_tokens = sum(grp_q_lens)
            grp_q_in = builder.narrow(q_attn_in, axis=0, start=grp_offset, length=grp_tokens)
            grp_offset += grp_tokens
            grp_eff_kv_lens = effective_attention_kv_lens(grp_seq_lens, sliding_window=traits.sliding_window, index_topk=eff_topk)
            grp_attn_kv_lens = tuple(
                max(q, c) if not plan.noncausal_attention else c
                for q, c in zip(grp_q_lens, grp_eff_kv_lens, strict=True)
            )
            grp_seq_pairs = tuple(SequenceLengthPair(query=q, context=c) for q, c in zip(grp_q_lens, grp_attn_kv_lens, strict=True))
            grp_seqs = tuple((q, c) for q, c in zip(grp_q_lens, grp_attn_kv_lens, strict=True))
            grp_page_counts = tuple(ceil(c / attn_page_size) for _, c in grp_seqs)
            grp_attn_phase: Literal["prefill", "decode"] = "prefill" if grp_phase == "prefill" else "decode"
            grp_attn_variant: Literal["gqa_prefill", "gqa_decode", "gqa_c8_nz_gather", "gqa_mxfp8_qfa"] = (
                "gqa_c8_nz_gather" if traits.fa_quant_mode == "int8_c8" and grp_attn_phase == "decode"
                else "gqa_prefill" if grp_attn_phase == "prefill"
                else "gqa_decode"
            )
            grp_is_fresh_prefill = grp_attn_phase == "prefill" and all(c == 0 for c in grp_ctx_lens)
            grp_kv_layout: GqaKvAttnLayout = (
                "TND" if grp_is_fresh_prefill and not use_gbsa else eff_kv_attn_layout
            )
            grp_paged: Slot[PagedAttentionParams] = (
                EMPTY_SLOT if grp_kv_layout == "TND"
                else Slot.of(PagedAttentionParams(
                    page_size=attn_page_size, page_counts=grp_page_counts, block_table_cols=max(grp_page_counts, default=1),
                ))
            )
            grp_spec = AttentionKernelSpec(
                variant=grp_attn_variant, phase=grp_attn_phase, batch_size=len(grp_seqs), query_tokens=grp_tokens,
                num_q_heads=traits.local_q_heads, num_kv_heads=traits.local_kv_heads, head_dim=traits.head_dim,
                v_head_dim=traits.v_head_dim, sequences=grp_seqs, causal=not plan.noncausal_attention,
                window_size=traits.sliding_window, kv_layout=grp_kv_layout, kv_dtype=traits.kv_dtype,
                query_dtype=grp_q_in.dtype, output_dtype=rctx.act_dtype, fa_quant_mode=traits.fa_quant_mode, paged=grp_paged,
            )
            grp_kv_read_k = paged_kv_four_layer_geometry(seq_lens=grp_eff_kv_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, kv_heads=traits.local_kv_heads, head_dim=traits.head_dim, dtype=traits.kv_dtype, access_mode="read", pool_id=Slot.of(k_pool_name))
            grp_kv_read_v = paged_kv_four_layer_geometry(seq_lens=grp_eff_kv_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, kv_heads=traits.local_kv_heads, head_dim=traits.v_head_dim, dtype=traits.kv_dtype, access_mode="read", pool_id=Slot.of(v_pool_name))
            grp_name = f"phase{grp_idx}.attn"
            grp_out = builder.attention(
                grp_q_in, k_attn_in, v_attn_in, kind="attention", v_head_dim=traits.v_head_dim, output_dtype=Slot.of(rctx.act_dtype),
                kv_layout=grp_kv_layout, attention_spec=Slot.of(grp_spec), attention_contract=EMPTY_SLOT,
                extra_inputs=tuple(attn_extra_inputs),
                port_geometries=(PortFourLayerGeometry(PortName("kv_cache_k"), "input", grp_kv_read_k), PortFourLayerGeometry(PortName("kv_cache_v"), "input", grp_kv_read_v)),
                name=grp_name, accepts_strided=True, capture=cap,
            )
            if first_attn_out is None:
                first_attn_out = grp_out
            phase_attn_patches.append(_PhaseAttnPatch(
                op_id=f"{ctx.prefix}.{grp_name}", role=grp_attn_phase, requests=grp_reqs,
                effective_seq_pairs=grp_seq_pairs, local_pairs=grp_spec.visible_pairs(),
            ))
        assert first_attn_out is not None
        attn_out_3d = first_attn_out
        attn_local_pairs = sum(patch.local_pairs or 0 for patch in phase_attn_patches)
    else:
        seqs = tuple((q, c) for q, c in zip(rctx.q_lens, attn_seq_kv_lens, strict=True))
        page_counts = tuple(ceil(c / attn_page_size) for _, c in seqs)
        attn_phase: Literal["prefill", "decode"] = "prefill" if rctx.step.phase == "prefill" else "decode"
        attn_variant: Literal["gqa_prefill", "gqa_decode", "gqa_c8_nz_gather", "gqa_mxfp8_qfa"] = (
            "gqa_mxfp8_qfa" if traits.fa_quant_mode == "mxfp8_qfa"
            else "gqa_c8_nz_gather" if traits.fa_quant_mode == "int8_c8" and attn_phase == "decode"
            else "gqa_prefill" if attn_phase == "prefill"
            else "gqa_decode"
        )
        paged_slot: Slot[PagedAttentionParams] = (
            EMPTY_SLOT if eff_kv_attn_layout == "TND"
            else Slot.of(PagedAttentionParams(
                page_size=attn_page_size, page_counts=page_counts, block_table_cols=max(page_counts, default=1),
                selected_tokens=Slot.of(traits.index_topk) if use_gbsa else EMPTY_SLOT,
            ))
        )
        attn_spec = AttentionKernelSpec(
            variant=attn_variant, phase=attn_phase, batch_size=len(seqs), query_tokens=tokens,
            num_q_heads=traits.local_q_heads, num_kv_heads=traits.local_kv_heads, head_dim=traits.head_dim,
            v_head_dim=traits.v_head_dim, sequences=seqs, causal=not plan.noncausal_attention,
            window_size=traits.sliding_window, kv_layout=eff_kv_attn_layout, kv_dtype=traits.kv_dtype,
            query_dtype=q_attn_in.dtype, output_dtype=rctx.act_dtype, fa_quant_mode=traits.fa_quant_mode, paged=paged_slot,
        )
        qfa_contract = Slot.of(NativeAttentionContract(abi=SymbolName(cann_symbols.QuantFlashAttn), geometry=attn_spec)) if traits.fa_quant_mode == "mxfp8_qfa" else EMPTY_SLOT
        kv_read_k = paged_kv_four_layer_geometry(seq_lens=eff_kv_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, kv_heads=traits.local_kv_heads, head_dim=traits.head_dim, dtype=traits.kv_dtype, access_mode="read", pool_id=Slot.of(k_pool_name))
        kv_read_v = paged_kv_four_layer_geometry(seq_lens=eff_kv_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, kv_heads=traits.local_kv_heads, head_dim=traits.v_head_dim, dtype=traits.kv_dtype, access_mode="read", pool_id=Slot.of(v_pool_name))
        attn_out_3d = builder.attention(
            q_attn_in, k_attn_in, v_attn_in, kind="attention", v_head_dim=traits.v_head_dim, output_dtype=Slot.of(rctx.act_dtype),
            kv_layout=eff_kv_attn_layout, attention_spec=Slot.of(attn_spec), attention_contract=qfa_contract,
            extra_inputs=tuple(attn_extra_inputs),
            port_geometries=(PortFourLayerGeometry(PortName("kv_cache_k"), "input", kv_read_k), PortFourLayerGeometry(PortName("kv_cache_v"), "input", kv_read_v)),
            name="attn", accepts_strided=True, capture=cap,
        )
        attn_local_pairs = attn_spec.visible_pairs()
        phase_attn_patches.append(_PhaseAttnPatch(
            op_id=f"{ctx.prefix}.attn", role=rctx.role, requests=rctx.request_ids,
            effective_seq_pairs=eff_seq_pairs, local_pairs=attn_local_pairs,
        ))
    attn_out_2d = TensorValue(
        producer=attn_out_3d.producer, dtype=attn_out_3d.dtype,
        layout=TensorLayout.contiguous((tokens, traits.local_q_heads * traits.v_head_dim)),
        output=attn_out_3d.output, layout_kind="ND",
    )
    if traits.has_q_output_gate:
        attn_out_2d = _emit_q_output_gate(
            builder, ctx, traits, attn_out_2d, tokens=tokens, normed=normed, packed_gate_flat=packed_gate_flat,
            explain=explain, gate_qplan=gate_qplan, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants,
        )

    o_proj = _emit_attn_linear(builder, attn_out_2d, weight_shape=(hidden, traits.local_q_heads * traits.v_head_dim), qplan=o_qplan, output_dtype=rctx.act_dtype, name="o_proj", prefix=ctx.prefix, capture=cap, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants)
    attn_final = builder.collective(o_proj, kind="allreduce", axis="tp", group_size=tp, name="attn_allreduce", capture=cap) if tp > 1 else o_proj
    if emit_post_attn_norm and traits.has_sandwich_norm:
        attn_final = emit_pre_norm(norm_ctx, attn_final, layer_idx=ctx.layer_idx, role="post_attention", prefix=ctx.prefix)

    nodes = list(builder.emit_logical_nodes(stage=ctx.stage, requests=rctx.request_ids, layer_idx=ctx.layer_idx))
    if pcp_kv_gather_nodes:
        kv_store_targets = {
            f"{ctx.prefix}.k_mxfp8_quant",
            f"{ctx.prefix}.v_mxfp8_inv_scale",
            f"{ctx.prefix}.kv_cache_store",
        }
        insert_at = next(
            (i for i, n in enumerate(nodes) if n.op_id in kv_store_targets),
            len(nodes),
        )
        nodes[insert_at:insert_at] = pcp_kv_gather_nodes
    apply_norm_patches(nodes, norm_ctx)
    unfused_qk_realizations: dict[str, AffinePortRealization] = {}
    if (
        qkv_packed is not None and traits.has_qk_norm and not traits.has_v_norm
        and not traits.is_shared_kv_consumer and not use_minimax_prepare
        and not fused_split_qkv_rope and not fused_split_qkv_mrope and not fused_global_rope
    ):
        q_view = q_3d if (q_3d is not None and traits.local_q_heads > 1) else q_flat
        if q_view is not None and q_view.layout.elements > 0 and q_view.layout.storage_shape:
            unfused_qk_realizations[f"{ctx.prefix}.q_norm"] = build_affine_realization(
                q_view, PortName("query"), shared_temporary=f"{ctx.prefix}.q_slice",
            )
        k_view = k_3d if (k_3d is not None and traits.local_kv_heads > 1) else k_flat
        if k_view is not None and k_view.layout.elements > 0 and k_view.layout.storage_shape:
            unfused_qk_realizations[f"{ctx.prefix}.k_norm"] = build_affine_realization(
                k_view, PortName("key"), shared_temporary=f"{ctx.prefix}.k_slice",
            )

    _patch_kv_store_and_attn(
        nodes, ctx, traits, tokens=tokens, effective_seq_pairs=eff_seq_pairs, indexer_res=indexer_res,
        fused_global_rope=fused_global_rope, fused_split_qkv_rope=fused_split_qkv_rope,
        fused_split_qkv_mrope=fused_split_qkv_mrope,
        minimax_prepare_call=minimax_prepare_call, use_gbsa=use_gbsa, triton_text_rope=triton_text_rope,
        attn_local_pairs=attn_local_pairs,
        rope_port_geometries=rope_port_geoms, rope_state_aliases=rope_state_aliases,
        rope_control_deps=rope_control_deps,
        quant_op_ids=tuple(quant_op_ids), matrix_quants=matrix_quants,
        qkv_packed_slices=qkv_packed_slices,
        unfused_qk_realizations=unfused_qk_realizations or None,
        v_store_realization=v_store_realization,
        phase_attn_patches=tuple(phase_attn_patches),
    )

    for attn_op_id in (patch.op_id for patch in phase_attn_patches):
        explain.add_node(
            f"op:{attn_op_id}", "logical_op", f"L{ctx.layer_idx} GQA attention ({traits.family})",
            (("family", traits.family), ("local_q_heads", str(traits.local_q_heads)), ("local_kv_heads", str(traits.local_kv_heads)),
             ("sliding_window", str(traits.sliding_window)), ("active_kv_tokens", str(sum(eff_kv_lens))),
             ("shared_kv_owner", str(traits.shared_kv_owner_layer)), ("fa_quant_mode", traits.fa_quant_mode)),
        )
        explain.link("policy:parallel", f"op:{attn_op_id}", "shards_heads")
        explain.link("policy:capture", f"op:{attn_op_id}", "binds_capture_mode")
        if traits.is_shared_kv_consumer:
            explain.link("policy:model_structure", f"op:{attn_op_id}", "reuses_shared_kv")
    if tp > 1:
        ar_id = f"{ctx.prefix}.attn_allreduce"
        explain.add_node(f"op:{ar_id}", "logical_op", f"L{ctx.layer_idx} TP allreduce (attn)")
        explain.link("policy:parallel", f"op:{ar_id}", "requires_tp_reduction")
    return tuple(nodes), attn_final


__all__ = [
    "GqaFaQuantMode", "GqaFamilyKind", "GqaIndexerMode", "GqaLayerTraits",
    "SharedKvSource", "build_gqa_attention_layer", "effective_attention_kv_lens", "resolve_gqa_traits",
]
