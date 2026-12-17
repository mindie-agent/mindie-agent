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

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import groupby
from math import ceil
from typing import Literal, TypeAlias

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.glm import GQA_WITH_QKV_BIAS
from mindie_agent.sim.catalog.quant import (
    apply_layer_quant_override,
    lookup_quant_recipe,
    projection_quant,
)
from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
from mindie_agent.sim.ir.bindings import BufferName, DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.comm_group_algebra import RankLatticeSpec
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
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
    StateHandleId,
    TensorSpec,
)
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeRecord,
    KvPortGeometry,
    OpQuantContract,
    PackedProjectionSlice,
    PhysicalCaptureDeclaration,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    IntSpan,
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
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.tensor_geometry import (
    paged_kv_four_layer_geometry,
    rotary_sincos_four_layer_geometry,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa.infer import build_affine_realization
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder, SsaOpSpec
from mindie_agent.sim.resolve import modes as policy_modes
from mindie_agent.sim.resolve.contracts import (
    MixedPhaseFiaContext,
    QkvNormRopeContext,
    QuantCachePolicy,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import FfnActivation, LayerAttention, LayerPlan, QuantSpec
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.spec.overrides import is_set

from .common import (
    ExplainAccumulator,
    LayerBuildContext,
    NormalizationFacts,
    ReplicaBuildContext,
    build_capture_declaration,
    make_op_family,
)
from .modes import (
    AttentionQuant,
    ExecutionRole,
    IndexerMode,
    KvLayout,
    OpKind,
    QkvProjection,
    QkvRopeMode,
    QkvSplit,
    StepKind,
)
from .norm_residual import (
    NormResidualContext,
    NormTraits,
    QuantActivationPolicy,
    emit_gamma_shift,
    emit_pre_norm,
    emit_qk_norm,
    emit_quant_activation,
    emit_v_norm,
    make_norm_context,
    resolve_norm_traits,
)
from .quantization import (
    ActivationQuant,
    DtypeAlias,
    Int8WeightMetadata,
    LinearMethod,
    Projection,
    QuantPreset,
    QuantSource,
    match_curated_quant_spec,
)
from .spmd import emit_auxiliary_capture
from .spmd_cp import emit_pcp_kv_allgather, plan_context_parallel, prepare_pcp_output_weight

GqaFamilyKind: TypeAlias = Literal["gqa_dense", "minimax", "gemma4", "swa_csa2", "stepfun"]
GqaIndexerMode: TypeAlias = Literal["none", "block_msa", "region_csa", "csa2", "qsa_pooled"]
GqaFaQuantMode: TypeAlias = Literal["none", "int8_c8", "mxfp8_qfa"]
GqaKvStoreLayout: TypeAlias = Literal["ND", "PA_NZ"]
GqaKvAttnLayout: TypeAlias = Literal["TND", "PA_BBND", "PA_NZ"]

_GBSA_METADATA_WORDS = 1024
_GBSA_METADATA_BYTES = _GBSA_METADATA_WORDS * 4
_QSA_FIA_MAX_LOGICAL_KV_LENGTH = 24 * 1024
_FLOAT_FORMATS = frozenset({DTypeCode.BF16, DtypeAlias.BFLOAT16, DTypeCode.FP16, DtypeAlias.FLOAT16, DTypeCode.FP32, DtypeAlias.FLOAT32})
_MXFP8_QFA_TOKENS = frozenset({QuantPreset.MXFP8, DtypeAlias.MX_FP8, DtypeAlias.MXFP8_E4M3, QuantPreset.QFA, QuantPreset.MXFP8_QFA})
_MXFP8_KV_TAG = "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL"
_GLOBAL_RMSNORM_ROPE_KERNEL = "_apply_global_rmsnorm_kernel"
_TRITON_ROPE_KERNEL = "_triton_rope"
_SPLIT_QKV_1D_KERNEL = "split_qkv_rmsnorm_rope_kernel"
_SPLIT_QKV_SIMT_KERNEL = "split_qkv_rmsnorm_rope_simt_kernel"
_SPLIT_QKV_192_KERNEL = "_split_qkv_norm_rope_192_kernel"
_SPLIT_QKV_MROPE_KERNEL = "split_qkv_rmsnorm_mrope_kernel"
_SPARSE_INDICES_PORT = PortName("sparse_indices")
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
    QuantPreset.W8A8, QuantPreset.W8A8_DYNAMIC, QuantPreset.W8A8_STATIC, QuantPreset.W8A8_INT8,
    QuantPreset.W8A8C8, QuantPreset.W8A8S, QuantPreset.W8A8_PERTOKEN, QuantPreset.W8A8_MIX,
    QuantPreset.W8A8_PDMIX, QuantPreset.W8A8_WITH_DYNAMIC, QuantPreset.W8A8_WITH_W4A8_DYNAMIC, DTypeCode.INT8,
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


    @property
    def is_region(self) -> bool:
        return self.indexer_mode == IndexerMode.REGION_CSA.value

    @property
    def is_qsa(self) -> bool:
        return self.indexer_mode == IndexerMode.QSA_POOLED.value

    @property
    def uses_c8_gather(self) -> bool:
        """Pooled row selection precedes the C8 NZ gather and FIA antiquantization."""
        return self.is_qsa and self.fa_quant_mode == AttentionQuant.INT8_C8.value

    @property
    def gbsa_eligible(self) -> bool:
        return (self.has_indexer and self.index_topk > 0 and not self.uses_c8_gather
                and self.fa_quant_mode != AttentionQuant.MXFP8_QFA.value)

    @property
    def is_block_msa(self) -> bool:
        return self.indexer_mode == IndexerMode.BLOCK_MSA.value


@dataclass(frozen=True, slots=True)
class _IndexerResult:
    sparse_indices: TensorValue
    metadata_handle: TensorValue | None = None
    sel_topk: int = 0


class _GqaEmitter:
    """Append-only single-pass SSA emitter wrapping ``LogicalGraphBuilder``."""

    __slots__ = ("builder", "capture", "ctx", "norm_ctx", "_cursor", "_nodes")

    def __init__(
        self,
        builder: LogicalGraphBuilder,
        ctx: LayerBuildContext,
        norm_ctx: NormResidualContext,
        capture: Slot[PhysicalCaptureDeclaration],
    ) -> None:
        self.builder = builder
        self.ctx = ctx
        self.norm_ctx = norm_ctx
        self.capture = capture
        self._nodes: list[LogicalOpNode] = []
        self._cursor = 0

    def flush(
        self,
        *,
        customize: Callable[[SsaOpSpec], SsaOpSpec] | None = None,
    ) -> tuple[LogicalOpNode, ...]:
        """Materialize newly built ops once, specialize on emission, and append."""
        rctx = self.ctx.replica_ctx
        new_nodes = self.builder.emit_logical_nodes(
            stage=self.ctx.stage, requests=rctx.request_ids, layer_idx=self.ctx.layer_idx, start=self._cursor,
            configure=customize,
        )
        self._cursor += len(new_nodes)
        self._nodes.extend(new_nodes)
        return new_nodes

    def append_external(self, external: Sequence[LogicalOpNode]) -> None:
        """Append pre-built external SSA nodes at the current forward point."""
        self._nodes.extend(external)

    @property
    def nodes(self) -> tuple[LogicalOpNode, ...]:
        return tuple(self._nodes)


@dataclass(frozen=True, slots=True)
class _AttnLinearQuant:
    weight_dtype: DTypeCode
    act_quant_kind: Literal["none", "dynamic_quant", "dynamic_mx_quant"]
    quant_act_dtype: DTypeCode
    act_scale_dtype: Slot[DTypeCode]
    weight_scale_dtype: Slot[DTypeCode]
    weight_layout: OpTensorLayout
    linear_method: Literal["dense", "w8a16", "w8a8", "w4a8", "fp8", "mx_fp8", "mx_fp4"]
    int8_meta: Literal["scale_only", "scale_offset"] = "scale_only"


def _attn_quant_from_token(token: str, *, act_dtype: DTypeCode, qc: QuantCachePolicy) -> _AttnLinearQuant:
    key = token.strip().lower().replace("-", "_")
    if key == QuantPreset.W8A16:
        if act_dtype not in {DTypeCode.BF16, DTypeCode.FP16}:
            raise ModelingError(f"w8a16_requires_native_16bit_activation:{act_dtype.value}")
        return _AttnLinearQuant(
            DTypeCode.INT8, "none", act_dtype, EMPTY_SLOT, Slot.of(act_dtype), "ND", "w8a16", "scale_offset",
        )
    if key in {QuantPreset.MXFP8, DtypeAlias.MX_FP8, QuantPreset.W8A8_MXFP8, QuantPreset.W8A8_MXFP} and qc.supports_a5_mxfp_composite:
        return _AttnLinearQuant(DTypeCode.FP8_E4M3, "dynamic_mx_quant", DTypeCode.FP8_E4M3, Slot.of(DTypeCode.FP8_E8M0), Slot.of(DTypeCode.FP8_E8M0), "NZ", "mx_fp8")
    if key == QuantPreset.W4A4_MXFP4 and qc.supports_a5_mxfp_composite:
        return _AttnLinearQuant(DTypeCode.FP4_E2M1, "dynamic_mx_quant", DTypeCode.FP4_E2M1, Slot.of(DTypeCode.FP8_E8M0), Slot.of(DTypeCode.FP8_E8M0), "ND", "mx_fp4")
    if key in {QuantPreset.MXFP4, DtypeAlias.MX_FP4, DTypeCode.FP4_E2M1, DtypeAlias.FP4, QuantPreset.W4A8_MXFP4, QuantPreset.W4A8_MXFP} and qc.supports_a5_mxfp_composite:
        return _AttnLinearQuant(DTypeCode.FP4_E2M1, "dynamic_mx_quant", DTypeCode.FP8_E4M3, Slot.of(DTypeCode.FP8_E8M0), Slot.of(DTypeCode.FP8_E8M0), "NZ", "mx_fp4")
    if key in {QuantPreset.W4A8, QuantPreset.W4A8_DYNAMIC}:
        return _AttnLinearQuant(DTypeCode.INT4, "dynamic_quant", DTypeCode.INT8, Slot.of(DTypeCode.FP32), Slot.of(DTypeCode.FP32), "NZ", "w4a8")
    if key in _W8A8_QUANT_TOKENS:
        return _AttnLinearQuant(DTypeCode.INT8, "dynamic_quant", DTypeCode.INT8, Slot.of(DTypeCode.FP32), Slot.of(act_dtype), "ND", "w8a8", "scale_only")
    if key in {DtypeAlias.FP8, DTypeCode.FP8_E4M3, DtypeAlias.FP8_E4M3FN, QuantPreset.FP8_DYNAMIC, QuantPreset.HF_FP8_BLOCK} and qc.supports_fp8_kv_and_compute:
        return _AttnLinearQuant(DTypeCode.FP8_E4M3, "dynamic_quant", DTypeCode.FP8_E4M3, Slot.of(DTypeCode.FP32), Slot.of(DTypeCode.FP32), "NZ", "fp8")
    return _AttnLinearQuant(act_dtype, "none", act_dtype, EMPTY_SLOT, EMPTY_SLOT, "ND", "dense")


def _attn_quant_from_qspec(
    qspec: QuantSpec, plan: LayerPlan, *, category: str, act_dtype: DTypeCode, qc: QuantCachePolicy,
) -> _AttnLinearQuant:
    layer_q = projection_quant(qspec, plan)
    cat_q = layer_q.for_category(category)
    w_fmt, a_fmt = layer_q.format_for(category).strip().lower(), cat_q.activation_format.strip().lower()
    if w_fmt in _FLOAT_FORMATS:
        return _attn_quant_from_token(act_dtype.value, act_dtype=act_dtype, qc=qc)
    if w_fmt in {DTypeCode.INT8, QuantPreset.W8A16} and a_fmt in {DTypeCode.BF16, DtypeAlias.BFLOAT16, DTypeCode.FP16, DtypeAlias.FLOAT16}:
        return _attn_quant_from_token("w8a16", act_dtype=act_dtype, qc=qc)
    s_fmt = cat_q.execution_weight_scale_format().strip().lower()
    is_e8m0 = s_fmt in {DtypeAlias.E8M0, DTypeCode.FP8_E8M0, DtypeAlias.UE8M0}
    if w_fmt in {QuantPreset.MXFP4, DtypeAlias.MX_FP4, DTypeCode.FP4_E2M1, DtypeAlias.FP4}:
        if not qc.supports_a5_mxfp_composite:
            return _attn_quant_from_token(act_dtype.value, act_dtype=act_dtype, qc=qc)
        a_dt = DTypeCode.FP4_E2M1 if a_fmt in {DTypeCode.FP4_E2M1, QuantPreset.MXFP4, DtypeAlias.MX_FP4, DtypeAlias.FP4} else DTypeCode.FP8_E4M3
        return _AttnLinearQuant(DTypeCode.FP4_E2M1, "dynamic_mx_quant", a_dt, Slot.of(DTypeCode.FP8_E8M0), Slot.of(DTypeCode.FP8_E8M0), "ND" if a_dt == DTypeCode.FP4_E2M1 else "NZ", "mx_fp4")
    if w_fmt in {QuantPreset.MXFP8, DtypeAlias.MX_FP8} or (w_fmt in {DtypeAlias.FP8, DTypeCode.FP8_E4M3, DtypeAlias.FP8_E4M3FN} and is_e8m0):
        return _attn_quant_from_token("mxfp8", act_dtype=act_dtype, qc=qc)
    if w_fmt in _W8A8_QUANT_TOKENS and a_fmt in (_W8A8_QUANT_TOKENS | {QuantPreset.UNSET}):
        meta: Literal["scale_only", "scale_offset"] = "scale_only" if cat_q.execution_int8_weight_metadata() == Int8WeightMetadata.SCALE_ONLY.value else "scale_offset"
        ws_dt = DTypeCode.FP16 if s_fmt in {DTypeCode.FP16, DtypeAlias.FLOAT16} else (DTypeCode.FP32 if s_fmt in {DTypeCode.FP32, DtypeAlias.FLOAT32} else act_dtype)
        return _AttnLinearQuant(DTypeCode.INT8, "dynamic_quant", DTypeCode.INT8, Slot.of(DTypeCode.FP32), Slot.of(ws_dt), "ND", "w8a8", meta)
    if w_fmt in {DTypeCode.INT4, QuantPreset.W4A8} and a_fmt in {DTypeCode.INT8, QuantPreset.W4A8}:
        return _attn_quant_from_token("w4a8", act_dtype=act_dtype, qc=qc)
    if w_fmt in {DtypeAlias.FP8, DTypeCode.FP8_E4M3, DtypeAlias.FP8_E4M3FN} and a_fmt in {DtypeAlias.FP8, DTypeCode.FP8_E4M3, DtypeAlias.FP8_E4M3FN, QuantPreset.UNSET}:
        return _attn_quant_from_token("fp8", act_dtype=act_dtype, qc=qc)
    return _attn_quant_from_token(act_dtype.value, act_dtype=act_dtype, qc=qc)


def _has_explicit_category_rule(qspec: QuantSpec, plan: LayerPlan, category: str) -> bool:
    parent = category.split(".", 1)[0]
    if category in qspec.exclusions or parent in qspec.exclusions:
        return True
    if any(str(k) in {category, parent} for k, _ in qspec.category_overrides):
        return True
    return projection_quant(qspec, plan).format_for(category).strip().lower() != qspec.weight_format.strip().lower()


def _resolve_attn_quant(rctx: ReplicaBuildContext, plan: LayerPlan, category: str = "attn.qkv") -> _AttnLinearQuant:
    qc = rctx.scenario.stack_policy_bundle.quant_cache
    opt_method = rctx.scenario.quant.quant_method.strip().lower()
    if is_set(rctx.scenario.spec.opt.quant) and opt_method in _FLOAT_FORMATS:
        return _attn_quant_from_token(rctx.act_dtype.value, act_dtype=rctx.act_dtype, qc=qc)
    if rctx.scenario.model_spec.quant.present and _has_explicit_category_rule(
        rctx.scenario.model_spec.quant.value, plan, category,
    ):
        return _attn_quant_from_qspec(
            rctx.scenario.model_spec.quant.value, plan, category=category, act_dtype=rctx.act_dtype, qc=qc,
        )
    if rctx.model.quant.present and _has_explicit_category_rule(rctx.model.quant.value, plan, category):
        return _attn_quant_from_qspec(
            rctx.model.quant.value, plan, category=category, act_dtype=rctx.act_dtype, qc=qc,
        )
    if is_set(rctx.scenario.spec.opt.quant) and opt_method not in {QuantPreset.UNSET, QuantPreset.NONE, QuantPreset.AUTO}:
        curated = match_curated_quant_spec(rctx.model.name, opt_method, Projection.GQA)
        if curated.present:
            return _attn_quant_from_qspec(curated.value, plan, category=category, act_dtype=rctx.act_dtype, qc=qc)
        rec = lookup_quant_recipe(opt_method, native_dtype=rctx.act_dtype.value)
        if rec.found:
            return _attn_quant_from_qspec(rec.value.spec, plan, category=category, act_dtype=rctx.act_dtype, qc=qc)
        return _attn_quant_from_token(opt_method, act_dtype=rctx.act_dtype, qc=qc)
    if rctx.model.quant.present:
        return _attn_quant_from_qspec(rctx.model.quant.value, plan, category=category, act_dtype=rctx.act_dtype, qc=qc)
    if rctx.scenario.model_spec.quant.present:
        return _attn_quant_from_qspec(
            rctx.scenario.model_spec.quant.value, plan, category=category, act_dtype=rctx.act_dtype, qc=qc,
        )
    if opt_method not in {QuantPreset.UNSET, QuantPreset.NONE, QuantPreset.AUTO}:
        return _attn_quant_from_token(opt_method, act_dtype=rctx.act_dtype, qc=qc)
    return _attn_quant_from_token(rctx.act_dtype.value, act_dtype=rctx.act_dtype, qc=qc)


def _resolve_gqa_kv_quant(rctx: ReplicaBuildContext, plan: LayerPlan) -> tuple[GqaFaQuantMode, DTypeCode]:
    scen_kv = rctx.scenario.quant.kv_cache_dtype.strip().lower()
    if scen_kv in _MXFP8_QFA_TOKENS:
        return "mxfp8_qfa", DTypeCode.FP8_E4M3
    if not is_set(rctx.scenario.spec.opt.kv_cache_dtype) or scen_kv in {QuantPreset.UNSET, QuantPreset.NONE, QuantPreset.AUTO, DtypeAlias.FP8, DTypeCode.FP8_E4M3, DtypeAlias.FP8_E4M3FN}:
        for qslot in (rctx.model.quant, rctx.scenario.model_spec.quant):
            if not qslot.present:
                continue
            qspec = qslot.value
            kv_tag = next((v for k, v in reversed(qspec.source) if k == QuantSource.KV_CACHE_TAG), "")
            layer_kv = apply_layer_quant_override(qspec, plan).kv_dtype.strip().lower()
            if kv_tag == _MXFP8_KV_TAG or layer_kv in _MXFP8_QFA_TOKENS:
                return "mxfp8_qfa", DTypeCode.FP8_E4M3
            if (not is_set(rctx.scenario.spec.opt.kv_cache_dtype) or scen_kv in {QuantPreset.UNSET, QuantPreset.NONE, QuantPreset.AUTO}) and layer_kv in {DTypeCode.INT8, DtypeAlias.C8}:
                return "int8_c8", DTypeCode.INT8
    if rctx.kv_dtype == DTypeCode.INT8 or scen_kv in {DTypeCode.INT8, DtypeAlias.C8}:
        return "int8_c8", DTypeCode.INT8
    return "none", rctx.kv_dtype


def _build_attn_quant_contract(qplan: _AttnLinearQuant, output_dtype: DTypeCode, rows: int, cols: int) -> OpQuantContract:
    sig = f"{qplan.linear_method}:{qplan.quant_act_dtype.value}x{qplan.weight_dtype.value}->{output_dtype.value}"
    epilogue: Slot[MatrixEpilogueContract] = EMPTY_SLOT
    int8_meta: Slot[Literal["scale_only", "scale_offset"]] = EMPTY_SLOT
    if qplan.linear_method == LinearMethod.W8A16.value:
        int8_meta = Slot.of("scale_offset")
    if qplan.linear_method == LinearMethod.W8A8.value and output_dtype in {DTypeCode.BF16, DTypeCode.FP16}:
        int8_meta = Slot.of(qplan.int8_meta)
        meta_cols = 1 if qplan.int8_meta == Int8WeightMetadata.SCALE_ONLY.value else 2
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
        weight_scale_shape=Slot.of((cols,)) if qplan.linear_method == LinearMethod.W8A16.value else EMPTY_SLOT,
        activation_scale_format=Slot.of(qplan.act_scale_dtype.value) if qplan.act_scale_dtype.present else EMPTY_SLOT,
        weight_layout=Slot.of(qplan.weight_layout), linear_method=Slot.of(qplan.linear_method),
        precision_abi_signature=Slot.of(sig), int8_weight_metadata=int8_meta, matrix_epilogue=epilogue,
    )


def _expand_phase_data_deps(data_deps: tuple[str, ...], phase_attn_ids: tuple[str, ...]) -> tuple[str, ...]:
    if len(phase_attn_ids) <= 1 or phase_attn_ids[0] not in data_deps:
        return data_deps
    primary_id = phase_attn_ids[0]
    seen: set[str] = set()
    out: list[str] = []
    for d in data_deps:
        for dep in (phase_attn_ids if d == primary_id else (d,)):
            if dep not in seen:
                seen.add(dep)
                out.append(dep)
    return tuple(out)


def _emit_attn_linear(
    em: _GqaEmitter, x: TensorValue, *, weight_shape: tuple[int, int], qplan: _AttnLinearQuant,
    output_dtype: DTypeCode, name: str, linear_role: Slot[OpFamilyId] = EMPTY_SLOT,
    packed_projection_slices: tuple[PackedProjectionSlice, ...] = (),
    phase_attn_ids: tuple[str, ...] = (),
    pre_quant_in: TensorValue | None = None,
    has_bias: bool = False,
    weight: Slot[TensorValue] = EMPTY_SLOT,
) -> TensorValue:
    builder, cap = em.builder, em.capture
    rows, cols = x.layout.shape[0], weight_shape[0]
    matmul_in = pre_quant_in if pre_quant_in is not None else x
    if pre_quant_in is None and qplan.act_quant_kind != ActivationQuant.NONE.value:
        q_name = f"{name}_quant"
        q_pair = (
            builder.dynamic_mx_quant(x, dtype=qplan.quant_act_dtype, scale_dtype=DTypeCode.FP8_E8M0, name=q_name)
            if qplan.act_quant_kind == ActivationQuant.DYNAMIC_MX_QUANT.value
            else builder.dynamic_quant(x, dtype=qplan.quant_act_dtype, scale_dtype=qplan.act_scale_dtype.value, name=q_name)
        )
        em.flush(
            customize=(lambda n: replace(n, capture=cap)) if cap.present else None,
        )
        matmul_in = q_pair.payload

    # AscendW8A16LinearMethod transposes the checkpoint weight once on load.
    # Activation quantization is independent of the runtime weight ABI.
    weight_only = qplan.linear_method == LinearMethod.W8A16.value
    quantized = qplan.linear_method != LinearMethod.DENSE.value
    if weight_only and (pre_quant_in is not None or matmul_in.dtype != qplan.quant_act_dtype):
        raise ModelingError(f"w8a16_activation_mismatch:{name}:{matmul_in.dtype.value}")
    runtime_shape = (weight_shape[1], cols) if weight_only else weight_shape
    out = builder.matmul(
        matmul_in, weight_shape=runtime_shape, transpose_b=not weight_only, has_bias=has_bias,
        weight=Slot.of(builder.reshape(weight.value, runtime_shape)) if weight.present else EMPTY_SLOT,
        output_dtype=Slot.of(output_dtype) if quantized else EMPTY_SLOT,
        weight_dtype=Slot.of(qplan.weight_dtype) if quantized else EMPTY_SLOT,
        compute_dtype=Slot.of(qplan.quant_act_dtype) if quantized else EMPTY_SLOT,
        name=name, capture=cap,
    )

    def _finish_gemm(node: SsaOpSpec) -> SsaOpSpec:
        low = replace(node.execution.lowering, linear_role=linear_role) if linear_role.present else node.execution.lowering
        ports = node.ports
        if ports.affine_realizations:
            in_names = {g.port.value for g in ports.tensor_inputs}
            fixed = tuple(replace(r, operand_port="") if r.operand_port and r.port_name in in_names else r for r in ports.affine_realizations)
            if fixed != ports.affine_realizations:
                ports = replace(ports, affine_realizations=fixed)
        if packed_projection_slices:
            ports = replace(ports, packed_projection_slices=(*ports.packed_projection_slices, *packed_projection_slices))
        quant_c = node.quant
        lat = replace(node.logical_attrs, linear_role=linear_role) if linear_role.present else node.logical_attrs
        pw = node.execution.pointwise
        if has_bias:
            lat = replace(lat, has_bias=Slot.of(True))
            pw = replace(pw, bias=Slot.of(True))
        if quantized:
            quant_c = _build_attn_quant_contract(qplan, output_dtype, rows, cols)
            lat = replace(lat, weight_dtype=Slot.of(qplan.weight_dtype))
        return replace(
            node,
            data_deps=_expand_phase_data_deps(node.data_deps, phase_attn_ids),
            logical_attrs=lat,
            ports=ports,
            quant=quant_c,
            execution=replace(node.execution, lowering=low, pointwise=pw),
            capture=cap if cap.present else node.capture,
        )

    em.flush(customize=_finish_gemm)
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
    q_gate_sep = bool(plan.q_output_gate and plan.q_gate_projection == QkvProjection.SEPARATE)
    q_gate_hw = bool(plan.q_output_gate and plan.q_output_gate_kind == QkvProjection.HEADWISE)

    fa_quant_mode, eff_kv_dtype = _resolve_gqa_kv_quant(rctx, plan)
    is_fresh_prefill = rctx.step.phase == StepKind.PREFILL.value and all(c == 0 for c in rctx.context_lens)
    kv_store_layout: GqaKvStoreLayout = "PA_NZ" if fa_quant_mode == AttentionQuant.INT8_C8.value else "ND"
    kv_attn_layout: GqaKvAttnLayout = (
        "TND" if is_fresh_prefill and fa_quant_mode != AttentionQuant.MXFP8_QFA.value
        else "PA_NZ" if fa_quant_mode in {AttentionQuant.INT8_C8, AttentionQuant.MXFP8_QFA}
        else "PA_BBND"
    )

    indexer_mode: GqaIndexerMode = "none"
    if plan.indexer:
        is_region = (
            plan.indexer_kind == IndexerMode.REGION_CSA.value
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
        if indexer_mode == IndexerMode.BLOCK_MSA.value
        else raw_index_heads
    )
    family: GqaFamilyKind = (
        "stepfun" if q_gate_sep or indexer_mode == IndexerMode.REGION_CSA.value or fa_quant_mode == AttentionQuant.MXFP8_QFA.value
        else "swa_csa2" if plan.window > 0 and plan.indexer
        else "gemma4" if nt.has_sandwich_norm or plan.k_eq_v or nt.has_v_norm or owner_id >= 0
        else "minimax" if nt.qk_norm_full_hidden or indexer_mode == IndexerMode.BLOCK_MSA.value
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
    if plan.activation_kind != FfnActivation.SWIGLUOAI:
        return False
    norm = NormalizationFacts.from_model(model)
    return norm.weight_offset == 1.0 and norm.multiply_before_output_cast


def _uses_minimax_sparse_prepare(ctx: LayerBuildContext, traits: GqaLayerTraits) -> bool:
    """Return True when block-MSA QK-Norm + RoPE + KV/Index cache fuse into ``_minimax_qknorm_rope_cache_kernel``."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    rows = rctx.active_tokens
    return (
        traits.indexer_mode == IndexerMode.BLOCK_MSA.value
        and _uses_gemma_swigluoai_norm(rctx.model, plan)
        and not traits.is_shared_kv_consumer
        and rctx.scenario.parallel.dcp == 1
        and rctx.scenario.parallel.pcp == 1
        and rctx.scenario.stack_policy_bundle.attention.supports_block_msa_prepare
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
    if plan.q_output_gate and plan.q_gate_projection != QkvProjection.SEPARATE:
        return True
    rope = model.lowering_hints.rope_parameters
    return model.vision.present or model.mrope_section.present or (
        rope.present and (rope.value.mrope_section.present or rope.value.mrope_interleaved)
    )


def _mrope_section_dims(model: ModelSpec) -> tuple[int, ...]:
    rope = model.lowering_hints.rope_parameters
    section = rope.value.mrope_section if rope.present and rope.value.mrope_section.present else model.mrope_section
    return tuple(dim for dim in section.value_or(()) if dim > 0)


def _is_pure_full_rope_gqa_model(model: ModelSpec) -> bool:
    """Return True when every layer is pure full-RoPE GQA with QK-norm and without v_norm/q_output_gate."""
    if NormalizationFacts.from_model(model).v_norm:
        return False
    plans = model.layer_plans
    return bool(plans) and all(
        p.attention == LayerAttention.GQA
        and p.qk_norm
        and not p.v_norm
        and not p.q_output_gate
        and int(p.qk_nope_head_dim or 0) == 0
        and int(p.qk_rope_head_dim or 0) > 0
        for p in plans
    )


def _select_qkv_norm_rope_mode(ctx: LayerBuildContext, traits: GqaLayerTraits, norm_traits: NormTraits) -> QkvRopeMode:
    """Resolve QKV-norm + RoPE fusion via ``ResolvedScenario.stack_policy_bundle.attention``."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    attn_policy = rctx.scenario.stack_policy_bundle.attention
    return QkvRopeMode(attn_policy.select_qkv_norm_rope_mode(
        attn_policy,
        QkvNormRopeContext(
            has_qk_norm=traits.has_qk_norm,
            is_shared_kv_consumer=traits.is_shared_kv_consumer,
            k_eq_v=traits.k_eq_v,
            has_v_norm=traits.has_v_norm,
            qk_norm_full_hidden=norm_traits.qk_norm_full_hidden,
            gemma_swigluoai_norm=_uses_gemma_swigluoai_norm(rctx.model, plan),
            mrope_qkv_kernel=_uses_mrope_qkv_kernel(rctx.model, plan),
            pure_full_rope_gqa=_is_pure_full_rope_gqa_model(rctx.model),
            torch_compile=rctx.scenario.capture.torch_compile,
        ),
    ))


def _uses_gbsa_attention(ctx: LayerBuildContext, traits: GqaLayerTraits) -> bool:
    """Return True when sparse GQA dispatches ``aclnnGenericBlockSparseAttention``."""
    if not traits.gbsa_eligible:
        return False
    if traits.indexer_mode in {IndexerMode.BLOCK_MSA, IndexerMode.REGION_CSA}:
        return True
    if traits.indexer_mode == IndexerMode.QSA_POOLED.value:
        rctx = ctx.replica_ctx
        if rctx.step.phase != StepKind.PREFILL.value:
            return True
        return any(
            kv > _QSA_FIA_MAX_LOGICAL_KV_LENGTH and (kv - q) >= _QSA_FIA_MAX_LOGICAL_KV_LENGTH
            for q, kv in zip(rctx.q_lens, rctx.seq_lens, strict=True)
        )
    return False


@dataclass(frozen=True, slots=True)
class BlockMsaGeometry:
    """Uniform decode metadata key, scoped to a single replica and step."""

    stage: int
    tokens: int
    query_heads: int
    kv_heads: int
    head_size: int
    topk: int
    query_len: int
    block_size: int
    kv_dtype: DTypeCode


BlockMsaMetadata: TypeAlias = dict[BlockMsaGeometry, TensorValue]


def _decode_metadata_key(
    ctx: LayerBuildContext, traits: GqaLayerTraits, tokens: int, topk: int,
) -> BlockMsaGeometry | None:
    rctx = ctx.replica_ctx
    if (
        traits.indexer_mode != IndexerMode.BLOCK_MSA.value or not rctx.scenario.stack_policy_bundle.attention.supports_block_msa_prepare
        or rctx.step.phase != StepKind.DECODE.value or not rctx.q_lens or len(set(rctx.q_lens)) != 1
    ):
        return None
    return BlockMsaGeometry(
        ctx.stage, tokens, traits.local_q_heads, traits.local_kv_heads, traits.head_dim, topk,
        rctx.q_lens[0], traits.candidate_block_size, traits.kv_dtype,
    )


def _needs_gbsa_metadata(ctx: LayerBuildContext, traits: GqaLayerTraits) -> bool:
    """Return True when sparse GQA requires per-layer AI_CPU ``GenericBlockSparseAttentionMetadata``."""
    if not traits.gbsa_eligible:
        return False
    rctx = ctx.replica_ctx
    phase = rctx.step.phase
    attn_policy = rctx.scenario.stack_policy_bundle.attention
    if traits.indexer_mode in {IndexerMode.REGION_CSA, IndexerMode.BLOCK_MSA}:
        return True
    if traits.indexer_mode != IndexerMode.QSA_POOLED.value:
        return False
    if phase == StepKind.PREFILL.value:
        return any(
            kv > _QSA_FIA_MAX_LOGICAL_KV_LENGTH and (kv - q) >= _QSA_FIA_MAX_LOGICAL_KV_LENGTH
            for q, kv in zip(rctx.q_lens, rctx.seq_lens, strict=True)
        )
    is_uniform_qsa_decode = (
        attn_policy.allows_optional_fusions
        and phase in {StepKind.DECODE, StepKind.DRAFT_DECODE, StepKind.VERIFY}
        and len(set(rctx.q_lens)) <= 1
    )
    return not is_uniform_qsa_decode


def _emit_gbsa_metadata(
    em: _GqaEmitter, ctx: LayerBuildContext, traits: GqaLayerTraits,
    sparse_indices: TensorValue, score_op_id: str, *, tokens: int, sel_topk: int, explain: ExplainAccumulator,
) -> TensorValue:
    builder, rctx, cap = em.builder, ctx.replica_ctx, em.capture
    symbol = SymbolName(cann_symbols.GenericBlockSparseAttentionMetadata)
    is_region = traits.is_region
    is_block_msa = traits.is_block_msa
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
    low = OpLoweringContract(
        kernel=Slot.of(symbol), native_kind=Slot.of(symbol), execution_core=Slot.of("aicpu"),
        invocation_class=Slot.of("aicpu"), metadata_call=Slot.of(call),
        metadata_batch=Slot.of(max(1, len(rctx.q_lens))),
    )
    ex_at = OpAttentionContract(
        heads=Slot.of(traits.local_q_heads), head_dim=Slot.of(traits.head_dim),
        sel_topk=Slot.of(sel_topk), region_csa=Slot.of(False),
    )
    em.flush(customize=lambda node: replace(node, execution=replace(node.execution, lowering=low, attention=ex_at)))
    meta_id = f"{ctx.prefix}.gbsa_metadata"
    explain.add_node(f"op:{meta_id}", "logical_op", f"L{ctx.layer_idx} AI_CPU GBSA metadata", (("index_topk", str(sel_topk)),))
    explain.link("policy:model_structure", f"op:{meta_id}", "emits_gbsa_metadata")
    return meta_val


def _append_control_deps(node: SsaOpSpec, dep_ids: tuple[str, ...]) -> SsaOpSpec:
    added = tuple(d for d in dep_ids if d and d != node.op_id and d not in node.data_deps and d not in node.control_deps)
    if not added:
        return node
    existing = node.ports.control_edges.value_or(())
    seen = {edge.predecessor.value for edge in existing}
    new_edges = (*existing, *(ControlEdgeRecord(NodeId(d)) for d in added if d not in seen))
    return replace(node, control_deps=(*node.control_deps, *added), ports=replace(node.ports, control_edges=Slot.of(new_edges)))


@dataclass(frozen=True, slots=True)
class _IndexProjection:
    """Projected sparse query, cache update and auxiliary score operands."""

    query: TensorValue
    key: TensorValue
    store_inputs: tuple[tuple[PortName, TensorValue], ...]
    score_inputs: tuple[tuple[PortName, TensorValue], ...]
    z_dependency: Slot[TensorValue]
    cache_dtype: DTypeCode
    summary_rows: int
    tail_rows: int


def _project_index_inputs(
    em: _GqaEmitter, traits: GqaLayerTraits, normed: TensorValue, *, tokens: int,
    positions: TensorValue | None, pre_idx_q: TensorValue | None, pre_idx_k: TensorValue | None,
) -> _IndexProjection:
    """Reuse fused MiniMax QK, or emit the QSA, region or standalone projections."""
    ctx = em.ctx
    builder, rctx, cap = em.builder, ctx.replica_ctx, em.capture
    plan = ctx.plan
    hidden = rctx.model.hidden_size
    idx_h, idx_d = traits.index_heads, traits.index_dim
    is_region = traits.is_region
    is_block_msa = traits.is_block_msa
    is_qsa = traits.is_qsa
    policy_bundle = rctx.scenario.stack_policy_bundle
    supports_fp8_region = policy_bundle.quant_cache.supports_fp8_kv_and_compute
    is_a5_region = is_region and supports_fp8_region
    region_dt = DTypeCode.FP8_E4M3 if is_a5_region else rctx.index_dtype

    extra_score_inputs: list[tuple[PortName, TensorValue]] = []
    idx_z_dep: TensorValue | None = None
    region_summary_rows = 0
    region_tail_rows = 0
    if pre_idx_q is not None and pre_idx_k is not None:
        idx_q_in, idx_k_in = pre_idx_q, pre_idx_k
        store_extra_inputs: tuple[tuple[PortName, TensorValue], ...] = ()
    else:
        wq_qplan = _resolve_attn_quant(rctx, plan, "indexer" if is_block_msa else "indexer.wq")
        wk_qplan = wq_qplan if is_block_msa else _resolve_attn_quant(rctx, plan, "indexer.wk")
        shared_idx_q_pair = None
        if is_region and wq_qplan.act_quant_kind != ActivationQuant.NONE.value:
            q_name = "index_wq_quant"
            shared_idx_q_pair = (
                builder.dynamic_mx_quant(normed, dtype=wq_qplan.quant_act_dtype, scale_dtype=DTypeCode.FP8_E8M0, name=q_name)
                if wq_qplan.act_quant_kind == ActivationQuant.DYNAMIC_MX_QUANT.value
                else builder.dynamic_quant(normed, dtype=wq_qplan.quant_act_dtype, scale_dtype=wq_qplan.act_scale_dtype.value, name=q_name)
            )
            em.flush(customize=(lambda n: replace(n, capture=cap)) if cap.present else None)

        def _emit_idx_proj(cols: int, proj_name: str, qplan: _AttnLinearQuant) -> TensorValue:
            shared_in = shared_idx_q_pair.payload if (shared_idx_q_pair is not None and qplan == wq_qplan) else None
            return _emit_attn_linear(
                em, normed, weight_shape=(cols, hidden), qplan=qplan, output_dtype=rctx.act_dtype,
                name=proj_name, pre_quant_in=shared_in,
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
            em.flush()
        else:
            idx_q_in = _emit_idx_proj(idx_h * idx_d, "index_wq", wq_qplan)
            idx_k_in = _emit_idx_proj(idx_d, "index_wk", wk_qplan)

        store_extra_inputs = ()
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
            em.flush()
            if is_a5_region:
                (idx_w_fp32,) = builder.native_vector(
                    ((PortName("x"), idx_w),), family=make_op_family("cast"),
                    output_dtype=Slot.of(DTypeCode.FP32), name="index_weights_fp32", capture=cap,
                )
                em.flush()
                if region_dt != rctx.act_dtype:
                    (idx_q_in,) = builder.native_vector(
                        ((PortName("x"), idx_q_rot),), family=make_op_family("quantize"),
                        output_dtype=Slot.of(region_dt), name="index_q_quant",
                        accepts_strided=True, capture=cap,
                    )
                    em.flush(customize=(lambda n: replace(n, capture=cap)) if cap.present else None)
                else:
                    idx_q_in = idx_q_rot
                idx_k_in, idx_z_dep = idx_k_rot, None
                store_extra_inputs = ((PortName("z"), idx_z),)
                extra_score_inputs.append((PortName("weights"), idx_w_fp32))
            else:
                idx_q_in, idx_k_in, idx_z_dep = builder.reshape(idx_q_rot, (tokens, idx_h * idx_d)), idx_k_rot, idx_z
                em.flush()
                extra_score_inputs.append((PortName("weights"), idx_w))
            region_sz = max(1, traits.index_kpool)
            region_summary_rows = max(1, ceil(tokens / region_sz))
            region_tail_rows = min(tokens, max(1, len(rctx.q_lens)) * region_sz)
    return _IndexProjection(
        idx_q_in, idx_k_in, store_extra_inputs, tuple(extra_score_inputs),
        Slot.of(idx_z_dep) if idx_z_dep is not None else EMPTY_SLOT, region_dt, region_summary_rows, region_tail_rows,
    )


def _bind_region_store(
    patched: SsaOpSpec, rctx: ReplicaBuildContext, traits: GqaLayerTraits, projection: _IndexProjection,
) -> SsaOpSpec:
    """Bind the FP8 region summaries and uncompressed tail to one cache update."""
    region_dt = projection.cache_dtype
    region_summary_rows, region_tail_rows = projection.summary_rows, projection.tail_rows
    region_sz = max(1, traits.index_kpool)
    low = replace(
        patched.execution.lowering, semantic_family=Slot.of(OpFamilyId("indexer_quant_cache")),
        native_kind=EMPTY_SLOT, native_source=Slot.of(_REGION_SUMMARY_SOURCE),
    )
    at = replace(
        patched.execution.attention, region_csa=Slot.of(True), kv_block_size=Slot.of(region_sz),
        valid_store_rows=Slot.of(region_summary_rows), tail_rows=Slot.of(region_tail_rows),
    )
    mem = OpMemoryContract(read_pipe=Slot.of("aiv"), slot_table_bytes=Slot.of(float(region_summary_rows * 8)))
    q_c = replace(patched.quant, input_format=Slot.of(rctx.act_dtype), output_format=Slot.of(region_dt), payload_dtype=Slot.of(region_dt))
    log_outs = tuple(
        replace(t, dtype=region_dt, logical_bytes=int(round(t.logical_bytes * dtype_bytes(region_dt.value) / max(1e-9, dtype_bytes(t.dtype.value)))))
        for t in patched.logical_outputs
    )
    p_outs = tuple(replace(g, dtype=Slot.of(region_dt)) for g in patched.ports.tensor_outputs)
    lat = replace(patched.logical_attrs, cache_store_kind=Slot.of("region_summary_dual"))
    return replace(
        patched, semantic_kind="indexer_quant_cache", quant=q_c,
        logical_attrs=lat, logical_outputs=log_outs,
        ports=replace(patched.ports, kv_ports=(), tensor_outputs=p_outs),
        execution=replace(patched.execution, lowering=low, attention=at, memory=mem),
    )


def _store_index_keys(
    em: _GqaEmitter, traits: GqaLayerTraits, projection: _IndexProjection, tokens: int,
) -> TensorValue:
    """Advance the index state, separating raw and pooled QSA rows when required."""
    ctx, builder, cap = em.ctx, em.builder, em.capture
    plan, rctx = ctx.plan, ctx.replica_ctx
    policy_bundle = rctx.scenario.stack_policy_bundle
    idx_d, region_dt = traits.index_dim, projection.cache_dtype
    idx_k_in, store_extra_inputs = projection.key, projection.store_inputs
    is_a5_region = traits.is_region and policy_bundle.quant_cache.supports_fp8_kv_and_compute
    dsa_state_id = StateHandleId(f"{ctx.prefix}.dsa_index")
    builder.declare_state(dsa_state_id, "dsa_index", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
    idx_pool_id = BufferName(f"{ctx.prefix}.dsa_index_pool")
    dsa_alias = builder.advance_state_alias(dsa_state_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(idx_pool_id))
    aliases = [dsa_alias]
    store_planes_list: list[StateObligationPlane] = ["dsa_index"]
    conv_alias = None
    if traits.index_kpool > 1 and traits.index_kpool_compress:
        conv_state_id = StateHandleId(f"{ctx.prefix}.index_pool_tail")
        builder.declare_state(conv_state_id, "conv", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
        conv_alias = builder.advance_state_alias(conv_state_id, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(BufferName(f"{ctx.prefix}.index_pool_tail")))
        aliases.append(conv_alias)
        store_planes_list.append("conv")
    store_planes = tuple(store_planes_list)

    idx_write_geom = paged_kv_four_layer_geometry(
        seq_lens=rctx.q_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.kernel_block_size,
        kv_heads=1, head_dim=idx_d, dtype=region_dt,
        access_mode="write", pool_id=Slot.of(idx_pool_id),
    )
    is_qsa_bf16_idx = (
        traits.is_qsa
        and traits.kv_dtype == DTypeCode.BF16
        and rctx.act_dtype == DTypeCode.BF16
        and traits.fa_quant_mode != AttentionQuant.MXFP8_QFA.value
    )
    qsa_split_idx = is_qsa_bf16_idx and policy_bundle.attention.supports_qsa_split_kv_store
    if qsa_split_idx:
        qsa_idx_sym = SymbolName("_store_qsa_rows_kernel")
        ratio = max(1, int(plan.compress_ratio or 4))
        idx_width = max(1, idx_d)
        live_views = tuple(v for v in rctx.views if not v.padding)
        raw_rows = max(1, sum(min(max(0, int(v.q_len)), 2 * ratio) for v in live_views)) if live_views else max(1, tokens)
        comp_rows = sum(max(0, (int(v.context) + max(0, int(v.q_len))) // ratio - int(v.context) // ratio) for v in live_views)
        raw_shape = (raw_rows, 1, idx_width)
        comp_shape = (max(tokens, comp_rows, 1), 1, idx_width)
        raw_aliases = (conv_alias,) if conv_alias is not None else ()
        raw_planes: tuple[StateObligationPlane, ...] = ("conv",) if raw_aliases else ()
        idx_planes: tuple[StateObligationPlane, ...] = ("dsa_index",)

        def _specialize_qsa_idx(node: SsaOpSpec, *, planes: tuple[StateObligationPlane, ...], out_spec: TensorSpec) -> SsaOpSpec:
            s_ex = replace(
                node.execution,
                lowering=replace(node.execution.lowering, native_kind=Slot.of(qsa_idx_sym)),
                attention=replace(
                    node.execution.attention, cache_kind=EMPTY_SLOT, kv_plane_count=EMPTY_SLOT,
                    compress_ratio=Slot.of(ratio), tail_rows=Slot.of(raw_rows), valid_store_rows=Slot.of(comp_rows),
                ),
            )
            return replace(
                node, semantic_kind="kv_cache_write",
                logical_outputs=(out_spec,),
                logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(qsa_idx_sym), cache_kind=EMPTY_SLOT, state_obligation_planes=planes),
                execution=s_ex, capture=cap if cap.present else node.capture,
            )

        raw_idx_stored = builder.cache_store(
            idx_k_in, kind="cache_store", cache_kind=Slot.of("index_store"), kv_plane_count=Slot.of(1), kv_layout="ND",
            extra_inputs=store_extra_inputs, port_geometries=(),
            state_aliases=raw_aliases, name="index_cache_store_raw", accepts_strided=True, capture=cap,
        )
        em.flush(customize=lambda node: _specialize_qsa_idx(
            node, planes=raw_planes, out_spec=TensorSpec("output", raw_shape, DTypeCode.BF16, raw_rows * idx_width * 2),
        ))
        idx_stored = builder.cache_store(
            idx_k_in, kind="cache_store", cache_kind=Slot.of("index_store"), kv_plane_count=Slot.of(1), kv_layout="ND",
            extra_inputs=store_extra_inputs,
            port_geometries=(PortFourLayerGeometry(PortName("index_cache"), "inout", idx_write_geom),),
            state_aliases=(dsa_alias,), control_deps=(NodeId(raw_idx_stored.producer),),
            name="index_cache_store", accepts_strided=True, capture=cap,
        )
        em.flush(customize=lambda node: _specialize_qsa_idx(
            node, planes=idx_planes, out_spec=TensorSpec("output", comp_shape, DTypeCode.BF16, comp_shape[0] * idx_width * 2),
        ))
    else:
        idx_stored = builder.cache_store(
            idx_k_in, kind="cache_store", cache_kind=Slot.of("index_store"), kv_plane_count=Slot.of(1), kv_layout="ND",
            extra_inputs=store_extra_inputs,
            port_geometries=(PortFourLayerGeometry(PortName("index_cache"), "inout", idx_write_geom),),
            state_aliases=tuple(aliases), name="index_cache_store", accepts_strided=True, capture=cap,
        )

        def _specialize_idx_store(node: SsaOpSpec) -> SsaOpSpec:
            patched = replace(
                node,
                logical_attrs=replace(node.logical_attrs, state_obligation_planes=store_planes),
                capture=cap if cap.present else node.capture,
            )
            if is_qsa_bf16_idx:
                qsa_idx_sym = SymbolName("_store_qsa_rows_kernel")
                ratio = max(1, int(plan.compress_ratio or 4))
                live_views = tuple(v for v in rctx.views if not v.padding)
                raw_rows = max(1, sum(min(max(0, int(v.q_len)), 2 * ratio) for v in live_views)) if live_views else max(1, tokens)
                comp_rows = sum(max(0, (int(v.context) + max(0, int(v.q_len))) // ratio - int(v.context) // ratio) for v in live_views)
                s_ex = replace(
                    patched.execution,
                    lowering=replace(patched.execution.lowering, native_kind=Slot.of(qsa_idx_sym)),
                    attention=replace(
                        patched.execution.attention, cache_kind=EMPTY_SLOT, kv_plane_count=EMPTY_SLOT,
                        compress_ratio=Slot.of(ratio), tail_rows=Slot.of(raw_rows), valid_store_rows=Slot.of(comp_rows),
                    ),
                )
                return replace(
                    patched, semantic_kind="kv_cache_write",
                    logical_attrs=replace(patched.logical_attrs, native_kind=Slot.of(qsa_idx_sym), cache_kind=EMPTY_SLOT),
                    execution=s_ex,
                )
            if is_a5_region:
                return _bind_region_store(patched, rctx, traits, projection)
            return patched
        em.flush(customize=_specialize_idx_store)
    return idx_stored


def _score_index_rows(
    em: _GqaEmitter, traits: GqaLayerTraits, projection: _IndexProjection, idx_stored: TensorValue,
    pre_store_dep: TensorValue | None, tokens: int, explain: ExplainAccumulator,
) -> tuple[TensorValue, int, int]:
    """Score the committed keys, respecting any fused store's control dependency."""
    ctx, builder, cap = em.ctx, em.builder, em.capture
    rctx, plan = ctx.replica_ctx, ctx.plan
    idx_h, idx_d, idx_q_in = traits.index_heads, traits.index_dim, projection.query
    region_dt = projection.cache_dtype
    is_region, is_qsa, is_block_msa = traits.is_region, traits.is_qsa, traits.is_block_msa
    supports_fp8_region = rctx.scenario.stack_policy_bundle.quant_cache.supports_fp8_kv_and_compute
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
    score_stem = "index_scores" if traits.indexer_mode in {IndexerMode.REGION_CSA, IndexerMode.BLOCK_MSA, IndexerMode.QSA_POOLED} else "indexer"
    score_q_in = (
        builder.reshape(idx_q_in, (tokens, idx_h, idx_d))
        if is_block_msa and len(idx_q_in.layout.shape) == 2
        else idx_q_in
    )
    em.flush()
    sparse_indices = builder.sparse_indexer(
        score_q_in, idx_stored, kind="indexer", spec=idx_spec, output_dtype=Slot.of(DTypeCode.INT32),
        msa_head_major=is_block_msa, extra_inputs=projection.score_inputs,
        name=score_stem, accepts_strided=True, capture=cap,
    )
    if projection.z_dependency.present:
        builder.add_control_dep(sparse_indices, projection.z_dependency.value)
    if pre_store_dep is not None:
        builder.add_control_dep(sparse_indices, pre_store_dep)
    score_op_id = f"{ctx.prefix}.{score_stem}"

    def _specialize_score_node(node: SsaOpSpec) -> SsaOpSpec:
        base_k = node.execution.kernels.value if node.execution.kernels.present else KernelExecutionDeclarations()
        eff_sel_k = sel_topk or traits.index_topk
        if is_block_msa:
            idx_dt = Slot.of(rctx.index_dtype)
            msa_call = NativeCallDeclaration(
                abi_id=Slot.of(cann_symbols.MsaIndexScore),
                native_kinds=(cann_symbols.MsaIndexScore,),
                inputs=(
                    TensorGeometry(PortName("q"), idx_dt, Slot.of((tokens, idx_h, idx_d))),
                    TensorGeometry(PortName("k"), idx_dt, Slot.of((tokens, 1, idx_d))),
                ),
                outputs=(
                    TensorGeometry(PortName("scores"), Slot.of(DTypeCode.INT32), Slot.of((idx_h, tokens, eff_sel_k))),
                ),
            )
            low = replace(
                node.execution.lowering, native_kind=Slot.of(SymbolName(cann_symbols.MsaIndexScore)),
                implementation=Slot.of("ascendc"), native_implementation=Slot.of(msa_call),
            )
            k_decl = replace(base_k, indexer_kind=Slot.of("msa_block_score"), score_dtype=Slot.of(DTypeCode.FP32))
            q_c = replace(node.quant, output_dtype=Slot.of(DTypeCode.INT32), selection_output_dtype=Slot.of(DTypeCode.INT32))
            return replace(node, quant=q_c, execution=replace(node.execution, lowering=low, kernels=Slot.of(k_decl)), capture=cap if cap.present else node.capture)
        if is_qsa:
            q_sh = (tokens, idx_h, idx_d)
            q_lay = TensorLayoutDeclaration(shape=Slot.of(q_sh), storage_shape=Slot.of(q_sh), format="ND")
            q_in_ports = (
                (replace(node.ports.tensor_inputs[0], shape=Slot.of(q_sh), layout=Slot.of(q_lay)), *node.ports.tensor_inputs[1:])
                if node.ports.tensor_inputs else node.ports.tensor_inputs
            )
            low = replace(node.execution.lowering, native_kind=Slot.of(SymbolName(cann_symbols.LightningIndexerV2)))
            at = replace(
                node.execution.attention, sel_topk=Slot.of(eff_sel_k), compress_ratio=Slot.of(max(1, traits.index_kpool)),
                query_rows=Slot.of(tokens), heads=Slot.of(idx_h), head_dim=Slot.of(idx_d),
            )
            k_decl = replace(base_k, indexer_kind=Slot.of("qsa_lightning_indexer_v2"))
            q_c = replace(node.quant, selection_output_dtype=Slot.of(DTypeCode.INT32))
            return replace(
                node, quant=q_c, ports=replace(node.ports, tensor_inputs=q_in_ports),
                logical_attrs=replace(node.logical_attrs, source_views=()),
                execution=replace(node.execution, lowering=low, attention=at, kernels=Slot.of(k_decl)),
                capture=cap if cap.present else node.capture,
            )
        if is_region:
            native_region_ok = supports_fp8_region
            low = replace(
                node.execution.lowering,
                native_kind=Slot.of(SymbolName("npu_indexer_region_score")) if native_region_ok else EMPTY_SLOT,
            )
            at = replace(
                node.execution.attention, region_csa=Slot.of(True), sel_topk=Slot.of(eff_sel_k),
                query_rows=Slot.of(tokens), heads=Slot.of(idx_h), head_dim=Slot.of(idx_d),
            )
            k_decl = replace(base_k, indexer_kind=Slot.of("region_csa_score"))
            q_c = replace(
                node.quant, selection_output_dtype=Slot.of(DTypeCode.INT32),
                output_format=Slot.of(DTypeCode.INT32) if native_region_ok else node.quant.output_format,
            )
            log_ins = tuple(
                replace(t, dtype=region_dt, logical_bytes=int(round(t.logical_bytes * dtype_bytes(region_dt.value) / max(1e-9, dtype_bytes(t.dtype.value)))))
                if i == 1 and native_region_ok else t
                for i, t in enumerate(node.logical_inputs)
            )
            p_ins = tuple(replace(g, dtype=Slot.of(region_dt)) if i == 1 and native_region_ok else g for i, g in enumerate(node.ports.tensor_inputs))
            deps, prods = node.data_deps, node.input_producers
            if native_region_ok and len(log_ins) == 3 and len(deps) == 3:
                log_ins = (log_ins[0], log_ins[2], log_ins[1])
                deps = (deps[0], deps[2], deps[1])
                if len(p_ins) == 3:
                    p_ins = (p_ins[0], p_ins[2], p_ins[1])
                if len(prods) == 3:
                    prods = (prods[0], (1, prods[2][1], prods[2][2]), (2, prods[1][1], prods[1][2]))
            return replace(
                node, quant=q_c, data_deps=deps, input_producers=prods, logical_inputs=log_ins,
                ports=replace(node.ports, tensor_inputs=p_ins),
                execution=replace(node.execution, lowering=low, attention=at, kernels=Slot.of(k_decl)),
                capture=cap if cap.present else node.capture,
            )
        return replace(node, capture=cap) if cap.present else node

    em.flush(customize=_specialize_score_node)
    explain.add_node(f"op:{score_op_id}", "logical_op", f"L{ctx.layer_idx} sparse indexer ({traits.indexer_mode})", (("indexer_mode", traits.indexer_mode), ("index_topk", str(sel_topk)), ("index_heads", str(idx_h))))
    explain.link("policy:model_structure", f"op:{score_op_id}", "emits_sparse_indexer")
    return sparse_indices, sel_topk, idx_ratio


def _emit_sparse_indexer(
    em: _GqaEmitter, ctx: LayerBuildContext, traits: GqaLayerTraits, normed: TensorValue, *,
    tokens: int, positions: TensorValue | None, explain: ExplainAccumulator,
    pre_idx_q: TensorValue | None = None, pre_idx_k: TensorValue | None = None,
    pre_store_dep: TensorValue | None = None, block_metadata: BlockMsaMetadata,
) -> _IndexerResult:
    """Build the index projection, store, scores and optional GBSA metadata in order."""
    builder, cap = em.builder, em.capture
    projection = _project_index_inputs(
        em, traits, normed, tokens=tokens, positions=positions, pre_idx_q=pre_idx_q, pre_idx_k=pre_idx_k,
    )
    idx_stored = (
        pre_idx_k if pre_store_dep is not None and pre_idx_k is not None
        else _store_index_keys(em, traits, projection, tokens)
    )
    sparse_indices, sel_topk, idx_ratio = _score_index_rows(
        em, traits, projection, idx_stored, pre_store_dep, tokens, explain,
    )
    if traits.is_qsa:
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
        pack_sym = SymbolName(_PACK_QSA_INDICES_KERNEL)
        em.flush(customize=lambda node: replace(
            node,
            quant=replace(node.quant, input_format=Slot.of(DTypeCode.INT32), output_format=Slot.of(DTypeCode.INT32), selection_output_dtype=Slot.of(DTypeCode.INT32)),
            logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(pack_sym)),
            execution=replace(
                node.execution,
                lowering=replace(node.execution.lowering, semantic_family=Slot.of(OpFamilyId("elementwise")), native_kind=Slot.of(pack_sym)),
                attention=replace(node.execution.attention, compress_ratio=Slot.of(idx_ratio), sel_topk=Slot.of(sel_topk or traits.index_topk)),
            ),
        ))

    meta_val: TensorValue | None = None
    if _needs_gbsa_metadata(ctx, traits):
        key = _decode_metadata_key(ctx, traits, tokens, sel_topk)
        if key is not None and key in block_metadata:
            meta_val = block_metadata[key]
        if meta_val is None:
            meta_val = _emit_gbsa_metadata(
                em, ctx, traits, sparse_indices, sparse_indices.producer,
                tokens=tokens, sel_topk=sel_topk, explain=explain,
            )
            if key is not None:
                block_metadata[key] = meta_val
    return _IndexerResult(sparse_indices, meta_val, sel_topk)


def _emit_q_output_gate(
    em: _GqaEmitter, ctx: LayerBuildContext, traits: GqaLayerTraits, attn_out_2d: TensorValue, *,
    tokens: int, normed: TensorValue, packed_gate_flat: TensorValue | None, explain: ExplainAccumulator,
    gate_qplan: _AttnLinearQuant, phase_attn_ids: tuple[str, ...] = (),
) -> TensorValue:
    """Emit separate headwise (``g_proj``) or packed-Q output gate before ``o_proj``."""
    builder, rctx, cap = em.builder, ctx.replica_ctx, em.capture
    hidden, act_dt = rctx.model.hidden_size, attn_out_2d.dtype
    if traits.q_gate_separate:
        gate_cols = traits.local_q_heads if traits.q_gate_headwise else traits.q_cols
        g_proj = _emit_attn_linear(em, normed, weight_shape=(gate_cols, hidden), qplan=gate_qplan, output_dtype=rctx.act_dtype, name="g_proj")
        g_sig = builder.vector_ssa(terms=(VectorTermBinding("gate_sig", "unary", "sigmoid", ("x",), (tokens, gate_cols), g_proj.dtype),), inputs=((PortName("x"), g_proj),), family=make_op_family("sigmoid"), name="g_sigmoid", capture=cap)
        mul_shape: tuple[int, ...] = (tokens, traits.local_q_heads, traits.v_head_dim) if traits.q_gate_headwise else attn_out_2d.layout.shape
        gate_in_shape: tuple[int, ...] = (tokens, traits.local_q_heads, 1) if traits.q_gate_headwise else attn_out_2d.layout.shape
        mul_call = NativeCallDeclaration(
            abi_id=Slot.of(cann_symbols.Mul), native_kinds=("Mul",),
            inputs=(TensorGeometry(PortName("x1"), Slot.of(act_dt), Slot.of(mul_shape)), TensorGeometry(PortName("x2"), Slot.of(act_dt), Slot.of(gate_in_shape))),
            outputs=(TensorGeometry(PortName("y"), Slot.of(act_dt), Slot.of(mul_shape)),),
        )
        (gated_raw,) = builder.native_vector(((PortName("x1"), attn_out_2d), (PortName("x2"), g_sig)), family=make_op_family("multiply"), output_dtype=Slot.of(act_dt), native_call=Slot.of(mul_call), name="output_gate", accepts_strided=True, capture=cap)
        em.flush(customize=lambda node: replace(
            node,
            data_deps=_expand_phase_data_deps(node.data_deps, phase_attn_ids) if node.op_id == f"{ctx.prefix}.output_gate" else node.data_deps,
            execution=replace(
                node.execution,
                lowering=replace(node.execution.lowering, aclnn_symbol=Slot.of(SymbolName(cann_symbols.Mul)), native_kinds=(SymbolName("Mul"),))
                if node.op_id == f"{ctx.prefix}.output_gate" else node.execution.lowering,
            ),
        ))
        gated = builder.reshape(gated_raw, attn_out_2d.layout.shape) if gated_raw.layout.shape != attn_out_2d.layout.shape else gated_raw
        em.flush()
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
    em.flush(customize=lambda node: replace(
        node,
        data_deps=_expand_phase_data_deps(node.data_deps, phase_attn_ids) if node.op_id == f"{ctx.prefix}.output_gate" else node.data_deps,
        execution=replace(
            node.execution,
            lowering=replace(node.execution.lowering, aclnn_symbol=Slot.of(SymbolName(cann_symbols.Mul)), native_kinds=(SymbolName("Mul"),))
            if node.op_id == f"{ctx.prefix}.output_gate" else node.execution.lowering,
        ),
    ))
    return gated


@dataclass(frozen=True, slots=True)
class _QkvProjOutputs:
    q_3d: TensorValue
    k_3d: TensorValue | None
    v_3d: TensorValue | None
    q_flat: TensorValue
    k_flat: TensorValue | None
    packed_gate_flat: TensorValue | None
    qkv_packed: TensorValue | None
    qkv_slice_views: dict[str, TensorValue] | None
    v_slice_view: TensorValue | None
    fused_idx_q: TensorValue | None
    fused_idx_k: TensorValue | None


@dataclass(frozen=True, slots=True)
class _NormRopeOutputs:
    q_rot: TensorValue
    k_rot: TensorValue | None
    v_normed: TensorValue | None
    kv_stored: TensorValue | None
    pre_idx_q: TensorValue | None
    pre_idx_k: TensorValue | None
    pre_idx_stored: TensorValue | None
    k_pool_name: BufferName | None = None
    v_pool_name: BufferName | None = None


def _emit_qkv_projections(
    em: _GqaEmitter, ctx: LayerBuildContext, traits: GqaLayerTraits, normed: TensorValue, *,
    tokens: int, hidden: int, qkv_qplan: _AttnLinearQuant, packed_gate_mult: int,
    fuse_block_msa_idx: bool, indexer_qplan: _AttnLinearQuant | None,
) -> _QkvProjOutputs:
    builder, rctx = em.builder, ctx.replica_ctx
    qkv_role = Slot.of(OpFamilyId("gqa.qkv"))
    has_bias = ctx.plan.architecture == GQA_WITH_QKV_BIAS
    if traits.is_shared_kv_consumer:
        q_proj_out = _emit_attn_linear(
            em, normed, weight_shape=(traits.q_cols * packed_gate_mult, hidden), qplan=qkv_qplan,
            output_dtype=rctx.act_dtype, name="q_proj", linear_role=qkv_role, has_bias=has_bias,
        )
        q_flat = builder.narrow(q_proj_out, axis=1, start=0, length=traits.q_cols) if packed_gate_mult > 1 else q_proj_out
        packed_gate_flat = builder.narrow(q_proj_out, axis=1, start=traits.q_cols, length=traits.q_cols) if packed_gate_mult > 1 else None
        q_3d = builder.reshape(q_flat, (tokens, traits.local_q_heads, traits.head_dim))
        em.flush()
        return _QkvProjOutputs(q_3d, None, None, q_flat, None, packed_gate_flat, None, None, None, None, None)

    base_qkv_cols = traits.q_cols * packed_gate_mult + traits.k_cols + (0 if traits.k_eq_v else traits.v_cols)
    idx_q_cols = traits.index_heads * traits.index_dim if fuse_block_msa_idx else 0
    idx_k_cols = traits.index_dim if fuse_block_msa_idx else 0
    qkv_cols = base_qkv_cols + idx_q_cols + idx_k_cols
    qkv_packed_slices: tuple[PackedProjectionSlice, ...] = (
        (
            PackedProjectionSlice(PortName("index_query"), IntSpan(0, tokens), IntSpan(base_qkv_cols, base_qkv_cols + idx_q_cols)),
            PackedProjectionSlice(PortName("index_key"), IntSpan(0, tokens), IntSpan(base_qkv_cols + idx_q_cols, qkv_cols)),
        )
        if fuse_block_msa_idx else ()
    )
    qkv = _emit_attn_linear(
        em, normed, weight_shape=(qkv_cols, hidden), qplan=qkv_qplan, output_dtype=rctx.act_dtype,
        name="qkv", linear_role=qkv_role, packed_projection_slices=qkv_packed_slices, has_bias=has_bias,
    )
    fused_idx_q: TensorValue | None = None
    fused_idx_k: TensorValue | None = None
    if indexer_qplan is not None:
        index_source, offset = qkv, base_qkv_cols
        if not fuse_block_msa_idx:
            # Mixed checkpoints store a second packed Q/K matrix. Its two
            # slices alias that projection even when it has its own quantizer.
            idx_q_cols, idx_k_cols = traits.index_heads * traits.index_dim, traits.index_dim
            width = idx_q_cols + idx_k_cols
            offset = 0
            index_source = _emit_attn_linear(
                em, normed, weight_shape=(width, hidden), qplan=indexer_qplan,
                output_dtype=rctx.act_dtype, name="index_qk",
                packed_projection_slices=(
                    PackedProjectionSlice(PortName("index_query"), IntSpan(0, tokens), IntSpan(0, idx_q_cols)),
                    PackedProjectionSlice(PortName("index_key"), IntSpan(0, tokens), IntSpan(idx_q_cols, width)),
                ),
            )
        index_producer = Slot.of(NodeId(index_source.producer))
        idx_q_narrow = builder.narrow(index_source, axis=1, start=offset, length=idx_q_cols)
        idx_k_narrow = builder.narrow(index_source, axis=1, start=offset + idx_q_cols, length=idx_k_cols)
        em.flush()
        (fused_idx_q,) = builder.native_vector(
            ((PortName("x"), idx_q_narrow),), family=make_op_family("view"),
            output_dtype=Slot.of(index_source.dtype),
            output_layout=Slot.of(TensorLayout.contiguous((tokens, traits.index_heads, traits.index_dim))),
            name="index_wq", accepts_strided=True,
        )
        (fused_idx_k,) = builder.native_vector(
            ((PortName("x"), idx_k_narrow),), family=make_op_family("view"),
            output_dtype=Slot.of(index_source.dtype),
            output_layout=Slot.of(TensorLayout.contiguous((tokens, traits.index_dim))),
            name="index_wk", accepts_strided=True,
        )
        em.flush(customize=lambda n: replace(
            n, ports=replace(n.ports, alias_of=index_producer, materialized=Slot.of(False)),
        ) if n.semantic_kind == OpKind.VIEW.value else n)

    q_flat = builder.narrow(qkv, axis=1, start=0, length=traits.q_cols)
    packed_gate_flat = builder.narrow(qkv, axis=1, start=traits.q_cols, length=traits.q_cols) if packed_gate_mult > 1 else None
    k_start = traits.q_cols * packed_gate_mult
    k_flat = builder.narrow(qkv, axis=1, start=k_start, length=traits.k_cols)
    q_3d = builder.reshape(q_flat, (tokens, traits.local_q_heads, traits.head_dim))
    k_3d = builder.reshape(k_flat, (tokens, traits.local_kv_heads, traits.head_dim))
    if traits.k_eq_v:
        v_flat, v_3d = k_flat, k_3d
    else:
        v_flat = builder.narrow(qkv, axis=1, start=k_start + traits.k_cols, length=traits.v_cols)
        v_3d = builder.reshape(v_flat, (tokens, traits.local_kv_heads, traits.v_head_dim))
    em.flush()
    qkv_slice_views = {"query": q_flat, "key": k_flat, "value": v_flat} if traits.has_v_norm else None
    v_slice_view = v_flat if traits.has_v_norm else None
    return _QkvProjOutputs(
        q_3d, k_3d, v_3d, q_flat, k_flat, packed_gate_flat, qkv, qkv_slice_views, v_slice_view,
        fused_idx_q, fused_idx_k,
    )


def _emit_minimax_prepare_qk_rope(
    em: _GqaEmitter, ctx: LayerBuildContext, traits: GqaLayerTraits,
    qkv_out: _QkvProjOutputs, *, tokens: int,
) -> _NormRopeOutputs:
    """Emit MiniMax fused QK-norm + RoPE + KV/indexer store prepare kernel."""
    builder, rctx, cap = em.builder, ctx.replica_ctx, em.capture
    assert qkv_out.qkv_packed is not None
    pre_idx_q, idx_k = qkv_out.fused_idx_q, qkv_out.fused_idx_k
    if pre_idx_q is None or idx_k is None:
        raise ModelingError("minimax_prepare_requires_indexer_projection")
    idx_d = traits.index_dim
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
    packed_width = qkv_out.qkv_packed.layout.shape[-1]
    minimax_prepare_call = NativeCallDeclaration(
        abi_id=Slot.of(_MINIMAX_SPARSE_PREPARE), source=Slot.of(_MINIMAX_SPARSE_PREPARE_SOURCE),
        native_kinds=(_MINIMAX_SPARSE_PREPARE,), query_rows=Slot.of(tokens),
        inputs=(
            TensorGeometry(PortName("packed"), dtype=Slot.of(bf16), shape=Slot.of((tokens, packed_width)), producer=Slot.of(NodeId(qkv_out.qkv_packed.producer))),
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
    prep_outs = builder.native_vector(
        ((PortName("packed"), qkv_out.qkv_packed), (PortName("index_key"), idx_k)),
        family=make_op_family("rotary"), output_dtype=Slot.of(bf16),
        native_call=Slot.of(minimax_prepare_call),
        name="rope", accepts_strided=True, capture=cap,
    )
    sym = SymbolName(_MINIMAX_SPARSE_PREPARE)
    em.flush(customize=lambda node: replace(
        node, semantic_kind="rotary",
        logical_attrs=replace(
            node.logical_attrs, head_dim=Slot.of(traits.head_dim), qk_rope_head_dim=Slot.of(traits.rope_dim),
            native_kind=Slot.of(sym), state_obligation_planes=("kv_k", "kv_v", "dsa_index"),
        ),
        semantics=Slot.of(RotaryPositionalSemantics("neox_1d", traits.rope_dim, (), "cached_cos_sin_index")),
        port_geometries=rope_port_geoms, state_aliases=(k_alias, v_alias, dsa_alias),
        execution=replace(
            node.execution,
            lowering=replace(node.execution.lowering, kernel=Slot.of(sym), native_kind=Slot.of(sym), native_implementation=Slot.of(minimax_prepare_call)),
            attention=replace(node.execution.attention, rotary_dim=Slot.of(traits.rope_dim), head_dim=Slot.of(traits.head_dim)),
        ),
    ))
    return _NormRopeOutputs(prep_outs[0], None, None, None, pre_idx_q, idx_k, prep_outs[1], k_pool_name, v_pool_name)


def _emit_fused_split_qkv_rope(
    em: _GqaEmitter, ctx: LayerBuildContext, traits: GqaLayerTraits,
    qkv_out: _QkvProjOutputs, *, tokens: int, fused_split_qkv_mrope: bool,
) -> _NormRopeOutputs:
    """Emit fused split-QKV QK-norm + 1D/3D RoPE kernel."""
    builder, rctx, cap = em.builder, ctx.replica_ctx, em.capture
    attn_policy = rctx.scenario.stack_policy_bundle.attention
    assert qkv_out.qkv_packed is not None
    gamma_ctrls: list[str] = []
    norm_policy = rctx.scenario.stack_policy_bundle.sp_norm
    mrope_shift = fused_split_qkv_mrope and (
        norm_policy.mrope_qk_gamma_shift_always or (norm_policy.supports_static_act_quant_a3_pass and rctx.model.vision.present)
    )
    if em.norm_ctx.traits.is_gemma_unit_offset and (em.norm_ctx.traits.standalone_gemma_rmsnorm or mrope_shift):
        for sfx in ("q", "k"):
            shift_id, _ = emit_gamma_shift(
                em.norm_ctx, traits.head_dim, rctx.act_dtype, stem=f"rope.{sfx}_norm", prefix=ctx.prefix,
                capture=cap, after=Slot.of(NodeId(qkv_out.qkv_packed.producer)) if mrope_shift else EMPTY_SLOT,
            )
            gamma_ctrls.append(shift_id)
        em.flush()
    sincos_geom = rotary_sincos_four_layer_geometry(
        tokens=tokens, rope_dim=traits.rope_dim, dtype=rctx.act_dtype,
        max_positions=Slot.of(rctx.scenario.capacity.max_model_len),
        pool_id=Slot.of(BufferName(f"{ctx.prefix}.rope_sincos_pool")),
    )
    split_sym = (
        _SPLIT_QKV_MROPE_KERNEL
        if fused_split_qkv_mrope
        else (_SPLIT_QKV_SIMT_KERNEL if attn_policy.split_qkv_rope_flavor == QkvSplit.SIMT.value else _SPLIT_QKV_1D_KERNEL)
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
        ((PortName("in_qkv"), qkv_out.qkv_packed),),
        family=make_op_family("rotary"), output_dtype=Slot.of(act_dt),
        native_call=Slot.of(split_call),
        name="rope", accepts_strided=True, capture=cap,
    )
    for predecessor in gamma_ctrls:
        builder.add_control_dep(q_rot, NodeId(predecessor))
    sym = SymbolName(split_sym)
    split_sem = (
        RotaryPositionalSemantics("mrope_3d", traits.rope_dim, _mrope_section_dims(rctx.model), "cached_cos_sin_index")
        if fused_split_qkv_mrope
        else RotaryPositionalSemantics("neox_1d", traits.rope_dim, (), "cached_cos_sin_index")
    )
    em.flush(customize=lambda node: replace(
        node, semantic_kind="rotary",
        logical_attrs=replace(node.logical_attrs, head_dim=Slot.of(traits.head_dim), qk_rope_head_dim=Slot.of(traits.rope_dim)),
        semantics=Slot.of(split_sem),
        port_geometries=rope_port_geoms,
        execution=replace(
            node.execution,
            lowering=replace(node.execution.lowering, kernel=Slot.of(sym), native_kind=Slot.of(sym)),
            pointwise=replace(node.execution.pointwise, norm_eps=Slot.of(rctx.model.norm_eps), reduction_width=Slot.of(traits.head_dim), norm_has_weight=Slot.of(True)),
            attention=replace(node.execution.attention, rotary_dim=Slot.of(traits.rope_dim), head_dim=Slot.of(traits.head_dim)),
        ),
    ))
    return _NormRopeOutputs(q_rot, k_rot, v_normed, None, qkv_out.fused_idx_q, qkv_out.fused_idx_k, None)


def _emit_qk_norm_and_rope(
    em: _GqaEmitter, ctx: LayerBuildContext, traits: GqaLayerTraits,
    qkv_out: _QkvProjOutputs, *, tokens: int,
    rope_sincos: tuple[TensorValue, TensorValue] | None, positions: TensorValue | None,
    use_minimax_prepare: bool, fused_global_rope: bool, fused_split_qkv_rope: bool,
    fused_split_qkv_mrope: bool, triton_text_rope: bool,
) -> _NormRopeOutputs:
    if use_minimax_prepare:
        return _emit_minimax_prepare_qk_rope(
            em, ctx, traits, qkv_out, tokens=tokens,
        )
    if fused_split_qkv_rope or fused_split_qkv_mrope:
        return _emit_fused_split_qkv_rope(
            em, ctx, traits, qkv_out, tokens=tokens, fused_split_qkv_mrope=fused_split_qkv_mrope,
        )
    builder, rctx, cap = em.builder, ctx.replica_ctx, em.capture
    pre_idx_q, pre_idx_k = qkv_out.fused_idx_q, qkv_out.fused_idx_k

    defer_v_norm = bool(traits.has_v_norm and not traits.is_shared_kv_consumer and qkv_out.v_3d is not None)
    q_normed, k_normed, v_normed = emit_qk_norm(
        em.norm_ctx, qkv_out.q_3d, qkv_out.k_3d, layer_idx=ctx.layer_idx, prefix=ctx.prefix, v_3d=qkv_out.v_3d,
        qkv_packed=qkv_out.qkv_packed, shared_kv=traits.is_shared_kv_consumer,
        emit_v_norm_op=not defer_v_norm, fuse_full_hidden_into_rope=fused_global_rope,
        qkv_slice_views=qkv_out.qkv_slice_views,
    )
    unfused_qk_realizations: dict[str, AffinePortRealization] = {}
    if qkv_out.qkv_packed is not None and traits.has_qk_norm and not traits.has_v_norm and not traits.is_shared_kv_consumer and not fused_global_rope:
        q_view = qkv_out.q_3d if traits.local_q_heads > 1 else qkv_out.q_flat
        if q_view.layout.elements > 0 and q_view.layout.storage_shape:
            unfused_qk_realizations[f"{ctx.prefix}.q_norm"] = build_affine_realization(q_view, PortName("query"), shared_temporary=f"{ctx.prefix}.q_slice")
        k_view = qkv_out.k_3d if (qkv_out.k_3d is not None and traits.local_kv_heads > 1) else qkv_out.k_flat
        if k_view is not None and k_view.layout.elements > 0 and k_view.layout.storage_shape:
            unfused_qk_realizations[f"{ctx.prefix}.k_norm"] = build_affine_realization(k_view, PortName("key"), shared_temporary=f"{ctx.prefix}.k_slice")

    def _specialize_unfused_qk(node: SsaOpSpec) -> SsaOpSpec:
        if node.op_id not in unfused_qk_realizations:
            return node
        real = unfused_qk_realizations[node.op_id]
        ports = replace(node.ports, affine_realizations=(real,)) if not node.ports.affine_realizations else node.ports
        low, lat = node.execution.lowering, node.logical_attrs
        if not low.native_kind.present:
            rms_sym = Slot.of(SymbolName("RmsNorm"))
            low = replace(low, native_kind=rms_sym)
            lat = replace(lat, native_kind=rms_sym)
        return replace(node, ports=ports, logical_attrs=lat, execution=replace(node.execution, lowering=low))

    em.flush(customize=_specialize_unfused_qk if unfused_qk_realizations else None)

    if fused_global_rope and em.norm_ctx.qk_local_stats.present and em.norm_ctx.qk_stats_ready.present:
        assert k_normed is not None
        rope_in = ((PortName("query"), q_normed), (PortName("key"), k_normed), (PortName("stats"), em.norm_ctx.qk_stats_ready.value))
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
        sym = SymbolName(_GLOBAL_RMSNORM_ROPE_KERNEL)
        em.flush(customize=lambda node: replace(
            node,
            logical_attrs=replace(node.logical_attrs, qk_rope_head_dim=Slot.of(traits.rope_dim)),
            execution=replace(
                node.execution,
                lowering=replace(node.execution.lowering, kernel=Slot.of(sym), native_kind=Slot.of(sym)),
                pointwise=replace(node.execution.pointwise, norm_eps=Slot.of(rctx.model.norm_eps)),
                attention=replace(node.execution.attention, rotary_dim=Slot.of(traits.rope_dim), head_dim=Slot.of(traits.head_dim)),
            ),
        ))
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
            em.flush()
        elif triton_text_rope or traits.has_v_norm:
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
                native_call=Slot.of(triton_call), name="rope", accepts_strided=True, capture=cap,
            )
            sym = SymbolName(_TRITON_ROPE_KERNEL)
            # The out-of-place caller clones both full heads before rotating in
            # place. Keep the original ports to distinguish DMA from a lowered copy.
            clone = rctx.scenario.stack_policy_bundle.attention.clone_triton_rope_inputs
            em.flush(customize=lambda node: replace(
                node, semantic_kind="rotary",
                logical_attrs=replace(
                    node.logical_attrs, head_dim=Slot.of(traits.head_dim), qk_rope_head_dim=Slot.of(traits.rope_dim),
                    materialization_reason=Slot.of("clone") if clone else EMPTY_SLOT,
                    source_views=node.ports.tensor_inputs if clone else (),
                ),
                semantics=Slot.of(RotaryPositionalSemantics("neox_1d", traits.rope_dim, (), "cached_cos_sin_index")),
                port_geometries=rope_ports,
                execution=replace(
                    node.execution,
                    lowering=replace(node.execution.lowering, kernel=Slot.of(sym), native_kind=Slot.of(sym)),
                    attention=replace(node.execution.attention, rotary_dim=Slot.of(traits.rope_dim), head_dim=Slot.of(traits.head_dim)),
                ),
            ))
        else:
            rope_extra = _resolve_rope_inputs(builder, ctx, rope_sincos=rope_sincos, positions=positions)
            q_rot, k_rot = builder.rotary(q_normed, k_normed, mode="apply_qk", rope_dim=traits.rope_dim, extra_inputs=rope_extra, port_geometries=rope_ports, name="rope")
            em.flush()

    if defer_v_norm and qkv_out.v_3d is not None:
        v_normed = emit_v_norm(em.norm_ctx, qkv_out.v_3d, layer_idx=ctx.layer_idx, prefix=ctx.prefix, slice_view=qkv_out.v_slice_view)
        em.flush()

    return _NormRopeOutputs(q_rot, k_rot, v_normed, None, pre_idx_q, pre_idx_k, None)


def _emit_mxfp8_kv_quant_prep(
    em: _GqaEmitter, ctx: LayerBuildContext, k_store_in: TensorValue, v_store_in: TensorValue,
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """Emit dynamic MXFP8 key/value quantization prep prior to cache store."""
    builder, cap = em.builder, em.capture
    k_pair = emit_quant_activation(
        em.norm_ctx, k_store_in, layer_idx=ctx.layer_idx, role="k_mxfp8_quant",
        prefix=ctx.prefix, policy=QuantActivationPolicy.dynamic_mxfp8(),
    )
    em.flush(customize=(lambda n: replace(n, capture=cap)) if cap.present else None)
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
    (v_quant,) = builder.native_vector(
        ((PortName("x"), v_scaled),), family=make_op_family("cast"),
        output_dtype=Slot.of(DTypeCode.FP8_E4M3), name="v_mxfp8_quant",
        accepts_strided=True, capture=cap,
    )
    em.flush()
    return k_pair.payload, v_quant, k_pair.scale


def _emit_mxfp8_k_scale_scatter(
    em: _GqaEmitter, rctx: ReplicaBuildContext, traits: GqaLayerTraits, k_mx_scale: TensorValue, *, tokens: int,
) -> TensorValue:
    """Emit MXFP8 key-scale scatter store alongside paged KV cache writes."""
    builder, cap = em.builder, em.capture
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

    def _specialize_k_scale_scatter(node: SsaOpSpec) -> SsaOpSpec:
        out_shape = node.logical_outputs[0].shape if node.logical_outputs else (rctx.active_tokens, traits.local_kv_heads, max(1, traits.head_dim // _MXFP8_GROUP_SIZE))
        sc_bytes = node.logical_outputs[0].logical_bytes if node.logical_outputs else max(1, rctx.active_tokens)
        idx_rows = max(1, rctx.active_tokens)
        upd_port = TensorPortContract("updates", "ND", DTypeCode.UINT8, out_shape, out_shape, sc_bytes, sc_bytes)
        var_port = TensorPortContract("var", "ND", DTypeCode.UINT8, out_shape, out_shape, sc_bytes, sc_bytes)
        idx_port = TensorPortContract("indices", "ND", DTypeCode.INT64, (idx_rows,), (idx_rows,), idx_rows * 8, idx_rows * 8)
        vec_sem = VectorSemantics(
            inputs=((PortName("updates"), upd_port), (PortName("indices"), idx_port)),
            terms=(VectorTermBinding("var", "indexed_move", "scatter", ("updates", "indices"), out_shape, DTypeCode.UINT8),),
            outputs=((PortName("var"), var_port),),
            independent_rows=idx_rows,
        )
        low = replace(node.execution.lowering, native_kind=Slot.of(SymbolName(_MXFP8_K_SCALE_SCATTER_KERNEL)), implementation=Slot.of(_MXFP8_K_SCALE_SCATTER_KERNEL))
        call_slot = node.execution.lowering.native_implementation
        ports = replace(node.ports, tensor_inputs=call_slot.value.inputs, tensor_outputs=call_slot.value.outputs) if call_slot.present else node.ports
        return replace(node, semantics=Slot.of(vec_sem), ports=ports, execution=replace(node.execution, lowering=low))

    em.flush(customize=_specialize_k_scale_scatter)
    return k_scale_scatter_val


def _emit_kv_store_stage(
    em: _GqaEmitter, ctx: LayerBuildContext, traits: GqaLayerTraits, nr: _NormRopeOutputs, *,
    tokens: int, shared_kv_sources: Mapping[int, SharedKvSource] | None, explain: ExplainAccumulator,
    use_minimax_prepare: bool,
) -> tuple[TensorValue | None, TensorValue | None, BufferName, BufferName]:
    builder, rctx, cap = em.builder, ctx.replica_ctx, em.capture
    attn_policy = rctx.scenario.stack_policy_bundle.attention
    if use_minimax_prepare:
        assert nr.k_pool_name is not None and nr.v_pool_name is not None
        return nr.kv_stored, None, nr.k_pool_name, nr.v_pool_name
    if traits.is_shared_kv_consumer:
        owner = traits.shared_kv_owner_layer
        shared_src = shared_kv_sources[owner] if shared_kv_sources is not None and owner in shared_kv_sources else None
        k_pool_name = shared_src.k_pool_id if shared_src is not None else BufferName(f"s{ctx.stage}.l{owner}.kv_k_pool")
        v_pool_name = shared_src.v_pool_id if shared_src is not None else BufferName(f"s{ctx.stage}.l{owner}.kv_v_pool")
        kv_stored = shared_src.kv_handle.value if (shared_src is not None and shared_src.kv_handle.present) else nr.kv_stored
        return kv_stored, None, k_pool_name, v_pool_name

    assert nr.k_rot is not None and nr.v_normed is not None
    k_store_in, v_store_in = nr.k_rot, nr.v_normed
    par = rctx.scenario.parallel
    if par.pcp > 1:
        cp_plan = plan_context_parallel(rctx.step, RankLatticeSpec(par.tp, par.dp, par.pp, par.pcp, par.dcp, par.ep, par.etp))
        if cp_plan.runs_kv_allgather:
            k_ag_nodes, k_store_in = emit_pcp_kv_allgather(
                k_store_in, cp_plan=cp_plan, layer_idx=ctx.layer_idx, prefix=ctx.prefix,
                stage=ctx.stage, role=rctx.role, requests=rctx.request_ids, replica=rctx.replica,
                capture_intent=rctx.capture_intent, capture=cap, name="kv_gather", explain=explain,
            )
            em.append_external(k_ag_nodes)
            if not traits.k_eq_v:
                v_ag_nodes, v_store_in = emit_pcp_kv_allgather(
                    v_store_in, cp_plan=cp_plan, layer_idx=ctx.layer_idx, prefix=ctx.prefix,
                    stage=ctx.stage, role=rctx.role, requests=rctx.request_ids, replica=rctx.replica,
                    capture_intent=rctx.capture_intent, capture=cap, name="value_gather", explain=explain,
                )
                em.append_external(v_ag_nodes)

    k_mx_scale: TensorValue | None = None
    if traits.fa_quant_mode == AttentionQuant.MXFP8_QFA.value:
        k_store_in, v_store_in, k_mx_scale = _emit_mxfp8_kv_quant_prep(em, ctx, k_store_in, v_store_in)

    kv_k_id, kv_v_id = StateHandleId(f"{ctx.prefix}.kv_k"), StateHandleId(f"{ctx.prefix}.kv_v")
    builder.declare_state(kv_k_id, "kv_k", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
    builder.declare_state(kv_v_id, "kv_v", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
    k_pool_name, v_pool_name = BufferName(f"{ctx.prefix}.kv_k_pool"), BufferName(f"{ctx.prefix}.kv_v_pool")
    k_alias = builder.advance_state_alias(kv_k_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(k_pool_name))
    v_alias = builder.advance_state_alias(kv_v_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(v_pool_name))
    kv_write_k = paged_kv_four_layer_geometry(seq_lens=rctx.q_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, kv_heads=traits.local_kv_heads, head_dim=traits.head_dim, dtype=traits.kv_dtype, access_mode="write", pool_id=Slot.of(k_pool_name))
    kv_write_v = paged_kv_four_layer_geometry(seq_lens=rctx.q_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, kv_heads=traits.local_kv_heads, head_dim=traits.v_head_dim, dtype=traits.kv_dtype, access_mode="write", pool_id=Slot.of(v_pool_name))
    v_store_realization = build_affine_realization(v_store_in, PortName("value")) if (not traits.k_eq_v and not v_store_in.layout.is_contiguous and v_store_in.layout.elements > 0) else None
    kv_ports = (
        KvPortGeometry(PortName("key"), traits.local_kv_heads, traits.head_dim, traits.kv_dtype),
        KvPortGeometry(PortName("value"), traits.local_kv_heads, traits.v_head_dim, traits.kv_dtype),
    )
    is_qsa_bf16_store = traits.indexer_mode == IndexerMode.QSA_POOLED.value and traits.kv_dtype == DTypeCode.BF16 and rctx.act_dtype == DTypeCode.BF16 and traits.fa_quant_mode != AttentionQuant.MXFP8_QFA.value
    qsa_store_sym = SymbolName("_store_qsa_rows_kernel")

    def _specialize_kv_store(
        node: SsaOpSpec, *, planes: tuple[StateObligationPlane, ...], ports_kv: tuple[KvPortGeometry, ...],
        realizations: tuple[AffinePortRealization, ...], out_spec: TensorSpec | None = None,
    ) -> SsaOpSpec:
        ex, lat = node.execution, node.logical_attrs
        if traits.fa_quant_mode in {AttentionQuant.INT8_C8, AttentionQuant.MXFP8_QFA}:
            ex = replace(ex, memory=replace(ex.memory, cache_source_residency=Slot.of("unresolved")))
        elif is_qsa_bf16_store:
            ex = replace(ex, lowering=replace(ex.lowering, native_kind=Slot.of(qsa_store_sym)))
            lat = replace(lat, native_kind=Slot.of(qsa_store_sym))
        store_ports = replace(node.ports, kv_ports=ports_kv)
        if realizations and not store_ports.affine_realizations:
            store_ports = replace(store_ports, affine_realizations=realizations)
        lat = replace(lat, state_obligation_planes=planes)
        return replace(
            node, logical_outputs=(out_spec,) if out_spec is not None else node.logical_outputs,
            logical_attrs=lat, ports=store_ports, execution=ex, capture=cap if cap.present else node.capture,
        )

    if is_qsa_bf16_store and attn_policy.supports_qsa_split_kv_store:
        k_shape = (max(1, tokens), traits.local_kv_heads, traits.head_dim)
        v_shape = (max(1, tokens), traits.local_kv_heads, traits.v_head_dim)
        k_stored = builder.cache_store(
            k_store_in, kind="cache_store", cache_kind=Slot.of("gqa"), kv_plane_count=Slot.of(1), kv_layout=traits.kv_store_layout,
            port_geometries=(PortFourLayerGeometry(PortName("kv_cache_k"), "inout", kv_write_k),),
            state_aliases=(k_alias,), name="kv_cache_store_k", accepts_strided=True, capture=cap,
        )
        em.flush(customize=lambda node: _specialize_kv_store(
            node, planes=("kv_k",), ports_kv=(kv_ports[0],), realizations=(),
            out_spec=TensorSpec("output", k_shape, DTypeCode.BF16, k_shape[0] * k_shape[1] * k_shape[2] * 2),
        ))
        kv_stored = builder.cache_store(
            v_store_in, kind="cache_store", cache_kind=Slot.of("gqa"), kv_plane_count=Slot.of(1), kv_layout=traits.kv_store_layout,
            port_geometries=(PortFourLayerGeometry(PortName("kv_cache_v"), "inout", kv_write_v),),
            state_aliases=(v_alias,), control_deps=(NodeId(k_stored.producer),),
            name="kv_cache_store", accepts_strided=True, capture=cap,
        )
        em.flush(customize=lambda node: _specialize_kv_store(
            node, planes=("kv_v",), ports_kv=(kv_ports[1],),
            realizations=(v_store_realization,) if v_store_realization is not None else (),
            out_spec=TensorSpec("output", v_shape, DTypeCode.BF16, v_shape[0] * v_shape[1] * v_shape[2] * 2),
        ))
    else:
        kv_stored = builder.cache_store(
            k_store_in, kind="cache_store", cache_kind=Slot.of("gqa"), kv_plane_count=Slot.of(2), kv_layout=traits.kv_store_layout,
            extra_inputs=((PortName("value"), v_store_in),),
            port_geometries=(PortFourLayerGeometry(PortName("kv_cache_k"), "inout", kv_write_k), PortFourLayerGeometry(PortName("kv_cache_v"), "inout", kv_write_v)),
            state_aliases=(k_alias, v_alias), name="kv_cache_store", accepts_strided=True, capture=cap,
        )
        em.flush(customize=lambda node: _specialize_kv_store(
            node, planes=("kv_k", "kv_v"), ports_kv=kv_ports,
            realizations=(v_store_realization,) if v_store_realization is not None else (),
        ))

    k_scale_scatter_val = (
        _emit_mxfp8_k_scale_scatter(em, rctx, traits, k_mx_scale, tokens=tokens)
        if k_mx_scale is not None else None
    )
    return kv_stored, k_scale_scatter_val, k_pool_name, v_pool_name


def _specialize_attn_node(
    node: SsaOpSpec, *, traits: GqaLayerTraits, eff_seq_pairs: tuple[SequenceLengthPair, ...],
    attn_page_size: int, local_pairs: int, sel_topk: int, use_gbsa: bool,
    cap: Slot[PhysicalCaptureDeclaration], override_role: LogicalRole | None = None,
    override_requests: tuple[str, ...] | None = None,
) -> SsaOpSpec:
    attrs = replace(
        node.logical_attrs,
        fa_quant_mode=Slot.of(traits.fa_quant_mode) if traits.fa_quant_mode != AttentionQuant.NONE.value else node.logical_attrs.fa_quant_mode,
        top_k=Slot.of(traits.index_topk) if (traits.has_indexer and traits.index_topk > 0) else node.logical_attrs.top_k,
    )
    q_attn = (
        replace(node.quant, query_dtype=Slot.of(DTypeCode.FP8_E4M3), kv_cache_dtype=Slot.of(traits.kv_dtype), compute_dtype=Slot.of(DTypeCode.FP8_E4M3))
        if traits.fa_quant_mode == AttentionQuant.MXFP8_QFA.value else node.quant
    )
    ex_attn = replace(
        node.execution.attention,
        sequences=eff_seq_pairs,
        kv_lens=tuple(pair.context for pair in eff_seq_pairs),
        kv_heads=Slot.of(traits.local_kv_heads),
        page_size=Slot.of(attn_page_size),
        rotary_dim=Slot.of(traits.rope_dim),
        sel_topk=Slot.of(sel_topk) if (traits.has_indexer and traits.index_topk > 0) else node.execution.attention.sel_topk,
        local_pairs=Slot.of(local_pairs),
    )
    ex_low = node.execution.lowering
    if use_gbsa:
        gbsa_sym = SymbolName(cann_symbols.GenericBlockSparseAttention)
        ex_low = replace(ex_low, native_kind=Slot.of(gbsa_sym))
        attrs = replace(attrs, native_kind=Slot.of(gbsa_sym))
    return replace(
        node, semantic_kind="gqa",
        role=override_role if override_role is not None else node.role,
        requests=override_requests if override_requests is not None else node.requests,
        logical_attrs=attrs, quant=q_attn, capture=cap if cap.present else node.capture,
        execution=replace(node.execution, lowering=ex_low, attention=ex_attn),
    )


@dataclass(frozen=True, slots=True)
class _GqaOperands:
    """Input ports and backing pools shared across attention phases."""

    query: TensorValue
    key: TensorValue | None
    value: TensorValue | None
    extra: tuple[tuple[PortName, TensorValue], ...]
    k_pool: BufferName
    v_pool: BufferName
    sel_topk: int
    use_gbsa: bool


@dataclass(frozen=True, slots=True)
class _GqaPhase:
    """A query slice and the associated requests in one attention call."""

    phase: Literal["prefill", "decode"]
    query: TensorValue
    extra: tuple[tuple[PortName, TensorValue], ...]
    indices: tuple[int, ...]
    name: str
    split: bool


def _gqa_operands(
    em: _GqaEmitter, traits: GqaLayerTraits, nr: _NormRopeOutputs, indexer_res: _IndexerResult | None,
    kv_stored: TensorValue | None, k_scale_scatter_val: TensorValue | None, k_pool: BufferName, v_pool: BufferName,
) -> _GqaOperands:
    """Use resident KV when available and bind QFA scales only for quantized calls."""
    cap, norm_ctx, ctx = em.capture, em.norm_ctx, em.ctx
    q_attn_in = nr.q_rot
    attn_extra_inputs: list[tuple[PortName, TensorValue]] = []
    if kv_stored is not None:
        attn_extra_inputs.append((PortName("kv_cache"), kv_stored))
    if indexer_res is not None:
        attn_extra_inputs.append((_SPARSE_INDICES_PORT, indexer_res.sparse_indices))
        if indexer_res.metadata_handle is not None:
            attn_extra_inputs.append((PortName("metadata"), indexer_res.metadata_handle))

    if traits.fa_quant_mode == AttentionQuant.MXFP8_QFA.value:
        q_pair = emit_quant_activation(norm_ctx, nr.q_rot, layer_idx=ctx.layer_idx, role="q_qfa", prefix=ctx.prefix, policy=QuantActivationPolicy.dynamic_mxfp8())
        em.flush(customize=(lambda n: replace(n, capture=cap)) if cap.present else None)
        q_attn_in = q_pair.payload
        attn_extra_inputs.append((PortName("q_scale"), q_pair.scale))
        if k_scale_scatter_val is not None:
            attn_extra_inputs.append((PortName("k_scale"), k_scale_scatter_val))
    k_attn_in = None if kv_stored is not None else nr.k_rot
    v_attn_in = None if kv_stored is not None else nr.v_normed
    attn_sel_k = indexer_res.sel_topk if (indexer_res is not None and indexer_res.sel_topk > 0) else traits.index_topk
    return _GqaOperands(
        q_attn_in, k_attn_in, v_attn_in, tuple(attn_extra_inputs), k_pool, v_pool, attn_sel_k,
        _uses_gbsa_attention(ctx, traits),
    )


def _gqa_phases(
    em: _GqaEmitter, traits: GqaLayerTraits, operands: _GqaOperands,
) -> tuple[_GqaPhase, ...]:
    """Partition eager FIA in packed row order, including the per-query index rows."""
    rctx, plan = em.ctx.replica_ctx, em.ctx.plan
    attn_policy = rctx.scenario.stack_policy_bundle.attention
    roles = tuple(StepKind(v.phase) for v in rctx.views) if rctx.role == ExecutionRole.MIXED.value else ()
    split_fia_phases = bool(roles) and attn_policy.select_mixed_phase_fia_split(
        attn_policy,
        MixedPhaseFiaContext(
            deployment_role=rctx.scenario.serving.deployment_role,
            cache_kind=policy_modes.CacheKind(plan.cache_kind),
            uses_gbsa=operands.use_gbsa,
            fa_quant_mode=policy_modes.AttentionQuant(traits.fa_quant_mode),
            capture_scope_mixed=policy_modes.CaptureMode(rctx.runtime.effective_capture_scope(ExecutionRole.MIXED)),
            distinct_phase_count=len(set(roles)),
        ),
    )
    if not split_fia_phases:
        return (_GqaPhase(
            "prefill" if rctx.step.phase == StepKind.PREFILL.value else "decode",
            operands.query, operands.extra, tuple(range(len(rctx.q_lens))), "attn", split=False,
        ),)
    phases: list[_GqaPhase] = []
    offset = 0
    # Nonadjacent requests of the same phase cannot share a contiguous view.
    for i, (role, run) in enumerate(groupby(range(len(roles)), key=roles.__getitem__)):
        indices = tuple(run)
        tokens = sum(rctx.q_lens[j] for j in indices)
        view_q = em.builder.narrow(operands.query, axis=0, start=offset, length=tokens)
        extra = tuple(
            (port, em.builder.narrow(value, axis=0, start=offset, length=tokens)
             if port == _SPARSE_INDICES_PORT else value)
            for port, value in operands.extra
        )
        phases.append(_GqaPhase(
            "prefill" if role == StepKind.PREFILL else "decode",
            view_q, extra, indices, f"phase{i}.attn", split=True,
        ))
        offset += tokens
    return tuple(phases)


def _emit_gqa_phase(
    em: _GqaEmitter, traits: GqaLayerTraits, operands: _GqaOperands, group: _GqaPhase,
    effective_lengths: tuple[int, ...],
) -> TensorValue:
    """Bind this phase's sequence pairs, page table geometry and attention parameters."""
    ctx, builder, cap = em.ctx, em.builder, em.capture
    rctx, plan = ctx.replica_ctx, ctx.plan
    q_attn_in, attn_phase = group.query, group.phase
    tokens = q_attn_in.layout.shape[0]
    use_gbsa = operands.use_gbsa
    eff_kv_lens = tuple(effective_lengths[i] for i in group.indices)
    q_lens = tuple(rctx.q_lens[i] for i in group.indices)
    eff_topk = traits.index_topk if traits.has_indexer else 0
    attn_seq_kv_lens = tuple(
        max(q, c) if not plan.noncausal_attention else c
        for q, c in zip(q_lens, eff_kv_lens, strict=True)
    )
    eff_seq_pairs = tuple(SequenceLengthPair(query=q, context=c) for q, c in zip(q_lens, attn_seq_kv_lens, strict=True))
    attn_page_size = max(512, ((rctx.kernel_block_size + 511) // 512) * 512) if traits.fa_quant_mode == AttentionQuant.MXFP8_QFA.value else rctx.block_size
    eff_kv_attn_layout: GqaKvAttnLayout = "PA_BBND" if use_gbsa else traits.kv_attn_layout
    if (
        group.split and attn_phase == StepKind.PREFILL.value and not use_gbsa
        and all(rctx.context_lens[i] == 0 for i in group.indices)
    ):
        eff_kv_attn_layout = KvLayout.TND.value
    seqs = tuple((q, c) for q, c in zip(q_lens, attn_seq_kv_lens, strict=True))
    page_counts = tuple(ceil(c / attn_page_size) for _, c in seqs)
    attn_variant: Literal["gqa_prefill", "gqa_decode", "gqa_c8_nz_gather", "gqa_mxfp8_qfa"] = (
        "gqa_mxfp8_qfa" if not group.split and traits.fa_quant_mode == AttentionQuant.MXFP8_QFA.value
        else "gqa_c8_nz_gather" if traits.fa_quant_mode == AttentionQuant.INT8_C8.value and attn_phase == StepKind.DECODE.value
        else "gqa_prefill" if attn_phase == StepKind.PREFILL.value
        else "gqa_decode"
    )
    paged_slot: Slot[PagedAttentionParams] = (
        EMPTY_SLOT if eff_kv_attn_layout == KvLayout.TND.value
        else Slot.of(PagedAttentionParams(
            page_size=attn_page_size, page_counts=page_counts, block_table_cols=max(page_counts, default=1),
            selected_tokens=Slot.of(traits.index_topk) if use_gbsa and not group.split else EMPTY_SLOT,
        ))
    )
    attn_spec = AttentionKernelSpec(
        variant=attn_variant, phase=attn_phase, batch_size=len(seqs), query_tokens=tokens,
        num_q_heads=traits.local_q_heads, num_kv_heads=traits.local_kv_heads, head_dim=traits.head_dim,
        v_head_dim=traits.v_head_dim, sequences=seqs, causal=not plan.noncausal_attention,
        window_size=traits.sliding_window, kv_layout=eff_kv_attn_layout, kv_dtype=traits.kv_dtype,
        query_dtype=q_attn_in.dtype, output_dtype=rctx.act_dtype, fa_quant_mode=traits.fa_quant_mode, paged=paged_slot,
    )
    qfa_contract = (
        Slot.of(NativeAttentionContract(abi=SymbolName(cann_symbols.QuantFlashAttn), geometry=attn_spec))
        if not group.split and traits.fa_quant_mode == AttentionQuant.MXFP8_QFA.value else EMPTY_SLOT
    )
    reads = tuple(
        PortFourLayerGeometry(PortName(port), "input", paged_kv_four_layer_geometry(
            seq_lens=eff_kv_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size,
            kv_heads=traits.local_kv_heads, head_dim=width, dtype=traits.kv_dtype, access_mode="read",
            pool_id=Slot.of(pool), is_window_clamped=traits.has_sliding_window or eff_topk > 0,
        ))
        for port, pool, width in (
            ("kv_cache_k", operands.k_pool, traits.head_dim), ("kv_cache_v", operands.v_pool, traits.v_head_dim),
        )
    )
    if group.split:
        em.flush()
    attn = builder.attention(
        q_attn_in, operands.key, operands.value, kind="attention", v_head_dim=traits.v_head_dim,
        output_dtype=Slot.of(rctx.act_dtype), kv_layout=eff_kv_attn_layout,
        attention_spec=Slot.of(attn_spec), attention_contract=qfa_contract, extra_inputs=group.extra,
        port_geometries=reads, name=group.name, accepts_strided=True, capture=cap,
    )
    requests = tuple(rctx.request_ids[i] for i in group.indices) if group.split else None
    em.flush(customize=lambda node: _specialize_attn_node(
        node, traits=traits, eff_seq_pairs=eff_seq_pairs, attn_page_size=attn_page_size,
        local_pairs=attn_spec.visible_pairs() or 0, sel_topk=operands.sel_topk, use_gbsa=use_gbsa, cap=cap,
        override_role=attn_phase if group.split else None, override_requests=requests,
    ))
    return attn


def build_gqa_attention_layer(
    ctx: LayerBuildContext, hidden_in: TensorValue, explain: ExplainAccumulator, *,
    shared_kv_sources: Mapping[int, SharedKvSource] | None = None,
    rope_sincos: tuple[TensorValue, TensorValue] | None = None,
    positions: TensorValue | None = None, emit_post_attn_norm: bool = True,
    block_metadata: BlockMsaMetadata | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Build one GQA, MHA, SWA, SharedKV or QFA layer in a single forward pass."""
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
    if traits.indexer_mode == IndexerMode.REGION_CSA.value and traits.index_topk > 0 and traits.local_kv_heads != 1:
        raise ModelingError(
            f"step5_region_csa_requires_single_local_kv_head:"
            f"num_kv_heads={traits.num_kv_heads}:tp={tp}:local={traits.local_kv_heads}"
        )
    em = _GqaEmitter(builder, ctx, norm_ctx, cap)
    o_qplan = _resolve_attn_quant(rctx, plan, "attn.o")
    o_shape = (hidden, traits.local_q_heads * traits.v_head_dim)
    weight_nodes, o_weight = prepare_pcp_output_weight(
        ctx, hidden_in, weight_shape=o_shape, weight_dtype=o_qplan.weight_dtype, capture=cap, explain=explain,
    )
    em.append_external(weight_nodes)
    normed = hidden_in
    if not ctx.attention_input_normalized:
        normed = emit_pre_norm(norm_ctx, hidden_in, layer_idx=ctx.layer_idx, role="attention", prefix=ctx.prefix)
        em.flush()

    qkv_qplan = _resolve_attn_quant(rctx, plan, "attn.qkv")
    gate_qplan = _resolve_attn_quant(rctx, plan, "attn.gate")
    packed_gate_mult = 2 if (traits.has_q_output_gate and not traits.q_gate_separate) else 1

    use_minimax_prepare = _uses_minimax_sparse_prepare(ctx, traits)
    fused_global_rope = bool(norm_ctx.traits.qk_norm_full_hidden and not traits.is_shared_kv_consumer)
    qkv_rope_mode = QkvRopeMode.UNFUSED_TRITON if (use_minimax_prepare or fused_global_rope) else _select_qkv_norm_rope_mode(ctx, traits, norm_ctx.traits)
    fused_split_qkv_mrope = qkv_rope_mode == QkvRopeMode.FUSED_MROPE
    fused_split_qkv_rope = qkv_rope_mode in {QkvRopeMode.FUSED_1D, QkvRopeMode.FUSED_SIMT}
    triton_text_rope = bool(
        traits.has_qk_norm
        and not traits.has_v_norm
        and not use_minimax_prepare and not fused_split_qkv_rope and not fused_split_qkv_mrope and not fused_global_rope
        and not _uses_mrope_qkv_kernel(rctx.model, plan)
    )

    block_msa_idx_qplan = _resolve_attn_quant(rctx, plan, "indexer") if traits.indexer_mode == IndexerMode.BLOCK_MSA.value else None
    fuse_block_msa_idx = bool(
        block_msa_idx_qplan is not None and not traits.is_shared_kv_consumer and block_msa_idx_qplan == qkv_qplan
    )
    qkv_out = _emit_qkv_projections(
        em, ctx, traits, normed, tokens=tokens, hidden=hidden, qkv_qplan=qkv_qplan,
        packed_gate_mult=packed_gate_mult, fuse_block_msa_idx=fuse_block_msa_idx, indexer_qplan=block_msa_idx_qplan,
    )
    nr = _emit_qk_norm_and_rope(
        em, ctx, traits, qkv_out, tokens=tokens, rope_sincos=rope_sincos,
        positions=positions, use_minimax_prepare=use_minimax_prepare, fused_global_rope=fused_global_rope,
        fused_split_qkv_rope=fused_split_qkv_rope, fused_split_qkv_mrope=fused_split_qkv_mrope,
        triton_text_rope=triton_text_rope,
    )
    kv_stored, k_scale_scatter_val, k_pool_name, v_pool_name = _emit_kv_store_stage(
        em, ctx, traits, nr, tokens=tokens, shared_kv_sources=shared_kv_sources,
        explain=explain, use_minimax_prepare=use_minimax_prepare,
    )
    indexer_res = (
        _emit_sparse_indexer(
            em, ctx, traits, normed, tokens=tokens, positions=positions, explain=explain,
            pre_idx_q=nr.pre_idx_q, pre_idx_k=nr.pre_idx_k, pre_store_dep=nr.pre_idx_stored,
            block_metadata=block_metadata if block_metadata is not None else {},
        )
        if traits.has_indexer else None
    )

    operands = _gqa_operands(em, traits, nr, indexer_res, kv_stored, k_scale_scatter_val, k_pool_name, v_pool_name)
    eff_topk = traits.index_topk if traits.has_indexer else 0
    eff_kv_lens = effective_attention_kv_lens(rctx.seq_lens, sliding_window=traits.sliding_window, index_topk=eff_topk)
    groups = _gqa_phases(em, traits, operands)
    outputs = tuple(_emit_gqa_phase(em, traits, operands, group, eff_kv_lens) for group in groups)
    attn_op_ids = tuple(out.producer for out in outputs)
    attn_out_3d = outputs[0]
    phase_attn_ids = attn_op_ids if len(attn_op_ids) > 1 else ()
    attn_out_2d = TensorValue(
        producer=attn_out_3d.producer, dtype=attn_out_3d.dtype,
        layout=TensorLayout.contiguous((tokens, traits.local_q_heads * traits.v_head_dim)),
        output=attn_out_3d.output, layout_kind="ND",
    )
    if traits.has_q_output_gate:
        attn_out_2d = _emit_q_output_gate(
            em, ctx, traits, attn_out_2d, tokens=tokens, normed=normed, packed_gate_flat=qkv_out.packed_gate_flat,
            explain=explain, gate_qplan=gate_qplan, phase_attn_ids=phase_attn_ids,
        )

    o_proj = _emit_attn_linear(
        em, attn_out_2d, weight_shape=o_shape, qplan=o_qplan,
        weight=o_weight,
        output_dtype=rctx.act_dtype, name="o_proj", linear_role=Slot.of(OpFamilyId("gqa.output")),
        phase_attn_ids=() if traits.has_q_output_gate else phase_attn_ids,
    )
    attn_final = o_proj
    if ctx.attention_post.present:
        post_nodes, attn_final = ctx.attention_post.value(o_proj)
        em.append_external(post_nodes)
    elif tp > 1:
        attn_final = builder.collective(o_proj, kind="allreduce", axis="tp", group_size=tp, name="attn_allreduce", capture=cap)
    if emit_post_attn_norm and norm_ctx.traits.has_sandwich_norm:
        attn_final = emit_pre_norm(norm_ctx, attn_final, layer_idx=ctx.layer_idx, role="post_attention", prefix=ctx.prefix)
    em.flush()

    for attn_op_id in attn_op_ids:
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
    if tp > 1 and not ctx.attention_post.present:
        ar_id = f"{ctx.prefix}.attn_allreduce"
        explain.add_node(f"op:{ar_id}", "logical_op", f"L{ctx.layer_idx} TP allreduce (attn)")
        explain.link("policy:parallel", f"op:{ar_id}", "requires_tp_reduction")
    aux = emit_auxiliary_capture(ctx, hidden_in, explain)
    return (*aux, *em.nodes), attn_final


__all__ = [
    "GqaFaQuantMode", "GqaFamilyKind", "GqaIndexerMode", "GqaLayerTraits",
    "SharedKvSource", "build_gqa_attention_layer", "effective_attention_kv_lens", "resolve_gqa_traits",
]
