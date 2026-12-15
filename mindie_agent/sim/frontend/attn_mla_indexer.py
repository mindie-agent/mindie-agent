# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical clean-sheet L5 MLA policy, 4D ABI geometry, DSA indexer, and compressed cache helpers.

[Role] Keep ``attn_mla.py`` concise by encapsulating:
  * Orthogonal MLA quantization and MLAPO / MlaPrologV3 / MlaPrologV4 policy
    resolution driven purely by ``ResolvedScenario`` and ``ResolvedStep``;
  * Exact 4D CANN ABI ``NativeCallDeclaration`` and ``PortFourLayerGeometry``
    builders for ``MlaPreprocess``, ``MlaPrologV3WeightNz``, and
    ``MlaPrologV4WeightNz`` (4D ``sin/cos`` ``(T, 1, 1, D_rope)`` and 4D paged
    ``kv_cache`` / ``kv_cache_out`` / ``kr_cache_out``);
  * Dynamic Sparse Attention (DSA) indexer subgraph emission supporting
    ``lightning_indexer_fused_topk``, ``paired_sfa`` allocator-vs-kernel block
    geometry, ``sfa_dcp_sharded_indexer`` cross-DCP merge, and shared-indexer
    consumer layers;
  * Multi-plane TurboQuant (4-bit compressed payload + scale heterogeneous
    multi-output via ``cache_store_multi``) and MQSMLA sliding-window +
    compressed KV bank emitters using pure SSA state version aliases.
[Invariants] Strictly L5; zero model-name branching (AG014); never
  self-certifies source obligations; every resident pool port separates
  ``allocated_storage`` / 4D ``abi_physical_view`` from active
  ``step_access_footprint``.
[Timeouts & Locks] Pure in-memory SSA emission; no I/O or locks.
[Side-Effect Policy] Mutates only caller-owned builder and explain accumulators.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Final, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.context_parallel import dcp_indexer_sharded
from mindie_agent.sim.catalog.paired_sfa import validate_dcp_cache
from mindie_agent.sim.catalog.quant import lookup_quant_recipe, projection_quant
from mindie_agent.sim.ir.bindings import BufferName, DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import OpFamilyId
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    CandidateMergeParams,
    CandidateMergeRoute,
    CompressionPoolParams,
    PoolIndexerParams,
    SparseIndexerKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import PortFourLayerGeometry, StateAliasSpec, StateHandleId
from mindie_agent.sim.ir.op_contracts import CacheRepresentation, PhysicalCaptureDeclaration
from mindie_agent.sim.ir.op_domain_contracts import (
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_enums import TensorLayout as IrTensorLayout
from mindie_agent.sim.ir.op_semantics import VectorSemantics, VectorTermBinding
from mindie_agent.sim.ir.tensor_geometry import (
    FourLayerTensorGeometry,
    dense_four_layer_geometry,
    paged_kv_four_layer_geometry,
    rotary_sincos_four_layer_geometry,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa.params import CompressedCachePlaneSpec
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.spec.overrides import is_set

from .common import (
    ExplainAccumulator,
    LayerBuildContext,
    ReplicaBuildContext,
    stage_for_layer,
    tensor_bytes,
)
from .spmd_cp import (
    SHARDED_FUSED_SORT_TOPK,
    sharded_candidate_allgather_tiles,
    sharded_fused_sort_eligible,
    sharded_indexer_tile_rows,
)

MlaPrologMode = Literal["mlapo", "prolog_v3", "prolog_v4", "decomposed"]
MlaKvLayout = Literal["PA_BBND", "TURBOQUANT_SFA", "TURBOQUANT_V4"]
MlaFaQuantMode = Literal["none", "int8_c8", "mxfp8_qfa", "fp8", "turboquant_v4", "turboquant_sfa"]

_PROLOG_SUPPORTED_HIDDEN: Final[frozenset[int]] = frozenset({1024, 2048, 3072, 4096, 5120, 6144, 7168, 7680, 8192})
_PROLOG_SUPPORTED_Q_LORA: Final[frozenset[int]] = frozenset({1536, 2048})
_PROLOG_SUPPORTED_NOPE: Final[frozenset[int]] = frozenset({128, 192})
_PROLOG_KV_LORA: Final[int] = 512
_PROLOG_ROPE_DIM: Final[int] = 64
_MLAPO_MAX_TOKENS: Final[int] = 1024
_NZ_INT8_C0: Final[int] = 32
_CUBE_TILE_ALIGN: Final[int] = 16
_TURBOQUANT_SCALE_GROUP: Final[int] = 32
_TURBOQUANT_SFA_ROW_BYTES: Final[int] = 386
_TURBOQUANT_V4_ROW_BYTES: Final[int] = 258
_MQSMLA_WINDOW_GROUP: Final[int] = 32
_MQSMLA_COMPRESSED_GROUP: Final[int] = 16
_WEIGHT_QUANT_BF16: Final[int] = 0
_WEIGHT_QUANT_INT8: Final[int] = 2
_WEIGHT_QUANT_MXFP8: Final[int] = 3
_WEIGHT_QUANT_FP8: Final[int] = 4
_KV_QUANT_NONE: Final[int] = 0
_KV_QUANT_PER_TENSOR: Final[int] = 1
_KV_QUANT_PER_TILE: Final[int] = 3
_STATIC_W8A8_MODES: Final[frozenset[str]] = frozenset({"w8a8", "w8a8_static", "w8a8_int8", "w8a8c8", "w8a8_c8"})
_DYNAMIC_W8A8_MODES: Final[frozenset[str]] = frozenset({
    "w8a8_dynamic", "w8a8_dyn", "w8a8_pertoken", "w4a8_dynamic", "w4a8c8", "w4a8_c8",
})
_BF16_WEIGHT_MODES: Final[frozenset[str]] = frozenset({"", "bf16", "bfloat16", "none", "auto"})
_MXFP8_MODES: Final[frozenset[str]] = frozenset({
    "mxfp8", "mxfp8_w8a8", "mxfp8_dynamic",
    "w8a8_mxfp8", "w8a8_mxfp", "w8a8_mxfp8_dynamic",
    "w4a8_mxfp8", "w4a8_mxfp", "w4a8_mxfp4", "mxfp8_mxfp4",
    "w4a4_mxfp4", "mxfp4",
})
_FP8_BLOCK_MODES: Final[frozenset[str]] = frozenset({
    "fp8", "fp8_e4m3", "fp8_block", "hf_fp8_block", "fp8_dynamic", "fp8_dynamic+mxfp4_experts",
})
_TURBOQUANT_KV_TAGS: Final[frozenset[str]] = frozenset({"turboquant_4bit_nc", "int4", "fp4_e2m1"})
_FLOAT_FORMATS: Final[frozenset[str]] = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
_MIXED_MX_OPT_TOKENS: Final[frozenset[str]] = frozenset({"w4a8_mxfp", "w4a8_mxfp4", "mxfp8_mxfp4", "mxfp4", "w4a4_mxfp4"})
_NATIVE_DCP_KV_CODES: Final[frozenset[DTypeCode]] = frozenset({DTypeCode.INT8, DTypeCode.FP8_E4M3})


@dataclass(frozen=True, slots=True)
class CompressorPoolPatch:
    """Typed native-kernel patch metadata for MQSMLA / DSA compression pool nodes."""

    op_id: str
    is_gated_ring: bool
    conv_alias: StateAliasSpec | None
    pool_params: CompressionPoolParams
    compress_ratio: int
    tokens: int
    width: int
    ring_op_id: str | None = None


@dataclass(frozen=True, slots=True)
class MlaQuantProfile:
    """Resolved orthogonal precision & KV compression profile for one MLA layer."""

    quant_method: str
    weight_dtype: DTypeCode
    act_dtype: DTypeCode
    kv_dtype: DTypeCode
    index_dtype: DTypeCode
    is_static_w8a8: bool
    is_dynamic_w8a8: bool
    is_mxfp8: bool
    is_fp8_block: bool
    is_turboquant: bool
    fa_quant_mode: MlaFaQuantMode
    kv_layout: MlaKvLayout
    weight_quant_mode: int
    kv_cache_quant_mode: int


@dataclass(frozen=True, slots=True)
class ShardedMergeNodePatch:
    """Typed native-kernel patch metadata for sharded DCP candidate merge nodes."""

    op_id: str
    kind: Literal["prepare", "sort", "sort_cast", "gather", "pack", "allgather", "merge"]
    kernel: str
    native_kinds: tuple[str, ...]
    shape: tuple[int, ...]
    dcp_degree: int = 1
    fused_sort: bool = False
    merge_params: CandidateMergeParams | None = None
    wire_bytes: float = 0.0
    input_port_refs: tuple[tuple[str, str], ...] = ()
    control_deps: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class IndexerBuildResult:
    """Outputs and 4-layer geometry metadata produced by the DSA indexer subgraph."""

    topk_indices: TensorValue | None
    index_store_op_id: str | None
    indexer_op_id: str | None
    effective_kv_lens: tuple[int, ...]
    is_dcp_sharded: bool
    index_pool_blocks: int
    index_block_size: int
    indexer_read_geometries: tuple[PortFourLayerGeometry, ...]
    index_quant_op_id: str | None = None
    is_quant_indexer: bool = False
    use_complete_qli_v2: bool = False
    index_key_quant_op_id: str | None = None
    index_scale_cast_op_id: str | None = None
    index_scale_store_op_id: str | None = None
    index_basis_scale_op_id: str | None = None
    fp32_index_norm_op_id: str | None = None
    fp32_index_weights_op_id: str | None = None
    fp32_index_weights_scale_op_id: str | None = None
    fp32_index_weights_target_dtype: DTypeCode | None = None
    is_keypool: bool = False
    keypool_score_dtype: DTypeCode | None = None
    keypool_cache_write_op_id: str | None = None
    keypool_conv_alias: StateAliasSpec | None = None
    keypool_prep_semantics: VectorSemantics | None = None
    keypool_state_gather_op_id: str | None = None
    keypool_state_gather_semantics: VectorSemantics | None = None
    keypool_state_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    keypool_pack_op_id: str | None = None
    keypool_pack_semantics: VectorSemantics | None = None
    index_q_rotary_op_id: str | None = None
    index_k_rotary_op_id: str | None = None
    index_pool_patch: CompressorPoolPatch | None = None
    shared_topk_read_bytes: float = 0.0
    uses_dsa_indexer_aux: bool = False
    uses_triton_int8_iqc: bool = False
    uses_a5_iqc: bool = False
    index_dtype: DTypeCode = DTypeCode.BF16
    sharded_merge_patches: tuple[ShardedMergeNodePatch, ...] = ()
    sharded_score_dtype: DTypeCode = DTypeCode.FP32


@dataclass(frozen=True, slots=True)
class CompressedCacheResult:
    """Outputs of TurboQuant multi-plane or MQSMLA dual-bank cache emitters."""

    primary_kv: TensorValue
    secondary_kv: TensorValue | None
    scale_plane: TensorValue | None
    rope_plane: TensorValue | None
    kv_read_geometries: tuple[PortFourLayerGeometry, ...]
    cache_representations: tuple[CacheRepresentation, ...]
    comp_normed: TensorValue | None = None
    has_conv_state: bool = False
    window_dtype: DTypeCode = DTypeCode.BF16
    compressed_dtype: DTypeCode = DTypeCode.BF16
    compress_pool_patch: CompressorPoolPatch | None = None
    compress_rotary_op_id: str | None = None


def is_mqsmla_plan(plan: LayerPlan) -> bool:
    """Return True when ``plan`` declares MQSMLA window-compressed latent MQA."""
    return plan.mla_variant == "latent_mqa" and plan.cache_kind == "window_compressed"


def _owner_stage_for_layer(rctx: ReplicaBuildContext, stage: int, owner_layer_id: int) -> int:
    """Resolve the PP stage owning ``owner_layer_id`` (falls back to ``stage`` for PP=1)."""
    partition = rctx.scenario.parallel.pp_layer_partition
    if not partition or rctx.scenario.parallel.pp <= 1 or owner_layer_id < 0:
        return stage
    return stage_for_layer(owner_layer_id, partition)


def is_sparse_mla_plan(plan: LayerPlan) -> bool:
    """Return True when ``plan`` uses DSA sparse indexing (owner or shared consumer)."""
    return bool(
        plan.indexer or plan.owns_topk or plan.index_query_per_layer
        or (0 <= plan.index_k_owner_layer_id < plan.index)
        or (0 <= plan.topk_owner_layer_id < plan.index)
    )


def prolog_query_quant_mode(qprof: MlaQuantProfile) -> int:
    """Return CANN-legal ``MlaProlog`` ``query_quant_mode`` coupled to ``kv_cache_quant_mode``."""
    return 1 if qprof.kv_cache_quant_mode == _KV_QUANT_PER_TENSOR else 0


def prolog_cache_mode(prolog_mode: MlaPrologMode, qprof: MlaQuantProfile) -> Literal["paged", "packed_latent"]:
    """Return CANN ``MlaProlog`` ``cache_mode`` (``packed_latent`` for tile-128 C8/FP8 KV)."""
    return "packed_latent" if (prolog_mode != "mlapo" and qprof.kv_cache_quant_mode == _KV_QUANT_PER_TILE) else "paged"


def make_paged_kv_geom(
    *, seq_lens: tuple[int, ...], num_blocks: int, block_size: int, head_dim: int,
    dtype: DTypeCode, pool_id: BufferName, access_mode: Literal["read", "write", "read_write"],
    storage_layout: IrTensorLayout = "PA_BBND",
) -> FourLayerTensorGeometry:
    """Construct canonical 4D ``(num_blocks, block_size, 1, head_dim)`` paged geometry."""
    return paged_kv_four_layer_geometry(
        seq_lens=seq_lens, num_blocks=num_blocks, block_size=block_size, kv_heads=1, head_dim=head_dim,
        dtype=dtype, storage_layout=storage_layout, abi_layout="PA_BBND",
        access_mode=access_mode, pool_id=Slot.of(pool_id),
    )


def resolve_effective_index_dtype(rctx: ReplicaBuildContext) -> DTypeCode:
    """Resolve effective DSA indexer cache dtype aligned with checkpoint cache ABI."""
    if is_set(rctx.scenario.spec.opt.indexer_kv_dtype):
        return rctx.index_dtype
    if rctx.model.quant.present and rctx.model.quant.value.index_dtype:
        raw = rctx.model.quant.value.index_dtype.strip().lower()
        if raw in {"bf16", "bfloat16"}:
            return DTypeCode.BF16
        if raw in {"fp16", "float16"}:
            return DTypeCode.FP16
        if raw in {"int8", "c8"}:
            return DTypeCode.INT8
        if raw in {"fp8", "fp8_e4m3", "fp8_e4m3fn"}:
            return DTypeCode.FP8_E4M3
    return rctx.index_dtype


def uses_fused_sparse_projections(ctx: LayerBuildContext) -> bool:
    """Return True when dense DSA MLA uses fused ``qkv_a_proj`` / ``k_weights_proj``."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    return (
        rctx.scenario.hardware.arch_family in {"A3", "A5"}
        and plan.mla_variant == "latent_mla" and plan.cache_kind == "dense"
        and bool(plan.indexer) and bool(plan.owns_index_k) and plan.index_input == "hidden"
        and not plan.candidate_filter and plan.index_kpool == 1 and plan.compress_ratio <= 1
        and not plan.mla_qkv_a_gate_fused
        and min(plan.q_lora_rank, plan.kv_lora_rank, plan.qk_rope_head_dim) > 0
    )


def resolve_mla_quant_profile(rctx: ReplicaBuildContext, plan: LayerPlan) -> MlaQuantProfile:
    """Resolve orthogonal quantization, KV compression, and FA-quant settings from ``rctx``."""
    q = rctx.scenario.quant
    qm = q.quant_method.strip().lower()
    attn_qm = qm.split("+", 1)[0].strip() if "+" in qm else qm
    kv_raw = q.kv_cache_dtype.strip().lower()
    tlayouts = rctx.bundle.case.runtime.tensor_layouts
    static_layout_hint = (
        "static_act_quant.mla.q_a_proj" in tlayouts
        and tlayouts["static_act_quant.mla.q_a_proj"] == "static_per_tensor"
    )
    is_c8_kv = kv_raw in {"int8", "c8", "int8_c8"} or rctx.kv_dtype == DTypeCode.INT8
    pcp = max(1, rctx.scenario.parallel.pcp)
    a3_static_sparse_w8a8 = (
        rctx.scenario.hardware.arch_family == "A3"
        and pcp <= 1
        and attn_qm in {"w8a8", "w8a8_static", "w8a8_int8", "w8a8_dynamic", "w8a8_dyn", "w8a8_pertoken"}
        and plan.mla_variant == "latent_mla"
        and plan.cache_kind == "dense"
        and bool(plan.mla_do_rope)
        and plan.q_lora_rank > 0
        and any(lp.indexer for lp in rctx.model.layer_plans)
    )
    is_static_w8a8 = (
        (attn_qm in _STATIC_W8A8_MODES and not is_c8_kv and attn_qm not in {"w8a8c8", "w8a8_c8"})
        or static_layout_hint
        or a3_static_sparse_w8a8
    )
    is_dynamic_w8a8 = (not is_static_w8a8) and (
        attn_qm in _DYNAMIC_W8A8_MODES
        or (is_c8_kv and attn_qm in _STATIC_W8A8_MODES)
    )
    is_mxfp8 = attn_qm in _MXFP8_MODES
    is_fp8_block = (not is_mxfp8) and (qm in _FP8_BLOCK_MODES or attn_qm in _FP8_BLOCK_MODES)
    is_turboquant = kv_raw in _TURBOQUANT_KV_TAGS or rctx.kv_dtype in {DTypeCode.INT4, DTypeCode.FP4_E2M1}
    mqsmla = is_mqsmla_plan(plan)

    if is_static_w8a8 or is_dynamic_w8a8:
        weight_dt, w_mode = DTypeCode.INT8, _WEIGHT_QUANT_INT8
    elif is_mxfp8:
        weight_dt, w_mode = DTypeCode.FP8_E4M3, _WEIGHT_QUANT_MXFP8
    elif is_fp8_block:
        weight_dt, w_mode = DTypeCode.FP8_E4M3, _WEIGHT_QUANT_FP8
    else:
        weight_dt, w_mode = rctx.act_dtype, _WEIGHT_QUANT_BF16

    fa_mode: MlaFaQuantMode
    kv_layout: MlaKvLayout
    kv_dt = rctx.kv_dtype
    kv_q_mode = _KV_QUANT_NONE
    if is_turboquant:
        kv_dt = DTypeCode.INT4
        fa_mode = "turboquant_v4" if mqsmla else "turboquant_sfa"
        kv_layout = "TURBOQUANT_V4" if mqsmla else "TURBOQUANT_SFA"
        kv_q_mode = _KV_QUANT_PER_TILE
    elif kv_raw in {"int8", "c8", "int8_c8"} or rctx.kv_dtype == DTypeCode.INT8:
        kv_dt, fa_mode, kv_layout, kv_q_mode = DTypeCode.INT8, "int8_c8", "PA_BBND", _KV_QUANT_PER_TILE
    elif kv_raw in {"fp8", "fp8_e4m3", "fp8_e4m3fn"} or rctx.kv_dtype == DTypeCode.FP8_E4M3:
        kv_dt, fa_mode, kv_layout, kv_q_mode = DTypeCode.FP8_E4M3, "fp8", "PA_BBND", _KV_QUANT_PER_TILE
    else:
        fa_mode, kv_layout = "none", "PA_BBND"

    return MlaQuantProfile(
        quant_method=qm or "bf16",
        weight_dtype=weight_dt,
        act_dtype=rctx.act_dtype,
        kv_dtype=kv_dt,
        index_dtype=resolve_effective_index_dtype(rctx),
        is_static_w8a8=is_static_w8a8,
        is_dynamic_w8a8=is_dynamic_w8a8,
        is_mxfp8=is_mxfp8,
        is_fp8_block=is_fp8_block,
        is_turboquant=is_turboquant,
        fa_quant_mode=fa_mode,
        kv_layout=kv_layout,
        weight_quant_mode=w_mode,
        kv_cache_quant_mode=kv_q_mode,
    )


def _has_explicit_mla_category_rule(qspec: QuantSpec, plan: LayerPlan, category: str) -> bool:
    parent = category.split(".", 1)[0]
    if category in qspec.exclusions or parent in qspec.exclusions or "attn" in qspec.exclusions:
        return True
    if any(str(k) in {category, parent} for k, _ in qspec.category_overrides):
        return True
    return projection_quant(qspec, plan).format_for(category).strip().lower() != qspec.weight_format.strip().lower()


def resolve_mla_linear_quant_profile(
    rctx: ReplicaBuildContext, plan: LayerPlan, base: MlaQuantProfile, category: str,
) -> MlaQuantProfile:
    """Honor checkpoint ``exclusions``/``category_overrides``/``layer_quant_overrides`` per MLA projection."""
    opt_qm = rctx.scenario.quant.quant_method.strip().lower()
    if is_set(rctx.scenario.spec.opt.quant) and opt_qm in _FLOAT_FORMATS:
        return MlaQuantProfile(
            quant_method=rctx.act_dtype.value, weight_dtype=rctx.act_dtype, act_dtype=rctx.act_dtype,
            kv_dtype=base.kv_dtype, index_dtype=base.index_dtype, is_static_w8a8=False, is_dynamic_w8a8=False,
            is_mxfp8=False, is_fp8_block=False, is_turboquant=base.is_turboquant, fa_quant_mode=base.fa_quant_mode,
            kv_layout=base.kv_layout, weight_quant_mode=_WEIGHT_QUANT_BF16, kv_cache_quant_mode=base.kv_cache_quant_mode,
        )
    qspec: QuantSpec | None = None
    explicit_opt = is_set(rctx.scenario.spec.opt.quant) and opt_qm not in {"", "none", "auto"}
    explicit_qspec = is_set(rctx.scenario.spec.opt.quant_spec)
    if explicit_qspec and rctx.scenario.model_spec.quant.present and _has_explicit_mla_category_rule(rctx.scenario.model_spec.quant.value, plan, category):
        qspec = rctx.scenario.model_spec.quant.value
    elif explicit_opt:
        rec = lookup_quant_recipe(opt_qm, native_dtype=rctx.act_dtype.value)
        if rec.found and _has_explicit_mla_category_rule(rec.value.spec, plan, category):
            qspec = rec.value.spec
        elif rctx.scenario.model_spec.quant.present and _has_explicit_mla_category_rule(rctx.scenario.model_spec.quant.value, plan, category):
            qspec = rctx.scenario.model_spec.quant.value
        elif rctx.model.quant.present and _has_explicit_mla_category_rule(rctx.model.quant.value, plan, category):
            qspec = rctx.model.quant.value
    elif rctx.scenario.model_spec.quant.present and _has_explicit_mla_category_rule(rctx.scenario.model_spec.quant.value, plan, category):
        qspec = rctx.scenario.model_spec.quant.value
    elif rctx.model.quant.present:
        qspec = rctx.model.quant.value
    if qspec is None:
        return base
    fmt = projection_quant(qspec, plan).format_for(category).strip().lower()
    if fmt in _FLOAT_FORMATS:
        return MlaQuantProfile(
            quant_method=rctx.act_dtype.value, weight_dtype=rctx.act_dtype, act_dtype=rctx.act_dtype,
            kv_dtype=base.kv_dtype, index_dtype=base.index_dtype, is_static_w8a8=False, is_dynamic_w8a8=False,
            is_mxfp8=False, is_fp8_block=False, is_turboquant=base.is_turboquant, fa_quant_mode=base.fa_quant_mode,
            kv_layout=base.kv_layout, weight_quant_mode=_WEIGHT_QUANT_BF16, kv_cache_quant_mode=base.kv_cache_quant_mode,
        )
    return base


def validate_mla_ngp_contracts(ctx: LayerBuildContext, qprof: MlaQuantProfile) -> None:
    """Enforce fail-closed NGP contracts for A3 colocated FAKQ, TQ4 indexer, and SFA DCP."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    scen = rctx.scenario
    arch = scen.hardware.arch_family
    model = rctx.model
    dcp, tp, pcp = scen.parallel.dcp, scen.parallel.tp, scen.parallel.pcp
    has_any_indexer = any(lp.indexer for lp in model.layer_plans)
    has_mla_indexer = is_sparse_mla_plan(plan) or has_any_indexer
    mqsmla = is_mqsmla_plan(plan)

    # 1. A3 colocated dense MLA INT8 KV (FAKQ / MlaProlog require PD decode role).
    if (
        arch == "A3"
        and scen.serving.deployment_role == "colocated"
        and qprof.kv_dtype == DTypeCode.INT8
        and plan.mla_variant == "latent_mla"
        and not has_mla_indexer
    ):
        raise ModelingError(
            f"a3_colocated_mla_int8_kv_unsupported:fa_quant_and_mla_prolog_require_pd_decode:{scen.hardware.sku}:role={scen.serving.deployment_role}"
        )

    # 2. A3 DS-V4 window-compressed TurboQuant4 requires explicit indexer_kv_dtype='int8' BEFORE kv_cache_store.
    if (
        arch in {"A2", "A3"}
        and qprof.is_turboquant
        and mqsmla
    ):
        raw_idx_dt = scen.spec.opt.indexer_kv_dtype
        idx_explicit = is_set(raw_idx_dt) and isinstance(raw_idx_dt, str)
        idx_dtype = raw_idx_dt.strip().lower() if isinstance(raw_idx_dt, str) else ""
        if not idx_explicit or idx_dtype != "int8":
            raise ModelingError(
                f"turboquant_dsv4_requires_explicit_int8_indexer_kv_dtype:{scen.hardware.sku}:"
                f"indexer_kv_dtype={idx_dtype or 'unset'}:explicit={idx_explicit}"
            )

    # 3. SFA DCP must equal TP when sfa_dcp_sharded_indexer is disabled.
    sfa_sparse = has_mla_indexer or model.cache_policy.cache_allocator == "paired_sfa"
    eff_sharded_idx = (
        scen.moe_comm.sfa_dcp_sharded_indexer
        if is_set(scen.spec.opt.sfa_dcp_sharded_indexer)
        else dcp_indexer_sharded(model, Slot.of(rctx.bundle.case.runtime))
    )
    if (
        dcp > 1
        and sfa_sparse
        and not eff_sharded_idx
        and dcp not in {pcp, tp * pcp}
    ):
        raise ModelingError(f"sfa_dcp_must_equal_tp:dcp={dcp},pcp={pcp},tp={tp}")

    # 4. NGP#19 paired_sfa DCP>1 mixed-MX requires native C8 or FP8 KV cache.
    if dcp > 1:
        kv_str = qprof.kv_dtype.value
        validate_dcp_cache(model, dcp, kv_str)
        opt_qm = scen.quant.quant_method.strip().lower()
        if (
            model.cache_policy.cache_allocator == "paired_sfa"
            and has_any_indexer
            and any(lp.attention == "kda" for lp in model.layer_plans)
            and opt_qm in _MIXED_MX_OPT_TOKENS
            and qprof.kv_dtype not in _NATIVE_DCP_KV_CODES
        ):
            raise ModelingError(f"NGP#19:paired_sfa_dcp_requires_native_c8_or_fp8_kv:{kv_str}:dcp={dcp}")


def resolve_mla_prolog_mode(ctx: LayerBuildContext, qprof: MlaQuantProfile) -> MlaPrologMode:
    """Resolve MLAPO / MlaPrologV3 / MlaPrologV4 / Decomposed purely from ``ResolvedStep`` policy."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    scen = rctx.scenario
    arch, track, tokens = scen.hardware.arch_family, scen.stack_profile.track, rctx.active_tokens
    mlapo_opt = scen.spec.opt.mlapo
    if is_set(mlapo_opt) and not mlapo_opt:
        return "decomposed"
    explicit_on = bool(scen.moe_comm.mlapo_enabled)
    auto_on = (not is_set(mlapo_opt)) and bool(scen.stack_profile.supports_mlapo)
    if (
        not (explicit_on or auto_on)
        or plan.mla_variant != "latent_mla" or plan.cache_kind != "dense"
        or qprof.is_turboquant or plan.mla_qkv_a_gate_fused
        or plan.q_lora_rank not in _PROLOG_SUPPORTED_Q_LORA or plan.kv_lora_rank != _PROLOG_KV_LORA
        or plan.qk_rope_head_dim != _PROLOG_ROPE_DIM or plan.qk_nope_head_dim not in _PROLOG_SUPPORTED_NOPE
        or rctx.model.hidden_size not in _PROLOG_SUPPORTED_HIDDEN or qprof.act_dtype != DTypeCode.BF16 or tokens <= 0
    ):
        return "decomposed"

    is_decode_like = rctx.step.phase in {"decode", "verify"}
    is_sparse = is_sparse_mla_plan(plan)
    attn_qm = qprof.quant_method.split("+", 1)[0].strip() if "+" in qprof.quant_method else qprof.quant_method
    is_w4a8_qm = "w4a8" in attn_qm or "w4a16" in attn_qm
    can_bf16_prolog = (
        qprof.weight_quant_mode == _WEIGHT_QUANT_BF16
        and attn_qm in _BF16_WEIGHT_MODES
        and qprof.kv_cache_quant_mode == _KV_QUANT_NONE
    )
    if arch == "A3":
        pcp = max(1, scen.parallel.pcp)
        if not plan.mla_do_rope or qprof.is_fp8_block:
            return "decomposed"
        if is_sparse and is_w4a8_qm and qprof.kv_dtype != DTypeCode.INT8:
            return "decomposed"
        if is_sparse and qprof.kv_dtype == DTypeCode.INT8 and not is_w4a8_qm:
            return "decomposed"
        if pcp > 1:
            return "decomposed"
        if (qprof.is_static_w8a8 and tokens <= _MLAPO_MAX_TOKENS and qprof.kv_dtype == DTypeCode.BF16 and (is_sparse or is_decode_like)):
            return "mlapo"
        if (
            (not is_sparse) and is_decode_like and tokens <= _MLAPO_MAX_TOKENS
            and qprof.kv_dtype in {DTypeCode.BF16, DTypeCode.INT8}
            and (
                (qprof.kv_dtype == DTypeCode.INT8 and (qprof.is_static_w8a8 or qprof.is_dynamic_w8a8 or can_bf16_prolog))
                or (explicit_on and (can_bf16_prolog or qprof.is_dynamic_w8a8))
                or (auto_on and qprof.is_dynamic_w8a8)
            )
        ):
            return "mlapo"
        if qprof.is_dynamic_w8a8 and qprof.kv_dtype in {DTypeCode.BF16, DTypeCode.INT8} and (is_sparse or is_decode_like):
            return "prolog_v3"
        if can_bf16_prolog and is_decode_like and (not is_sparse or scen.serving.deployment_role == "pd_decode"):
            return "prolog_v3"
        return "decomposed"
    if arch == "A5":
        if qprof.is_mxfp8 and qprof.kv_dtype in {DTypeCode.BF16, DTypeCode.FP8_E4M3} and (is_decode_like or is_sparse):
            return "prolog_v4"
        if explicit_on and is_decode_like and track == "nightly" and not plan.mla_do_rope:
            return "prolog_v4"
        if plan.mla_do_rope and not qprof.is_fp8_block:
            if can_bf16_prolog and is_decode_like:
                return "prolog_v3"
            if qprof.weight_quant_mode == _WEIGHT_QUANT_INT8 and qprof.kv_dtype in {DTypeCode.BF16, DTypeCode.INT8} and (is_decode_like or is_sparse):
                return "prolog_v3"
    return "decomposed"


def _nz_int8_shape(rows: int, cols: int) -> tuple[int, int, int, int]:
    return (1, ceil(cols / _NZ_INT8_C0), ceil(rows / _CUBE_TILE_ALIGN) * _CUBE_TILE_ALIGN, _NZ_INT8_C0)


def build_mlapo_native_call_4d(
    *, tokens: int, hidden: int, local_q_heads: int, q_lora: int, kv_lora: int,
    nope_dim: int, rope_dim: int, num_blocks: int, block_size: int,
) -> NativeCallDeclaration:
    """Build exact 4D CANN ``aclnnMlaPreprocess`` ABI port declaration (fixes 2D/3D mismatch)."""
    bf16, i8, i32, f32 = DTypeCode.BF16, DTypeCode.INT8, DTypeCode.INT32, DTypeCode.FP32
    nz = Slot.of(TensorLayoutDeclaration(format="FRACTAL_NZ"))
    dqkv_w, uq_w = q_lora + kv_lora + rope_dim, local_q_heads * (nope_dim + rope_dim)
    sincos_4d = (tokens, 1, 1, rope_dim)
    kv_pool_4d, kr_pool_4d = (num_blocks, block_size, 1, kv_lora), (num_blocks, block_size, 1, rope_dim)
    ins: tuple[tuple[str, DTypeCode, tuple[int, ...]], ...] = (
        ("input", bf16, (tokens, hidden)), ("quant_scale_0", bf16, (1,)), ("quant_offset_0", i8, (1,)),
        ("wdqkv", i8, _nz_int8_shape(dqkv_w, hidden)), ("bias_0", i32, (dqkv_w,)),
        ("gamma_1", bf16, (q_lora,)), ("beta_1", bf16, (q_lora,)), ("quant_scale_1", bf16, (1,)),
        ("quant_offset_1", i8, (1,)), ("gamma_2", bf16, (kv_lora,)),
        ("sin", bf16, sincos_4d), ("cos", bf16, sincos_4d), ("sin_2", bf16, sincos_4d), ("cos_2", bf16, sincos_4d),
        ("kv_cache", bf16, kv_pool_4d), ("slot_mapping", i32, (tokens,)),
        ("wuq", i8, _nz_int8_shape(uq_w, q_lora)), ("bias_1", i32, (uq_w,)),
        ("wuk", bf16, (local_q_heads, nope_dim, kv_lora)), ("descale_0", f32, (dqkv_w,)), ("descale_1", f32, (uq_w,)),
        ("ctkv_scale", bf16, (1,)), ("q_nope_scale", bf16, (1,)),
    )
    outs: tuple[tuple[str, DTypeCode, tuple[int, ...]], ...] = (
        ("q_out", bf16, (tokens, local_q_heads, kv_lora)), ("kv_cache_out", bf16, kv_pool_4d),
        ("q_rope_out", bf16, (tokens, local_q_heads, rope_dim)), ("kr_cache_out", bf16, kr_pool_4d),
        ("norm", bf16, (tokens, q_lora)),
    )
    return NativeCallDeclaration(
        inputs=tuple(TensorGeometry(PortName(n), Slot.of(dt), Slot.of(sh), layout=nz if n in {"wdqkv", "wuq"} else EMPTY_SLOT) for n, dt, sh in ins ),
        outputs=tuple(TensorGeometry(PortName(n), Slot.of(dt), Slot.of(sh)) for n, dt, sh in outs),
        native_kinds=("MlaPreprocess",),
    )


def build_mla_prolog_port_geometries(
    *, prefix: str, tokens: int, q_lens: tuple[int, ...], local_q_heads: int, kv_lora: int, rope_dim: int,
    num_blocks: int, block_size: int, max_model_len: int, act_dtype: DTypeCode, kv_dtype: DTypeCode,
    prolog_mode: MlaPrologMode, do_rope: bool,
) -> tuple[PortFourLayerGeometry, ...]:
    """Attach exact 4-layer tensor geometries (4D sin/cos & 4D paged KV) onto fused prolog nodes."""
    geoms: list[PortFourLayerGeometry] = []
    kv_write = make_paged_kv_geom(seq_lens=q_lens, num_blocks=num_blocks, block_size=block_size, head_dim=kv_lora, dtype=kv_dtype, pool_id=BufferName(f"{prefix}.mla_kv_pool"), access_mode="write", )
    kr_write = make_paged_kv_geom(seq_lens=q_lens, num_blocks=num_blocks, block_size=block_size, head_dim=rope_dim, dtype=act_dtype, pool_id=BufferName(f"{prefix}.mla_kr_pool"), access_mode="write", )
    q_out_geom = dense_four_layer_geometry((tokens, local_q_heads, kv_lora), act_dtype, access_mode="write")
    q_rope_geom = dense_four_layer_geometry((tokens, local_q_heads, rope_dim), act_dtype, access_mode="write")
    if do_rope:
        sincos = rotary_sincos_four_layer_geometry(tokens=tokens, rope_dim=rope_dim, dtype=act_dtype, max_positions=Slot.of(max_model_len), pool_id=Slot.of(BufferName(f"{prefix}.rope_sincos_pool")), )
        rope_ports = ("sin", "cos", "sin_2", "cos_2") if prolog_mode == "mlapo" else ("rope_sin", "rope_cos")
        geoms.extend(PortFourLayerGeometry(PortName(p), "input", sincos) for p in rope_ports)
    if prolog_mode == "mlapo":
        geoms.extend((
            PortFourLayerGeometry(PortName("kv_cache"), "inout", kv_write),
            PortFourLayerGeometry(PortName("kv_cache_out"), "output", kv_write),
            PortFourLayerGeometry(PortName("kr_cache_out"), "output", kr_write),
            PortFourLayerGeometry(PortName("q_out"), "output", q_out_geom),
            PortFourLayerGeometry(PortName("q_rope_out"), "output", q_rope_geom),
        ))
    else:
        geoms.extend((
            PortFourLayerGeometry(PortName("kv_cache_ref"), "inout", kv_write),
            PortFourLayerGeometry(PortName("kr_cache_ref"), "inout", kr_write),
            PortFourLayerGeometry(PortName("query_out"), "output", q_out_geom),
            PortFourLayerGeometry(PortName("query_rope_out"), "output", q_rope_geom),
        ))
    return tuple(geoms)


def prolog_native_symbol(prolog_mode: MlaPrologMode) -> str:
    """Return canonical CANN ABI symbol string for ``prolog_mode``."""
    if prolog_mode == "mlapo":
        return "MlaPreprocess"
    if prolog_mode == "prolog_v4":
        return cann_symbols.MlaPrologV4WeightNz
    return cann_symbols.MlaPrologV3WeightNz


def resolve_effective_kv_lens(
    rctx: ReplicaBuildContext,
    plan: LayerPlan,
    *,
    has_indexer: bool,
    index_topk: int,
) -> tuple[int, ...]:
    """Compute active per-sequence KV tokens touched by attention (never the full pool!)."""
    mqsmla = is_mqsmla_plan(plan)
    effective: list[int] = []
    for seq_len in rctx.seq_lens:
        if mqsmla and plan.window > 0:
            win_toks = min(seq_len, plan.window)
            if plan.compress_ratio > 0:
                cmp_toks = seq_len // max(1, plan.compress_ratio)
                if has_indexer and index_topk > 0:
                    cmp_toks = min(cmp_toks, index_topk)
                effective.append(max(1, win_toks + cmp_toks) if seq_len > 0 else 0)
            else:
                effective.append(win_toks)
        elif has_indexer and index_topk > 0:
            effective.append(min(seq_len, index_topk))
        else:
            effective.append(seq_len)
    return tuple(effective)


def emit_dsa_indexer_subgraph(
    builder: LogicalGraphBuilder, ctx: LayerBuildContext, *, normed: TensorValue, q_normed: TensorValue | None,
    cap_decl: Slot[PhysicalCaptureDeclaration], explain: ExplainAccumulator,
    comp_normed: TensorValue | None = None, has_conv_state: bool = False,
) -> IndexerBuildResult:
    """[Cohesive-Pipeline] Emit DSA Lightning Indexer with paired_sfa, fused k_weights_proj, keypool, and C8KV ABI."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    owns_ik = bool(plan.owns_index_k)
    needs_q = bool(plan.indexer or plan.owns_topk or plan.index_query_per_layer)
    shares_ik = (not owns_ik) and 0 <= plan.index_k_owner_layer_id < plan.index
    shares_topk = (not needs_q) and 0 <= plan.topk_owner_layer_id < plan.index
    index_heads, index_dim, index_topk = plan.index_heads or 64, plan.index_dim or 128, plan.index_topk or 2048
    allocator_block, kernel_block = rctx.block_size, rctx.kernel_block_size
    index_pool_blocks = rctx.kv_pool_num_blocks * max(1, allocator_block // max(1, kernel_block))
    eff_idx_dt = resolve_effective_index_dtype(rctx)
    effective_kv_lens = resolve_effective_kv_lens(rctx, plan, has_indexer=(owns_ik or needs_q or shares_ik or shares_topk), index_topk=index_topk, )
    if not owns_ik and not needs_q and not shares_ik and not shares_topk:
        return IndexerBuildResult(None, None, None, effective_kv_lens, False, index_pool_blocks, kernel_block, ())

    tokens, hidden, q_lora = rctx.active_tokens, rctx.model.hidden_size, plan.q_lora_rank
    dcp = rctx.scenario.parallel.dcp
    eff_sharded_idx = (
        rctx.scenario.moe_comm.sfa_dcp_sharded_indexer
        if is_set(rctx.scenario.spec.opt.sfa_dcp_sharded_indexer)
        else dcp_indexer_sharded(rctx.model, Slot.of(rctx.bundle.case.runtime))
    )
    dcp_sharded = bool(eff_sharded_idx and dcp > 1 and owns_ik and needs_q)
    scan_lens = tuple(ceil(s / dcp) for s in rctx.seq_lens) if dcp_sharded else rctx.seq_lens
    idx_spans = tuple((q, c) for q, c in zip(rctx.q_lens, scan_lens, strict=True))
    use_aux_stream = (
        plan.mla_variant == "latent_mla" and plan.cache_kind == "dense"
        and bool(plan.indexer) and plan.index_kpool == 1 and not plan.mla_do_rope
        and rctx.role != "draft" and plan.scope != "draft"
        and (dcp > 1 or bool(rctx.scenario.moe_comm.multistream_shared_expert))
    )
    aux_stream = "dsa_indexer_aux" if use_aux_stream else ""
    rotate_basis = (
        (
            plan.mla_variant == "latent_mla" and plan.cache_kind == "dense"
            and plan.index_kpool == 1 and plan.index_input == "hidden"
            and index_dim == 128
            and eff_idx_dt not in {DTypeCode.BF16, DTypeCode.FP16, DTypeCode.FP32}
        )
        or (
            plan.compress_ratio > 1 and plan.compressor_kind == "weighted_pool"
            and plan.index_input != "compressed"
        )
    )

    if shares_topk:
        topk_stage = _owner_stage_for_layer(rctx, ctx.stage, plan.topk_owner_layer_id)
        owner_idx_id = NodeId(f"s{topk_stage}.l{plan.topk_owner_layer_id}.indexer")
        shared_topk = builder.input("sparse_indices", (tokens, 1, index_topk), DTypeCode.INT32, producer=owner_idx_id, port=PortName("sparse_indices"))
        ik_owner = plan.index_k_owner_layer_id if plan.index_k_owner_layer_id >= 0 else plan.topk_owner_layer_id
        ik_stage = _owner_stage_for_layer(rctx, ctx.stage, ik_owner)
        owner_pool = BufferName(f"s{ik_stage}.l{ik_owner}.dsa_index_pool")
        idx_read = make_paged_kv_geom(seq_lens=scan_lens, num_blocks=index_pool_blocks, block_size=kernel_block, head_dim=index_dim, dtype=eff_idx_dt, pool_id=owner_pool, access_mode="read")
        return IndexerBuildResult(
            topk_indices=shared_topk, index_store_op_id=None, indexer_op_id=None, effective_kv_lens=effective_kv_lens,
            is_dcp_sharded=False, index_pool_blocks=index_pool_blocks, index_block_size=kernel_block,
            indexer_read_geometries=(PortFourLayerGeometry(PortName("index_cache"), "input", idx_read),),
            is_quant_indexer=eff_idx_dt == DTypeCode.INT8,
            shared_topk_read_bytes=float(max(1, tokens * index_topk * 4)),
        )

    if shares_ik and not needs_q:
        ik_stage = _owner_stage_for_layer(rctx, ctx.stage, plan.index_k_owner_layer_id)
        owner_pool = BufferName(f"s{ik_stage}.l{plan.index_k_owner_layer_id}.dsa_index_pool")
        idx_read = make_paged_kv_geom(seq_lens=scan_lens, num_blocks=index_pool_blocks, block_size=kernel_block, head_dim=index_dim, dtype=eff_idx_dt, pool_id=owner_pool, access_mode="read")
        sh_int8 = eff_idx_dt == DTypeCode.INT8
        sh_q_dt, sh_w_dt = (DTypeCode.INT8, DTypeCode.FP16) if sh_int8 else (rctx.act_dtype, rctx.act_dtype)
        sh_q = builder.input("query", (tokens, index_heads, index_dim), sh_q_dt)
        sh_k = builder.input("key", (tokens, index_dim), eff_idx_dt)
        sh_w = builder.input("weights", (tokens, index_heads), sh_w_dt)
        sh_b, sh_c = (sh_w, (PortName("k"), sh_k)) if sh_int8 else (sh_k, (PortName("weights"), sh_w))
        shared_spec = SparseIndexerKernelSpec(
            variant="lightning_indexer_fused_topk", batch_size=len(idx_spans), query_tokens=tokens, scanned_rows=max(scan_lens, default=0),
            index_heads=index_heads, index_dim=index_dim, page_size=kernel_block, manager_block_size=allocator_block, topk_items=index_topk,
            fused_topk=True, causal=not plan.noncausal_attention, s2_splits=1, request_spans=idx_spans,
            query_dtype=sh_q_dt, cache_dtype=eff_idx_dt, head_weight_dtype=sh_w_dt, output_dtype=DTypeCode.INT32,
        )
        topk_out = builder.sparse_indexer(sh_q, sh_b, kind="indexer", spec=shared_spec, extra_inputs=(sh_c,), name="indexer", accepts_strided=True, capture=cap_decl)
        builder.add_control_dep(topk_out, normed)
        return IndexerBuildResult(
            topk_indices=topk_out, index_store_op_id=None, indexer_op_id=f"{ctx.prefix}.indexer", effective_kv_lens=effective_kv_lens,
            is_dcp_sharded=False, index_pool_blocks=index_pool_blocks, index_block_size=kernel_block,
            indexer_read_geometries=(PortFourLayerGeometry(PortName("index_cache"), "input", idx_read),), is_quant_indexer=sh_int8,
        )

    use_q_normed = q_normed is not None and q_lora > 0
    idx_q_in = q_normed if use_q_normed and q_normed is not None else normed
    idx_q_width = q_lora if use_q_normed else hidden
    idx_q_quant_in = idx_q_in.dtype != rctx.act_dtype

    def _emit_index_q() -> TensorValue:
        return builder.matmul(
            idx_q_in, weight_shape=(index_heads * index_dim, idx_q_width), transpose_b=True,
            weight_dtype=Slot.of(idx_q_in.dtype) if idx_q_quant_in else EMPTY_SLOT,
            compute_dtype=Slot.of(idx_q_in.dtype) if idx_q_quant_in else EMPTY_SLOT,
            output_dtype=Slot.of(rctx.act_dtype) if idx_q_quant_in else EMPTY_SLOT,
            name="index_q", stream=aux_stream, capture=cap_decl,
        )

    fp32_norm_op: str | None = None
    idx_k_normed: TensorValue | None = None
    index_pool_patch: CompressorPoolPatch | None = None
    idx_q: TensorValue
    if not owns_ik:
        idx_q = _emit_index_q()
        idx_weights = builder.matmul(normed, weight_shape=(index_heads, hidden), transpose_b=True, name="index_weights", capture=cap_decl)
    elif plan.index_input == "hidden" and plan.compress_ratio > 1:
        idx_q = _emit_index_q()
        idx_exp = max(1, plan.compressor_width)
        idx_comp_dim = index_dim * idx_exp
        is_gated_ring = plan.compressor_kind == "gated_ring"
        if is_gated_ring:
            idx_comp_in = builder.native_vector(
                ((PortName("x"), normed),), family=OpFamilyId("cast"),
                output_dtype=Slot.of(DTypeCode.FP32), name="index_compress_input_cast", capture=cap_decl,
            )[0]
            idx_cv = builder.matmul(
                idx_comp_in, weight_shape=(idx_comp_dim, hidden), transpose_b=True,
                output_dtype=Slot.of(DTypeCode.FP32), weight_dtype=Slot.of(DTypeCode.FP32),
                compute_dtype=Slot.of(DTypeCode.FP32), name="index_compress_values", capture=cap_decl,
            )
            idx_cg = builder.matmul(
                idx_comp_in, weight_shape=(idx_comp_dim, hidden), transpose_b=True,
                output_dtype=Slot.of(DTypeCode.FP32), weight_dtype=Slot.of(DTypeCode.FP32),
                compute_dtype=Slot.of(DTypeCode.FP32), name="index_compress_gates", capture=cap_decl,
            )
        else:
            idx_cv = builder.matmul(normed, weight_shape=(idx_comp_dim, hidden), transpose_b=True, name="index_compress_values", capture=cap_decl)
            idx_cg = builder.matmul(normed, weight_shape=(idx_comp_dim, hidden), transpose_b=True, name="index_compress_gates", capture=cap_decl)
        idx_conv_alias: StateAliasSpec | None = None
        if not has_conv_state:
            cid = StateHandleId(f"{ctx.prefix}.conv")
            builder.declare_state(cid, "conv", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
            idx_conv_alias = builder.advance_state_alias(cid, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(BufferName(f"{ctx.prefix}.idx_compressor_ring_pool")))
        idx_pool_params = CompressionPoolParams(
            completed_rows=max(1, tokens // max(1, plan.compress_ratio)),
            ratio=plan.compress_ratio, width=index_dim, expansion=idx_exp, valid_rows=tokens, index_pool=True,
        )
        if is_gated_ring:
            idx_pool_call = NativeCallDeclaration(
                outputs=(TensorGeometry(PortName("output"), Slot.of(rctx.act_dtype), Slot.of((tokens, index_dim))),),
            )
            idx_cp = builder.native_vector(
                ((PortName("values"), idx_cv), (PortName("gates"), idx_cg)),
                family=OpFamilyId("elementwise"), output_dtype=Slot.of(rctx.act_dtype),
                native_call=Slot.of(idx_pool_call), name="index_compress_pool", capture=cap_decl,
            )[0]
            idx_ring_call = NativeCallDeclaration(
                outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.FP32), Slot.of((max(1, tokens), 2 * idx_comp_dim))),),
            )
            builder.native_vector(
                ((PortName("values"), idx_cv), (PortName("gates"), idx_cg), (PortName("pooled"), idx_cp)),
                family=OpFamilyId("cache_store"), output_dtype=Slot.of(DTypeCode.FP32),
                native_call=Slot.of(idx_ring_call), name="index_compress_ring_cache_update", capture=cap_decl,
            )
            index_pool_patch = CompressorPoolPatch(
                op_id=f"{ctx.prefix}.index_compress_pool", is_gated_ring=True, conv_alias=idx_conv_alias,
                pool_params=idx_pool_params, compress_ratio=plan.compress_ratio, tokens=tokens, width=index_dim,
                ring_op_id=f"{ctx.prefix}.index_compress_ring_cache_update",
            )
            idx_k_normed = builder.norm(idx_cp, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="index_compress_norm").normed
        else:
            idx_comp_call = NativeCallDeclaration(
                abi_id=Slot.of(cann_symbols.Compressor),
                inputs=(
                    TensorGeometry(PortName("kv"), Slot.of(rctx.act_dtype), Slot.of((tokens, idx_comp_dim)), producer=Slot.of(NodeId(idx_cv.producer))),
                    TensorGeometry(PortName("score"), Slot.of(rctx.act_dtype), Slot.of((tokens, idx_comp_dim)), producer=Slot.of(NodeId(idx_cg.producer))),
                ),
                outputs=(TensorGeometry(PortName("out"), Slot.of(rctx.act_dtype), Slot.of((tokens, index_dim))),),
                native_kinds=(cann_symbols.Compressor,),
            )
            idx_cp = builder.native_vector(
                ((PortName("kv"), idx_cv), (PortName("score"), idx_cg)),
                family=OpFamilyId("elementwise"), output_dtype=Slot.of(rctx.act_dtype),
                native_call=Slot.of(idx_comp_call), name="index_compress_pool", capture=cap_decl,
            )[0]
            index_pool_patch = CompressorPoolPatch(
                op_id=f"{ctx.prefix}.index_compress_pool", is_gated_ring=False, conv_alias=idx_conv_alias,
                pool_params=idx_pool_params, compress_ratio=plan.compress_ratio, tokens=tokens, width=index_dim,
            )
            idx_k_normed = builder.norm(idx_cp, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="index_compress_norm").normed
        idx_weights = builder.matmul(normed, weight_shape=(index_heads, hidden), transpose_b=True, name="index_weights", capture=cap_decl)
    elif plan.index_kpool > 1:
        idx_q = _emit_index_q()
        pool = plan.index_kpool
        batch = max(1, len(rctx.views))
        cap_rows = max(1, min(tokens, tokens // pool + batch))
        cid = StateHandleId(f"{ctx.prefix}.conv")
        builder.declare_state(cid, "conv", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
        pool_alias = builder.advance_state_alias(cid, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(BufferName(f"{ctx.prefix}.index_pool_tail")))
        def _vp(p_name: str, dt: DTypeCode, sh: tuple[int, ...]) -> TensorPortContract:
            nb = tensor_bytes(sh, dt)
            return TensorPortContract(port_name=p_name, dtype=dt, storage_format="ND", logical_shape=sh, physical_shape=sh, payload_bytes=nb, physical_bytes=nb)
        gather_shape = (batch, pool, 2 * index_dim)
        state_shape = (1 + 2 * batch, pool, 2 * index_dim)
        gather_sem = VectorSemantics(
            inputs=((PortName("self"), _vp("self", DTypeCode.FP32, state_shape)), (PortName("index"), _vp("index", DTypeCode.INT64, gather_shape))),
            terms=(VectorTermBinding("out", "indexed_move", "gather", ("self", "index"), gather_shape, DTypeCode.FP32),),
            outputs=((PortName("out"), _vp("out", DTypeCode.FP32, gather_shape)),),
            independent_rows=0,
        )
        gather_call = NativeCallDeclaration(
            outputs=(TensorGeometry(PortName("out"), Slot.of(DTypeCode.FP32), Slot.of(gather_shape)),),
        )
        kp_state_gather = builder.native_vector(
            ((PortName("self"), normed),), family=OpFamilyId("copy"), output_dtype=Slot.of(DTypeCode.FP32),
            native_call=Slot.of(gather_call), name="cann_keypool_state_gather", capture=cap_decl,
        )[0]
        kp_call = NativeCallDeclaration(
            abi_id=Slot.of("KeyPool"), native_kinds=("KeyPool",),
            inputs=(
                TensorGeometry(PortName("hidden"), Slot.of(DTypeCode.BF16), Slot.of((tokens, hidden)), producer=Slot.of(NodeId(normed.producer))),
                TensorGeometry(PortName("state"), Slot.of(DTypeCode.FP32), Slot.of(gather_shape), producer=Slot.of(NodeId(kp_state_gather.producer))),
            ),
            outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.BF16), Slot.of((cap_rows, index_dim))),),
        )
        kp_out = builder.native_vector(
            ((PortName("hidden"), normed), (PortName("state"), kp_state_gather)),
            family=OpFamilyId("key_pool"), output_dtype=Slot.of(DTypeCode.BF16),
            native_call=Slot.of(kp_call), name="cann_key_pool", capture=cap_decl,
        )[0]
        w_qspec = (
            rctx.scenario.model_spec.quant.value
            if rctx.scenario.model_spec.quant.present and any(
                k == "indexer.weights" for k, _ in rctx.scenario.model_spec.quant.value.category_overrides
            )
            else (rctx.model.quant.value if rctx.model.quant.present else None)
        )
        w_act_fmt = (
            projection_quant(w_qspec, plan).for_category("indexer.weights").activation_format.strip().lower()
            if w_qspec is not None
            else ""
        )
        fp32_w_op: str | None = None
        fp32_w_scale_op: str | None = None
        fp32_w_target: DTypeCode | None = None
        if w_act_fmt in {"fp32", "float32"} and rctx.act_dtype != DTypeCode.FP32:
            idx_weights = builder.matmul(
                normed, weight_shape=(index_heads, hidden), transpose_b=True,
                weight_dtype=Slot.of(DTypeCode.FP32), compute_dtype=Slot.of(DTypeCode.FP32),
                output_dtype=Slot.of(DTypeCode.FP32), name="index_weights", capture=cap_decl,
            )
            fp32_w_op = f"{ctx.prefix}.index_weights"
            fp32_w_target = eff_idx_dt if eff_idx_dt in {DTypeCode.BF16, DTypeCode.FP16} else rctx.act_dtype
            scale_call = NativeCallDeclaration(
                abi_id=Slot.of(cann_symbols.Mul),
                outputs=(TensorGeometry(PortName("y"), Slot.of(fp32_w_target), Slot.of((tokens, index_heads))),),
                native_kinds=("Mul",),
            )
            idx_weights = builder.native_vector(
                ((PortName("x"), idx_weights),), family=OpFamilyId("elementwise"),
                output_dtype=Slot.of(fp32_w_target), native_call=Slot.of(scale_call),
                name="index_weights_scale", capture=cap_decl,
            )[0]
            fp32_w_scale_op = f"{ctx.prefix}.index_weights_scale"
        else:
            idx_weights = builder.matmul(normed, weight_shape=(index_heads, hidden), transpose_b=True, name="index_weights", capture=cap_decl)
        dsa_state_id = StateHandleId(f"{ctx.prefix}.dsa_index")
        builder.declare_state(dsa_state_id, "dsa_index", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
        idx_pool_id = BufferName(f"{ctx.prefix}.dsa_index_pool")
        dsa_alias = builder.advance_state_alias(dsa_state_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(idx_pool_id))
        idx_write_geom = make_paged_kv_geom(seq_lens=rctx.q_lens, num_blocks=index_pool_blocks, block_size=kernel_block, head_dim=index_dim, dtype=eff_idx_dt, pool_id=idx_pool_id, access_mode="write", )
        kp_cached = builder.cache_store(
            kp_out, kind="cache_store", cache_kind=Slot.of("index_store"), kv_plane_count=Slot.of(1),
            kv_layout="PA_BBND", output_dtype=Slot.of(eff_idx_dt),
            port_geometries=(PortFourLayerGeometry(PortName("index_cache"), "inout", idx_write_geom),),
            state_aliases=(dsa_alias,), name="cann_keypool_cache_write", capture=cap_decl,
        )
        native_rows = tokens + 1
        pool_topk = max(1, index_topk // pool)
        index_cols = index_topk + max(1, pool) - 1
        wave_rows = min(32, native_rows)
        n_waves = max(1, ceil(native_rows / max(1, wave_rows)))
        wave_scanned = [0 for _ in range(n_waves)]
        row_cursor = 0
        for view in rctx.views:
            if view.padding or int(view.q_len) <= 0:
                continue
            for offset in range(int(view.q_len)):
                visible = int(view.kv_len) if plan.noncausal_attention else int(view.context) + offset + 1
                req_pools = max(0, visible // max(1, pool))
                wave_idx = min(n_waves - 1, row_cursor // max(1, wave_rows))
                wave_scanned[wave_idx] += req_pools
                row_cursor += 1
        scanned_by_wave = tuple(max(1, sc) if (i == 0 and sum(wave_scanned) == 0) else sc for i, sc in enumerate(wave_scanned))
        max_visible_pools = max((max(0, s // max(1, pool)) for s in scan_lens), default=0)
        pool_params = PoolIndexerParams(
            physical_rows=native_rows, wave_rows=wave_rows, scanned_pools_by_wave=scanned_by_wave,
            sparse_count=pool_topk, sort_selected=max_visible_pools > pool_topk,
            index_columns=index_cols, return_values=False,
        )
        kp_idx_spec = SparseIndexerKernelSpec(
            variant="lightning_indexer_fused_topk", batch_size=len(idx_spans) + 1, query_tokens=native_rows,
            scanned_rows=max(1, max_visible_pools), index_heads=index_heads, index_dim=index_dim,
            page_size=kernel_block, manager_block_size=allocator_block, topk_items=index_topk,
            fused_topk=True, causal=not plan.noncausal_attention, compress_ratio=pool,
            request_spans=(*idx_spans, (1, 0)), query_dtype=eff_idx_dt, cache_dtype=eff_idx_dt,
            head_weight_dtype=DTypeCode.FP16 if eff_idx_dt == DTypeCode.INT8 else rctx.act_dtype,
            output_dtype=DTypeCode.INT32, pool_indexer=Slot.of(pool_params),
        )
        prep_shape, req_shape = (native_rows, index_heads, index_dim), (batch + 1,)
        prep_sem = VectorSemantics(
            inputs=((PortName("query"), _vp("query", eff_idx_dt, prep_shape)), (PortName("raw_lengths"), _vp("raw_lengths", DTypeCode.INT32, req_shape)), (PortName("raw_positions"), _vp("raw_positions", DTypeCode.INT32, req_shape))),
            terms=(
                VectorTermBinding("output", "indexed_move", "copy", ("query",), prep_shape, eff_idx_dt),
                VectorTermBinding("has_tokens", "compare", "gt", ("raw_lengths", 0), req_shape, DTypeCode.INT32, result_dtype=Slot.of(DTypeCode.BOOL)),
                VectorTermBinding("nonempty_indices", "select", "where", ("has_tokens", "raw_positions", 0), req_shape, DTypeCode.INT32),
            ),
            outputs=((PortName("output"), _vp("output", eff_idx_dt, prep_shape)), (PortName("nonempty_indices"), _vp("nonempty_indices", DTypeCode.INT32, req_shape))),
            independent_rows=0,
        )
        prep_call = NativeCallDeclaration(
            outputs=(TensorGeometry(PortName("output"), Slot.of(eff_idx_dt), Slot.of(prep_shape)),),
            native_kinds=("_prepare_nonempty_keypool_inputs_kernel",),
        )
        kp_prep = builder.native_vector(
            ((PortName("query"), idx_q),), family=OpFamilyId("elementwise"),
            output_dtype=Slot.of(eff_idx_dt),
            native_call=Slot.of(prep_call),
            name="cann_keypool_nonempty_inputs", capture=cap_decl,
        )[0]
        kp_topk = builder.sparse_indexer(kp_prep, kp_cached, kind="indexer", spec=kp_idx_spec, name="cann_pool_key_indexer", accepts_strided=True, capture=cap_decl, )
        builder.add_control_dep(kp_topk, idx_weights)
        pack_in_sh, pack_seq_sh, pack_out_sh = (native_rows, index_cols), (tokens,), (tokens, index_cols)
        pack_sem = VectorSemantics(
            inputs=(
                (PortName("pool_indices"), _vp("pool_indices", DTypeCode.INT32, pack_in_sh)),
                (PortName("seq_lens"), _vp("seq_lens", DTypeCode.INT32, pack_seq_sh)),
            ),
            terms=(
                VectorTermBinding("gathered_slots", "indexed_move", "gather", ("pool_indices", "seq_lens"), pack_out_sh, DTypeCode.INT32),
                VectorTermBinding("seq_lens_view", "broadcast", "expand", ("seq_lens",), pack_out_sh, DTypeCode.INT32),
                VectorTermBinding("token_indices", "binary", "min", ("gathered_slots", "seq_lens_view"), pack_out_sh, DTypeCode.INT32),
            ),
            outputs=((PortName("token_indices"), _vp("token_indices", DTypeCode.INT32, pack_out_sh)),),
            independent_rows=0,
        )
        pack_call = NativeCallDeclaration(
            outputs=(TensorGeometry(PortName("token_indices"), Slot.of(DTypeCode.INT32), Slot.of(pack_out_sh)),),
            native_kinds=("_pack_indices_kernel",),
        )
        kp_packed = builder.native_vector(
            ((PortName("pool_indices"), kp_topk),), family=OpFamilyId("elementwise"),
            output_dtype=Slot.of(DTypeCode.INT32), native_call=Slot.of(pack_call),
            name="index_topk", capture=cap_decl,
        )[0]
        idx_read_geom = make_paged_kv_geom(seq_lens=scan_lens, num_blocks=index_pool_blocks, block_size=kernel_block, head_dim=index_dim, dtype=eff_idx_dt, pool_id=idx_pool_id, access_mode="read", )
        return IndexerBuildResult(
            topk_indices=kp_packed, index_store_op_id=f"{ctx.prefix}.cann_keypool_cache_write",
            indexer_op_id=f"{ctx.prefix}.cann_pool_key_indexer", effective_kv_lens=effective_kv_lens,
            is_dcp_sharded=False, index_pool_blocks=index_pool_blocks, index_block_size=kernel_block,
            indexer_read_geometries=(PortFourLayerGeometry(PortName("index_cache"), "input", idx_read_geom),),
            is_keypool=True, keypool_score_dtype=eff_idx_dt,
            keypool_cache_write_op_id=f"{ctx.prefix}.cann_keypool_cache_write",
            keypool_conv_alias=pool_alias,
            keypool_prep_semantics=prep_sem,
            keypool_state_gather_op_id=f"{ctx.prefix}.cann_keypool_state_gather",
            keypool_state_gather_semantics=gather_sem,
            keypool_state_shape=Slot.of(state_shape),
            keypool_pack_op_id=f"{ctx.prefix}.index_topk",
            keypool_pack_semantics=pack_sem,
            fp32_index_weights_op_id=fp32_w_op,
            fp32_index_weights_scale_op_id=fp32_w_scale_op,
            fp32_index_weights_target_dtype=fp32_w_target,
        )
    elif uses_fused_sparse_projections(ctx):
        kw_proj = builder.matmul(normed, weight_shape=(index_dim + index_heads, hidden), transpose_b=True, name="k_weights_proj", capture=cap_decl)
        idx_k_raw = builder.narrow(kw_proj, axis=1, start=0, length=index_dim)
        idx_weights_raw = builder.narrow(kw_proj, axis=1, start=index_dim, length=index_heads)
        if eff_idx_dt in {DTypeCode.BF16, DTypeCode.FP16} and rctx.act_dtype != DTypeCode.FP32:
            norm_fp32 = builder.norm(idx_k_raw, kind="layernorm", eps=Slot.of(1e-6), has_weight=True, has_norm_bias=True, output_dtype=Slot.of(DTypeCode.FP32), name="index_norm", ).normed
            fp32_norm_op = f"{ctx.prefix}.index_norm"
            idx_k_normed = builder.materialize_view(norm_fp32, name="index_norm_output", required_dtype=Slot.of(rctx.act_dtype))
        else:
            idx_k_normed = builder.norm(idx_k_raw, kind="layernorm", eps=Slot.of(1e-6), has_weight=True, has_norm_bias=True, name="index_norm").normed
        idx_q = _emit_index_q()
        idx_weights = builder.materialize_view(idx_weights_raw, name="index_weights")
    else:
        idx_q = _emit_index_q()
        k_src = comp_normed if (plan.index_input == "compressed" and comp_normed is not None) else normed
        idx_k = builder.matmul(k_src, weight_shape=(index_dim, k_src.layout.shape[-1]), transpose_b=True, name="index_k", capture=cap_decl)
        idx_uses_rmsnorm = plan.compressor_kind == "gated_ring" and plan.index_input == "compressed"
        idx_k_normed = builder.norm(
            idx_k,
            kind="rmsnorm" if idx_uses_rmsnorm else "layernorm",
            eps=Slot.of(rctx.model.norm_eps),
            has_weight=True,
            has_norm_bias=not idx_uses_rmsnorm,
            name="index_k_norm",
        ).normed
        idx_weights = builder.matmul(normed, weight_shape=(index_heads, hidden), transpose_b=True, name="index_weights", capture=cap_decl)

    idx_q_rotary_op: str | None = None
    idx_k_rotary_op: str | None = None
    idx_basis_scale_op: str | None = None
    index_rope = plan.qk_rope_head_dim if (plan.mla_do_rope and not plan.mla_use_nope and plan.qk_rope_head_dim > 0) else 0
    unfused_basis_scale = rotate_basis and not uses_fused_sparse_projections(ctx)
    if plan.index_kpool == 1:
        idx_q_3d = builder.reshape(idx_q, (tokens, index_heads, index_dim))
        if index_rope > 0:
            idx_q = builder.native_vector(
                ((PortName("qk"), idx_q_3d),), family=OpFamilyId("rotary"),
                output_dtype=Slot.of(idx_q.dtype),
                output_layout=Slot.of(TensorLayout.contiguous((tokens, index_heads, index_dim))),
                name="index_query_rotary", capture=cap_decl,
            )[0]
            idx_q_rotary_op = f"{ctx.prefix}.index_query_rotary"
        else:
            idx_q = builder.native_vector(
                ((PortName("x"), idx_q),), family=OpFamilyId("view"),
                output_dtype=Slot.of(idx_q.dtype),
                output_layout=Slot.of(TensorLayout.contiguous((tokens, index_heads, index_dim))),
                name="index_q_view",
            )[0]
        if rotate_basis:
            idx_q_2d = builder.reshape(idx_q, (tokens * index_heads, index_dim), name="index_query_hadamard_in")
            idx_q_rot_2d = builder.matmul(
                idx_q_2d, weight_shape=(index_dim, index_dim), transpose_b=True,
                name="index_query_hadamard", stream=aux_stream, capture=cap_decl,
            )
            if unfused_basis_scale:
                scale_nc = NativeCallDeclaration(
                    abi_id=Slot.of(cann_symbols.Mul),
                    outputs=(TensorGeometry(PortName("y"), Slot.of(rctx.act_dtype), Slot.of((tokens * index_heads, index_dim))),),
                    native_kinds=("Mul",),
                )
                idx_q_rot_2d = builder.native_vector(
                    ((PortName("x"), idx_q_rot_2d),), family=OpFamilyId("elementwise"),
                    output_dtype=Slot.of(rctx.act_dtype), native_call=Slot.of(scale_nc),
                    name="index_query_basis_scale", capture=cap_decl,
                )[0]
                idx_basis_scale_op = f"{ctx.prefix}.index_query_basis_scale"
            idx_q = (
                idx_q_rot_2d
                if (unfused_basis_scale and eff_idx_dt == DTypeCode.INT8)
                else builder.reshape(idx_q_rot_2d, (tokens, index_heads, index_dim), name="index_query_hadamard_out")
            )

    if owns_ik and idx_k_normed is not None and index_rope > 0 and not (plan.compress_ratio > 1 and plan.index_input == "hidden"):
        idx_k_normed = builder.native_vector(
            ((PortName("qk"), idx_k_normed),), family=OpFamilyId("rotary"),
            output_dtype=Slot.of(idx_k_normed.dtype),
            output_layout=Slot.of(TensorLayout.contiguous((tokens, index_dim))),
            name="index_rotary", capture=cap_decl,
        )[0]
        idx_k_rotary_op = f"{ctx.prefix}.index_rotary"

    if owns_ik and idx_k_normed is not None and rotate_basis and plan.compressor_kind != "weighted_pool":
        idx_k_normed = builder.matmul(
            idx_k_normed, weight_shape=(index_dim, index_dim), transpose_b=True,
            name="index_key_hadamard", stream=aux_stream, capture=cap_decl,
        )

    arch = rctx.scenario.hardware.arch_family
    pcp = max(1, rctx.scenario.parallel.pcp)
    is_int8_idx = eff_idx_dt == DTypeCode.INT8
    is_fp8_idx = eff_idx_dt == DTypeCode.FP8_E4M3
    uses_triton_int8_iqc = bool(
        is_int8_idx and arch == "A3" and pcp <= 1
        and index_dim == 128 and plan.index_kpool == 1 and plan.cache_kind == "dense"
        and 0 < tokens <= 128 and owns_ik and idx_k_normed is not None
    )
    uses_a5_iqc = bool(
        is_fp8_idx and arch == "A5"
        and plan.index_kpool == 1 and plan.cache_kind == "dense"
        and owns_ik and idx_k_normed is not None
    )
    index_quant_op: str | None = None
    idx_key_quant_op: str | None = None
    idx_scale_cast_op: str | None = None
    idx_scale_store_op: str | None = None
    idx_scale_stored: TensorValue | None = None
    if is_int8_idx:
        q_quant = builder.dynamic_quant(idx_q, dtype=DTypeCode.INT8, scale_dtype=DTypeCode.FP16, name="index_query_quantize")
        index_quant_op = f"{ctx.prefix}.index_query_quantize"
        cast_call = NativeCallDeclaration(outputs=(TensorGeometry(PortName("y"), Slot.of(DTypeCode.FP16), Slot.of(idx_weights.layout.shape)),), native_kinds=("aclnnCast",), )
        w_operand = builder.native_vector(inputs=((PortName("x"), idx_weights),), family=OpFamilyId("cast"), native_call=Slot.of(cast_call), name="index_weights_fp16", capture=cap_decl, )[0]
        idx_q_operand, head_w_dt = q_quant.payload, DTypeCode.FP16
        if uses_triton_int8_iqc or uses_a5_iqc:
            idx_k_operand: TensorValue | None = idx_k_normed
        elif idx_k_normed is not None:
            k_quant = builder.dynamic_quant(idx_k_normed, dtype=DTypeCode.INT8, scale_dtype=DTypeCode.FP32, name="index_key_quantize")
            idx_key_quant_op = f"{ctx.prefix}.index_key_quantize"
            idx_k_operand = k_quant.payload
            sc_cast_call = NativeCallDeclaration(outputs=(TensorGeometry(PortName("y"), Slot.of(DTypeCode.FP16), Slot.of((tokens, 1))),), native_kinds=("aclnnCast",), )
            k_scale_fp16 = builder.native_vector(
                inputs=((PortName("x"), k_quant.scale),), family=OpFamilyId("cast"),
                output_dtype=Slot.of(DTypeCode.FP16), native_call=Slot.of(sc_cast_call),
                name="index_scale_cast", capture=cap_decl,
            )[0]
            idx_scale_cast_op = f"{ctx.prefix}.index_scale_cast"
            idx_scale_stored = builder.cache_store(
                k_scale_fp16, kind="cache_store", cache_kind=Slot.of("index_scale_store"),
                kv_plane_count=Slot.of(1), kv_layout="PA_BBND", row_bytes=Slot.of(2),
                output_dtype=Slot.of(DTypeCode.FP16), name="index_scale_store", capture=cap_decl,
            )
            idx_scale_store_op = f"{ctx.prefix}.index_scale_store"
        else:
            idx_k_operand = None
    elif is_fp8_idx and arch == "A5":
        q_quant = builder.dynamic_quant(idx_q, dtype=DTypeCode.FP8_E4M3, scale_dtype=DTypeCode.FP32, name="index_query_quantize")
        index_quant_op = f"{ctx.prefix}.index_query_quantize"
        cast_call = NativeCallDeclaration(outputs=(TensorGeometry(PortName("y"), Slot.of(DTypeCode.FP32), Slot.of(idx_weights.layout.shape)),), native_kinds=("aclnnCast",), )
        w_operand = builder.native_vector(inputs=((PortName("x"), idx_weights),), family=OpFamilyId("cast"), native_call=Slot.of(cast_call), name="index_weights_fp32", capture=cap_decl, )[0]
        idx_q_operand, head_w_dt = q_quant.payload, DTypeCode.FP32
        idx_k_operand = idx_k_normed if uses_a5_iqc else (
            builder.dynamic_quant(idx_k_normed, dtype=DTypeCode.FP8_E4M3, scale_dtype=DTypeCode.FP32, name="index_key_quantize").payload
            if idx_k_normed is not None else None
        )
    else:
        idx_q_operand, idx_k_operand, w_operand, head_w_dt = idx_q, idx_k_normed, idx_weights, rctx.act_dtype

    idx_store_op: str | None = None
    if owns_ik and idx_k_operand is not None:
        dsa_state_id = StateHandleId(f"{ctx.prefix}.dsa_index")
        builder.declare_state(dsa_state_id, "dsa_index", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
        idx_pool_id = BufferName(f"{ctx.prefix}.dsa_index_pool")
        dsa_alias = builder.advance_state_alias(dsa_state_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(idx_pool_id))
        idx_write_geom = make_paged_kv_geom(seq_lens=rctx.q_lens, num_blocks=index_pool_blocks, block_size=kernel_block, head_dim=index_dim, dtype=eff_idx_dt, pool_id=idx_pool_id, access_mode="write", )
        store_ctrl = (NodeId(idx_scale_stored.producer),) if idx_scale_stored is not None else ()
        idx_stored = builder.cache_store(
            idx_k_operand, kind="cache_store", cache_kind=Slot.of("index_store"), kv_plane_count=Slot.of(1),
            kv_layout="PA_BBND",
            output_dtype=Slot.of(eff_idx_dt) if (uses_triton_int8_iqc or uses_a5_iqc) else EMPTY_SLOT,
            port_geometries=(PortFourLayerGeometry(PortName("index_cache"), "inout", idx_write_geom),),
            state_aliases=(dsa_alias,), control_deps=store_ctrl, name="index_cache_store", capture=cap_decl,
        )
        idx_store_op = f"{ctx.prefix}.index_cache_store"
    else:
        ik_stage = _owner_stage_for_layer(rctx, ctx.stage, plan.index_k_owner_layer_id)
        idx_pool_id = BufferName(f"s{ik_stage}.l{plan.index_k_owner_layer_id}.dsa_index_pool")
        owner_store_id = NodeId(f"s{ik_stage}.l{plan.index_k_owner_layer_id}.index_cache_store")
        idx_stored = builder.input("index_cache", (tokens, index_dim), eff_idx_dt, producer=owner_store_id, port=PortName("output"))

    model_idx_dtype = (
        rctx.model.quant.value.index_dtype.strip().lower()
        if rctx.model.quant.present and rctx.model.quant.value.index_dtype
        else ""
    )
    model_idx_scale = (
        rctx.model.quant.value.index_scale_dtype.strip().lower()
        if rctx.model.quant.present and rctx.model.quant.value.index_scale_dtype
        else ""
    )
    idx_scale_str = model_idx_scale or ("fp16" if is_int8_idx else "")
    use_complete_qli_v2 = bool(
        is_int8_idx and not dcp_sharded and plan.index_kpool == 1 and not plan.candidate_filter
        and index_dim == 128 and index_heads == 64 and index_topk <= 2048
        and 1 <= plan.compress_ratio <= 128 and (plan.compress_ratio & (plan.compress_ratio - 1)) == 0
        and idx_scale_str == "fp16"
        and (not model_idx_dtype or model_idx_dtype == "int8")
        and (not model_idx_scale or model_idx_scale == "fp16")
    )
    idx_spec = SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk", batch_size=len(idx_spans), query_tokens=tokens,
        scanned_rows=max(scan_lens, default=0), index_heads=index_heads, index_dim=index_dim,
        page_size=kernel_block, manager_block_size=allocator_block, topk_items=index_topk,
        fused_topk=True, causal=not plan.noncausal_attention, compress_ratio=max(1, plan.compress_ratio),
        s2_splits=dcp if dcp_sharded else 1,
        request_spans=idx_spans, query_dtype=idx_q_operand.dtype, cache_dtype=eff_idx_dt,
        head_weight_dtype=head_w_dt, output_dtype=DTypeCode.INT32,
        return_values=dcp_sharded or use_complete_qli_v2,
    )
    idx_read_geom = make_paged_kv_geom(seq_lens=scan_lens, num_blocks=index_pool_blocks, block_size=kernel_block, head_dim=index_dim, dtype=eff_idx_dt, pool_id=idx_pool_id, access_mode="read", )
    is_quant_idx = is_int8_idx or (is_fp8_idx and arch == "A5")
    # QuantLightningIndexerV2 lowering binds (q, w, k) in order; BF16 LightningIndexer binds (q, k, weights).
    idx_second, idx_third = (w_operand, (PortName("k"), idx_stored)) if is_quant_idx else (idx_stored, (PortName("weights"), w_operand))
    sharded_patches: list[ShardedMergeNodePatch] = []
    sharded_score_dt = DTypeCode.BF16 if is_quant_idx else DTypeCode.FP32
    if dcp_sharded:
        local_topk, local_scores = builder.sparse_indexer(idx_q_operand, idx_second, kind="indexer", spec=idx_spec, return_values=True, extra_inputs=(idx_third,), name="indexer", accepts_strided=True, capture=cap_decl, )
        topk_id = local_topk.producer
        is_a5 = arch == "A5"
        r_tile = sharded_indexer_tile_rows(dcp, index_topk)
        cand_tiles = max(1, sharded_candidate_allgather_tiles(tokens, dcp, index_topk))
        presorted = index_topk == SHARDED_FUSED_SORT_TOPK
        gather_kern = "GatherElements" if is_a5 else "GatherElementsV2"
        pack_seq: tuple[str, ...] = (
            ("_prepare_local_sort_inputs", "Sort", "GatherElements", "Sort", "GatherElements", "_pack_candidates")
            if is_a5 else
            ("_prepare_local_sort_inputs", "Sort", "Cast", "GatherElementsV2", "Sort", "Cast", "GatherElementsV2", "_pack_candidates")
        )
        remaining = tokens
        last_merge_val: TensorValue = local_topk
        last_merge_id = topk_id
        for tile_idx in range(cand_tiles):
            tile_rows = min(r_tile, remaining)
            remaining -= tile_rows
            if tile_rows <= 0:
                break
            tile_sh = (tile_rows, index_topk)
            suffix = "" if tile_idx == 0 else f"_t{tile_idx}"
            tile_ctrl = (last_merge_id,) if tile_idx > 0 else ()
            tile_fused = presorted and sharded_fused_sort_eligible(world_size=dcp, topk=index_topk, rows=tile_rows)
            if not presorted or tile_fused:
                pack_kern = "_pack_sorted_candidates" if tile_fused else "_pack_candidates"
                merge_kerns: tuple[str, ...] = (
                    (
                        ("_unpack_candidates", "Sort", "GatherElements", "Sort", "GatherElements", "_select_local_candidates")
                        if is_a5 else
                        ("_unpack_candidates", "Sort", "Cast", "GatherElementsV2", "Sort", "Cast", "GatherElementsV2", "_select_local_candidates")
                    )
                    if not presorted else ("_merge_owner_prefix",)
                )
                pack_call = NativeCallDeclaration(
                    outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of((tile_rows, index_topk, 2))),),
                )
                pack_val = builder.native_vector(
                    ((PortName("output"), local_topk), (PortName("candidate_scores"), local_scores)),
                    family=OpFamilyId("elementwise"),
                    output_dtype=Slot.of(DTypeCode.INT32),
                    native_call=Slot.of(pack_call),
                    extra_deps=tuple(NodeId(c) for c in tile_ctrl),
                    name=f"candidate_pack{suffix}", capture=cap_decl,
                )[0]
                sharded_patches.append(ShardedMergeNodePatch(
                    op_id=pack_val.producer, kind="pack", kernel=pack_kern, native_kinds=(pack_kern,),
                    shape=(tile_rows, index_topk, 2), dcp_degree=dcp, fused_sort=tile_fused,
                    input_port_refs=((topk_id, "output"), (topk_id, "candidate_scores")), control_deps=tile_ctrl,
                ))
                gather_dep_val = pack_val
            else:
                merge_kerns = ("_merge_owner_prefix",)
                prep_val = builder.native_vector(
                    ((PortName("output"), local_topk), (PortName("candidate_scores"), local_scores)),
                    family=OpFamilyId("elementwise"),
                    output_dtype=Slot.of(DTypeCode.FP32),
                    output_layout=Slot.of(TensorLayout.contiguous(tile_sh)),
                    extra_deps=tuple(NodeId(c) for c in tile_ctrl),
                    name=f"candidate_sort_prepare{suffix}", capture=cap_decl,
                )[0]
                sharded_patches.append(ShardedMergeNodePatch(
                    op_id=prep_val.producer, kind="prepare", kernel="_prepare_local_sort_inputs",
                    native_kinds=("_prepare_local_sort_inputs",), shape=tile_sh, dcp_degree=dcp,
                    input_port_refs=((topk_id, "output"), (topk_id, "candidate_scores")), control_deps=tile_ctrl,
                ))
                sort_ids_val = builder.native_vector(
                    ((PortName("x"), prep_val),), family=OpFamilyId("topk"),
                    output_dtype=Slot.of(DTypeCode.FP32), output_layout=Slot.of(TensorLayout.contiguous(tile_sh)),
                    name=f"candidate_sort_ids{suffix}", capture=cap_decl,
                )[0]
                sharded_patches.append(ShardedMergeNodePatch(
                    op_id=sort_ids_val.producer, kind="sort", kernel="Sort", native_kinds=("Sort",),
                    shape=tile_sh, dcp_degree=dcp, input_port_refs=((prep_val.producer, "keys"),),
                ))
                id_idx_val = sort_ids_val
                if not is_a5:
                    id_idx_val = builder.native_vector(
                        ((PortName("x"), sort_ids_val),), family=OpFamilyId("cast"),
                        output_dtype=Slot.of(DTypeCode.INT32), output_layout=Slot.of(TensorLayout.contiguous(tile_sh)),
                        name=f"candidate_sort_cast{suffix}", capture=cap_decl,
                    )[0]
                    sharded_patches.append(ShardedMergeNodePatch(
                        op_id=id_idx_val.producer, kind="sort_cast", kernel="Cast", native_kinds=("Cast",),
                        shape=tile_sh, dcp_degree=dcp, input_port_refs=((sort_ids_val.producer, "indices"),),
                    ))
                g_scores_val = builder.native_vector(
                    ((PortName("x"), prep_val), (PortName("index"), id_idx_val)), family=OpFamilyId("elementwise"),
                    output_dtype=Slot.of(DTypeCode.FP32), output_layout=Slot.of(TensorLayout.contiguous(tile_sh)),
                    name=f"candidate_gather_scores{suffix}", capture=cap_decl,
                )[0]
                sharded_patches.append(ShardedMergeNodePatch(
                    op_id=g_scores_val.producer, kind="gather", kernel=gather_kern, native_kinds=(gather_kern,),
                    shape=tile_sh, dcp_degree=dcp,
                    input_port_refs=((prep_val.producer, "values"), (id_idx_val.producer, "indices")),
                ))
                sort_sc_val = builder.native_vector(
                    ((PortName("x"), g_scores_val),), family=OpFamilyId("topk"),
                    output_dtype=Slot.of(DTypeCode.FP32), output_layout=Slot.of(TensorLayout.contiguous(tile_sh)),
                    name=f"candidate_sort_scores{suffix}", capture=cap_decl,
                )[0]
                sharded_patches.append(ShardedMergeNodePatch(
                    op_id=sort_sc_val.producer, kind="sort", kernel="Sort", native_kinds=("Sort",),
                    shape=tile_sh, dcp_degree=dcp, input_port_refs=((g_scores_val.producer, "output"),),
                ))
                sc_idx_val = sort_sc_val
                if not is_a5:
                    sc_idx_val = builder.native_vector(
                        ((PortName("x"), sort_sc_val),), family=OpFamilyId("cast"),
                        output_dtype=Slot.of(DTypeCode.INT32), output_layout=Slot.of(TensorLayout.contiguous(tile_sh)),
                        name=f"candidate_sort_cast_scores{suffix}", capture=cap_decl,
                    )[0]
                    sharded_patches.append(ShardedMergeNodePatch(
                        op_id=sc_idx_val.producer, kind="sort_cast", kernel="Cast", native_kinds=("Cast",),
                        shape=tile_sh, dcp_degree=dcp, input_port_refs=((sort_sc_val.producer, "indices"),),
                    ))
                g_ids_val = builder.native_vector(
                    ((PortName("x"), sort_ids_val), (PortName("index"), sc_idx_val)), family=OpFamilyId("elementwise"),
                    output_dtype=Slot.of(DTypeCode.FP32), output_layout=Slot.of(TensorLayout.contiguous(tile_sh)),
                    name=f"candidate_gather_ids{suffix}", capture=cap_decl,
                )[0]
                sharded_patches.append(ShardedMergeNodePatch(
                    op_id=g_ids_val.producer, kind="gather", kernel=gather_kern, native_kinds=(gather_kern,),
                    shape=tile_sh, dcp_degree=dcp,
                    input_port_refs=((sort_ids_val.producer, "values"), (sc_idx_val.producer, "indices")),
                ))
                pack_call = NativeCallDeclaration(
                    outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of((tile_rows, index_topk, 2))),),
                )
                pack_val = builder.native_vector(
                    ((PortName("x"), g_ids_val), (PortName("scores"), sort_sc_val)), family=OpFamilyId("elementwise"),
                    output_dtype=Slot.of(DTypeCode.INT32),
                    native_call=Slot.of(pack_call),
                    name=f"candidate_pack{suffix}", capture=cap_decl,
                )[0]
                sharded_patches.append(ShardedMergeNodePatch(
                    op_id=pack_val.producer, kind="pack", kernel="_pack_candidates", native_kinds=pack_seq,
                    shape=(tile_rows, index_topk, 2), dcp_degree=dcp,
                    input_port_refs=((g_ids_val.producer, "output"), (sort_sc_val.producer, "values")),
                ))
                gather_dep_val = pack_val
            gather_in_4d = builder.reshape(gather_dep_val, (1, tile_rows, index_topk, 2))
            gathered_val = builder.collective(
                gather_in_4d, kind="allgather", axis="cp", group_size=dcp, dim=0,
                name=f"candidate_gather{suffix}", stream="cp_comm_stream", capture=cap_decl,
            )
            sharded_patches.append(ShardedMergeNodePatch(
                op_id=gathered_val.producer, kind="allgather", kernel="", native_kinds=(),
                shape=(dcp, tile_rows, index_topk, 2), dcp_degree=dcp,
                wire_bytes=float(tile_rows * index_topk * 8 * max(0, dcp - 1)),
            ))
            merge_route: CandidateMergeRoute = "full_sort" if not presorted else ("empty_local" if max(scan_lens, default=0) <= 0 else "owner_prefix")
            merge_geom = CandidateMergeParams(tile_rows, index_topk, dcp, merge_route, not is_a5)
            merge_call = NativeCallDeclaration(
                outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of(tile_sh)),),
            )
            merge_val = builder.native_vector(
                ((PortName("x"), gathered_val),), family=OpFamilyId("topk"),
                output_dtype=Slot.of(DTypeCode.INT32),
                native_call=Slot.of(merge_call),
                name=f"candidate_merge{suffix}", capture=cap_decl,
            )[0]
            sharded_patches.append(ShardedMergeNodePatch(
                op_id=merge_val.producer, kind="merge", kernel=merge_kerns[0], native_kinds=merge_kerns,
                shape=tile_sh, dcp_degree=dcp, fused_sort=tile_fused, merge_params=merge_geom,
            ))
            last_merge_val = merge_val
            last_merge_id = merge_val.producer
        topk_out = last_merge_val
    elif use_complete_qli_v2:
        topk_out, _v2_scores = builder.sparse_indexer(idx_q_operand, idx_second, kind="indexer", spec=idx_spec, return_values=True, extra_inputs=(idx_third,), name="indexer", accepts_strided=True, capture=cap_decl, )
    else:
        topk_out = builder.sparse_indexer(idx_q_operand, idx_second, kind="indexer", spec=idx_spec, extra_inputs=(idx_third,), name="indexer", accepts_strided=True, capture=cap_decl, )

    indexer_op = f"{ctx.prefix}.indexer"
    explain.add_node(
        f"op:{indexer_op}", "logical_op", f"L{ctx.layer_idx} DSA lightning indexer",
        (("index_topk", str(index_topk)), ("allocator_block_size", str(allocator_block)),
         ("kernel_block_size", str(kernel_block)), ("sfa_dcp_sharded", str(dcp_sharded))),
    )
    explain.link("policy:block_geometry", f"op:{indexer_op}", "binds_indexer_block_geometry")
    if dcp_sharded:
        explain.link("policy:parallel", f"op:{indexer_op}", "shards_indexer_across_dcp")
    return IndexerBuildResult(
        topk_indices=topk_out, index_store_op_id=idx_store_op, indexer_op_id=indexer_op,
        effective_kv_lens=effective_kv_lens, is_dcp_sharded=dcp_sharded,
        index_pool_blocks=index_pool_blocks, index_block_size=kernel_block,
        indexer_read_geometries=(PortFourLayerGeometry(PortName("index_cache"), "input", idx_read_geom),),
        index_quant_op_id=index_quant_op, is_quant_indexer=is_quant_idx,
        use_complete_qli_v2=use_complete_qli_v2,
        index_key_quant_op_id=idx_key_quant_op,
        index_scale_cast_op_id=idx_scale_cast_op,
        index_scale_store_op_id=idx_scale_store_op,
        index_basis_scale_op_id=idx_basis_scale_op,
        fp32_index_norm_op_id=fp32_norm_op,
        index_q_rotary_op_id=idx_q_rotary_op, index_k_rotary_op_id=idx_k_rotary_op,
        index_pool_patch=index_pool_patch,
        uses_dsa_indexer_aux=use_aux_stream,
        uses_triton_int8_iqc=uses_triton_int8_iqc,
        uses_a5_iqc=uses_a5_iqc,
        index_dtype=eff_idx_dt,
        sharded_merge_patches=tuple(sharded_patches),
        sharded_score_dtype=sharded_score_dt,
    )


def emit_turboquant_multi_plane_cache(
    builder: LogicalGraphBuilder,
    ctx: LayerBuildContext,
    *,
    kv_c: TensorValue,
    k_pe_rot: TensorValue | None,
    qprof: MlaQuantProfile,
    kv_lora: int,
    rope_dim: int,
    effective_kv_lens: tuple[int, ...],
) -> CompressedCacheResult:
    """Emit TurboQuant heterogeneous multi-plane compressed KV + scale pools via ``cache_store_multi``."""
    rctx = ctx.replica_ctx
    plan = ctx.plan
    kv_state_id = StateHandleId(f"{ctx.prefix}.kv_latent")
    builder.declare_state(kv_state_id, "kv_latent", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
    payload_pool = BufferName(f"{ctx.prefix}.tq_compressed_kv_pool")
    scale_pool = BufferName(f"{ctx.prefix}.tq_scale_pool")
    rope_pool = BufferName(f"{ctx.prefix}.tq_rope_pool")
    kv_alias = builder.advance_state_alias(kv_state_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(payload_pool))
    scale_cols = max(1, ceil(kv_lora / _TURBOQUANT_SCALE_GROUP))
    row_bytes = _TURBOQUANT_V4_ROW_BYTES if qprof.fa_quant_mode == "turboquant_v4" else _TURBOQUANT_SFA_ROW_BYTES

    planes: list[CompressedCachePlaneSpec] = [
        CompressedCachePlaneSpec(
            port=PortName("compressed_kv"), dtype=DTypeCode.INT4, trailing_dims=(1, kv_lora),
            scale_port=Slot.of(PortName("kv_scales")), scale_dtype=Slot.of(DTypeCode.BF16),
            scale_group_size=_TURBOQUANT_SCALE_GROUP,
        )
    ]
    if k_pe_rot is not None and plan.mla_do_rope:
        planes.append(CompressedCachePlaneSpec(port=PortName("k_rope"), dtype=rctx.act_dtype, trailing_dims=(1, rope_dim)))

    write_geoms: list[PortFourLayerGeometry] = [
        PortFourLayerGeometry(
            PortName("kv_cache"), "inout",
            make_paged_kv_geom(
                seq_lens=rctx.q_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size,
                head_dim=kv_lora, dtype=DTypeCode.INT4, pool_id=payload_pool,
                access_mode="write", storage_layout=qprof.kv_layout,
            ),
        ),
        PortFourLayerGeometry(
            PortName("kv_scales"), "output",
            make_paged_kv_geom(seq_lens=rctx.q_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=scale_cols, dtype=DTypeCode.BF16, pool_id=scale_pool, access_mode="write", ),
        ),
    ]
    extra_in: list[tuple[PortName, TensorValue]] = []
    if k_pe_rot is not None and plan.mla_do_rope:
        write_geoms.append(
            PortFourLayerGeometry(
                PortName("kr_cache"), "inout",
                make_paged_kv_geom(seq_lens=rctx.q_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=rope_dim, dtype=rctx.act_dtype, pool_id=rope_pool, access_mode="write", ),
            )
        )
        extra_in.append((PortName("k_pe"), k_pe_rot))

    cache_rep = CacheRepresentation(
        region="mla_kv", dtype=DTypeCode.INT4, group_size=Slot.of(_TURBOQUANT_SCALE_GROUP),
        packed_elements=Slot.of(2), scale_dtype=Slot.of(DTypeCode.BF16),
        suffix_elements=Slot.of(rope_dim) if plan.mla_do_rope else EMPTY_SLOT,
        suffix_dtype=Slot.of(rctx.act_dtype) if plan.mla_do_rope else EMPTY_SLOT,
    )
    outputs = builder.cache_store_multi(
        kv_c, kind="kv_compress", compressed_planes=tuple(planes), cache_format=Slot.of(cache_rep),
        cache_kind=Slot.of("mla"), kv_plane_count=Slot.of(len(planes)), kv_layout=qprof.kv_layout,
        row_bytes=Slot.of(row_bytes), extra_inputs=tuple(extra_in),
        port_geometries=tuple(write_geoms), state_aliases=(kv_alias,), name="kv_cache_store",
    )
    compressed_kv, kv_scales = outputs[0], outputs[1]
    rope_out = outputs[2] if len(outputs) > 2 else None

    read_geoms: list[PortFourLayerGeometry] = [
        PortFourLayerGeometry(
            PortName("kv_cache"), "input",
            make_paged_kv_geom(
                seq_lens=effective_kv_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size,
                head_dim=kv_lora, dtype=DTypeCode.INT4, pool_id=payload_pool,
                access_mode="read", storage_layout=qprof.kv_layout,
            ),
        ),
        PortFourLayerGeometry(
            PortName("kv_scales"), "input",
            make_paged_kv_geom(seq_lens=effective_kv_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=scale_cols, dtype=DTypeCode.BF16, pool_id=scale_pool, access_mode="read", ),
        ),
    ]
    if rope_out is not None:
        read_geoms.append(
            PortFourLayerGeometry(
                PortName("kr_cache"), "input",
                make_paged_kv_geom(seq_lens=effective_kv_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=rope_dim, dtype=rctx.act_dtype, pool_id=rope_pool, access_mode="read", ),
            )
        )
    return CompressedCacheResult(compressed_kv, None, kv_scales, rope_out, tuple(read_geoms), (cache_rep,))


def emit_mqsmla_dual_bank_cache(
    builder: LogicalGraphBuilder,
    ctx: LayerBuildContext,
    *,
    normed: TensorValue,
    kv_c: TensorValue,
    qprof: MlaQuantProfile,
    kv_lora: int,
    effective_kv_lens: tuple[int, ...],
    cap_decl: Slot[PhysicalCaptureDeclaration],
) -> CompressedCacheResult:
    """[Cohesive-Pipeline] Emit MQSMLA sliding-window bank + optional KV compressor and compressed long-KV bank."""
    rctx = ctx.replica_ctx
    plan = ctx.plan
    arch = rctx.scenario.hardware.arch_family
    tokens, hidden = rctx.active_tokens, rctx.model.hidden_size
    head_dim = plan.head_dim or kv_lora
    is_a5 = arch == "A5"
    has_gated_ring = any(lp.compressor_kind == "gated_ring" for lp in rctx.model.layer_plans)
    explicit_bf16_kv = (
        is_set(rctx.scenario.spec.opt.kv_cache_dtype)
        and str(rctx.scenario.spec.opt.kv_cache_dtype).strip().lower() in {"bf16", "bfloat16"}
    )
    use_a5_mqsmla_dsl = bool(
        is_a5 and (not qprof.is_turboquant) and (not explicit_bf16_kv)
        and (
            qprof.is_fp8_block or qprof.is_mxfp8
            or qprof.kv_dtype in {DTypeCode.FP8_E4M3, DTypeCode.FP8_E5M2}
            or (has_gated_ring and (qprof.is_dynamic_w8a8 or qprof.is_static_w8a8))
        )
    )
    win_dtype = (
        DTypeCode.FP8_E4M3 if use_a5_mqsmla_dsl
        else (qprof.act_dtype if (qprof.is_turboquant and not is_a5) else qprof.kv_dtype)
    )
    cmp_dtype = (
        DTypeCode.INT4 if qprof.is_turboquant
        else (DTypeCode.FP4_E2M1 if use_a5_mqsmla_dsl else qprof.kv_dtype)
    )

    win_state_id = StateHandleId(f"{ctx.prefix}.local_window_kv")
    builder.declare_state(win_state_id, "local_window_kv", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
    win_pool = BufferName(f"{ctx.prefix}.mqsmla_window_pool")
    win_alias = builder.advance_state_alias(win_state_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(win_pool))
    win_write = make_paged_kv_geom(seq_lens=rctx.q_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=kv_lora, dtype=win_dtype, pool_id=win_pool, access_mode="write", )
    win_rep = CacheRepresentation(
        region="window", dtype=win_dtype,
        group_size=Slot.of(_MQSMLA_WINDOW_GROUP) if win_dtype == DTypeCode.FP8_E4M3 else EMPTY_SLOT,
        packed_elements=Slot.of(1),
        scale_dtype=Slot.of(DTypeCode.BF16) if win_dtype == DTypeCode.FP8_E4M3 else EMPTY_SLOT,
    )
    win_out_dt: Slot[DTypeCode] = (
        Slot.of(DTypeCode.INT8) if win_dtype == DTypeCode.INT8
        else Slot.of(DTypeCode.UINT8) if (is_a5 and win_dtype in {DTypeCode.FP8_E4M3, DTypeCode.INT4, DTypeCode.FP4_E2M1})
        else Slot.of(qprof.act_dtype)
    )
    win_stored = builder.cache_store(
        kv_c, kind="cache_store", cache_format=Slot.of(win_rep), cache_kind=Slot.of("swa"),
        kv_plane_count=Slot.of(1), kv_layout="PA_BBND", output_dtype=win_out_dt,
        port_geometries=(PortFourLayerGeometry(PortName("ori_kv"), "inout", win_write),),
        state_aliases=(win_alias,), name="kv_cache_store", capture=cap_decl,
    )
    win_read_lens = tuple(min(s, plan.window) if plan.window > 0 else s for s in rctx.seq_lens)
    read_geoms: list[PortFourLayerGeometry] = [
        PortFourLayerGeometry(
            PortName("ori_kv"), "input",
            make_paged_kv_geom(seq_lens=win_read_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=kv_lora, dtype=win_dtype, pool_id=win_pool, access_mode="read", ),
        ),
    ]
    reps: list[CacheRepresentation] = [win_rep]
    cmp_stored: TensorValue | None = None
    cmp_scale: TensorValue | None = None
    comp_normed_out: TensorValue | None = None
    has_conv_state = False
    compress_pool_patch: CompressorPoolPatch | None = None
    compress_rotary_op_id: str | None = None

    if plan.owns_long_kv and plan.compress_ratio > 0:
        comp_exp = max(1, plan.compressor_width)
        comp_dim = head_dim * comp_exp
        is_gated_ring = plan.compress_ratio > 1 and plan.compressor_kind == "gated_ring"
        if is_gated_ring:
            comp_in_fp32 = builder.native_vector(
                ((PortName("x"), normed),), family=OpFamilyId("cast"),
                output_dtype=Slot.of(DTypeCode.FP32), name="compress_input_cast", capture=cap_decl,
            )[0]
            comp_v = builder.matmul(
                comp_in_fp32, weight_shape=(comp_dim, hidden), transpose_b=True,
                output_dtype=Slot.of(DTypeCode.FP32), weight_dtype=Slot.of(DTypeCode.FP32),
                compute_dtype=Slot.of(DTypeCode.FP32), name="compress_values", capture=cap_decl,
            )
        else:
            comp_in_fp32 = normed
            comp_v = builder.matmul(normed, weight_shape=(comp_dim, hidden), transpose_b=True, name="compress_values", capture=cap_decl)
        comp_normed: TensorValue
        if plan.compress_ratio > 1:
            if is_gated_ring:
                comp_g = builder.matmul(
                    comp_in_fp32, weight_shape=(comp_dim, hidden), transpose_b=True,
                    output_dtype=Slot.of(DTypeCode.FP32), weight_dtype=Slot.of(DTypeCode.FP32),
                    compute_dtype=Slot.of(DTypeCode.FP32), name="compress_gates", capture=cap_decl,
                )
            else:
                comp_g = builder.matmul(normed, weight_shape=(comp_dim, hidden), transpose_b=True, name="compress_gates", capture=cap_decl)
            conv_state_id = StateHandleId(f"{ctx.prefix}.conv")
            builder.declare_state(conv_state_id, "conv", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
            conv_alias = builder.advance_state_alias(conv_state_id, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(BufferName(f"{ctx.prefix}.compressor_ring_pool")), )
            has_conv_state = True
            pool_params = CompressionPoolParams(
                completed_rows=max(1, tokens // max(1, plan.compress_ratio)),
                ratio=plan.compress_ratio, width=head_dim, expansion=comp_exp, valid_rows=tokens,
            )
            if is_gated_ring:
                pool_call = NativeCallDeclaration(
                    outputs=(TensorGeometry(PortName("output"), Slot.of(qprof.act_dtype), Slot.of((tokens, head_dim))),),
                )
                comp_in = builder.native_vector(
                    ((PortName("values"), comp_v), (PortName("gates"), comp_g)),
                    family=OpFamilyId("elementwise"), output_dtype=Slot.of(qprof.act_dtype),
                    native_call=Slot.of(pool_call), name="compress_pool", capture=cap_decl,
                )[0]
                ring_call = NativeCallDeclaration(
                    outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.FP32), Slot.of((max(1, tokens), 2 * comp_dim))),),
                )
                builder.native_vector(
                    ((PortName("values"), comp_v), (PortName("gates"), comp_g), (PortName("pooled"), comp_in)),
                    family=OpFamilyId("cache_store"), output_dtype=Slot.of(DTypeCode.FP32),
                    native_call=Slot.of(ring_call), name="compress_ring_cache_update", capture=cap_decl,
                )
                compress_pool_patch = CompressorPoolPatch(
                    op_id=f"{ctx.prefix}.compress_pool", is_gated_ring=True, conv_alias=conv_alias,
                    pool_params=pool_params, compress_ratio=plan.compress_ratio, tokens=tokens, width=head_dim,
                    ring_op_id=f"{ctx.prefix}.compress_ring_cache_update",
                )
                comp_normed = builder.norm(comp_in, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="compress_norm", ).normed
            else:
                comp_call = NativeCallDeclaration(
                    abi_id=Slot.of(cann_symbols.Compressor),
                    inputs=(
                        TensorGeometry(PortName("kv"), Slot.of(qprof.act_dtype), Slot.of((tokens, comp_dim)), producer=Slot.of(NodeId(comp_v.producer))),
                        TensorGeometry(PortName("score"), Slot.of(qprof.act_dtype), Slot.of((tokens, comp_dim)), producer=Slot.of(NodeId(comp_g.producer))),
                    ),
                    outputs=(TensorGeometry(PortName("out"), Slot.of(qprof.act_dtype), Slot.of((tokens, head_dim))),),
                    native_kinds=(cann_symbols.Compressor,),
                )
                comp_in = builder.native_vector(
                    ((PortName("kv"), comp_v), (PortName("score"), comp_g)),
                    family=OpFamilyId("elementwise"), output_dtype=Slot.of(qprof.act_dtype),
                    native_call=Slot.of(comp_call), name="compress_pool", capture=cap_decl,
                )[0]
                compress_pool_patch = CompressorPoolPatch(
                    op_id=f"{ctx.prefix}.compress_pool", is_gated_ring=False, conv_alias=conv_alias,
                    pool_params=pool_params, compress_ratio=plan.compress_ratio, tokens=tokens, width=head_dim,
                )
                comp_normed = builder.norm(comp_in, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="compress_norm", ).normed
        else:
            comp_norm_in = builder.narrow(comp_v, axis=1, start=0, length=head_dim) if comp_v.layout.shape[-1] != head_dim else comp_v
            comp_normed = builder.norm(comp_norm_in, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="compress_norm", ).normed
        comp_normed_out = comp_normed
        comp_ready = comp_normed
        fused_weighted_pool = plan.compress_ratio > 1 and not is_gated_ring
        if plan.mla_do_rope and plan.qk_rope_head_dim > 0 and not fused_weighted_pool:
            comp_ready = builder.native_vector(
                ((PortName("qk"), comp_normed),), family=OpFamilyId("rotary"),
                output_dtype=Slot.of(qprof.act_dtype),
                output_layout=Slot.of(TensorLayout.contiguous((tokens, head_dim))),
                name="compress_rotary", capture=cap_decl,
            )[0]
            compress_rotary_op_id = f"{ctx.prefix}.compress_rotary"

        cmp_state_id = StateHandleId(f"{ctx.prefix}.kv_latent")
        builder.declare_state(cmp_state_id, "kv_latent", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
        cmp_pool = BufferName(f"{ctx.prefix}.mqsmla_compressed_pool")
        cmp_scale_pool = BufferName(f"{ctx.prefix}.mqsmla_compressed_scale_pool")
        cmp_alias = builder.advance_state_alias(cmp_state_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(cmp_pool))
        cmp_write_lens = tuple(max(1, q // max(1, plan.compress_ratio)) for q in rctx.q_lens)
        is_4bit = cmp_dtype in {DTypeCode.FP4_E2M1, DTypeCode.INT4}
        cmp_rep = CacheRepresentation(
            region="compressed_kv", dtype=cmp_dtype,
            group_size=Slot.of(_MQSMLA_COMPRESSED_GROUP) if is_4bit else EMPTY_SLOT,
            packed_elements=Slot.of(2) if is_4bit else Slot.of(1),
            scale_dtype=Slot.of(DTypeCode.BF16) if is_4bit else EMPTY_SLOT,
        )
        scale_cols = max(1, ceil(kv_lora / _MQSMLA_COMPRESSED_GROUP))
        if cmp_dtype in {DTypeCode.BF16, DTypeCode.FP16}:
            cmp_stored = builder.cache_store(
                comp_ready, kind="cache_store", cache_kind=Slot.of("latent"), kv_plane_count=Slot.of(1),
                kv_layout="PA_BBND",
                port_geometries=(
                    PortFourLayerGeometry(
                        PortName("cmp_kv"), "inout",
                        make_paged_kv_geom(seq_lens=cmp_write_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=kv_lora, dtype=cmp_dtype, pool_id=cmp_pool, access_mode="write", ),
                    ),
                ),
                state_aliases=(cmp_alias,), name="compressed_cache_store", capture=cap_decl,
            )
            cmp_scale = None
        else:
            cmp_outs = builder.cache_store_multi(
                comp_ready, kind="kv_compress",
                compressed_planes=(
                    CompressedCachePlaneSpec(
                        port=PortName("cmp_kv"), dtype=cmp_dtype, trailing_dims=(1, kv_lora),
                        scale_port=Slot.of(PortName("cmp_kv_scales")), scale_dtype=Slot.of(DTypeCode.BF16),
                        scale_group_size=_MQSMLA_COMPRESSED_GROUP,
                    ),
                ),
                cache_format=Slot.of(cmp_rep), cache_kind=Slot.of("latent"), kv_plane_count=Slot.of(1), kv_layout="PA_BBND",
                port_geometries=(
                    PortFourLayerGeometry(
                        PortName("cmp_kv"), "inout",
                        make_paged_kv_geom(seq_lens=cmp_write_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=kv_lora, dtype=cmp_dtype, pool_id=cmp_pool, access_mode="write", ),
                    ),
                    PortFourLayerGeometry(
                        PortName("cmp_kv_scales"), "output",
                        make_paged_kv_geom(seq_lens=cmp_write_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=scale_cols, dtype=DTypeCode.BF16, pool_id=cmp_scale_pool, access_mode="write", ),
                    ),
                ),
                state_aliases=(cmp_alias,), name="compressed_cache_store",
            )
            cmp_stored, cmp_scale = cmp_outs[0], cmp_outs[1]
        cmp_read_lens = tuple(max(0, eff - win) for eff, win in zip(effective_kv_lens, win_read_lens, strict=True))
        read_geoms.append(
            PortFourLayerGeometry(
                PortName("cmp_kv"), "input",
                make_paged_kv_geom(seq_lens=cmp_read_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=kv_lora, dtype=cmp_dtype, pool_id=cmp_pool, access_mode="read", ),
            )
        )
        reps.append(cmp_rep)

    return CompressedCacheResult(
        win_stored, cmp_stored, cmp_scale, None, tuple(read_geoms), tuple(reps),
        comp_normed_out, has_conv_state, win_dtype, cmp_dtype, compress_pool_patch,
        compress_rotary_op_id=compress_rotary_op_id,
    )


__all__ = (
    "CompressedCacheResult", "CompressorPoolPatch", "IndexerBuildResult", "MlaPrologMode", "MlaQuantProfile",
    "ShardedMergeNodePatch", "build_mla_prolog_port_geometries", "build_mlapo_native_call_4d",
    "emit_dsa_indexer_subgraph", "emit_mqsmla_dual_bank_cache", "emit_turboquant_multi_plane_cache",
    "is_mqsmla_plan", "is_sparse_mla_plan", "make_paged_kv_geom", "prolog_cache_mode", "prolog_native_symbol",
    "prolog_query_quant_mode", "resolve_effective_index_dtype", "resolve_effective_kv_lens",
    "resolve_mla_linear_quant_profile", "resolve_mla_prolog_mode", "resolve_mla_quant_profile",
    "uses_fused_sparse_projections", "validate_mla_ngp_contracts",
)
