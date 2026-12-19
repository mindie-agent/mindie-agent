# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed geometry and arithmetic for executable simulator kernels.

[Role]
Define the closed LeafKernelSpec union and its invocation geometry.
[Invariants]
Derive semantic operation counts from typed operands and dimensions.
[Timeouts & Locks]
Geometry validation and arithmetic are synchronous and lock-free.
[Side-Effect Policy]
Construct immutable records and compute work in memory.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from math import ceil, log2, prod
from re import IGNORECASE
from re import compile as re_compile
from types import MappingProxyType
from typing import Literal, TypeAlias, get_args

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir.affine_legalize import AffineTransfer
from mindie_agent.sim.ir.bindings import (
    BitAffineIndexMap,
    CanonicalValueEncoder,
    DTypeCode,
    FabricPortKey,
    ModelingError,
    PhysicalRouteKey,
    PortName,
    _require_dtype_code,
    _require_optional_dtype_code,
)
from mindie_agent.sim.ir.total_values import JsonObject

from .cache_abi import KvChannelQuantization, KvPointwiseKind
from .feature_plan import DiffusionFeatureConfig
from .leaf_linkage import (
    CacheTransferContract,
    RoutingRealizationContract,
    ScalePlaneKind,
    SpeculativeStepContract,
    StatePlaneKind,
    StorageFormat,
    TensorPortContract,
)
from .op_enums import ClippedSwigluStage, EmbeddingRole, RouterTopkMode
from .op_semantics import (
    ActivationScalarSpec,
    CastConversionSpec,
    ReductionOrderKind,
    ReductionTreeSpec,
    RoundingMode,
    SaturationMode,
    VectorSemantics,
    VectorTermBinding,
)
from .total_values import EMPTY_SLOT, Slot


class KdaCallerAbi(StrEnum):
    """Wire variants for activation-precision and preprocessed beta inputs."""

    ACTIVATION_SIGMOID = "glm"
    PREPROCESSED_FP32 = "kimi"


class SpecializedVectorAbi(StrEnum):
    """Leaf variants that change emitted vector instructions or reduction geometry."""

    BLOCK_MAX_INDEX = "minimax_indexer"
    ENGRAM_INT8_LOOKUP = "_engram_int8_gather_dequant_kernel"
    ROUTER_SOFTMAX = "moe_gating_softmax_qwen"
    UNIT_OFFSET_RMS = "gemma_rmsnorm"


# ---------------------------------------------------------------------------
# 1. MatrixKernelSpec — covers: matrix, mx_quant_matrix, grouped_moe
# ---------------------------------------------------------------------------


def int8_dequant_ops_per_output(output_dtype: str) -> int:
    """Count the accumulator cast, two scale multiplies, and optional output cast."""
    return 3 if output_dtype in {"fp32", "float32"} else 4


@dataclass(frozen=True, slots=True)
class GroupedMatrixParams:
    """Grouped GEMM / MoE expert-bank geometry (from GroupedMoeContract + MatrixGeometry)."""

    routing: Slot[RoutingRealizationContract] = Slot()
    group_rows: tuple[int, ...] = ()
    allocated_rows: int = 0
    group_list_type: Literal["cumsum", "count", "none", "key_value"] = "cumsum"
    base_m: int = 0
    base_n: int = 0
    tail_split: bool = False
    m_tail_cnt: int = 0
    n_tail_cnt: int = 0
    wave_rows: int = 0
    row_scale: float = 1.0
    shared_intermediate: int = 0
    shared_compute_dtype: DTypeCode | Literal[""] = ""
    shared_weight_dtype: DTypeCode | Literal[""] = ""
    dual_batch_overlap: bool = False
    dbo_cohort_rows: tuple[int, ...] = ()
    group_list: tuple[int, ...] = field(default_factory=tuple)
    routing_valid_tokens: int = 0
    declared_active_banks: int = 0

    def __post_init__(self) -> None:
        if type(self.declared_active_banks) is not int or self.declared_active_banks < 0:
            raise ModelingError("grouped_matrix_active_bank_count_invalid")
        _require_optional_dtype_code(self.shared_compute_dtype, "grouped_matrix_shared_compute_dtype")
        _require_optional_dtype_code(self.shared_weight_dtype, "grouped_matrix_shared_weight_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "allocated_rows": encode(self.allocated_rows),
            "base_m": encode(self.base_m),
            "base_n": encode(self.base_n),
            "dbo_cohort_rows": encode(self.dbo_cohort_rows),
            "dual_batch_overlap": encode(self.dual_batch_overlap),
            "group_list": encode(self.group_list),
            "group_list_type": encode(self.group_list_type),
            "group_rows": encode(self.group_rows),
            "m_tail_cnt": encode(self.m_tail_cnt),
            "n_tail_cnt": encode(self.n_tail_cnt),
            "routing": encode(self.routing),
            "routing_valid_tokens": encode(self.routing_valid_tokens),
            "declared_active_banks": encode(self.declared_active_banks),
            "row_scale": encode(self.row_scale),
            "shared_compute_dtype": encode(self.shared_compute_dtype),
            "shared_intermediate": encode(self.shared_intermediate),
            "shared_weight_dtype": encode(self.shared_weight_dtype),
            "tail_split": encode(self.tail_split),
            "wave_rows": encode(self.wave_rows),
        }


@dataclass(frozen=True, slots=True)
class MxQuantEpilogueParams:
    """MXFP4 / MXFP8 / W4A8 / INT8 dequant & fused SwiGLU/SiTU/GeGLU epilogue contract."""

    epilogue_activation: Literal["none", "swiglu", "geglu", "situ", "gelu", "silu"] = "none"
    epilogue_quant_dtype: DTypeCode | Literal[""] = ""
    epilogue_scale_plane: ScalePlaneKind = "none"
    act_mx_scaled: bool = False
    weight_mx_scaled: bool = False
    act_mx_padded: bool = False
    weight_mx_padded: bool = False
    dequant_before_compute: bool = False
    weight_scale_dtype: DTypeCode | Literal[""] = ""
    weight_scale_group_size: int = 0
    activation_scale_group_size: int = 0
    has_smooth_scale: bool = False
    activation_linear_beta: float = 1.0
    l1_k_tile: int = 0
    compact_scale_pack: bool = False

    def __post_init__(self) -> None:
        _require_optional_dtype_code(self.epilogue_quant_dtype, "mx_quant_epilogue_quant_dtype")
        _require_optional_dtype_code(self.weight_scale_dtype, "mx_quant_weight_scale_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "act_mx_padded": encode(self.act_mx_padded),
            "act_mx_scaled": encode(self.act_mx_scaled),
            "activation_linear_beta": encode(self.activation_linear_beta),
            "activation_scale_group_size": encode(self.activation_scale_group_size),
            "compact_scale_pack": encode(self.compact_scale_pack),
            "dequant_before_compute": encode(self.dequant_before_compute),
            "epilogue_activation": encode(self.epilogue_activation),
            "epilogue_quant_dtype": encode(self.epilogue_quant_dtype),
            "epilogue_scale_plane": encode(self.epilogue_scale_plane),
            "has_smooth_scale": encode(self.has_smooth_scale),
            "l1_k_tile": encode(self.l1_k_tile),
            "weight_mx_padded": encode(self.weight_mx_padded),
            "weight_mx_scaled": encode(self.weight_mx_scaled),
            "weight_scale_dtype": encode(self.weight_scale_dtype),
            "weight_scale_group_size": encode(self.weight_scale_group_size),
        }


@dataclass(frozen=True, slots=True)
class MatrixKernelSpec:
    """Dense GEMM, MX-quantized GEMM/SwiGLU, and Grouped MoE GEMM."""

    kind: Literal["matrix"] = "matrix"
    variant: Literal[
        "dense_gemm",
        "grouped_gemm",
        "grouped_swiglu_quant",
        "dequant_swiglu_quant",
        "w4a8_gemm",
        "mxfp4_gemm",
        "mxfp8_gemm",
        "gate_up_situ_mx",
        "dual_batch_moe",
    ] = "dense_gemm"
    m: int = 0
    n: int = 0
    k: int = 0
    padded_m: int = 0
    dtype_a: DTypeCode = DTypeCode.BF16
    dtype_b: DTypeCode = DTypeCode.BF16
    compute_dtype: DTypeCode = DTypeCode.BF16
    output_dtype: DTypeCode = DTypeCode.BF16
    layout_a: StorageFormat = "ND"
    layout_b: StorageFormat = "NZ"
    transpose_a: bool = False
    transpose_b: bool = True
    has_bias: bool = False
    is_hf32: bool = False
    l2_weight_cache_disable: bool = False
    split_k: int = 1
    tile_m: int = 0
    tile_n: int = 0
    tile_k: int = 0
    grouped: Slot[GroupedMatrixParams] = Slot()
    mx_quant: Slot[MxQuantEpilogueParams] = Slot()
    activation_scale_format: DTypeCode | Literal[""] = ""
    activation_scale_pack: str = ""
    weight_scale_format: DTypeCode | Literal[""] = ""
    weight_scale_pack: str = ""
    # Independent dense BMM matrices. M is the per-matrix row count.
    batch_groups: int = 1

    def __post_init__(self) -> None:
        if self.batch_groups < 1:
            raise ValueError("matrix_batch_groups_must_be_positive")
        _require_dtype_code(self.dtype_a, "matrix_dtype_a")
        _require_dtype_code(self.dtype_b, "matrix_dtype_b")
        _require_dtype_code(self.compute_dtype, "matrix_compute_dtype")
        _require_dtype_code(self.output_dtype, "matrix_output_dtype")
        _require_optional_dtype_code(self.activation_scale_format, "matrix_activation_scale_format")
        _require_optional_dtype_code(self.weight_scale_format, "matrix_weight_scale_format")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation_scale_format": encode(self.activation_scale_format),
            "activation_scale_pack": encode(self.activation_scale_pack),
            "batch_groups": encode(self.batch_groups),
            "compute_dtype": encode(self.compute_dtype),
            "dtype_a": encode(self.dtype_a),
            "dtype_b": encode(self.dtype_b),
            "grouped": encode(self.grouped),
            "has_bias": encode(self.has_bias),
            "is_hf32": encode(self.is_hf32),
            "k": encode(self.k),
            "kind": encode(self.kind),
            "l2_weight_cache_disable": encode(self.l2_weight_cache_disable),
            "layout_a": encode(self.layout_a),
            "layout_b": encode(self.layout_b),
            "m": encode(self.m),
            "mx_quant": encode(self.mx_quant),
            "n": encode(self.n),
            "output_dtype": encode(self.output_dtype),
            "padded_m": encode(self.padded_m),
            "split_k": encode(self.split_k),
            "tile_k": encode(self.tile_k),
            "tile_m": encode(self.tile_m),
            "tile_n": encode(self.tile_n),
            "transpose_a": encode(self.transpose_a),
            "transpose_b": encode(self.transpose_b),
            "variant": encode(self.variant),
            "weight_scale_format": encode(self.weight_scale_format),
            "weight_scale_pack": encode(self.weight_scale_pack),
        }


# ---------------------------------------------------------------------------
# 2. AttentionKernelSpec — covers: attention, mla, paged_mla, sharedkv, mla_prolog
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MlaParams:
    """Dense/absorbed MLA & chunked dense MLA geometry (H1-1-04)."""

    kv_lora_rank: int
    q_lora_rank: int = 0
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    absorbed: bool = True
    chunked_history_load: bool = False
    lse_merge_enabled: bool = False
    head_padding_to: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "absorbed": encode(self.absorbed),
            "chunked_history_load": encode(self.chunked_history_load),
            "head_padding_to": encode(self.head_padding_to),
            "kv_lora_rank": encode(self.kv_lora_rank),
            "lse_merge_enabled": encode(self.lse_merge_enabled),
            "q_lora_rank": encode(self.q_lora_rank),
            "qk_nope_head_dim": encode(self.qk_nope_head_dim),
            "qk_rope_head_dim": encode(self.qk_rope_head_dim),
            "v_head_dim": encode(self.v_head_dim),
        }


@dataclass(frozen=True, slots=True)
class PagedAttentionParams:
    """Paged KV / FlashMLA / MQSMLA V4.1 packed-latent / DSA sparse attention."""

    page_size: int = 128
    block_table_cols: int = 0
    selected_tokens: Slot[int] = Slot()
    kv_splits: int = 1
    s2_base_size: int = 0
    atomic_split_decode: bool = False
    is_mqsmla_packed: bool = False
    ori_bank_tokens: int = 0
    cmp_bank_tokens: int = 0
    cmp_ratio: int = 1
    ori_mask_mode: int = 0
    cmp_mask_mode: int = 0
    topk_value_mode: int = 0
    has_sinks: bool = False
    precompute_scale_addr: bool = False
    selection_lists: tuple[tuple[int, ...], ...] = ()  # Physical byte addresses per query.
    block_table: tuple[tuple[int, ...], ...] = ()  # Logical-to-physical page IDs per request.
    page_touches: tuple[int, ...] = ()  # Distinct physical pages touched per query.
    page_counts: tuple[int, ...] = ()  # Pages in the declared KV sequence views.
    bank_page_map: tuple[tuple[int, ...], ...] = ()
    source_split_core: bool = False
    selection_identities: tuple[tuple[str, int, int], ...] = ()  # Per-query (pool_id, seq_id, shared_block_id).
    selection_is_estimated: bool = False  # True when only counts are known and cross-query reuse is unproven.
    precompression_lengths: tuple[int, ...] = ()  # Per request, including this step's query rows.

    def __post_init__(self) -> None:
        if (
            self.selection_identities
            and self.selection_lists
            and len(self.selection_identities) != len(self.selection_lists)
        ):
            raise ModelingError(
                f"paged_selection_identities_length_mismatch:{len(self.selection_identities)}!={len(self.selection_lists)}"
            )
        if self.selection_lists and self.selection_is_estimated:
            raise ModelingError("paged_explicit_selection_lists_cannot_be_estimated")
        if self.precompression_lengths and (
            not self.is_mqsmla_packed or self.cmp_ratio <= 0 or min(self.precompression_lengths) < 0
        ):
            raise ModelingError("paged_invalid_precompression_lengths")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "atomic_split_decode": encode(self.atomic_split_decode),
            "bank_page_map": encode(self.bank_page_map),
            "block_table": encode(self.block_table),
            "block_table_cols": encode(self.block_table_cols),
            "cmp_bank_tokens": encode(self.cmp_bank_tokens),
            "cmp_mask_mode": encode(self.cmp_mask_mode),
            "cmp_ratio": encode(self.cmp_ratio),
            "has_sinks": encode(self.has_sinks),
            "is_mqsmla_packed": encode(self.is_mqsmla_packed),
            "kv_splits": encode(self.kv_splits),
            "ori_bank_tokens": encode(self.ori_bank_tokens),
            "ori_mask_mode": encode(self.ori_mask_mode),
            "page_counts": encode(self.page_counts),
            "page_size": encode(self.page_size),
            "page_touches": encode(self.page_touches),
            "precompute_scale_addr": encode(self.precompute_scale_addr),
            "precompression_lengths": encode(self.precompression_lengths),
            "s2_base_size": encode(self.s2_base_size),
            "selected_tokens": encode(self.selected_tokens),
            "selection_identities": encode(self.selection_identities),
            "selection_is_estimated": encode(self.selection_is_estimated),
            "selection_lists": encode(self.selection_lists),
            "source_split_core": encode(self.source_split_core),
            "topk_value_mode": encode(self.topk_value_mode),
        }


@dataclass(frozen=True, slots=True)
class MlaPrologParams:
    """Fused MLA Prolog V3/V4 + draft context projection & KV compression."""

    hidden_size: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    weight_quant_mode: int = 0
    kv_cache_quant_mode: int = 0
    query_quant_mode: int = 0
    cache_mode: Literal["paged", "contiguous", "packed_latent"] = "paged"
    do_rope: bool = True
    batch_seq_fused: bool = False
    emit_query_norm_out: bool = False
    dsl_d_width: int = 0
    draft_cache_contiguous: bool = False

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "batch_seq_fused": encode(self.batch_seq_fused),
            "cache_mode": encode(self.cache_mode),
            "do_rope": encode(self.do_rope),
            "draft_cache_contiguous": encode(self.draft_cache_contiguous),
            "dsl_d_width": encode(self.dsl_d_width),
            "emit_query_norm_out": encode(self.emit_query_norm_out),
            "hidden_size": encode(self.hidden_size),
            "kv_cache_quant_mode": encode(self.kv_cache_quant_mode),
            "kv_lora_rank": encode(self.kv_lora_rank),
            "q_lora_rank": encode(self.q_lora_rank),
            "qk_nope_head_dim": encode(self.qk_nope_head_dim),
            "qk_rope_head_dim": encode(self.qk_rope_head_dim),
            "query_quant_mode": encode(self.query_quant_mode),
            "weight_quant_mode": encode(self.weight_quant_mode),
        }


@dataclass(frozen=True, slots=True)
class SharedKvParams:
    """Shared-prefix / suffix split-core attention parameters."""

    prefix_tokens: int
    suffix_tokens: int
    shared_batch_size: int
    prefix_reuse_applied: bool = True
    scratch_policy: Literal["resident", "offchip"] = "offchip"
    cmp_ratio: float = 1.0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cmp_ratio": encode(self.cmp_ratio),
            "prefix_reuse_applied": encode(self.prefix_reuse_applied),
            "prefix_tokens": encode(self.prefix_tokens),
            "scratch_policy": encode(self.scratch_policy),
            "shared_batch_size": encode(self.shared_batch_size),
            "suffix_tokens": encode(self.suffix_tokens),
        }


@dataclass(frozen=True, slots=True)
class ContextParallelParams:
    """PCP Ring / DCP Query-Gather attention context-parallel sharding (locks PURE-003!).

    Explicitly separates per-PCP-rank local query/KV shard lengths from global
    unsharded sequence lengths so PCP=2 x GQA/MoE never trips sequence-geometry mismatch.
    """

    pcp_degree: int = 1
    dcp_degree: int = 1
    cp_rank: int = 0
    cp_mode: Literal["none", "pcp_ring", "dcp_gather", "hybrid_pcp_dcp"] = "none"
    dual_chunk_load_balanced: bool = False
    pcp_rank_q_lens: tuple[int, ...] = ()
    pcp_rank_kv_lens: tuple[int, ...] = ()
    global_seq_lens: tuple[int, ...] = ()
    dcp_local_kv_heads: int = 0

    def __post_init__(self) -> None:
        if self.pcp_degree < 1 or self.dcp_degree < 1:
            raise ValueError("cp_degree_must_be_positive")
        if self.pcp_rank_q_lens and self.pcp_rank_kv_lens and len(self.pcp_rank_q_lens) != len(
            self.pcp_rank_kv_lens
        ):
            raise ValueError("pcp_q_and_kv_len_count_mismatch")
        if self.pcp_rank_q_lens and self.global_seq_lens:
            if len(self.pcp_rank_q_lens) != len(self.global_seq_lens):
                raise ValueError("pcp_rank_vs_global_seq_count_mismatch")
            for q_local, seq_global in zip(self.pcp_rank_q_lens, self.global_seq_lens, strict=True):
                if q_local < 0 or q_local > seq_global:
                    raise ValueError(f"pcp_local_q_exceeds_global:{q_local}>{seq_global}")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cp_mode": encode(self.cp_mode),
            "cp_rank": encode(self.cp_rank),
            "dcp_degree": encode(self.dcp_degree),
            "dcp_local_kv_heads": encode(self.dcp_local_kv_heads),
            "dual_chunk_load_balanced": encode(self.dual_chunk_load_balanced),
            "global_seq_lens": encode(self.global_seq_lens),
            "pcp_degree": encode(self.pcp_degree),
            "pcp_rank_kv_lens": encode(self.pcp_rank_kv_lens),
            "pcp_rank_q_lens": encode(self.pcp_rank_q_lens),
        }


@dataclass(frozen=True, slots=True)
class _FlashMlaUbAllocationFields:
    bytes_per_aiv: int
    build_flags: tuple[str, ...] = ()
    vf_stack_reservation_bytes: int = 8_192


@dataclass(frozen=True, slots=True, init=False)
class FlashMlaUbAllocation(_FlashMlaUbAllocationFields):
    """Per-AIV allocation and pinned compiler evidence for the UB ceiling."""

    def __init__(
        self,
        bytes_per_aiv: int,
        build_flags: Iterable[str] = (),
        vf_stack_reservation_bytes: int = 8192,
    ) -> None:
        _FlashMlaUbAllocationFields.__init__(
            self,
            bytes_per_aiv=bytes_per_aiv,
            build_flags=tuple(sorted(set(build_flags))),
            vf_stack_reservation_bytes=vf_stack_reservation_bytes,
        )
        self.__post_init__()

    def __post_init__(self) -> None:
        if not 0 <= self.vf_stack_reservation_bytes <= 8_192:
            raise ValueError("flash_mla_ub_reservation_invalid")
        stack_disabled = "--cce-disable-vf-stack-reserved-ubuf" in self.build_flags
        ceiling = 262_144 if stack_disabled else 262_144 - self.vf_stack_reservation_bytes
        if not 0 <= self.bytes_per_aiv <= ceiling:
            raise ValueError(f"flash_mla_ub_allocation_exceeds_ceiling:{ceiling}")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "build_flags": encode(self.build_flags),
            "bytes_per_aiv": encode(self.bytes_per_aiv),
            "vf_stack_reservation_bytes": encode(self.vf_stack_reservation_bytes),
        }


GBSA_GQA_IMPLEMENTATION = "gqa_block_sparse_attention"


@dataclass(frozen=True, slots=True)
class AttentionKernelSpec:
    """GQA/MHA, Dense/Absorbed MLA, PagedMLA/FlashMLA/MQSMLA, SharedKV, and MLA Prolog."""

    kind: Literal["attention"] = "attention"
    variant: Literal[
        "gqa_prefill",
        "gqa_decode",
        "gqa_mixed_dual_fia",
        "gqa_c8_nz_gather",
        "gqa_mxfp8_qfa",
        "mla_prefill",
        "mla_decode",
        "paged_mla",
        "flash_mla",
        "mqsmla_v41",
        "dsa_sparse_mla",
        "sharedkv",
        "mla_prolog",
    ] = "gqa_decode"
    phase: Literal["prefill", "decode", "mixed", "draft", "verify"] = "decode"
    batch_size: int = 1
    query_tokens: int = 1
    num_q_heads: int = 1
    num_kv_heads: int = 1
    head_dim: int = 128
    v_head_dim: int = 128
    sequences: tuple[tuple[int, int], ...] = ()  # Exact local-rank ((q_len, kv_len), ...)
    causal: bool = True
    window_size: int = 0
    return_lse: bool = False
    kv_layout: StorageFormat = "PA_BSND"
    kv_dtype: DTypeCode = DTypeCode.BF16
    query_dtype: DTypeCode = DTypeCode.BF16
    output_dtype: DTypeCode = DTypeCode.BF16
    fa_quant_mode: Literal[
        "none", "int8_c8", "mxfp8_qfa", "fp8", "turboquant_v4", "turboquant_sfa"
    ] = "none"
    speculative: Slot[SpeculativeStepContract] = Slot()
    mla: Slot[MlaParams] = Slot()
    paged: Slot[PagedAttentionParams] = Slot()
    prolog: Slot[MlaPrologParams] = Slot()
    sharedkv: Slot[SharedKvParams] = Slot()
    cp: Slot[ContextParallelParams] = Slot()
    flash_mla_ub: Slot[FlashMlaUbAllocation] = Slot()
    channel_quantization: Slot[tuple[KvChannelQuantization, KvChannelQuantization]] = Slot()
    triton_program: Slot[TritonProgramSpec] = EMPTY_SLOT

    def visible_pairs(self) -> int | None:
        paged = self.paged.value if self.paged.present else None
        if paged is not None and paged.selection_lists:
            return sum(sum(address >= 0 for address in selections[:min(
                paged.selected_tokens.value_or(len(selections)), self.window_size or len(selections),
            )]) for selections in paged.selection_lists)
        if paged is not None and paged.precompression_lengths:
            # A query at position t sees min(t, window) ordinary keys
            # and at most floor(t / ratio) completed compressed keys.
            # Batch maxima describe allocation, not work for every row.
            compressed = min(paged.cmp_bank_tokens, paged.selected_tokens.value_or(paged.cmp_bank_tokens))
            return sum(
                visible_sequence_pairs(queries, total, paged.ori_bank_tokens, causal=self.causal)
                + visible_index_pairs(queries, total, paged.cmp_ratio,
                                      min(compressed, total // paged.cmp_ratio), causal=self.causal)
                for (queries, _), total in zip(self.sequences, paged.precompression_lengths, strict=True)
            )
        if paged is not None and paged.cmp_bank_tokens:
            return self.query_tokens * (paged.ori_bank_tokens + paged.cmp_bank_tokens)
        if self.sequences:
            return sum(visible_sequence_pairs(
                queries, keys, min(self.window_size or keys, paged.selected_tokens.value_or(keys) if paged else keys),
                causal=self.causal,
            ) for queries, keys in self.sequences)
        if paged is not None and paged.selected_tokens.present:
            selected = paged.selected_tokens.value
            return self.query_tokens * min(selected, self.window_size or selected)
        return None

    def arithmetic_widths(self) -> tuple[int, int]:
        if self.mla.present and self.mla.value.absorbed:
            mla = self.mla.value
            return mla.kv_lora_rank + mla.qk_rope_head_dim, mla.kv_lora_rank
        return self.head_dim, self.v_head_dim

    def __post_init__(self) -> None:
        _require_dtype_code(self.kv_dtype, "attention_kv_dtype")
        _require_dtype_code(self.query_dtype, "attention_query_dtype")
        _require_dtype_code(self.output_dtype, "attention_output_dtype")
        if self.paged.present and self.paged.value.precompression_lengths:
            lengths = self.paged.value.precompression_lengths
            if len(lengths) != len(self.sequences) or any(
                q > total for (q, _), total in zip(self.sequences, lengths, strict=True)
            ):
                raise ModelingError("attention_precompression_request_mismatch")
        # PURE-003: Guarantee local query_tokens & sequences match PCP rank shard exactly.
        if self.sequences and sum(q for q, _ in self.sequences) != self.query_tokens:
            raise ValueError(
                f"attention_local_query_tokens_mismatch:{sum(q for q, _ in self.sequences)}!={self.query_tokens}"
            )
        if self.cp.present and self.sequences:
            cp = self.cp.value
            query_lens = tuple(query for query, _ in self.sequences)
            kv_lens = tuple(kv for _, kv in self.sequences)
            if cp.pcp_rank_q_lens and query_lens != cp.pcp_rank_q_lens:
                raise ValueError("attention_sequences_mismatch_pcp_rank_q_lens")
            if cp.pcp_rank_kv_lens and kv_lens != cp.pcp_rank_kv_lens:
                raise ValueError("attention_sequences_mismatch_pcp_rank_kv_lens")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "batch_size": encode(self.batch_size),
            "causal": encode(self.causal),
            "channel_quantization": encode(self.channel_quantization),
            "cp": encode(self.cp),
            "fa_quant_mode": encode(self.fa_quant_mode),
            "flash_mla_ub": encode(self.flash_mla_ub),
            "head_dim": encode(self.head_dim),
            "kind": encode(self.kind),
            "kv_dtype": encode(self.kv_dtype),
            "kv_layout": encode(self.kv_layout),
            "mla": encode(self.mla),
            "num_kv_heads": encode(self.num_kv_heads),
            "num_q_heads": encode(self.num_q_heads),
            "output_dtype": encode(self.output_dtype),
            "paged": encode(self.paged),
            "phase": encode(self.phase),
            "prolog": encode(self.prolog),
            "query_dtype": encode(self.query_dtype),
            "query_tokens": encode(self.query_tokens),
            "return_lse": encode(self.return_lse),
            "sequences": encode(self.sequences),
            "sharedkv": encode(self.sharedkv),
            "speculative": encode(self.speculative),
            "triton_program": encode(self.triton_program),
            "v_head_dim": encode(self.v_head_dim),
            "variant": encode(self.variant),
            "window_size": encode(self.window_size),
        }


def prolog_projection_work(geometry: AttentionKernelSpec, dtype: str) -> tuple[tuple[str, float], ...]:
    prolog = geometry.prolog.value
    dsl = prolog.dsl_d_width > 0
    kv_width = prolog.dsl_d_width if dsl else prolog.kv_lora_rank + prolog.qk_rope_head_dim
    q_width = prolog.dsl_d_width if dsl else prolog.qk_nope_head_dim + prolog.qk_rope_head_dim
    rows, heads = geometry.query_tokens, geometry.num_q_heads
    projections = 2 * rows * (
        prolog.hidden_size * (prolog.q_lora_rank + kv_width) + prolog.q_lora_rank * heads * q_width
    )
    absorbed = 0 if dsl else 2 * rows * heads * prolog.qk_nope_head_dim * prolog.kv_lora_rank
    return (dtype, float(projections)), ("bf16", float(absorbed))


def visible_sequence_pairs(queries: int, keys: int, limit: int, *, causal: bool) -> int:
    if not causal:
        return queries * min(keys, limit)
    first = max(1, keys - queries + 1)
    last = min(keys, limit)
    ramp = max(0, last - first + 1)
    return ramp * (first + last) // 2 + (min(queries, keys) - ramp) * limit


def visible_index_rows(start: int, end: int, divisor: int, limit: int) -> int:
    """Sum clipped causal visibility without walking the query tokens."""
    saturation = limit * divisor
    first, last = min(start, saturation), min(end, saturation)

    def prefix(stop: int) -> int:
        blocks, tail = divmod(stop, divisor)
        return blocks * (blocks - 1) // 2 * divisor + blocks * tail

    return prefix(last) - prefix(first) + (end - last - start + first) * limit


def visible_index_pairs(queries: int, context: int, compression: int, rows: int, *, causal: bool) -> int:
    if not causal:
        return queries * rows
    return visible_index_rows(max(1, context - queries + 1), context + 1, compression, rows)


def index_score_selection_work(pairs: int, heads: int, selection_rows: int) -> int:
    return 3 * pairs * heads + 4 * selection_rows


def attention_matrix_work(pairs: int, heads: int, qk: int, pv: int) -> tuple[int, int]:
    lanes = 2 * pairs * heads
    return lanes * qk, lanes * pv


def pool_index_wave_work(scans: int, rows: int, heads: int, width: int, sparse_count: int, sort: bool) -> tuple[int, int, int]:
    return (
        2 * scans * heads * width,
        scans * (3 * heads - 1) if heads > 0 else 0,
        scans + rows * sparse_count if scans and sort else 0,
    )


def pool_index_publication_work(rows: int, columns: int) -> int:
    return 2 * rows * columns


@dataclass(frozen=True, slots=True)
class PoolIndexerParams:
    physical_rows: int
    wave_rows: int
    scanned_pools_by_wave: tuple[int, ...]
    sparse_count: int
    sort_selected: bool
    index_columns: int
    return_values: bool

    def arithmetic(self, heads: int, width: int) -> tuple[int, int, int, int]:
        qk = reduce = sort = 0
        for wave, scans in enumerate(self.scanned_pools_by_wave):
            rows = min(self.wave_rows, max(0, self.physical_rows - wave * self.wave_rows))
            wave_qk, wave_reduce, wave_sort = pool_index_wave_work(
                scans, rows, heads, width, self.sparse_count, self.sort_selected,
            )
            qk += wave_qk
            reduce += wave_reduce
            sort += wave_sort
        return qk, reduce, sort, pool_index_publication_work(self.physical_rows, self.index_columns)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "physical_rows": encode(self.physical_rows), "wave_rows": encode(self.wave_rows),
            "scanned_pools_by_wave": encode(self.scanned_pools_by_wave), "sparse_count": encode(self.sparse_count),
            "sort_selected": encode(self.sort_selected), "index_columns": encode(self.index_columns),
            "return_values": encode(self.return_values),
        }


@dataclass(frozen=True, slots=True)
class QuantIndexerV2Reduction:
    head_reduction_tile: int
    active_query_rows: int
    weight_ops_per_head: int
    topk_comparisons: float
    sentinel_fills: int

    def arithmetic(self, pairs: int, heads: int) -> tuple[int, float]:
        cube = 2 * pairs * heads * self.head_reduction_tile
        vector = (self.active_query_rows * heads * self.weight_ops_per_head
                  + 2 * pairs + self.topk_comparisons + self.sentinel_fills)
        return cube, vector

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "head_reduction_tile": encode(self.head_reduction_tile), "active_query_rows": encode(self.active_query_rows),
            "weight_ops_per_head": encode(self.weight_ops_per_head), "topk_comparisons": encode(self.topk_comparisons),
            "sentinel_fills": encode(self.sentinel_fills),
        }


@dataclass(frozen=True, slots=True)
class SparseIndexerKernelSpec:
    """Lightning Indexer / DSA sparse scorer & top-k selector (from SparseIndexerContract)."""

    kind: Literal["sparse_indexer"] = "sparse_indexer"
    variant: Literal[
        "lightning_indexer_score",
        "lightning_indexer_fused_topk",
        "dsa_indexer_prolog",
        "dsa_candidate_merge",
        "minimax_indexer",
    ] = "lightning_indexer_score"
    batch_size: int = 1
    query_tokens: int = 1
    scanned_rows: int = 0
    index_heads: int = 1
    index_dim: int = 128
    block_size: int = 64
    page_size: int = 128
    manager_block_size: int = 128
    topk_items: int = 2048
    fused_topk: bool = False
    has_head_weights: bool = True
    has_mask3_sort: bool = False
    is_sparse_count_over_2k: bool = False
    shared_prefix: bool = False
    causal: bool = True
    compress_ratio: int = 1
    residual_tokens: int = 0
    s2_splits: int = 1
    s2_tile_size: int = 0
    native_split_core: bool = False
    request_spans: tuple[tuple[int, int], ...] = ()
    query_dtype: DTypeCode = DTypeCode.BF16
    cache_dtype: DTypeCode = DTypeCode.INT8
    head_weight_dtype: DTypeCode = DTypeCode.BF16
    output_dtype: DTypeCode = DTypeCode.INT32
    layout_query: StorageFormat = "TND"
    layout_key: StorageFormat = "PA_BSND"
    return_values: bool = False
    sparse_mode: Slot[int] = Slot()
    invalid_sentinel: int = -1
    pool_indexer: Slot[PoolIndexerParams] = EMPTY_SLOT
    selection_scan_rows: Slot[int] = EMPTY_SLOT
    quant_v2_reduction: Slot[QuantIndexerV2Reduction] = EMPTY_SLOT
    quant_v2_vector_reduction: bool = False
    sort_dtype: Slot[DTypeCode] = EMPTY_SLOT

    def __post_init__(self) -> None:
        _require_dtype_code(self.query_dtype, "sparse_indexer_query_dtype")
        _require_dtype_code(self.cache_dtype, "sparse_indexer_cache_dtype")
        _require_dtype_code(self.head_weight_dtype, "sparse_indexer_head_weight_dtype")
        _require_dtype_code(self.output_dtype, "sparse_indexer_output_dtype")
        if self.sort_dtype.present:
            _require_dtype_code(self.sort_dtype.value, "sparse_indexer_sort_dtype")
        if self.quant_v2_vector_reduction and (
            self.quant_v2_reduction.present or not self.fused_topk or not self.has_head_weights
            or self.cache_dtype != self.query_dtype
            or (self.query_dtype, self.head_weight_dtype) not in {
                (DTypeCode.INT8, DTypeCode.FP16), (DTypeCode.FP8_E4M3, DTypeCode.FP32),
            }
        ):
            raise ValueError("incompatible_quant_indexer_vector_reduction")

    def visible_pairs(self) -> int:
        if not self.request_spans:
            return self.query_tokens * self.scanned_rows
        return sum(visible_index_pairs(
            queries, context, self.compress_ratio, min(self.scanned_rows, context // self.compress_ratio),
            causal=self.causal,
        ) for queries, context in self.request_spans)

    def block_max_work(self, pairs: int, candidates: int) -> int:
        return self.index_heads * (pairs - candidates)

    def block_max_visibility(self) -> tuple[int, int]:
        pairs = candidates = 0
        compression, block = self.compress_ratio, self.block_size
        for queries, context in self.request_spans:
            rows = min(self.scanned_rows, context // compression)
            blocks = (rows + block - 1) // block
            if self.causal:
                start, end = max(1, context - queries + 1), context + 1
                shift = compression * (block - 1)
                pairs += visible_index_rows(start, end, compression, rows)
                candidates += visible_index_rows(start + shift, end + shift, compression * block, blocks)
            else:
                pairs += queries * rows
                candidates += queries * blocks
        return pairs, candidates

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "batch_size": encode(self.batch_size),
            "block_size": encode(self.block_size),
            "cache_dtype": encode(self.cache_dtype),
            "causal": encode(self.causal),
            "compress_ratio": encode(self.compress_ratio),
            "fused_topk": encode(self.fused_topk),
            "has_head_weights": encode(self.has_head_weights),
            "has_mask3_sort": encode(self.has_mask3_sort),
            "head_weight_dtype": encode(self.head_weight_dtype),
            "index_dim": encode(self.index_dim),
            "index_heads": encode(self.index_heads),
            "invalid_sentinel": encode(self.invalid_sentinel),
            "is_sparse_count_over_2k": encode(self.is_sparse_count_over_2k),
            "kind": encode(self.kind),
            "layout_key": encode(self.layout_key),
            "layout_query": encode(self.layout_query),
            "manager_block_size": encode(self.manager_block_size),
            "native_split_core": encode(self.native_split_core),
            "output_dtype": encode(self.output_dtype),
            "page_size": encode(self.page_size),
            "pool_indexer": encode(self.pool_indexer),
            "query_dtype": encode(self.query_dtype),
            "query_tokens": encode(self.query_tokens),
            "quant_v2_reduction": encode(self.quant_v2_reduction),
            "quant_v2_vector_reduction": encode(self.quant_v2_vector_reduction),
            "request_spans": encode(self.request_spans),
            "residual_tokens": encode(self.residual_tokens),
            "return_values": encode(self.return_values),
            "s2_splits": encode(self.s2_splits),
            "s2_tile_size": encode(self.s2_tile_size),
            "scanned_rows": encode(self.scanned_rows),
            "selection_scan_rows": encode(self.selection_scan_rows),
            "shared_prefix": encode(self.shared_prefix),
            "sort_dtype": encode(self.sort_dtype),
            "sparse_mode": encode(self.sparse_mode),
            "topk_items": encode(self.topk_items),
            "variant": encode(self.variant),
        }


# ---------------------------------------------------------------------------
# 4. RecurrentKernelSpec — covers: linear_attention, kda, causal_conv, recurrent
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GdnParams:
    """Gated DeltaNet prefill chunk / decode recurrence parameters."""

    hq: int
    hk: int
    hv: int
    dk: int
    dv: int
    chunk_size: int = 64
    bt: int = 64
    bv: int = 64
    bk: int = 64
    stored_chunk_state_dtype: DTypeCode = DTypeCode.FP32
    gate_dtype: DTypeCode = DTypeCode.FP32
    beta_dtype: DTypeCode = DTypeCode.BF16
    use_initial_state: bool = True
    output_final_state: bool = True
    save_intermediate_state: bool = False
    save_matrices: bool = False
    fp32_mmad_mode: bool = False
    checkpoint_workspace_enabled: bool = False
    qkvz_ba_reshape: bool = False
    stage: Literal["default", "chunk_products", "chunk32_state"] = "default"

    def __post_init__(self) -> None:
        _require_dtype_code(self.stored_chunk_state_dtype, "gdn_stored_chunk_state_dtype")
        _require_dtype_code(self.gate_dtype, "gdn_gate_dtype")
        _require_dtype_code(self.beta_dtype, "gdn_beta_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "beta_dtype": encode(self.beta_dtype),
            "bk": encode(self.bk),
            "bt": encode(self.bt),
            "bv": encode(self.bv),
            "checkpoint_workspace_enabled": encode(self.checkpoint_workspace_enabled),
            "chunk_size": encode(self.chunk_size),
            "dk": encode(self.dk),
            "dv": encode(self.dv),
            "fp32_mmad_mode": encode(self.fp32_mmad_mode),
            "gate_dtype": encode(self.gate_dtype),
            "hk": encode(self.hk),
            "hq": encode(self.hq),
            "hv": encode(self.hv),
            "output_final_state": encode(self.output_final_state),
            "qkvz_ba_reshape": encode(self.qkvz_ba_reshape),
            "save_intermediate_state": encode(self.save_intermediate_state),
            "save_matrices": encode(self.save_matrices),
            "stage": encode(self.stage),
            "stored_chunk_state_dtype": encode(self.stored_chunk_state_dtype),
            "use_initial_state": encode(self.use_initial_state),
        }


KDA_NATIVE_DECODE_DIM = 128


@dataclass(frozen=True, slots=True)
class KdaParams:
    """Kimi Delta Attention prepare / chunk / recurrent decode / state parameters."""

    heads: int
    key_heads: int
    dk: int
    dv: int
    chunk_size: int = 64
    caller_variant: Literal["glm", "kimi", "generic"] = "generic"
    compact_prepare: bool = False
    safe_gate: bool = True
    use_qk_l2norm_in_kernel: bool = False
    use_gate_in_kernel: bool = True
    use_beta_sigmoid: bool = True
    allow_neg_eigval: bool = False
    has_a_log: bool = False
    has_dt_bias: bool = False
    has_initial_state: bool = True
    inplace_final_state: bool = True
    state_v_first: bool = False
    is_beta_headwise: bool = False
    wy_cube_verify: bool = False
    gate_dtype: DTypeCode = DTypeCode.FP32
    beta_dtype: DTypeCode = DTypeCode.FP32

    def __post_init__(self) -> None:
        _require_dtype_code(self.gate_dtype, "kda_gate_dtype")
        _require_dtype_code(self.beta_dtype, "kda_beta_dtype")

    def intra_score_work(self, rows: int) -> tuple[int, int, int]:
        tile = min(KDA_DIAGONAL_TILE, self.chunk_size)
        lanes = tile * max(1 << (self.dk - 1).bit_length(), KDA_DIAGONAL_TILE)
        return (1 + rows * _KDA_INTRA_STEP_ALU) * lanes, rows * lanes, 2 * rows * lanes

    def native_decode_step_work(self) -> tuple[int, int, int]:
        elements = self.dk * self.dv
        predict = (2 * self.dk - 1) * self.dv
        update = predict + 3 * elements + 2 * self.dv
        decay = (8 if self.safe_gate else 10) + self.has_dt_bias
        coefficients = self.dk * (2 + 8 * self.use_qk_l2norm_in_kernel + (decay if self.use_gate_in_kernel else 1))
        coefficients += (4 + self.allow_neg_eigval) * self.use_beta_sigmoid
        return coefficients, predict, update

    def reference_decode_work(self, tokens: int) -> int:
        state_ops = tokens * self.heads * (7 * self.dk * self.dv + 2 * self.dv)
        norm_ops = 10 * tokens * self.key_heads * self.dk if self.use_qk_l2norm_in_kernel else 0
        return state_ops + norm_ops

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "allow_neg_eigval": encode(self.allow_neg_eigval),
            "beta_dtype": encode(self.beta_dtype),
            "caller_variant": encode(self.caller_variant),
            "chunk_size": encode(self.chunk_size),
            "compact_prepare": encode(self.compact_prepare),
            "dk": encode(self.dk),
            "dv": encode(self.dv),
            "gate_dtype": encode(self.gate_dtype),
            "has_a_log": encode(self.has_a_log),
            "has_dt_bias": encode(self.has_dt_bias),
            "has_initial_state": encode(self.has_initial_state),
            "heads": encode(self.heads),
            "inplace_final_state": encode(self.inplace_final_state),
            "is_beta_headwise": encode(self.is_beta_headwise),
            "key_heads": encode(self.key_heads),
            "safe_gate": encode(self.safe_gate),
            "state_v_first": encode(self.state_v_first),
            "use_beta_sigmoid": encode(self.use_beta_sigmoid),
            "use_gate_in_kernel": encode(self.use_gate_in_kernel),
            "use_qk_l2norm_in_kernel": encode(self.use_qk_l2norm_in_kernel),
            "wy_cube_verify": encode(self.wy_cube_verify),
        }


@dataclass(frozen=True, slots=True)
class CausalConvParams:
    """Causal 1D depthwise convolution prefill (varlen) / decode update parameters."""

    channels: int
    kernel_width: int
    mode: Literal["varlen", "incremental"] = "incremental"
    has_bias: bool = True
    activation: Literal["none", "silu", "swish"] = "silu"
    write_state: bool = True
    state_history_slots: int = 1
    state_rows: int = 0
    null_block_id: Slot[int] = Slot()
    pad_slot_id: int = -1
    seq_lengths: tuple[int, ...] = ()
    rolling_update: bool = False
    has_residual_add: bool = False

    def active_lengths(self, lengths: tuple[int, ...], slots: tuple[Slot[int], ...]) -> tuple[int, ...]:
        lengths = self.seq_lengths or lengths
        if not slots:
            return tuple(length for length in lengths if length)
        skipped = {self.pad_slot_id, *self.null_block_id.entries}
        return tuple(
            length for length, index in zip(lengths, slots, strict=True)
            if length and (not index.present or index.value not in skipped)
        )

    def setup_work(self, active_sequences: int) -> int:
        return self.channels * active_sequences * (self.kernel_width + 1) if self.rolling_update else 0

    def rolling_work(self, tokens: int) -> tuple[int, int]:
        elements = self.channels * tokens
        taps = 3 if self.rolling_update else 2
        activated = self.activation != "none"
        return elements * (taps * self.kernel_width + self.has_bias + self.has_residual_add + 3 * activated), 2 * elements * activated

    def arithmetic(self, lengths: tuple[int, ...], slots: tuple[Slot[int], ...]) -> tuple[int, int]:
        active = self.active_lengths(lengths, slots)
        alu, sfu = self.rolling_work(sum(active))
        return alu + self.setup_work(len(active)), sfu

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation": encode(self.activation),
            "channels": encode(self.channels),
            "has_bias": encode(self.has_bias),
            "has_residual_add": encode(self.has_residual_add),
            "kernel_width": encode(self.kernel_width),
            "mode": encode(self.mode),
            "null_block_id": encode(self.null_block_id),
            "pad_slot_id": encode(self.pad_slot_id),
            "rolling_update": encode(self.rolling_update),
            "seq_lengths": encode(self.seq_lengths),
            "state_history_slots": encode(self.state_history_slots),
            "state_rows": encode(self.state_rows),
            "write_state": encode(self.write_state),
        }


@dataclass(frozen=True, slots=True)
class RecoverSsmParams:
    """Speculative RecoverSSM verify-record & post-accept state commit parameters (H1-2-04/05)."""

    max_num_seqs: int
    mamba_block_size: int = 0
    record_bytes_per_token: int = 0
    record_dtype: DTypeCode = DTypeCode.BF16
    kg_dtype: DTypeCode = DTypeCode.FP32
    single_checkpoint: bool = False
    async_commit: bool = False
    align_mode: Literal["none", "mrv2_aligned"] = "none"
    accepted_lengths: Slot[tuple[int, ...]] = EMPTY_SLOT
    num_layers: int = 1
    boundary_ops: int = 0

    def __post_init__(self) -> None:
        _require_dtype_code(self.record_dtype, "recover_ssm_record_dtype")
        _require_dtype_code(self.kg_dtype, "recover_ssm_kg_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "accepted_lengths": encode(self.accepted_lengths),
            "align_mode": encode(self.align_mode),
            "async_commit": encode(self.async_commit),
            "boundary_ops": encode(self.boundary_ops),
            "kg_dtype": encode(self.kg_dtype),
            "mamba_block_size": encode(self.mamba_block_size),
            "max_num_seqs": encode(self.max_num_seqs),
            "num_layers": encode(self.num_layers),
            "record_bytes_per_token": encode(self.record_bytes_per_token),
            "record_dtype": encode(self.record_dtype),
            "single_checkpoint": encode(self.single_checkpoint),
        }


@dataclass(frozen=True, slots=True)
class RecurrentStateTransfer:
    """An explicitly placed recurrent-state send or receive."""

    route: PhysicalRouteKey
    port: FabricPortKey
    byte_count: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "byte_count": encode(self.byte_count),
            "port": encode(self.port),
            "route": encode(self.route),
        }


@dataclass(frozen=True, slots=True)
class RecurrentKernelSpec:
    """GDN, KDA, CausalConv1D, and RecoverSSM / Mamba recurrent kernels."""

    kind: Literal["recurrent"] = "recurrent"
    variant: Literal[
        "gdn_prefill_chunk64",
        "gdn_prefill_chunk32",
        "gdn_decode",
        "kda_prepare",
        "kda_chunk_prefill",
        "kda_recurrent_decode",
        "kda_state_gather_scatter",
        "causal_conv_prefill",
        "causal_conv_update",
        "recover_ssm_verify",
        "recover_ssm_commit",
    ] = "gdn_decode"
    lengths: tuple[int, ...] = ()
    dtype: DTypeCode = DTypeCode.BF16
    state_dtype: DTypeCode = DTypeCode.FP32
    speculative: Slot[SpeculativeStepContract] = Slot()
    gdn: Slot[GdnParams] = Slot()
    kda: Slot[KdaParams] = Slot()
    causal_conv: Slot[CausalConvParams] = Slot()
    recover_ssm: Slot[RecoverSsmParams] = Slot()
    cache_indices: tuple[Slot[int], ...] = ()
    has_initial_state: tuple[bool, ...] = field(default_factory=tuple)
    fused_qk_l2norm_ops: int = 0
    fused_gdn_gate_ops: int = 0
    gdn_launch_lengths: tuple[int, ...] = ()
    state_transfers: Slot[tuple[RecurrentStateTransfer, ...]] = EMPTY_SLOT
    triton_program: Slot[TritonProgramSpec] = EMPTY_SLOT

    def __post_init__(self) -> None:
        _require_dtype_code(self.dtype, "recurrent_dtype")
        _require_dtype_code(self.state_dtype, "recurrent_state_dtype")

    def gdn_decode_preprocess_work(self) -> int:
        return self.fused_qk_l2norm_ops + self.fused_gdn_gate_ops

    def gdn_decode_work(self) -> int:
        gdn = self.gdn.value
        align = GDN_DECODE_VECTOR_LANE_ALIGNMENT
        aligned_k = ceil(gdn.dk / align) * align
        aligned_v = ceil(gdn.dv / align) * align
        return (
            sum(self.lengths) * gdn.hv * gdn_decode_token_vector_ops(aligned_k, aligned_v, gdn.dv)
            + self.gdn_decode_preprocess_work()
        )

    def recover_commit_lengths(self) -> tuple[int, ...]:
        accepted = self.recover_ssm.value.accepted_lengths
        if accepted.present:
            return accepted.value
        if self.cache_indices:
            return tuple(length for length, slot in zip(self.lengths, self.cache_indices, strict=True)
                         if not slot.present or slot.value >= 0)
        return self.lengths

    def recover_commit_work(self) -> int:
        params = self.recover_ssm.value
        if self.gdn.present:
            gdn = self.gdn.value
            elements = gdn.hv * gdn.dk * gdn.dv
        else:
            kda = self.kda.value
            elements = kda.heads * kda.dk * kda.dv
        return params.num_layers * recover_ssm_replay_work(self.recover_commit_lengths(), elements, params.boundary_ops)

    def triangular_solve_work(self) -> tuple[int, int]:
        if self.kda.present:
            params = self.kda.value
            return triangular_solve_work(self.lengths, params.heads, params.chunk_size, kda=True)
        if self.gdn.present:
            gdn = self.gdn.value
            return triangular_solve_work(self.lengths, gdn.hv, gdn.chunk_size, kda=False)
        raise ModelingError("triangular_solve_geometry_required")

    def gdn_chunk_products_work(self) -> tuple[int, int]:
        params = self.gdn.value
        chunk = params.chunk_size
        tiles = sum((length + chunk - 1) // chunk for length in self.lengths)
        return (
            2 * tiles * chunk * chunk * params.hv * params.dk,
            4 * sum(self.lengths) * chunk * params.hv,
        )

    def kda_chunk_products_work(self) -> int:
        params = self.kda.value
        tile = min(KDA_DIAGONAL_TILE, params.chunk_size)

        def chunk_work(rows: int) -> int:
            full, tail = divmod(rows, tile)
            return full * sum(params.intra_score_work(tile)) + (sum(params.intra_score_work(tail)) if tail else 0)

        full_chunk_work = chunk_work(params.chunk_size)
        return params.heads * sum(
            full * full_chunk_work + chunk_work(tail)
            for full, tail in (divmod(length, params.chunk_size) for length in self.lengths)
        )

    def gdn_chunk32_state_work(self) -> tuple[int, int]:
        gdn = self.gdn.value
        chunks = sum(ceil(length / gdn.chunk_size) for length in self.lengths)
        state_elements = gdn.hv * gdn.dk * gdn.dv
        value_elements = sum(self.lengths) * gdn.hv * gdn.dv
        return (
            _GDN_CHUNK32_STATE_FLOPS * chunks * gdn.chunk_size * state_elements,
            _GDN_CHUNK32_STATE_VECTOR_PASSES * (chunks * state_elements + value_elements),
        )

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cache_indices": encode(self.cache_indices),
            "causal_conv": encode(self.causal_conv),
            "dtype": encode(self.dtype),
            "fused_gdn_gate_ops": encode(self.fused_gdn_gate_ops),
            "gdn_launch_lengths": encode(self.gdn_launch_lengths),
            "fused_qk_l2norm_ops": encode(self.fused_qk_l2norm_ops),
            "gdn": encode(self.gdn),
            "has_initial_state": encode(self.has_initial_state),
            "kda": encode(self.kda),
            "kind": encode(self.kind),
            "lengths": encode(self.lengths),
            "recover_ssm": encode(self.recover_ssm),
            "speculative": encode(self.speculative),
            "state_dtype": encode(self.state_dtype),
            "state_transfers": encode(self.state_transfers),
            "triton_program": encode(self.triton_program),
            "variant": encode(self.variant),
        }


# ---------------------------------------------------------------------------
# 5. MoeRoutingKernelSpec — covers: moe_routing
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MoeRoutingKernelSpec:
    """Intra-die MoE router gating/top-k, MoeInitRoutingV2/V3 sort/permute, and group list."""

    kind: Literal["moe_routing"] = "moe_routing"
    variant: Literal[
        "moe_gating_topk",
        "moe_gating_topk_hash",
        "moe_gating_softmax_qwen",
        "moe_init_routing_v2",
        "moe_init_routing_v3",
        "moe_group_list",
        "moe_unpermute_finalize",
    ] = "moe_gating_topk"
    routing: Slot[RoutingRealizationContract] = Slot()
    tokens: int = 0
    hidden_size: int = 0
    num_experts: int = 0
    top_k: int = 1
    group_count: int = 1
    group_topk: int = 1
    norm_type: Literal["softmax", "sigmoid", "noaux_tc", "sqrtsoftplus"] = "softmax"
    has_correction_bias: bool = False
    expert_range_start: int = 0
    expert_range_end: int = 0
    quant_mode: Literal["none", "dynamic_int8", "dynamic_mxfp8", "dynamic_mxfp4"] = "none"
    has_input_scale: bool = False
    expert_tokens_num_type: Literal["cumsum", "count", "key_value"] = "cumsum"
    is_fullload: bool = False
    dtype: DTypeCode = DTypeCode.BF16
    output_dtype: DTypeCode = DTypeCode.BF16
    renormalize: bool = False
    routed_scaling_factor: float = 1.0
    selection_mode: Literal["score", "hash"] = "score"
    triton_program: Slot[TritonProgramSpec] = EMPTY_SLOT

    def __post_init__(self) -> None:
        _require_dtype_code(self.dtype, "moe_routing_dtype")
        _require_dtype_code(self.output_dtype, "moe_routing_output_dtype")

    def unpermute_shape(
        self, outputs: tuple[TensorPortContract, ...], weights: TensorPortContract | None,
    ) -> tuple[int, int, int]:
        """Use the launched token allocation and the routing weight fan-out."""
        rows, width = self.tokens, self.hidden_size
        if outputs and len(outputs[0].physical_shape) == 2:
            rows, width = outputs[0].physical_shape
        top_k = weights.physical_shape[1] if weights is not None and len(weights.physical_shape) == 2 else self.top_k
        return rows, width, top_k

    def gating_arithmetic(self) -> tuple[int, int, int, int]:
        rows, experts, selected, groups = self.tokens, self.num_experts, self.top_k, self.group_count
        if (
            self.norm_type == "softmax"
            and self.renormalize
            and self.selection_mode == "score"
            and groups == 1
            and not self.has_correction_bias
        ):
            alu = 2 * selected + selected * (self.routed_scaling_factor != 1.0)
            reduce = 2 * max(0, selected - 1)
            sfu = 2 * selected
            sort = router_topk_work(rows, experts, selected, "expert_topk")
            return rows * alu, rows * reduce, rows * sfu, sort
        if self.norm_type == "softmax":
            alu, reduce, sfu = 2 * experts, 2 * (experts - 1), experts
        elif self.norm_type == "sqrtsoftplus":
            alu, reduce, sfu = 0, 0, 3 * experts
        else:
            alu, reduce, sfu = 2 * experts, 0, 2 * experts
        alu += experts * self.has_correction_bias
        sort = 0
        if self.selection_mode == "score":
            if groups > 1:
                group_width = experts // groups
                padded_group = ceil(group_width / SORT32_BLOCK_ELEMS) * SORT32_BLOCK_ELEMS
                merge_passes = sum(1 for _ in sort32_merge_rounds(group_width))
                in_group_sort = groups * (padded_group + (padded_group // SORT32_MERGE_FAN_IN) * merge_passes)
                alu += groups
                sort += rows * in_group_sort
                sort += router_topk_work(rows, groups, self.group_topk, "expert_topk")
                sort += router_topk_work(rows, self.group_topk * group_width, selected, "expert_topk")
            else:
                sort += router_topk_work(rows, experts, selected, "expert_topk")
        if self.renormalize or self.norm_type == "sqrtsoftplus":
            alu += selected + 1
            reduce += selected - 1
        alu += selected * (self.routed_scaling_factor != 1.0)
        return rows * alu, rows * reduce, rows * sfu, sort

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "dtype": encode(self.dtype),
            "expert_range_end": encode(self.expert_range_end),
            "expert_range_start": encode(self.expert_range_start),
            "expert_tokens_num_type": encode(self.expert_tokens_num_type),
            "group_count": encode(self.group_count),
            "group_topk": encode(self.group_topk),
            "has_correction_bias": encode(self.has_correction_bias),
            "has_input_scale": encode(self.has_input_scale),
            "hidden_size": encode(self.hidden_size),
            "is_fullload": encode(self.is_fullload),
            "kind": encode(self.kind),
            "norm_type": encode(self.norm_type),
            "num_experts": encode(self.num_experts),
            "output_dtype": encode(self.output_dtype),
            "quant_mode": encode(self.quant_mode),
            "renormalize": encode(self.renormalize),
            "routed_scaling_factor": encode(self.routed_scaling_factor),
            "routing": encode(self.routing),
            "selection_mode": encode(self.selection_mode),
            "tokens": encode(self.tokens),
            "top_k": encode(self.top_k),
            "triton_program": encode(self.triton_program),
            "variant": encode(self.variant),
        }


# ---------------------------------------------------------------------------
# 6. MoeDispatchKernelSpec — covers: mc2, moe_transport
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DboCohortSlice:
    """One Dual-Batch Overlap (DBO) cohort slice for MC2 / MegaMoE."""

    cohort_id: int
    tokens: int
    dispatch_bytes: int
    combine_bytes: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cohort_id": encode(self.cohort_id),
            "combine_bytes": encode(self.combine_bytes),
            "dispatch_bytes": encode(self.dispatch_bytes),
            "tokens": encode(self.tokens),
        }


@dataclass(frozen=True, slots=True)
class MoeDispatchKernelSpec:
    """Inter-die MoE dispatch/combine: MC2 Arch22/35, MegaMoE, AllToAllV, ep_alltoall, AllGather."""

    kind: Literal["moe_dispatch"] = "moe_dispatch"
    variant: Literal[
        "mc2_dispatch",
        "mc2_combine",
        "mc2_all_gather_matmul",
        "mc2_matmul_reduce_scatter",
        "mc2_matmul_all_reduce",
        "megamoe_fused",
        "dispatch_ffn_combine",
        "moe_alltoallv",
        "moe_alltoall",
        "moe_ep_alltoall_low_latency",
        "moe_ep_alltoall_normal",
        "moe_allgather_dispatch",
        "moe_reducescatter_combine",
    ] = "mc2_dispatch"
    routing: Slot[RoutingRealizationContract] = Slot()
    stage: Literal["dispatch", "combine", "fused_dispatch_ffn_combine", "mc2_gemm"] = "dispatch"
    tokens: int | float = 0
    hidden_size: int = 0
    intermediate_size: int = 0
    dtype: DTypeCode = DTypeCode.BF16
    dispatch_dtype: DTypeCode = DTypeCode.BF16
    combine_dtype: DTypeCode = DTypeCode.BF16
    comm_quant_mode: int = 0
    mc2_comm_alg: Literal["default", "fullmesh_v2", "hierarchy"] = "default"
    fused_mc2_mode: int = 0
    internal_chunks: int = 1
    independent_buffers: bool = False
    enable_group_send: bool = False
    symmetric_recv_buffer_bytes: int = 0
    activation_scale_bytes: int = 0
    activation_scale_bytes_per_row: Slot[int] = EMPTY_SLOT
    weight_scale_bytes: int = 0
    status_bytes: int = 0
    has_shared_expert_overlap: bool = False
    is_sp_enabled: bool = False
    is_draft_model: bool = False
    has_lora: bool = False
    dbo_cohorts: tuple[DboCohortSlice, ...] = ()
    top_k: int = 1
    native_peer_bytes: tuple[tuple[float, ...], ...] = ()
    native_combine_peer_bytes: tuple[tuple[float, ...], ...] = ()
    dispatch_link_bytes: float = 0.0
    combine_link_bytes: float = 0.0
    mc2_experts: Slot[int] = EMPTY_SLOT
    mc2_global_bs: Slot[int] = EMPTY_SLOT
    mc2_scaling_down: bool = False
    local_expert_rows: Slot[int] = EMPTY_SLOT

    def __post_init__(self) -> None:
        _require_dtype_code(self.dtype, "moe_dispatch_dtype")
        _require_dtype_code(self.dispatch_dtype, "moe_dispatch_dispatch_dtype")
        _require_dtype_code(self.combine_dtype, "moe_dispatch_combine_dtype")
        for count in (self.mc2_experts, self.mc2_global_bs, self.local_expert_rows):
            if count.present and (type(count.value) is not int or count.value < 0):
                raise ModelingError("mc2_invalid_rank_geometry")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation_scale_bytes": encode(self.activation_scale_bytes),
            "activation_scale_bytes_per_row": encode(self.activation_scale_bytes_per_row),
            "combine_dtype": encode(self.combine_dtype),
            "combine_link_bytes": encode(self.combine_link_bytes),
            "comm_quant_mode": encode(self.comm_quant_mode),
            "dbo_cohorts": encode(self.dbo_cohorts),
            "dispatch_dtype": encode(self.dispatch_dtype),
            "dispatch_link_bytes": encode(self.dispatch_link_bytes),
            "dtype": encode(self.dtype),
            "enable_group_send": encode(self.enable_group_send),
            "fused_mc2_mode": encode(self.fused_mc2_mode),
            "has_lora": encode(self.has_lora),
            "has_shared_expert_overlap": encode(self.has_shared_expert_overlap),
            "hidden_size": encode(self.hidden_size),
            "independent_buffers": encode(self.independent_buffers),
            "intermediate_size": encode(self.intermediate_size),
            "internal_chunks": encode(self.internal_chunks),
            "is_draft_model": encode(self.is_draft_model),
            "is_sp_enabled": encode(self.is_sp_enabled),
            "kind": encode(self.kind),
            "mc2_comm_alg": encode(self.mc2_comm_alg),
            "native_peer_bytes": encode(self.native_peer_bytes),
            "native_combine_peer_bytes": encode(self.native_combine_peer_bytes),
            "mc2_experts": encode(self.mc2_experts),
            "mc2_global_bs": encode(self.mc2_global_bs),
            "mc2_scaling_down": encode(self.mc2_scaling_down),
            "local_expert_rows": encode(self.local_expert_rows),
            "routing": encode(self.routing),
            "stage": encode(self.stage),
            "status_bytes": encode(self.status_bytes),
            "symmetric_recv_buffer_bytes": encode(self.symmetric_recv_buffer_bytes),
            "tokens": encode(self.tokens),
            "top_k": encode(self.top_k),
            "variant": encode(self.variant),
            "weight_scale_bytes": encode(self.weight_scale_bytes),
        }


# ---------------------------------------------------------------------------
# 7. CollectiveKernelSpec — covers: collectives
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CollectiveKernelSpec:
    """Standalone HCCL / DirectPeer / SHMEM collective communication kernel."""

    kind: Literal["collective"] = "collective"
    collective: Literal[
        "allreduce",
        "allgather",
        "reduce_scatter",
        "alltoall",
        "alltoallv",
        "broadcast",
        "send",
        "recv",
        "direct_peer",
    ] = "allreduce"
    comm_axis: Literal["tp", "etp", "local_tp", "sp", "dp", "ep", "cp", "pcp", "dcp", "dcp_tp", "dcp_dp", "dcp_a2a", "dcp_pcp", "pp", "ulysses", "cfg", "pd"] = "tp"
    algorithm: Literal["auto", "ring", "hd", "fullmesh", "hierarchy", "nbtree", "direct"] = "auto"
    payload_bytes: int = 0
    dtype: DTypeCode = DTypeCode.BF16
    chunk_bytes: int = 0
    max_physical_chunks: int = 0
    hop_startup_us: float = 0.0
    remote_signal_enabled: bool = False
    transfer: Slot[CacheTransferContract] = Slot()
    payload_matrix_bytes: tuple[tuple[float, ...], ...] = ()
    send_counts: tuple[int, ...] = ()
    recv_counts: tuple[int, ...] = ()
    in_place_alias_witness: bool = False
    reduction_op_kind: Literal["auto", "none", "sum", "prod", "min", "max", "avg"] = "auto"
    ready_time_skew_ns: float = 0.0
    aicpu_launch_externalized: bool = False

    def __post_init__(self) -> None:
        _require_dtype_code(self.dtype, "collective_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "aicpu_launch_externalized": encode(self.aicpu_launch_externalized),
            "algorithm": encode(self.algorithm),
            "chunk_bytes": encode(self.chunk_bytes),
            "collective": encode(self.collective),
            "comm_axis": encode(self.comm_axis),
            "dtype": encode(self.dtype),
            "hop_startup_us": encode(self.hop_startup_us),
            "in_place_alias_witness": encode(self.in_place_alias_witness),
            "kind": encode(self.kind),
            "max_physical_chunks": encode(self.max_physical_chunks),
            "payload_bytes": encode(self.payload_bytes),
            "payload_matrix_bytes": encode(self.payload_matrix_bytes),
            "ready_time_skew_ns": encode(self.ready_time_skew_ns),
            "recv_counts": encode(self.recv_counts),
            "reduction_op_kind": encode(self.reduction_op_kind),
            "remote_signal_enabled": encode(self.remote_signal_enabled),
            "send_counts": encode(self.send_counts),
            "transfer": encode(self.transfer),
        }


@dataclass(frozen=True, slots=True)
class DirectedWireTransfer:
    """Directed byte movement bound to the port or rail that supplies service."""

    route: PhysicalRouteKey
    port: FabricPortKey
    byte_count: int

    def __post_init__(self) -> None:
        if type(self.byte_count) is not int or self.byte_count <= 0:
            raise ModelingError("aicpu_comm_transfer_requires_positive_integer_bytes")
        if self.route.src_die == self.route.dst_die:
            raise ModelingError("aicpu_comm_transfer_requires_distinct_dies")

    def direction_on(self, die: int) -> Literal["tx", "rx"]:
        if die == self.route.src_die and self.route.direction in {"tx", "bidir"}:
            return "tx"
        if die == self.route.dst_die and self.route.direction in {"rx", "bidir"}:
            return "rx"
        raise ModelingError(f"aicpu_comm_transfer_die_mismatch:{die}:{self.route}")


    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "route": encode(self.route),
            "port": encode(self.port),
            "byte_count": encode(self.byte_count),
        }


AicpuCommTransfer: TypeAlias = DirectedWireTransfer


@dataclass(frozen=True, slots=True)
class AicpuCommKernelSpec:
    """A collective companion with explicit physical wire transfers."""

    kind: Literal["aicpu_comm"] = "aicpu_comm"
    collective: Literal[
        "allreduce",
        "allgather",
        "reduce_scatter",
        "alltoall",
        "alltoallv",
        "broadcast",
        "send",
        "recv",
        "direct_peer",
    ] = "allreduce"
    comm_axis: Literal["tp", "etp", "local_tp", "sp", "dp", "ep", "cp", "pcp", "dcp", "dcp_tp", "dcp_dp", "dcp_a2a", "dcp_pcp", "pp", "ulysses", "cfg", "pd"] = "tp"
    comm_domain: str = ""
    group_ranks: tuple[int, ...] = ()
    stream_kind: Literal["aicpu_comm", "hccl_supervisor", "aiv_comm"] = "aicpu_comm"
    payload_bytes: int = 0
    dtype: DTypeCode = DTypeCode.BF16
    transfers: tuple[DirectedWireTransfer, ...] = ()
    eager_unfold_event_count: int = 0

    def __post_init__(self) -> None:
        _require_dtype_code(self.dtype, "aicpu_comm_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "kind": encode(self.kind),
            "collective": encode(self.collective),
            "comm_axis": encode(self.comm_axis),
            "comm_domain": encode(self.comm_domain),
            "group_ranks": encode(self.group_ranks),
            "stream_kind": encode(self.stream_kind),
            "payload_bytes": encode(self.payload_bytes),
            "dtype": encode(self.dtype),
            "transfers": encode(self.transfers),
            "eager_unfold_event_count": encode(self.eager_unfold_event_count),
        }


# ---------------------------------------------------------------------------
# 8. VectorNormKernelSpec — covers: vector, rotary
# ---------------------------------------------------------------------------


_MROPE_AXIS_COUNT = 3
_COS_SIN_TENSOR_COUNT = 2


@dataclass(frozen=True, slots=True)
class MRopeSectionConfig:
    """Section lengths of the three position axes for the default cache layout."""

    sections: tuple[int, int, int]

    def __post_init__(self) -> None:
        if len(self.sections) != _MROPE_AXIS_COUNT or min(self.sections) <= 0:
            raise ValueError("rotary_invalid_mrope_sections")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"sections": encode(self.sections)}


@dataclass(frozen=True, slots=True)
class RotaryParams:
    """RoPE / InplacePartialRotaryMul geometry."""

    rotary_dim: int
    rotary_width: int
    num_heads: int
    head_dim: int
    coefficient_dtype: DTypeCode = DTypeCode.FP32
    partial_inplace: bool = False
    interleaved: bool = False
    coefficient_sections: tuple[int, ...] = ()
    mrope: Slot[MRopeSectionConfig] = EMPTY_SLOT
    split_qkv_fused: bool = False

    def __post_init__(self) -> None:
        _require_dtype_code(self.coefficient_dtype, "rotary_coefficient_dtype")
        if (self.mrope.present
                and sum(self.mrope.value.sections) * _COS_SIN_TENSOR_COUNT != self.rotary_width):
            raise ValueError("rotary_invalid_mrope_sections")

    def section_widths(self) -> tuple[int, ...]:
        return self.mrope.value.sections if self.mrope.present else self.coefficient_sections

    def token_rows(self, rows: int, width: int, abi: str) -> int:
        packed = width == self.num_heads * self.head_dim or (
            (self.partial_inplace or abi == ROTARY_SISO_ABI)
            and width == self.num_heads * self.rotary_width and width != self.head_dim
        )
        if packed:
            return rows
        tokens, remainder = divmod(rows, self.num_heads)
        if remainder:
            raise ModelingError("rotary_invalid_token_head_geometry")
        return tokens

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "coefficient_dtype": encode(self.coefficient_dtype),
            "coefficient_sections": encode(self.coefficient_sections),
            "head_dim": encode(self.head_dim),
            "interleaved": encode(self.interleaved),
            "mrope": encode(self.mrope),
            "num_heads": encode(self.num_heads),
            "partial_inplace": encode(self.partial_inplace),
            "rotary_dim": encode(self.rotary_dim),
            "rotary_width": encode(self.rotary_width),
            "split_qkv_fused": encode(self.split_qkv_fused),
        }


ROTARY_QUERY_PORTS = frozenset({"query", "q", "query_in", "query_in_gm_ptr", "x", "input", "output"})
ROTARY_KEY_PORTS = frozenset({"key", "k", "key_in", "key_in_gm_ptr"})
ROTARY_COEFFICIENT_PORTS = frozenset({
    "cos_sin_cache", "cos_sin", "cos_sin_table", "cos_sin_cache_gm_ptr", "cos_sin_ptr", "cache",
})
ROTARY_PRECOMPUTE_ABI = "precompute_rope_cos_sin_kernel"
ROTARY_SISO_ABI = "_triton_rope_siso"
ROTARY_PARTIAL_ABI = "inplace_partial_rotary_mul"
TRITON_QK_NORM_ROPE_CACHE_ABI = "_minimax_qknorm_rope_cache_kernel"
ROTARY_MULTIPLY_ADD_PASSES = 3
MLA_PROLOG_ROTARY_PASSES = 6
_MLA_PROLOG_MXFP8_WEIGHT_MODE = 3
_MLA_PROLOG_MX_SCALE_GROUP = 32
MLA_PROLOG_C8_TILE = 128
MLA_PROLOG_C8_QUANT_MODE = 3
ROTARY_CACHE_ABIS = frozenset({
    "RopeWithSinCosCache", "RopeWithSinCosCacheV2", "RoepWithSinCosCacheAICore",
})
ROTARY_APPLY_ABIS = frozenset({"ApplyRotaryPosEmb", "torch_npu.npu_apply_rotary_pos_emb"})


def rotary_lane_work(passes: int, head_rows: int, width: int, sign_rows: int, sign_width: int) -> int:
    return passes * head_rows * width + sign_rows * sign_width


def rotary_invocation_lanes(
    tokens: int, rows: int, width: int, casts: int, *,
    interleaved: bool, dual: bool, indexed: bool, precompute: bool,
) -> tuple[int, int, int]:
    if precompute:
        return 1 + casts, 0, 0
    if dual:
        return ROTARY_MULTIPLY_ADD_PASSES + casts, rows if indexed else 0, width
    return ROTARY_MULTIPLY_ADD_PASSES + casts, rows if interleaved else tokens, width // 2


def partial_rotary_work(tokens: int, heads: int, width: int) -> int:
    rows = tokens * heads
    # BF16 in/out casts, two products, a pair permutation, an addition and
    # one sign per pair. InplacePartialRotaryMulABA::ComputeMul reuses one
    # FP32 cosine/sine row with zero repeat stride. InterleaveModeVFMixed
    # also reuses the coefficients directly, without a per-head expansion.
    return rotary_lane_work(6, rows, width, rows, width // 2)


def mrope_lane_work(
    head_rows: int, width: int, casts: int, gathers: int, scratch_lanes: int, *,
    interleaved: bool, register_pairs: bool, coefficient_cast: bool, sign_tiles: int,
) -> int:
    return rotary_lane_work(
        3 + casts + 2 * interleaved, head_rows, width, head_rows, width // 2 if register_pairs else width,
    ) + 2 * gathers * (scratch_lanes + width * coefficient_cast) + sign_tiles * width


def mrope_scratch_lanes(sections: tuple[int, ...], item_bytes: int, alignment: int) -> int:
    offset, scratch = 0, 0
    for section in sections[:-1]:
        size = section * item_bytes
        if item_bytes != 4 or size % alignment:
            scratch += offset % alignment + size
        offset += size
    return scratch // item_bytes


def split_qkv_rotary_work(
    rows: int, heads: int, head_dim: int, width: int, gate_elements: int, *, bias: bool, narrow: bool,
) -> tuple[int, int, int, int]:
    head_rows = rows * heads
    alu, reduction, sfu = rms_work(head_rows, head_dim, bias=bias)
    coefficients = rows * width
    rotation = rotary_lane_work(3, head_rows, width, head_rows, width // 2) + 2 * coefficients
    casts = (2 * (head_rows * head_dim + gate_elements) + coefficients) * narrow
    return alu + rotation, reduction, sfu, casts


def rotary_geometry_work(
    params: RotaryParams, tokens: int, q_heads: int, k_heads: int, input_bytes: float, output_bytes: float,
    coefficient_bytes: float, compute_bytes: float, abi: str,
) -> tuple[int, int]:
    width = params.rotary_width
    rows = tokens * (q_heads + k_heads)
    if params.partial_inplace:
        return partial_rotary_work(tokens, q_heads, width), 0
    if abi == ROTARY_PRECOMPUTE_ABI:
        return tokens * width * (coefficient_bytes != output_bytes), tokens * width
    indexed = abi in ROTARY_CACHE_ABIS
    dual = k_heads > 0
    cast_activation = dual or not indexed
    casts = (int(input_bytes != compute_bytes) + int(output_bytes != compute_bytes)) * cast_activation
    sections = params.section_widths()
    if sections and dual and indexed:
        scratch = mrope_scratch_lanes(sections, ceil(coefficient_bytes), 32)
        return mrope_lane_work(
            rows, width, int(input_bytes != 4) + int(output_bytes != 4), 2 * tokens, scratch,
            interleaved=params.interleaved, register_pairs=False, coefficient_cast=coefficient_bytes != 4,
            sign_tiles=tokens,
        ), 0
    passes, sign_rows, sign_width = rotary_invocation_lanes(
        tokens, rows, width, casts, interleaved=params.interleaved, dual=dual, indexed=indexed, precompute=False,
    )
    return rotary_lane_work(passes, rows, width, sign_rows, sign_width), 0


def rotary_key_head_count(
    params: RotaryParams, tokens: int, key_elements: int, abi: str,
) -> int:
    if abi in ROTARY_CACHE_ABIS | ROTARY_APPLY_ABIS and tokens and key_elements:
        heads, remainder = divmod(key_elements, tokens * params.head_dim)
        if not heads or remainder:
            raise ModelingError("rotary_invalid_key_head_geometry")
        return heads
    return params.num_heads if abi in ROTARY_APPLY_ABIS else 0


@dataclass(frozen=True, slots=True)
class DeepSelectWorkWitness:
    """Per-row candidate counts in execution order for each radix pass."""

    candidates_by_pass: tuple[tuple[int, ...], ...]
    input_read_bytes: int = 0
    output_write_bytes: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "candidates_by_pass": encode(self.candidates_by_pass),
            "input_read_bytes": encode(self.input_read_bytes),
            "output_write_bytes": encode(self.output_write_bytes),
        }


@dataclass(frozen=True, slots=True)
class _DeepSelectTopKParamsFields:
    valid_lengths: tuple[int, ...]
    sort_policy: Literal["sorted", "unsorted"]
    output_modes: tuple[Literal["indices", "values"], ...]
    work_witness: DeepSelectWorkWitness


@dataclass(frozen=True, slots=True, init=False)
class DeepSelectTopKParams(_DeepSelectTopKParamsFields):

    def __init__(
        self,
        valid_lengths: tuple[int, ...],
        sort_policy: Literal['sorted', 'unsorted'],
        output_modes: Iterable[Literal["indices", "values"]],
        work_witness: DeepSelectWorkWitness,
    ) -> None:
        _DeepSelectTopKParamsFields.__init__(
            self,
            valid_lengths=valid_lengths,
            sort_policy=sort_policy,
            output_modes=tuple(sorted(set(output_modes))),
            work_witness=work_witness,
        )
        self.__post_init__()

    def __post_init__(self) -> None:
        if not self.output_modes or any(length < 0 for length in self.valid_lengths):
            raise ValueError("deepselect_invalid_output_or_length")
        previous = self.valid_lengths
        for counts in self.work_witness.candidates_by_pass:
            if len(counts) != len(previous) or any(not 0 <= count <= limit for count, limit in zip(counts, previous, strict=True)):
                raise ValueError("deepselect_invalid_pass_witness")
            previous = counts

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "output_modes": encode(self.output_modes),
            "sort_policy": encode(self.sort_policy),
            "valid_lengths": encode(self.valid_lengths),
            "work_witness": encode(self.work_witness),
        }


_SOLVE_FLOPS_PER_MAC = 2
_KDA_INVERSE_PANEL = 16
_KDA_INVERSE_DOTS_PER_CHUNK = 16
_KDA_SOLVE_VECTOR_OPS_PER_PAIR = 256
_GDN_SOLVE_VECTOR_OPS_PER_PAIR = 2


def triangular_solve_work(
    lengths: tuple[int, ...], heads: int, chunk: int, *, kda: bool,
) -> tuple[int, int]:
    tiles = tuple(divmod(length, chunk) for length in lengths)
    chunk_square = chunk * chunk
    pairs = heads * sum(full * chunk_square + tail * tail for full, tail in tiles)
    if kda:
        n_chunks = sum(full + bool(tail) for full, tail in tiles)
        panel = min(chunk, _KDA_INVERSE_PANEL)
        flops = _SOLVE_FLOPS_PER_MAC * _KDA_INVERSE_DOTS_PER_CHUNK * n_chunks * heads * panel * panel * panel
        return flops, pairs * _KDA_SOLVE_VECTOR_OPS_PER_PAIR
    cubes = sum(full * chunk_square * chunk + tail * tail * tail for full, tail in tiles)
    return round(_SOLVE_FLOPS_PER_MAC * cubes * heads / 3), pairs * _GDN_SOLVE_VECTOR_OPS_PER_PAIR


VectorNormVariant: TypeAlias = Literal[
    "rmsnorm", "add_rmsnorm", "add_rmsnorm_quant", SpecializedVectorAbi.UNIT_OFFSET_RMS, "layernorm",
    "swiglu", "swiglu_quant", "silu_mul", "quantize", "dequantize", "cast",
    "gather_d", "indexed_gather", "scatter_update", "constant_pad_nd", "topk_sort",
    "ring_attention_update", "engram_query", "gdn_gating", "rotary_embedding", "qk_rmsnorm_rotary",
    "inplace_partial_rotary_mul", "rejection_sampler", "ssa", "triton",
    "attention_metadata", "reduce_sum", "index_pool", "affine_transfer",
    "compression_pool", "token_permute", "token_unpermute", "hc_inv_rms", "hc_affine",
    "gated_rmsnorm", "split_qkv_rmsnorm_rope", "rope_precompute", "gdn_projection_split",
    "tensor_move", "tensor_copy_alu", "tensor_fill", "tensor_select", "histogram", "prefix_sum",
    "kda_commit_plan", "qsa_mask_prep", "qsa_mask_scatter", "engram_request_index",
    "engram_gate_apply", "ple_ngram_ids", "ple_gate", "route_normalize",
    "pointwise_alu", "pointwise_activation", "softmax",
]
_VECTOR_NORM_MEMBERS: tuple[VectorNormVariant, ...] = get_args(VectorNormVariant)
_VALID_VECTOR_NORM_VARIANTS: frozenset[str] = frozenset(_VECTOR_NORM_MEMBERS)

VECTOR_NORM_VARIANTS: Mapping[str, VectorNormVariant] = MappingProxyType({
    "rmsnorm": "rmsnorm", "rmsnorm_quant": "add_rmsnorm_quant",
    "add_rmsnorm": "add_rmsnorm", "add_rmsnorm_quant": "add_rmsnorm_quant",
    SpecializedVectorAbi.UNIT_OFFSET_RMS: SpecializedVectorAbi.UNIT_OFFSET_RMS, "layernorm": "layernorm",
    "swiglu": "swiglu", "swiglu_quant": "swiglu_quant", "silu": "silu_mul", "silu_mul": "silu_mul",
    "quantize": "quantize", "dequantize": "dequantize", "cast": "cast",
    "gather_d": "gather_d", "index_select": "indexed_gather", "sparse_index_remap": "indexed_gather",
    "pad": "constant_pad_nd", "topk": "topk_sort", "sampling": "rejection_sampler",
    "acceptance": "rejection_sampler", "rejection_sampler": "rejection_sampler",
    "engram_query": "engram_query", "gdn_gating": "gdn_gating",
    "histogram": "histogram", "prefix_sum": "prefix_sum",
    "attention_merge": "ring_attention_update", "dcp_logsumexp_attention_update": "ring_attention_update",
    "rotary_embedding": "rotary_embedding", "inplace_partial_rotary_mul": "inplace_partial_rotary_mul",
})
POINTWISE_VECTOR_VARIANTS: Mapping[str, VectorNormVariant] = MappingProxyType({
    "add": "pointwise_alu", "mul": "pointwise_alu", "elementwise": "pointwise_alu",
    "vector": "pointwise_alu", "confidence": "pointwise_alu",
    "activation": "pointwise_activation", "geglu": "pointwise_activation",
    "gelu": "pointwise_activation", "gelu_tanh": "pointwise_activation",
    "sigmoid": "pointwise_activation", "situ": "pointwise_activation",
    "situglu": "pointwise_activation", "swiglu_clamped": "pointwise_activation",
    "swigluoai": "pointwise_activation", "swiglustep": "pointwise_activation",
    "softmax": "softmax",
})
INDEXED_COPY_VECTOR_FAMILIES: Mapping[str, VectorNormVariant] = MappingProxyType({
    "embedding": "indexed_gather", "state_gather": "indexed_gather", "state_scatter": "scatter_update",
    "slice": "tensor_move", "copy": "tensor_move", "fill": "tensor_fill",
    "cache_load": "tensor_move",
    "contiguous_tensor_move": "tensor_move", "tensor_copy": "tensor_move",
    "tensor_fill": "tensor_fill", "tensor_materialization": "tensor_move",
    "tensor_select": "tensor_select",
})


def resolve_vector_norm_variant(
    op_id: str, family: str, *, implementation_id: str = "", aclnn_symbol: str = "",
) -> VectorNormVariant:
    """Select the vector variant for a family with a declared vector lowering."""
    if family == "rmsnorm" and aclnn_symbol == cann_symbols.AddRmsNorm:
        return SpecializedVectorAbi.UNIT_OFFSET_RMS
    if family == "rotary" and implementation_id == "torch_npu.npu_rotary_mul":
        return "rotary_embedding"
    if (variant := VECTOR_NORM_VARIANTS.get(family)) is not None:
        return variant
    if (variant := INDEXED_COPY_VECTOR_FAMILIES.get(family)) is not None:
        return variant
    if (variant := POINTWISE_VECTOR_VARIANTS.get(family)) is not None:
        return variant
    raise ModelingError(f"unmatched_lowering_op_family:{op_id}:{family}")


def vector_cast(result: str, source: str, shape: tuple[int, ...], src: DTypeCode, dst: DTypeCode, *,
                saturation: SaturationMode = SaturationMode.IEEE_OVERFLOW,
                arithmetic_dtype: Slot[DTypeCode] = EMPTY_SLOT) -> VectorTermBinding:
    return VectorTermBinding(
        result, "cast", "convert", (source,), shape, arithmetic_dtype.value_or(src),
        conversion=Slot.of(CastConversionSpec(src, dst, RoundingMode.RNE, saturation)),
    )


def situ_terms(gate: str, up: str, shape: tuple[int, ...], activation: ActivationScalarSpec) -> tuple[VectorTermBinding, ...]:
    fp32 = DTypeCode.FP32
    terms: tuple[VectorTermBinding, ...] = (
        VectorTermBinding("gate_div", "binary", "div", (gate, activation.beta), shape, fp32),
        VectorTermBinding("gate_tanh", "unary", "tanh", ("gate_div",), shape, fp32),
        VectorTermBinding("gate_scale", "binary", "mul", ("gate_tanh", activation.beta), shape, fp32),
        VectorTermBinding("gate_sigmoid", "unary", "sigmoid", (gate,), shape, fp32),
        VectorTermBinding("gate_mul", "binary", "mul", ("gate_scale", "gate_sigmoid"), shape, fp32),
    )
    if activation.linear_beta.present:
        beta = activation.linear_beta.value
        terms += (
            VectorTermBinding("up_div", "binary", "div", (up, beta), shape, fp32),
            VectorTermBinding("up_tanh", "unary", "tanh", ("up_div",), shape, fp32),
            VectorTermBinding("up_scale", "binary", "mul", ("up_tanh", beta), shape, fp32),
        )
        up = "up_scale"
    return (*terms, VectorTermBinding("situ_product", "binary", "mul", ("gate_mul", up), shape, fp32))


def mx_quant_terms(
    source: str, shape: tuple[int, ...], scale_shape: tuple[int, ...], dtype: DTypeCode, group: int,
    *, input_dtype: DTypeCode = DTypeCode.FP32,
) -> tuple[VectorTermBinding, ...]:
    fp32 = DTypeCode.FP32
    width = shape[-1]
    if group < 1 or width % group or prod(scale_shape) != prod(shape) // group:
        raise ModelingError("vector_mx_requires_complete_published_groups")
    # The target format bounds the maximum unbiased exponent. E2M1
    # has largest finite magnitude 6, hence the highest exponent is 2.
    if dtype in {DTypeCode.FP4_E2M1, DTypeCode.MXFP4}:
        max_exponent = 2
    elif dtype in {DTypeCode.FP8_E4M3, DTypeCode.MXFP8}:
        max_exponent = 8
    elif dtype == DTypeCode.FP8_E5M2:
        max_exponent = 15
    else:
        raise ModelingError(f"vector_mx_output_format_unsupported:{dtype}")
    blocks = (*shape[:-1], width // group)
    lanes = (*blocks, group)
    scale_bits = 32 if input_dtype == fp32 else 16
    stats = ReductionTreeSpec((-1,), ReductionOrderKind.FIXED_TILE_TREE, group, fp32,
                              RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW)
    return (
        VectorTermBinding("mx_element_exp", "unary", "exponent", (source,), lanes, input_dtype),
        VectorTermBinding("mx_max", "reduce", "max", ("mx_element_exp",), lanes, fp32, reduction=Slot.of(stats)),
        VectorTermBinding("mx_exponents", "binary", "mx_exponent", ("mx_max", max_exponent), blocks, fp32),
        VectorTermBinding("mx_inverse", "unary", "mx_reciprocal", ("mx_exponents",), blocks, input_dtype),
        VectorTermBinding("mx_scale_view", "broadcast", "expand", ("mx_inverse",), lanes, input_dtype,
                          source_index=Slot.of(BitAffineIndexMap(
                              lanes, 0, (*BitAffineIndexMap.dense_strides(blocks, scale_bits), 0), scale_bits,
                          )) if 0 not in lanes else EMPTY_SLOT),
        VectorTermBinding("mx_scaled", "binary", "mx_scale", (source, "mx_scale_view"), lanes, input_dtype,
                          result_shape=Slot.of(shape)),
        *((vector_cast("mx_scaled_fp32", "mx_scaled", shape, input_dtype, fp32),) if input_dtype != fp32 else ()),
        vector_cast("mx_payload", "mx_scaled_fp32" if input_dtype != fp32 else "mx_scaled", shape, fp32, dtype,
                    saturation=SaturationMode.SATFINITE),
        vector_cast("mx_scales", "mx_exponents", scale_shape, fp32, DTypeCode.FP8_E8M0),
    )


def reduction_sum_work(output_elements: int, axis_extent: int) -> int:
    return output_elements * max(0, axis_extent - 1)


def rms_work(
    rows: int, width: int, *, weighted: bool = True, bias: bool = False,
    residual: bool = False, weight_offset: bool = False, layernorm: bool = False,
) -> tuple[int, int, int]:
    elements = rows * width
    alu = (2 + weighted + bias + residual + weight_offset + layernorm) * elements + (2 + layernorm) * rows
    return alu, rows * reduction_sum_work(1, width) * (1 + layernorm), rows


def gdn_gate_work(elements: int, decay_input: str, beta_input: str, beta_output: str) -> tuple[int, int, int]:
    casts = elements * sum(dtype not in {"fp32", "float32"} for dtype in (decay_input, beta_input, beta_output))
    return 10 * elements, 5 * elements, casts


def kda_gate_work(rows: int, heads: int, width: int) -> tuple[int, int]:
    beta_lanes = rows * heads
    decay_lanes = beta_lanes * width
    decay_alu, decay_sfu = 3 * decay_lanes, 2 * decay_lanes
    beta_alu, beta_sfu = 3 * beta_lanes, 2 * beta_lanes
    return decay_alu + beta_alu, decay_sfu + beta_sfu


def group_quant_work(rows: float, width: int, group_size: int) -> tuple[int, int]:
    elements = rows * width
    groups = rows * ceil(width / (group_size or width)) if width else 0
    alu = round(3 * elements + 3 * groups)
    return alu, round(4 * elements + 2 * groups) - alu


def prolog_vector_work(geometry: AttentionKernelSpec) -> tuple[int, int, int]:
    """Return the ALU, reduction and rsqrt work of a typed MLA prolog call."""
    prolog = geometry.prolog.value
    rows = geometry.query_tokens
    # CQ and CKV are separately normalized. Cache reads and writes are
    # transfers, so only an actual cache conversion adds arithmetic here.
    q_norm = rms_work(rows, prolog.q_lora_rank) if prolog.q_lora_rank else (0, 0, 0)
    kv_norm = rms_work(rows, prolog.kv_lora_rank) if prolog.kv_lora_rank else (0, 0, 0)
    rope = rows * (geometry.num_q_heads + 1) * prolog.qk_rope_head_dim if prolog.do_rope else 0
    quant_alu, quant_reduce = (0, 0)
    if prolog.weight_quant_mode:
        group = _MLA_PROLOG_MX_SCALE_GROUP if prolog.weight_quant_mode == _MLA_PROLOG_MXFP8_WEIGHT_MODE else 0
        quant_alu, quant_reduce = group_quant_work(float(rows), prolog.q_lora_rank, group)
    cache_quant = grouped_cache_conversion_work(
        rows, prolog.kv_lora_rank, MLA_PROLOG_C8_TILE,
    ) if prolog.kv_cache_quant_mode == MLA_PROLOG_C8_QUANT_MODE else 0
    return (
        q_norm[0] + kv_norm[0] + MLA_PROLOG_ROTARY_PASSES * rope + quant_alu + cache_quant,
        q_norm[1] + kv_norm[1] + quant_reduce,
        q_norm[2] + kv_norm[2],
    )


def recover_ssm_replay_work(accepted: Iterable[int], state_elements: int, boundary_ops: int = 0) -> int:
    active = tuple(length for length in accepted if length > 0)
    return 2 * (sum(active) + len(active)) * state_elements + boundary_ops


SORT32_BLOCK_ELEMS = 32
SORT32_MERGE_FAN_IN = 4


def sort32_merge_rounds(width: int) -> Iterable[tuple[int, int, int, int]]:
    groups = ceil(width / SORT32_BLOCK_ELEMS)
    while groups > 1:
        full, tail = divmod(groups, SORT32_MERGE_FAN_IN)
        output = full + bool(tail)
        yield groups, full, tail, output
        groups = output


def sort32_topk_work(rows: int, width: int) -> int:
    rounds = tuple(sort32_merge_rounds(width))
    passes = 1 + len(rounds) + (bool(rounds) and len(rounds) % 2 == 0)
    padded_blocks = ceil(width / SORT32_BLOCK_ELEMS)
    return rows * SORT32_BLOCK_ELEMS * (padded_blocks * passes + sum(bool(tail) for _, _, tail, _ in rounds))


def gelu_work(elements: int, activation: Literal["gelu", "gelu_tanh"]) -> tuple[int, int]:
    return (6 * elements if activation == "gelu_tanh" else 7 * elements), elements


def router_topk_work(rows: int, experts: int, selected: int, mode: RouterTopkMode) -> int:
    if mode == "group_score":
        return 3 * rows * (experts - selected)
    if mode == "group_topk":
        return 2 * rows * experts
    return round(rows * experts * max(1.0, log2(max(1, selected))))


def sequence_right_pad_work(input_rows: int, global_rows: int, width: int) -> int:
    return (global_rows - input_rows) * width


def clipped_swiglu_gate_passes(alpha: float) -> int:
    return 5 + (alpha != 1.0)


def clipped_swiglu_passes(alpha: float, beta: float) -> int:
    return 4 + clipped_swiglu_gate_passes(alpha) + bool(beta)


def hyper_connection_gate_mix_work(rows: int, width: int, streams: int) -> int:
    return rows * width * (6 * streams + 1)


@dataclass(frozen=True, slots=True)
class DcpLseMergeParams:
    partitions: int
    heads: int
    current_rows: int
    fast: bool

    def arithmetic(self, head_rows: int, width: int) -> int:
        partials = head_rows * self.partitions + self.heads * self.current_rows
        if self.fast:
            return 3 * width * partials
        return (2 * partials + head_rows) * width + 4 * partials

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "partitions": encode(self.partitions), "heads": encode(self.heads),
            "current_rows": encode(self.current_rows), "fast": encode(self.fast),
        }


@dataclass(frozen=True, slots=True)
class CompressionPoolParams:
    completed_rows: int
    ratio: int
    width: int
    expansion: int = 1
    valid_rows: int = 0
    index_pool: bool = False
    projection_passes: Slot[int] = EMPTY_SLOT

    def arithmetic(self) -> int:
        if self.projection_passes.present:
            return self.completed_rows * self.width * self.expansion * self.projection_passes.value
        if self.index_pool:
            return self.completed_rows * self.width * (8 * self.ratio - 2)
        return self.width * (self.valid_rows + 6 * self.completed_rows * self.ratio * self.expansion)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "completed_rows": encode(self.completed_rows), "ratio": encode(self.ratio), "width": encode(self.width),
            "expansion": encode(self.expansion), "valid_rows": encode(self.valid_rows), "index_pool": encode(self.index_pool),
            "projection_passes": encode(self.projection_passes),
        }


COMPRESSION_PROJECTION_POOL_PASSES = 6


CandidateMergeRoute: TypeAlias = Literal["full_sort", "owner_prefix", "empty_local", "presorted_merge"]
_OWNER_PREFIX_PEER_TILE = 256
_CANDIDATE_BYTES = 8
_CANDIDATE_INDEX_BYTES = 4


@dataclass(frozen=True, slots=True)
class CandidateMergeParams:
    tile_rows: int
    top_k: int
    peers: int
    route: CandidateMergeRoute
    sort_casts: bool

    def work(self) -> tuple[int, int, float]:
        rows, top_k, peers = self.tile_rows, self.top_k, self.peers
        elements = rows * top_k
        read = elements * _CANDIDATE_BYTES
        write = elements * _CANDIDATE_INDEX_BYTES
        if self.route == "full_sort":
            candidates = elements * peers
            ops = candidates * (4 * log2(max(2, peers * top_k)) + 4 + 4 * self.sort_casts)
            return 2 * read * peers, write + read * peers, ops
        if self.route == "empty_local":
            return read, write, float(4 * elements)
        block_log = (max(2, top_k) - 1).bit_length()
        if self.route == "owner_prefix":
            peer_ranks = peers - 1
            bisect = max(2, top_k // peers)
            probes = min(block_log + 4, 2 + (bisect - 1).bit_length())
            peer_width = min(top_k, ceil(top_k / peers) + _OWNER_PREFIX_PEER_TILE)
            probed = rows * peer_ranks * peer_width
            ops = 8 * elements + 4 * rows * peer_ranks + 4 * probes * probed
            return read + probed * _CANDIDATE_BYTES, write, float(ops)
        block = 1 << block_log
        return read * peers, write, float(rows * block * ((peers - 1) * (4 + 2 * block_log) + 4))

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "tile_rows": encode(self.tile_rows), "top_k": encode(self.top_k), "peers": encode(self.peers),
            "route": encode(self.route), "sort_casts": encode(self.sort_casts),
        }


_TRITON_FP32_BYTES = 4
_TRITON_HALF_BYTES = 2
_TRITON_MAC_FLOPS = 2
_TRITON_INDEX_BYTES = frozenset({0, 4, 8})
_TRITON_BUFFER_COUNTS = frozenset({1, 2})
_TRITON_SUPER_KERNEL = re_compile(r"(?:^sk_[0-9a-z]|super[_ -]?kernel|updatable[_ -]?graph)", IGNORECASE)


@dataclass(frozen=True, slots=True)
class TritonTransfer:
    """Rows with independent transfer granularity and address issue requirements."""

    rows: int
    row_bytes: int
    pattern: Literal["contiguous", "strided", "indirect"] = "contiguous"
    stride_bytes: int = 0
    index_bytes: Literal[0, 4, 8] = 0
    masked: bool = False
    bank_conflict_degree: int = 1
    operand_port: Slot[PortName] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if self.rows <= 0 or self.row_bytes <= 0 or self.index_bytes not in _TRITON_INDEX_BYTES:
            raise ModelingError("triton_invalid_transfer_shape")
        if self.pattern not in ("contiguous", "strided", "indirect"):
            raise ModelingError("triton_invalid_transfer_pattern")
        if self.pattern == "strided" and self.stride_bytes < self.row_bytes:
            raise ModelingError("triton_invalid_transfer_stride")
        if self.pattern != "strided" and self.stride_bytes:
            raise ModelingError("triton_unexpected_transfer_stride")
        if self.bank_conflict_degree < 1 or (self.bank_conflict_degree > 1 and self.pattern != "indirect"):
            raise ModelingError("triton_invalid_bank_conflict_degree")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "rows": self.rows, "row_bytes": self.row_bytes, "pattern": self.pattern,
            "stride_bytes": self.stride_bytes, "index_bytes": self.index_bytes,
            "masked": self.masked, "bank_conflict_degree": self.bank_conflict_degree,
            "operand_port": encode(self.operand_port),
        }


@dataclass(frozen=True, slots=True)
class TritonDot:
    """One mixed AIV/Cube dot tile with an FP32 accumulator, including repeated tiles."""

    m: int
    n: int
    k: int
    operand_dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    repeats: int = 1

    def __post_init__(self) -> None:
        if min(self.m, self.n, self.k, self.repeats) <= 0 or self.operand_dtype not in ("bf16", "fp16", "fp32"):
            raise ModelingError("triton_invalid_dot_tile")

    @property
    def operand_bytes(self) -> tuple[int, int]:
        size = _TRITON_FP32_BYTES if self.operand_dtype == "fp32" else _TRITON_HALF_BYTES
        return self.m * self.k * size, self.k * self.n * size

    @property
    def accumulator_bytes(self) -> int:
        return self.m * self.n * _TRITON_FP32_BYTES

    @property
    def flops(self) -> int:
        return _TRITON_MAC_FLOPS * self.m * self.n * self.k

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"m": self.m, "n": self.n, "k": self.k, "operand_dtype": self.operand_dtype, "repeats": self.repeats}


@dataclass(frozen=True, slots=True)
class TritonProgramWork:
    """Live UB storage and work for a single program ID."""

    reads: tuple[TritonTransfer, ...] = ()
    writes: tuple[TritonTransfer, ...] = ()
    vector_ops: int = 0
    reduction_ops: int = 0
    sfu_ops: int = 0
    scalar_ops: int = 0
    simt_instructions: int = 0
    epilogue_ops: int = 0
    ub_working_bytes: int = 0
    buffered_bytes: int = 0
    dots: tuple[TritonDot, ...] = ()
    atomic_updates: int = 0
    atomic_contention: int = 1
    vector_precision: Slot[Literal[DTypeCode.FP32]] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if min(self.vector_ops, self.reduction_ops, self.sfu_ops, self.scalar_ops, self.simt_instructions,
               self.epilogue_ops, self.ub_working_bytes, self.buffered_bytes, self.atomic_updates) < 0:
            raise ModelingError("triton_negative_program_work")
        if self.buffered_bytes > self.ub_working_bytes or self.atomic_contention < 1:
            raise ModelingError("triton_invalid_program_storage_or_contention")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "reads": encode(self.reads), "writes": encode(self.writes), "dots": encode(self.dots),
            "vector_ops": self.vector_ops, "reduction_ops": self.reduction_ops, "sfu_ops": self.sfu_ops,
            "scalar_ops": self.scalar_ops, "simt_instructions": self.simt_instructions,
            "epilogue_ops": self.epilogue_ops, "ub_working_bytes": self.ub_working_bytes,
            "buffered_bytes": self.buffered_bytes, "atomic_updates": self.atomic_updates,
            "atomic_contention": self.atomic_contention, "vector_precision": encode(self.vector_precision),
        }


@dataclass(frozen=True, slots=True)
class TritonSharedRead:
    """A read of the same contiguous row by consecutive program IDs in each group."""

    row_bytes: int
    programs_per_row: int

    def __post_init__(self) -> None:
        if min(self.row_bytes, self.programs_per_row) <= 0:
            raise ModelingError("triton_invalid_shared_read")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"row_bytes": self.row_bytes, "programs_per_row": self.programs_per_row}


@dataclass(frozen=True, slots=True)
class TritonProgramSpec:
    """One Triton launch, optionally with a masked last program and shared L2 reads."""

    implementation_id: str
    grid_programs: int
    work: TritonProgramWork
    tail_work: Slot[TritonProgramWork] = EMPTY_SLOT
    shared_read: Slot[TritonSharedRead] = EMPTY_SLOT
    buffers: Literal[1, 2] = 1

    def __post_init__(self) -> None:
        if not self.implementation_id or self.grid_programs < 0 or self.buffers not in _TRITON_BUFFER_COUNTS:
            raise ModelingError("triton_invalid_launch")
        if _TRITON_SUPER_KERNEL.search(self.implementation_id):
            raise ModelingError(
                f"super_kernel_deferred_v0_2_1: unsupported Triton capability {self.implementation_id}"
            )
        if not self.grid_programs and self.tail_work.present:
            raise ModelingError("triton_tail_without_grid")
        if self.tail_work.present and self.tail_work.value.dots != self.work.dots:
            raise ModelingError("triton_tail_dot_tiles_must_match")
        if self.tail_work.present and self.tail_work.value.vector_precision != self.work.vector_precision:
            raise ModelingError("triton_tail_vector_precision_must_match")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "implementation_id": encode(self.implementation_id), "grid_programs": self.grid_programs,
            "work": encode(self.work), "tail_work": encode(self.tail_work), "shared_read": encode(self.shared_read),
            "buffers": self.buffers,
        }


@dataclass(frozen=True, slots=True)
class VectorNormKernelSpec:
    """AIV elementwise, norm, fused norm+quant, SwiGLU, gather/scatter/pad, topk, ring update, RoPE."""

    kind: Literal["vector_norm"] = "vector_norm"
    variant: VectorNormVariant = "rmsnorm"
    rows: int = 0
    width: int = 0
    num_heads: int = 1
    head_dim: int = 0
    input_dtype: DTypeCode = DTypeCode.BF16
    output_dtype: DTypeCode = DTypeCode.BF16
    compute_dtype: DTypeCode = DTypeCode.FP32
    has_residual_add: bool = False
    has_bias: bool = False
    has_smooth_scale: bool = False
    quant_group_size: int = 0
    quant_scale_plane: ScalePlaneKind = "none"
    top_k: int = 1
    gather_src_width: int = 0
    gather_index_dtype_bytes: int = 4
    pad_two_launch: bool = False
    regbase_partition: bool = False
    is_sfu: bool = False
    rotary: Slot[RotaryParams] = Slot()
    speculative: Slot[SpeculativeStepContract] = Slot()
    deepselect_topk: Slot[DeepSelectTopKParams] = Slot()
    kv_pointwise_kind: Slot[KvPointwiseKind] = Slot()
    reduction_extent: int = 0
    has_norm_weight: bool = True
    has_norm_weight_offset: bool = False
    gelu: Slot[Literal["gelu", "gelu_tanh"]] = EMPTY_SLOT
    active_rows: Slot[float] = EMPTY_SLOT
    kda_gate_width: int = 0
    decay_input_dtype: DTypeCode | Literal[""] = ""
    beta_input_dtype: DTypeCode | Literal[""] = ""
    beta_output_dtype: DTypeCode | Literal[""] = ""
    compression_pool: Slot[CompressionPoolParams] = EMPTY_SLOT
    candidate_merge: Slot[CandidateMergeParams] = EMPTY_SLOT
    dcp_lse_merge: Slot[DcpLseMergeParams] = EMPTY_SLOT
    pad_geometry: Slot[tuple[int, int]] = EMPTY_SLOT
    affine_transfer: Slot[AffineTransfer] = EMPTY_SLOT
    vector_terms: Slot[VectorSemantics] = EMPTY_SLOT
    triton_program: Slot[TritonProgramSpec] = EMPTY_SLOT
    router_topk_mode: Slot[RouterTopkMode] = EMPTY_SLOT
    clipped_swiglu_stage: Slot[ClippedSwigluStage] = EMPTY_SLOT
    embedding_role: Slot[EmbeddingRole] = EMPTY_SLOT
    fused_swiglu_quant: bool = False
    cast_arithmetic_in_output_dtype: bool = False

    def __post_init__(self) -> None:
        if self.variant not in _VALID_VECTOR_NORM_VARIANTS:
            raise ModelingError(f"invalid_vector_norm_variant:{self.variant}")
        _require_dtype_code(self.input_dtype, "vector_norm_input_dtype")
        _require_dtype_code(self.output_dtype, "vector_norm_output_dtype")
        _require_dtype_code(self.compute_dtype, "vector_norm_compute_dtype")
        _require_optional_dtype_code(self.decay_input_dtype, "vector_norm_decay_input_dtype")
        _require_optional_dtype_code(self.beta_input_dtype, "vector_norm_beta_input_dtype")
        _require_optional_dtype_code(self.beta_output_dtype, "vector_norm_beta_output_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "compute_dtype": encode(self.compute_dtype),
            "compression_pool": encode(self.compression_pool),
            "candidate_merge": encode(self.candidate_merge),
            "affine_transfer": encode(self.affine_transfer),
            "active_rows": encode(self.active_rows),
            "beta_input_dtype": encode(self.beta_input_dtype),
            "beta_output_dtype": encode(self.beta_output_dtype),
            "cast_arithmetic_in_output_dtype": encode(self.cast_arithmetic_in_output_dtype),
            "clipped_swiglu_stage": encode(self.clipped_swiglu_stage),
            "deepselect_topk": encode(self.deepselect_topk),
            "dcp_lse_merge": encode(self.dcp_lse_merge),
            "decay_input_dtype": encode(self.decay_input_dtype),
            "embedding_role": encode(self.embedding_role),
            "fused_swiglu_quant": encode(self.fused_swiglu_quant),
            "gather_index_dtype_bytes": encode(self.gather_index_dtype_bytes),
            "gather_src_width": encode(self.gather_src_width),
            "has_bias": encode(self.has_bias),
            "has_norm_weight": encode(self.has_norm_weight),
            "has_norm_weight_offset": encode(self.has_norm_weight_offset),
            "has_residual_add": encode(self.has_residual_add),
            "has_smooth_scale": encode(self.has_smooth_scale),
            "head_dim": encode(self.head_dim),
            "input_dtype": encode(self.input_dtype),
            "is_sfu": encode(self.is_sfu),
            "gelu": encode(self.gelu),
            "kda_gate_width": encode(self.kda_gate_width),
            "kind": encode(self.kind),
            "kv_pointwise_kind": encode(self.kv_pointwise_kind),
            "num_heads": encode(self.num_heads),
            "output_dtype": encode(self.output_dtype),
            "pad_two_launch": encode(self.pad_two_launch),
            "pad_geometry": encode(self.pad_geometry),
            "quant_group_size": encode(self.quant_group_size),
            "quant_scale_plane": encode(self.quant_scale_plane),
            "reduction_extent": encode(self.reduction_extent),
            "regbase_partition": encode(self.regbase_partition),
            "rotary": encode(self.rotary),
            "router_topk_mode": encode(self.router_topk_mode),
            "rows": encode(self.rows),
            "speculative": encode(self.speculative),
            "top_k": encode(self.top_k),
            "triton_program": encode(self.triton_program),
            "variant": encode(self.variant),
            "vector_terms": encode(self.vector_terms),
            "width": encode(self.width),
        }


# ---------------------------------------------------------------------------
# 9. CacheCommitKernelSpec — covers cache writes/offloads across attention/mla/
#    mla_prolog/sparse_indexer/recurrent/causal_conv
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CacheCommitKernelSpec:
    """Physical KV / latent / index / SSM / conv cache write, rollback, or PD/host offload."""

    kind: Literal["cache_commit"] = "cache_commit"
    variant: Literal[
        "scatter_pa_kv_cache",
        "mla_latent_cache_store",
        "index_cache_writer",
        "sparse_kv_offload",
        "ssm_state_commit",
        "conv_state_commit",
        "pd_kv_handoff_cast",
    ] = "scatter_pa_kv_cache"
    state_plane: StatePlaneKind = "gqa_kv"
    tokens: int = 0
    slot_count: int = 0
    row_bytes: int = 0
    page_size: int = 128
    source_dtype: DTypeCode = DTypeCode.BF16
    cache_dtype: DTypeCode = DTypeCode.BF16
    cache_layout: StorageFormat = "PA_BSND"
    scale_plane: ScalePlaneKind = "none"
    scale_bytes_per_token: int = 0
    dest_l2_resident: bool = False
    folded_with_prolog: bool = False
    speculative: Slot[SpeculativeStepContract] = Slot()
    transfer: Slot[CacheTransferContract] = Slot()
    index_write_kind: Literal["scatter", "quantize", "mxfp4_quantize", "region_summary"] = "scatter"
    index_input_rows: int = 0
    index_payload_width: int = 0
    index_tail_rows: int = 0
    cache_quant_group_size: int = 0
    cache_quant_width: int = 0
    native_cache_quantization: bool = False

    def __post_init__(self) -> None:
        _require_dtype_code(self.source_dtype, "cache_commit_source_dtype")
        _require_dtype_code(self.cache_dtype, "cache_commit_cache_dtype")

    def index_write_work(self) -> int:
        return self.index_input_rows * self.index_payload_width * _INDEX_WRITE_ALU_PASSES[self.index_write_kind]

    def conversion_work(self) -> int:
        if self.native_cache_quantization:
            return self.tokens * self.cache_quant_width * KV_COMPRESS_OPS_PER_ELEMENT
        return grouped_cache_conversion_work(self.tokens, self.cache_quant_width, self.cache_quant_group_size)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cache_dtype": encode(self.cache_dtype),
            "cache_layout": encode(self.cache_layout),
            "cache_quant_group_size": encode(self.cache_quant_group_size),
            "cache_quant_width": encode(self.cache_quant_width),
            "dest_l2_resident": encode(self.dest_l2_resident),
            "folded_with_prolog": encode(self.folded_with_prolog),
            "index_input_rows": encode(self.index_input_rows),
            "index_payload_width": encode(self.index_payload_width),
            "index_tail_rows": encode(self.index_tail_rows),
            "index_write_kind": encode(self.index_write_kind),
            "kind": encode(self.kind),
            "native_cache_quantization": encode(self.native_cache_quantization),
            "page_size": encode(self.page_size),
            "row_bytes": encode(self.row_bytes),
            "scale_bytes_per_token": encode(self.scale_bytes_per_token),
            "scale_plane": encode(self.scale_plane),
            "slot_count": encode(self.slot_count),
            "source_dtype": encode(self.source_dtype),
            "speculative": encode(self.speculative),
            "state_plane": encode(self.state_plane),
            "tokens": encode(self.tokens),
            "transfer": encode(self.transfer),
            "variant": encode(self.variant),
        }


_INDEX_WRITE_ALU_PASSES = MappingProxyType({
    "scatter": 0, "quantize": 4, "mxfp4_quantize": 4, "region_summary": 6,
})
KV_COMPRESS_OPS_PER_ELEMENT = 16
KDA_COMMIT_PLAN_OPS_PER_REQUEST = 16
_GDN_CHUNK32_STATE_FLOPS = 4
_GDN_CHUNK32_STATE_VECTOR_PASSES = 4
GDN_DECODE_VECTOR_LANE_ALIGNMENT = 16
_GDN_DECODE_QK_CAST_SCALE_OPS_PER_LANE = 3
_GDN_DECODE_DOT_COUNT = 2
_GDN_DECODE_OPS_PER_MAC = 2
_GDN_DECODE_STATE_UPDATE_PASSES = 4
_GDN_DECODE_VALUE_DELTA_CAST_OPS = 3
_GDN_DECODE_KEY_BASE_OPS_PER_LANE = 3
KDA_DIAGONAL_TILE = 16
_KDA_INTRA_STEP_ALU = 7


def gdn_decode_token_vector_ops(aligned_key: int, aligned_value: int, dv: int) -> int:
    """Exact per-token, per-head AIV ops for native GDN recurrent decode."""
    dot_ops = _GDN_DECODE_DOT_COUNT * (_GDN_DECODE_OPS_PER_MAC * aligned_key - 1)
    state_ops = _GDN_DECODE_STATE_UPDATE_PASSES * aligned_key
    value_ops = dot_ops + state_ops + _GDN_DECODE_VALUE_DELTA_CAST_OPS
    key_ops = (_GDN_DECODE_KEY_BASE_OPS_PER_LANE + _GDN_DECODE_QK_CAST_SCALE_OPS_PER_LANE) * aligned_key
    return value_ops * dv + key_ops + aligned_value


def grouped_cache_conversion_work(rows: int, width: int, group_size: int) -> int:
    if width < 0:
        raise ModelingError("cache_suffix_exceeds_row_width")
    return rows * (4 * width + ceil(width / group_size)) if group_size and width else 0


# ---------------------------------------------------------------------------
# 10. HyperConnKernelSpec — covers: hyper_connections
# ---------------------------------------------------------------------------


_SINKHORN_SIGMOID_OPS = 4
_SINKHORN_SOFTMAX_OPS = 4


@dataclass(frozen=True, slots=True)
class MhcParams:
    """Manifold-Constrained Hyper-Connections (mHC) Sinkhorn & branch mix."""

    hc_mult: int
    n_mix: int = 0
    sinkhorn_iters: int = 0
    split_k: int = 1
    aux_cores: int = 0
    has_collapse: bool = False
    collapse_mode: Literal["none", "post_collapse", "final_mix", "final_sigmoid"] = "none"
    unbounded_rows: bool = False
    lowrank_fused_pre: bool = False

    def split_sinkhorn_work(self, tokens: int) -> tuple[int, int, int]:
        streams = self.hc_mult
        coefficients = streams * streams
        reductions = streams * (streams - 1)
        passes = 2 * self.sinkhorn_iters - 1
        return (
            tokens * 2 * streams * _SINKHORN_SIGMOID_OPS,
            tokens * (2 * reductions + _SINKHORN_SOFTMAX_OPS * coefficients),
            tokens * passes * (reductions + streams + coefficients),
        )

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "aux_cores": encode(self.aux_cores),
            "collapse_mode": encode(self.collapse_mode),
            "has_collapse": encode(self.has_collapse),
            "hc_mult": encode(self.hc_mult),
            "lowrank_fused_pre": encode(self.lowrank_fused_pre),
            "n_mix": encode(self.n_mix),
            "sinkhorn_iters": encode(self.sinkhorn_iters),
            "split_k": encode(self.split_k),
            "unbounded_rows": encode(self.unbounded_rows),
        }


@dataclass(frozen=True, slots=True)
class TextGatedResidualParams:
    """Text-gated residual low-rank projection & gate."""

    hc_mult: int
    d_dim: int
    rank: int
    has_gate: bool = True
    has_gamma: bool = True
    stack_binding: Literal["ez1008", "cann_current"] = "cann_current"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "d_dim": encode(self.d_dim),
            "has_gamma": encode(self.has_gamma),
            "has_gate": encode(self.has_gate),
            "hc_mult": encode(self.hc_mult),
            "rank": encode(self.rank),
            "stack_binding": encode(self.stack_binding),
        }


@dataclass(frozen=True, slots=True)
class AttnResParams:
    """Attention Residual (AttnRes) cross-layer history bank."""

    capacity: int
    valid_history: int
    token_stride: int = 0
    fuse_add: bool = False
    output_norm: bool = False
    cached_rows: int = 0
    ub_overhead_bytes: int = 0
    fused_chain: bool = False
    need_backward: bool = False
    save_materialized: bool = False
    optimize_prefill: bool = False

    def arithmetic(self, tokens: int, hidden: int) -> tuple[int, int, int, int, int]:
        add = 4 * tokens * hidden * self.fuse_add
        norm = tokens * (7 * hidden + 3) * self.output_norm
        if not self.valid_history:
            return add, 2 * tokens * hidden, 0, 0, norm
        rows = self.valid_history + 1
        score = tokens * rows * (2 * (hidden - 1) + 4 * hidden + 3)
        mix = tokens * (5 * rows - 1 + 2 * rows * hidden)
        return add, 0, score, mix, norm

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cached_rows": encode(self.cached_rows),
            "capacity": encode(self.capacity),
            "fuse_add": encode(self.fuse_add),
            "fused_chain": encode(self.fused_chain),
            "save_materialized": encode(self.save_materialized),
            "optimize_prefill": encode(self.optimize_prefill),
            "need_backward": encode(self.need_backward),
            "output_norm": encode(self.output_norm),
            "token_stride": encode(self.token_stride),
            "ub_overhead_bytes": encode(self.ub_overhead_bytes),
            "valid_history": encode(self.valid_history),
        }


@dataclass(frozen=True, slots=True)
class EngramGateParams:
    """Engram gated memory injection."""

    active_tokens: int = 0
    chunk_dim: int = 0
    branches: int = 1

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "active_tokens": encode(self.active_tokens),
            "branches": encode(self.branches),
            "chunk_dim": encode(self.chunk_dim),
        }


@dataclass(frozen=True, slots=True)
class HyperConnKernelSpec:
    """Hyper-Connections family: mHC, TextGatedResidual, AttnRes, EngramGate & native UB fusion."""

    kind: Literal["hyper_conn"] = "hyper_conn"
    variant: Literal[
        "mhc_pre_mix",
        "mhc_post_mix",
        "mhc_sinkhorn",
        "mhc_fused_native",
        "text_gated_residual",
        "attn_res_prefix",
        "engram_gate",
    ] = "mhc_fused_native"
    tokens: int = 0  # Explicitly allows 0 for EP=256 empty-rank guard (H3-04)!
    hidden_size: int = 0
    dtype: DTypeCode = DTypeCode.BF16
    fused_ub_resident: bool = False
    mhc: Slot[MhcParams] = Slot()
    text_gated: Slot[TextGatedResidualParams] = Slot()
    attn_res: Slot[AttnResParams] = Slot()
    engram_gate: Slot[EngramGateParams] = Slot()

    def __post_init__(self) -> None:
        _require_dtype_code(self.dtype, "hyper_conn_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "attn_res": encode(self.attn_res),
            "dtype": encode(self.dtype),
            "engram_gate": encode(self.engram_gate),
            "fused_ub_resident": encode(self.fused_ub_resident),
            "hidden_size": encode(self.hidden_size),
            "kind": encode(self.kind),
            "mhc": encode(self.mhc),
            "text_gated": encode(self.text_gated),
            "tokens": encode(self.tokens),
            "variant": encode(self.variant),
        }


# ---------------------------------------------------------------------------
# 11. DiffusionKernelSpec — covers: diffusion (MindIE-SD DiT custom kernels)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DiffusionSparseAttnParams:
    """RainFusion / AdaBSA / EagleBSA / EagleQBSA block-sparse DiT attention."""

    batch_size: int
    num_heads: int
    head_dim: int
    q_seq_len: int
    kv_seq_len: int
    block_q: int
    block_k: int
    sparsity_ratio: float
    active_block_count: int = 0
    total_block_count: int = 0
    layout: StorageFormat = "BNSD"
    q_dtype: DTypeCode = DTypeCode.BF16
    kv_dtype: DTypeCode = DTypeCode.BF16
    has_lse: bool = False
    is_training: bool = False

    def __post_init__(self) -> None:
        _require_dtype_code(self.q_dtype, "diffusion_sparse_attn_q_dtype")
        _require_dtype_code(self.kv_dtype, "diffusion_sparse_attn_kv_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "active_block_count": encode(self.active_block_count),
            "batch_size": encode(self.batch_size),
            "block_k": encode(self.block_k),
            "block_q": encode(self.block_q),
            "has_lse": encode(self.has_lse),
            "head_dim": encode(self.head_dim),
            "is_training": encode(self.is_training),
            "kv_dtype": encode(self.kv_dtype),
            "kv_seq_len": encode(self.kv_seq_len),
            "layout": encode(self.layout),
            "num_heads": encode(self.num_heads),
            "q_dtype": encode(self.q_dtype),
            "q_seq_len": encode(self.q_seq_len),
            "sparsity_ratio": encode(self.sparsity_ratio),
            "total_block_count": encode(self.total_block_count),
        }


@dataclass(frozen=True, slots=True)
class DiffusionNormRopeParams:
    """Dual-stream image + text encoder fused Norm + N-D RoPE + Concat."""

    batch_size: int
    num_heads: int
    head_dim: int
    image_seq_len: int
    encoder_seq_len: int = 0
    norm_type: Literal["rmsnorm", "layernorm", "none"] = "rmsnorm"
    norm_added_type: Literal["rmsnorm", "layernorm", "none"] = "rmsnorm"
    concat_order: Literal["image_first", "encoder_first", "none"] = "image_first"
    rope_axes: tuple[int, ...] = ()

    def arithmetic(self) -> tuple[int, int, int, int]:
        alu = reduce = sfu = 0
        for stream, norm in ((self.image_seq_len, self.norm_type), (self.encoder_seq_len, self.norm_added_type)):
            if norm != "none":
                stream_alu, stream_reduce, stream_sfu = rms_work(
                    2 * self.batch_size * self.num_heads * stream, self.head_dim, layernorm=norm == "layernorm",
                )
                alu += stream_alu
                reduce += stream_reduce
                sfu += stream_sfu
        rotate = 6 * self.batch_size * self.image_seq_len * self.num_heads * sum(self.rope_axes)
        return alu, reduce, sfu, rotate

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "batch_size": encode(self.batch_size),
            "concat_order": encode(self.concat_order),
            "encoder_seq_len": encode(self.encoder_seq_len),
            "head_dim": encode(self.head_dim),
            "image_seq_len": encode(self.image_seq_len),
            "norm_added_type": encode(self.norm_added_type),
            "norm_type": encode(self.norm_type),
            "num_heads": encode(self.num_heads),
            "rope_axes": encode(self.rope_axes),
        }


@dataclass(frozen=True, slots=True)
class DiffusionBlockParams:
    """AdaLayerNorm, Laurel low-rank residual, EagleFFN, or A5 QuantFourOverSix."""

    tokens: int
    hidden_size: int
    intermediate_size: int = 0
    laurel_rank: int = 0
    has_bias1: bool = False
    has_bias2: bool = False
    activation: Literal["none", "gelu", "silu", "swiglu"] = "gelu"
    quant_block_size: int = 0
    packed_weight_bytes: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation": encode(self.activation),
            "has_bias1": encode(self.has_bias1),
            "has_bias2": encode(self.has_bias2),
            "hidden_size": encode(self.hidden_size),
            "intermediate_size": encode(self.intermediate_size),
            "laurel_rank": encode(self.laurel_rank),
            "packed_weight_bytes": encode(self.packed_weight_bytes),
            "quant_block_size": encode(self.quant_block_size),
            "tokens": encode(self.tokens),
        }


@dataclass(frozen=True, slots=True)
class DiffusionKernelSpec:
    """MindIE-SD DiT custom kernels (distinct from LLM attention/vector)."""

    kind: Literal["diffusion"] = "diffusion"
    variant: Literal[
        "block_sparse",
        "rainfusion_attention",
        "ada_bsa",
        "eagle_bsa",
        "eagle_qbsa",
        "norm_rope_concat",
        "adalayernorm",
        "laurel",
        "eagle_ffn",
        "quant_four_over_six_a5",
    ] = "eagle_bsa"
    dtype: DTypeCode = DTypeCode.BF16
    output_dtype: DTypeCode = DTypeCode.BF16
    cfg_branches: int = 1
    ulysses_degree: int = 1
    ring_degree: int = 1
    sparse_attn: Slot[DiffusionSparseAttnParams] = Slot()
    norm_rope: Slot[DiffusionNormRopeParams] = Slot()
    block: Slot[DiffusionBlockParams] = Slot()
    features: Slot[DiffusionFeatureConfig] = Slot()

    def __post_init__(self) -> None:
        _require_dtype_code(self.dtype, "diffusion_dtype")
        _require_dtype_code(self.output_dtype, "diffusion_output_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "block": encode(self.block),
            "cfg_branches": encode(self.cfg_branches),
            "dtype": encode(self.dtype),
            "features": encode(self.features),
            "kind": encode(self.kind),
            "norm_rope": encode(self.norm_rope),
            "output_dtype": encode(self.output_dtype),
            "ring_degree": encode(self.ring_degree),
            "sparse_attn": encode(self.sparse_attn),
            "ulysses_degree": encode(self.ulysses_degree),
            "variant": encode(self.variant),
        }


# ---------------------------------------------------------------------------
# Closed Discriminated Union (Exhaustively Matched via `match op.spec:`)
# ---------------------------------------------------------------------------

def declared_vector_arithmetic(
    compression: Slot[CompressionPoolParams], candidates: Slot[CandidateMergeParams],
    recurrent: Slot[RecurrentKernelSpec], hyper: Slot[HyperConnKernelSpec], diffusion: Slot[DiffusionKernelSpec],
    routing: Slot[MoeRoutingKernelSpec],
) -> tuple[int, int, int, int] | None:
    if compression.present:
        return compression.value.arithmetic(), 0, 0, 0
    if candidates.present:
        return 0, 0, 0, round(candidates.value.work()[2])
    if recurrent.present and recurrent.value.causal_conv.present:
        spec = recurrent.value
        alu, sfu = spec.causal_conv.value.arithmetic(spec.lengths, spec.cache_indices)
        return alu, 0, sfu, 0
    if hyper.present and hyper.value.attn_res.present:
        return sum(hyper.value.attn_res.value.arithmetic(hyper.value.tokens, hyper.value.hidden_size)), 0, 0, 0
    if hyper.present and hyper.value.variant == "mhc_sinkhorn" and hyper.value.mhc.present:
        return sum(hyper.value.mhc.value.split_sinkhorn_work(hyper.value.tokens)), 0, 0, 0
    if diffusion.present and diffusion.value.norm_rope.present:
        alu, reduction, sfu, rotation = diffusion.value.norm_rope.value.arithmetic()
        return alu + rotation, reduction, sfu, 0
    if routing.present and routing.value.variant in {"moe_gating_topk", "moe_gating_topk_hash", SpecializedVectorAbi.ROUTER_SOFTMAX}:
        return routing.value.gating_arithmetic()
    return None


LeafKernelSpec: TypeAlias = (
    MatrixKernelSpec
    | AttentionKernelSpec
    | SparseIndexerKernelSpec
    | RecurrentKernelSpec
    | MoeRoutingKernelSpec
    | MoeDispatchKernelSpec
    | CollectiveKernelSpec
    | AicpuCommKernelSpec
    | VectorNormKernelSpec
    | CacheCommitKernelSpec
    | HyperConnKernelSpec
    | DiffusionKernelSpec
)

LEAF_SPEC_KINDS: frozenset[str] = frozenset({
    "matrix",
    "attention",
    "sparse_indexer",
    "recurrent",
    "moe_routing",
    "moe_dispatch",
    "collective",
    "aicpu_comm",
    "vector_norm",
    "cache_commit",
    "hyper_conn",
    "diffusion",
})
