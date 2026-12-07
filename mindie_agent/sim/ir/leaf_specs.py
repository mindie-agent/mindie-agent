# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Closed strongly-typed LeafKernelSpec discriminated union covering all 21 Sim operator families."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, TypeAlias

from mindie_agent.sim.ir.bindings import (
    CanonicalValueEncoder,
    FabricPortKey,
    ModelingError,
    PhysicalRouteKey,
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
)
from .total_values import EMPTY_SLOT, Slot


class KdaCallerAbi(StrEnum):
    """Wire variants for activation-precision and preprocessed beta inputs."""

    ACTIVATION_SIGMOID = "glm"
    PREPROCESSED_FP32 = "kimi"


class SpecializedVectorAbi(StrEnum):
    """Leaf variants that change emitted vector instructions or reduction geometry."""

    BLOCK_MAX_INDEX = "minimax_indexer"
    ROUTER_SOFTMAX = "moe_gating_softmax_qwen"
    UNIT_OFFSET_RMS = "gemma_rmsnorm"


# ---------------------------------------------------------------------------
# 1. MatrixKernelSpec — covers: matrix, mx_quant_matrix, grouped_moe
# ---------------------------------------------------------------------------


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
    shared_compute_dtype: str = ""
    shared_weight_dtype: str = ""
    dual_batch_overlap: bool = False
    dbo_cohort_rows: tuple[int, ...] = ()
    group_list: tuple[int, ...] = field(default_factory=tuple)
    routing_valid_tokens: int = 0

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
    epilogue_quant_dtype: str = ""
    epilogue_scale_plane: ScalePlaneKind = "none"
    act_mx_scaled: bool = False
    weight_mx_scaled: bool = False
    act_mx_padded: bool = False
    weight_mx_padded: bool = False
    dequant_before_compute: bool = False
    weight_scale_dtype: str = ""
    weight_scale_group_size: int = 0
    activation_scale_group_size: int = 0
    has_smooth_scale: bool = False
    activation_linear_beta: float = 1.0
    l1_k_tile: int = 0
    compact_scale_pack: bool = False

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
    dtype_a: str = "bf16"
    dtype_b: str = "bf16"
    compute_dtype: str = "bf16"
    output_dtype: str = "bf16"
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
    activation_scale_format: str = ""
    activation_scale_pack: str = ""
    weight_scale_format: str = ""
    weight_scale_pack: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation_scale_format": encode(self.activation_scale_format),
            "activation_scale_pack": encode(self.activation_scale_pack),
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
            "s2_base_size": encode(self.s2_base_size),
            "selected_tokens": encode(self.selected_tokens),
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
    kv_dtype: str = "bf16"
    query_dtype: str = "bf16"
    output_dtype: str = "bf16"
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

    def __post_init__(self) -> None:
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
            "v_head_dim": encode(self.v_head_dim),
            "variant": encode(self.variant),
            "window_size": encode(self.window_size),
        }


# ---------------------------------------------------------------------------
# 3. SparseIndexerKernelSpec — covers: sparse_indexer (scoring & top-k)
# ---------------------------------------------------------------------------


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
    query_dtype: str = "bf16"
    cache_dtype: str = "int8"
    head_weight_dtype: str = "bf16"
    output_dtype: str = "int32"
    layout_query: StorageFormat = "TND"
    layout_key: StorageFormat = "PA_BSND"
    return_values: bool = False
    sparse_mode: Slot[int] = Slot()
    invalid_sentinel: int = -1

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
            "query_dtype": encode(self.query_dtype),
            "query_tokens": encode(self.query_tokens),
            "request_spans": encode(self.request_spans),
            "residual_tokens": encode(self.residual_tokens),
            "return_values": encode(self.return_values),
            "s2_splits": encode(self.s2_splits),
            "s2_tile_size": encode(self.s2_tile_size),
            "scanned_rows": encode(self.scanned_rows),
            "shared_prefix": encode(self.shared_prefix),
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
    stored_chunk_state_dtype: str = "fp32"
    gate_dtype: str = "fp32"
    beta_dtype: str = "bf16"
    use_initial_state: bool = True
    output_final_state: bool = True
    save_intermediate_state: bool = False
    save_matrices: bool = False
    fp32_mmad_mode: bool = False
    checkpoint_workspace_enabled: bool = False
    qkvz_ba_reshape: bool = False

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
            "stored_chunk_state_dtype": encode(self.stored_chunk_state_dtype),
            "use_initial_state": encode(self.use_initial_state),
        }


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
    gate_dtype: str = "fp32"
    beta_dtype: str = "fp32"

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

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation": encode(self.activation),
            "channels": encode(self.channels),
            "has_bias": encode(self.has_bias),
            "kernel_width": encode(self.kernel_width),
            "mode": encode(self.mode),
            "null_block_id": encode(self.null_block_id),
            "pad_slot_id": encode(self.pad_slot_id),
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
    record_dtype: str = "bf16"
    kg_dtype: str = "fp32"
    single_checkpoint: bool = False
    async_commit: bool = False
    align_mode: Literal["none", "mrv2_aligned"] = "none"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "align_mode": encode(self.align_mode),
            "async_commit": encode(self.async_commit),
            "kg_dtype": encode(self.kg_dtype),
            "mamba_block_size": encode(self.mamba_block_size),
            "max_num_seqs": encode(self.max_num_seqs),
            "record_bytes_per_token": encode(self.record_bytes_per_token),
            "record_dtype": encode(self.record_dtype),
            "single_checkpoint": encode(self.single_checkpoint),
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
    dtype: str = "bf16"
    state_dtype: str = "fp32"
    speculative: Slot[SpeculativeStepContract] = Slot()
    gdn: Slot[GdnParams] = Slot()
    kda: Slot[KdaParams] = Slot()
    causal_conv: Slot[CausalConvParams] = Slot()
    recover_ssm: Slot[RecoverSsmParams] = Slot()
    cache_indices: tuple[Slot[int], ...] = ()
    has_initial_state: tuple[bool, ...] = field(default_factory=tuple)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cache_indices": encode(self.cache_indices),
            "causal_conv": encode(self.causal_conv),
            "dtype": encode(self.dtype),
            "gdn": encode(self.gdn),
            "has_initial_state": encode(self.has_initial_state),
            "kda": encode(self.kda),
            "kind": encode(self.kind),
            "lengths": encode(self.lengths),
            "recover_ssm": encode(self.recover_ssm),
            "speculative": encode(self.speculative),
            "state_dtype": encode(self.state_dtype),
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
    dtype: str = "bf16"
    output_dtype: str = "bf16"
    renormalize: bool = False
    routed_scaling_factor: float = 1.0
    selection_mode: Literal["score", "hash"] = "score"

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
    dtype: str = "bf16"
    dispatch_dtype: str = "bf16"
    combine_dtype: str = "bf16"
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
    dtype: str = "bf16"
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

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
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
    dtype: str = "bf16"
    transfers: tuple[DirectedWireTransfer, ...] = ()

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
        }


# ---------------------------------------------------------------------------
# 8. VectorNormKernelSpec — covers: vector, rotary
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RotaryParams:
    """RoPE / InplacePartialRotaryMul geometry."""

    rotary_dim: int
    rotary_width: int
    num_heads: int
    head_dim: int
    coefficient_dtype: str = "fp32"
    partial_inplace: bool = False
    interleaved: bool = False

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "coefficient_dtype": encode(self.coefficient_dtype),
            "head_dim": encode(self.head_dim),
            "interleaved": encode(self.interleaved),
            "num_heads": encode(self.num_heads),
            "partial_inplace": encode(self.partial_inplace),
            "rotary_dim": encode(self.rotary_dim),
            "rotary_width": encode(self.rotary_width),
        }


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


@dataclass(frozen=True, slots=True)
class VectorNormKernelSpec:
    """AIV elementwise, norm, fused norm+quant, SwiGLU, gather/scatter/pad, topk, ring update, RoPE."""

    kind: Literal["vector_norm"] = "vector_norm"
    variant: Literal[
        "rmsnorm",
        "add_rmsnorm",
        "add_rmsnorm_quant",
        "gemma_rmsnorm",
        "layernorm",
        "swiglu",
        "swiglu_quant",
        "silu_mul",
        "quantize",
        "dequantize",
        "cast",
        "gather_d",
        "indexed_gather",
        "scatter_update",
        "constant_pad_nd",
        "topk_sort",
        "ring_attention_update",
        "engram_query",
        "gdn_gating",
        "rotary_embedding",
        "inplace_partial_rotary_mul",
        "rejection_sampler",
        "elementwise_generic",
    ] = "rmsnorm"
    rows: int = 0
    width: int = 0
    num_heads: int = 1
    head_dim: int = 0
    input_dtype: str = "bf16"
    output_dtype: str = "bf16"
    compute_dtype: str = "fp32"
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

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "compute_dtype": encode(self.compute_dtype),
            "deepselect_topk": encode(self.deepselect_topk),
            "gather_index_dtype_bytes": encode(self.gather_index_dtype_bytes),
            "gather_src_width": encode(self.gather_src_width),
            "has_bias": encode(self.has_bias),
            "has_residual_add": encode(self.has_residual_add),
            "has_smooth_scale": encode(self.has_smooth_scale),
            "head_dim": encode(self.head_dim),
            "input_dtype": encode(self.input_dtype),
            "is_sfu": encode(self.is_sfu),
            "kind": encode(self.kind),
            "kv_pointwise_kind": encode(self.kv_pointwise_kind),
            "num_heads": encode(self.num_heads),
            "output_dtype": encode(self.output_dtype),
            "pad_two_launch": encode(self.pad_two_launch),
            "quant_group_size": encode(self.quant_group_size),
            "quant_scale_plane": encode(self.quant_scale_plane),
            "regbase_partition": encode(self.regbase_partition),
            "rotary": encode(self.rotary),
            "rows": encode(self.rows),
            "speculative": encode(self.speculative),
            "top_k": encode(self.top_k),
            "variant": encode(self.variant),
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
    source_dtype: str = "bf16"
    cache_dtype: str = "bf16"
    cache_layout: StorageFormat = "PA_BSND"
    scale_plane: ScalePlaneKind = "none"
    scale_bytes_per_token: int = 0
    dest_l2_resident: bool = False
    folded_with_prolog: bool = False
    speculative: Slot[SpeculativeStepContract] = Slot()
    transfer: Slot[CacheTransferContract] = Slot()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cache_dtype": encode(self.cache_dtype),
            "cache_layout": encode(self.cache_layout),
            "dest_l2_resident": encode(self.dest_l2_resident),
            "folded_with_prolog": encode(self.folded_with_prolog),
            "kind": encode(self.kind),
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


# ---------------------------------------------------------------------------
# 10. HyperConnKernelSpec — covers: hyper_connections
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MhcParams:
    """Manifold-Constrained Hyper-Connections (mHC) Sinkhorn & branch mix."""

    hc_mult: int
    n_mix: int = 0
    sinkhorn_iters: int = 0
    split_k: int = 1
    aux_cores: int = 0
    has_collapse: bool = False
    unbounded_rows: bool = False
    lowrank_fused_pre: bool = False

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "aux_cores": encode(self.aux_cores),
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

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cached_rows": encode(self.cached_rows),
            "capacity": encode(self.capacity),
            "fuse_add": encode(self.fuse_add),
            "fused_chain": encode(self.fused_chain),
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
    dtype: str = "bf16"
    fused_ub_resident: bool = False
    mhc: Slot[MhcParams] = Slot()
    text_gated: Slot[TextGatedResidualParams] = Slot()
    attn_res: Slot[AttnResParams] = Slot()
    engram_gate: Slot[EngramGateParams] = Slot()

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
    q_dtype: str = "bf16"
    kv_dtype: str = "bf16"
    has_lse: bool = False
    is_training: bool = False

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
    dtype: str = "bf16"
    output_dtype: str = "bf16"
    cfg_branches: int = 1
    ulysses_degree: int = 1
    ring_degree: int = 1
    sparse_attn: Slot[DiffusionSparseAttnParams] = Slot()
    norm_rope: Slot[DiffusionNormRopeParams] = Slot()
    block: Slot[DiffusionBlockParams] = Slot()
    features: Slot[DiffusionFeatureConfig] = Slot()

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
