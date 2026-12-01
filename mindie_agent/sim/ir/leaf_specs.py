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

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, TypeAlias

from .feature_plan import DiffusionFeatureConfig
from .leaf_linkage import (
    CacheTransferContract,
    RoutingRealizationContract,
    ScalePlaneKind,
    SpeculativeStepContract,
    StatePlaneKind,
    StorageFormat,
)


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

    routing: RoutingRealizationContract | None = None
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
    enable_dbo: bool = False
    dbo_cohort_rows: tuple[int, ...] = ()
    group_list: tuple[int, ...] = ()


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
    grouped: GroupedMatrixParams | None = None
    mx_quant: MxQuantEpilogueParams | None = None
    activation_scale_format: str = ""
    activation_scale_pack: str = ""
    weight_scale_format: str = ""
    weight_scale_pack: str = ""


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


@dataclass(frozen=True, slots=True)
class PagedAttentionParams:
    """Paged KV / FlashMLA / MQSMLA V4.1 packed-latent / DSA sparse attention."""

    page_size: int = 128
    block_table_cols: int = 0
    selected_tokens: int | None = None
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


@dataclass(frozen=True, slots=True)
class SharedKvParams:
    """Shared-prefix / suffix split-core attention parameters."""

    prefix_tokens: int
    suffix_tokens: int
    shared_batch_size: int
    prefix_reuse_applied: bool = True
    scratch_policy: Literal["resident", "offchip"] = "offchip"
    cmp_ratio: float = 1.0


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


@dataclass(frozen=True, slots=True)
class FlashMlaUbAllocation:
    """Per-AIV allocation and pinned compiler evidence for the UB ceiling."""

    bytes_per_aiv: int
    build_flags: frozenset[str] = frozenset()
    vf_stack_reservation_bytes: int = 8_192

    def __post_init__(self) -> None:
        if not 0 <= self.vf_stack_reservation_bytes <= 8_192:
            raise ValueError("flash_mla_ub_reservation_invalid")
        stack_disabled = "--cce-disable-vf-stack-reserved-ubuf" in self.build_flags
        ceiling = 262_144 if stack_disabled else 262_144 - self.vf_stack_reservation_bytes
        if not 0 <= self.bytes_per_aiv <= ceiling:
            raise ValueError(f"flash_mla_ub_allocation_exceeds_ceiling:{ceiling}")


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
    speculative: SpeculativeStepContract | None = None
    mla: MlaParams | None = None
    paged: PagedAttentionParams | None = None
    prolog: MlaPrologParams | None = None
    sharedkv: SharedKvParams | None = None
    cp: ContextParallelParams | None = None
    flash_mla_ub: FlashMlaUbAllocation | None = None

    def __post_init__(self) -> None:
        # PURE-003: Guarantee local query_tokens & sequences match PCP rank shard exactly.
        if self.sequences and sum(q for q, _ in self.sequences) != self.query_tokens:
            raise ValueError(
                f"attention_local_query_tokens_mismatch:{sum(q for q, _ in self.sequences)}!={self.query_tokens}"
            )
        if self.cp is not None and self.sequences:
            query_lens, kv_lens = zip(*self.sequences, strict=True)
            if self.cp.pcp_rank_q_lens and query_lens != self.cp.pcp_rank_q_lens:
                raise ValueError("attention_sequences_mismatch_pcp_rank_q_lens")
            if self.cp.pcp_rank_kv_lens and kv_lens != self.cp.pcp_rank_kv_lens:
                raise ValueError("attention_sequences_mismatch_pcp_rank_kv_lens")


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
    sparse_mode: int | None = None
    invalid_sentinel: int = -1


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
    null_block_id: int | None = None
    pad_slot_id: int = -1
    seq_lengths: tuple[int, ...] = ()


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
    speculative: SpeculativeStepContract | None = None
    gdn: GdnParams | None = None
    kda: KdaParams | None = None
    causal_conv: CausalConvParams | None = None
    recover_ssm: RecoverSsmParams | None = None
    cache_indices: tuple[int | None, ...] = ()
    has_initial_state: tuple[bool, ...] = ()


# ---------------------------------------------------------------------------
# 5. MoeRoutingKernelSpec — covers: moe_routing
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MoeRoutingKernelSpec:
    """Intra-die MoE router gating/top-k, MoeInitRoutingV2/V3 sort/permute, and group list."""

    kind: Literal["moe_routing"] = "moe_routing"
    variant: Literal[
        "moe_gating_topk",
        "moe_gating_softmax_qwen",
        "moe_init_routing_v2",
        "moe_init_routing_v3",
        "moe_group_list",
        "moe_unpermute_finalize",
    ] = "moe_gating_topk"
    routing: RoutingRealizationContract | None = None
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


@dataclass(frozen=True, slots=True)
class MoeDispatchKernelSpec:
    """Inter-die MoE dispatch/combine: MC2 Arch22/35, MegaMoE, AllToAllV, DeepEP, AllGather."""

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
        "moe_deepep_low_latency",
        "moe_deepep_normal",
        "moe_allgather_dispatch",
        "moe_reducescatter_combine",
    ] = "mc2_dispatch"
    routing: RoutingRealizationContract | None = None
    stage: Literal["dispatch", "combine", "fused_dispatch_ffn_combine", "mc2_gemm"] = "dispatch"
    tokens: int = 0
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
    weight_scale_bytes: int = 0
    status_bytes: int = 0
    has_shared_expert_overlap: bool = False
    is_sp_enabled: bool = False
    is_draft_model: bool = False
    has_lora: bool = False
    dbo_cohorts: tuple[DboCohortSlice, ...] = ()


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
    comm_axis: Literal["tp", "etp", "local_tp", "sp", "dp", "ep", "pcp", "dcp", "pp", "ulysses", "cfg", "pd"] = "tp"
    algorithm: Literal["auto", "ring", "hd", "fullmesh", "hierarchy", "nbtree", "direct"] = "auto"
    payload_bytes: int = 0
    dtype: str = "bf16"
    chunk_bytes: int = 0
    max_physical_chunks: int = 0
    hop_startup_us: float = 0.0
    remote_signal_enabled: bool = False
    transfer: CacheTransferContract | None = None
    payload_matrix_bytes: tuple[tuple[float, ...], ...] = ()
    send_counts: tuple[int, ...] = ()
    recv_counts: tuple[int, ...] = ()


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


@dataclass(frozen=True, slots=True)
class DeepSelectWorkWitness:
    """Per-row candidate counts in execution order for each radix pass."""

    candidates_by_pass: tuple[tuple[int, ...], ...]
    input_read_bytes: int = 0
    output_write_bytes: int = 0


@dataclass(frozen=True, slots=True)
class DeepSelectTopKParams:
    valid_lengths: tuple[int, ...]
    sort_policy: Literal["sorted", "unsorted"]
    output_modes: frozenset[Literal["indices", "values"]]
    work_witness: DeepSelectWorkWitness

    def __post_init__(self) -> None:
        if not self.output_modes or any(length < 0 for length in self.valid_lengths):
            raise ValueError("deepselect_invalid_output_or_length")
        previous = self.valid_lengths
        for counts in self.work_witness.candidates_by_pass:
            if len(counts) != len(previous) or any(not 0 <= count <= limit for count, limit in zip(counts, previous, strict=True)):
                raise ValueError("deepselect_invalid_pass_witness")
            previous = counts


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
    rotary: RotaryParams | None = None
    speculative: SpeculativeStepContract | None = None
    deepselect_topk: DeepSelectTopKParams | None = None


# ---------------------------------------------------------------------------
# 9. CacheCommitKernelSpec — covers cache writes/offloads across attention/mla/
#    mla_prolog/sparse_indexer/recurrent/causal_conv
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CacheCommitKernelSpec:
    """Physical KV / latent / index / SSM / conv cache write, rollback, or PD/host offload."""

    kind: Literal["cache_commit"] = "cache_commit"
    variant: Literal[
        "kv_reshape_and_cache",
        "mla_latent_cache_store",
        "index_cache_writer",
        "sparse_kv_offload",
        "ssm_state_commit",
        "conv_state_commit",
        "pd_kv_handoff_cast",
    ] = "kv_reshape_and_cache"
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
    speculative: SpeculativeStepContract | None = None
    transfer: CacheTransferContract | None = None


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


@dataclass(frozen=True, slots=True)
class TextGatedResidualParams:
    """Text-gated residual low-rank projection & gate."""

    hc_mult: int
    d_dim: int
    rank: int
    has_gate: bool = True
    has_gamma: bool = True
    stack_binding: Literal["ez1008", "cann_current"] = "cann_current"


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


@dataclass(frozen=True, slots=True)
class EngramGateParams:
    """Engram gated memory injection."""

    active_tokens: int = 0
    chunk_dim: int = 0
    branches: int = 1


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
    mhc: MhcParams | None = None
    text_gated: TextGatedResidualParams | None = None
    attn_res: AttnResParams | None = None
    engram_gate: EngramGateParams | None = None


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
    sparse_attn: DiffusionSparseAttnParams | None = None
    norm_rope: DiffusionNormRopeParams | None = None
    block: DiffusionBlockParams | None = None
    features: DiffusionFeatureConfig | None = None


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
    "vector_norm",
    "cache_commit",
    "hyper_conn",
    "diffusion",
})
