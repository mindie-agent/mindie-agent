# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar, cast

from ._validate import (
    require_finite_nonneg,
    require_finite_pos,
    require_finite_ratio,
    require_nonempty_str,
    require_nonneg_int,
    require_pos_int,
    require_sorted_unique_nonneg_ints,
)
from .types import AttentionKind, DType, FfnKind, PrecisionSpec, StageKind

_CanonicalValue = TypeVar("_CanonicalValue")


@dataclass(frozen=True, slots=True)
class AttentionSpec:
    kind: AttentionKind
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    v_head_dim: int
    rope_dim: int
    qk_norm: bool
    q_output_gate: bool
    sliding_window: int | None
    norm_eps: float

    def __post_init__(self) -> None:
        require_pos_int(self.num_q_heads, "num_q_heads")
        require_pos_int(self.num_kv_heads, "num_kv_heads")
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError("num_q_heads must be divisible by num_kv_heads")
        require_pos_int(self.head_dim, "head_dim")
        require_pos_int(self.v_head_dim, "v_head_dim")
        require_nonneg_int(self.rope_dim, "rope_dim")
        if self.rope_dim > self.head_dim:
            raise ValueError("rope_dim must be <= head_dim")
        if self.sliding_window is not None:
            require_pos_int(self.sliding_window, "sliding_window")
        require_finite_pos(self.norm_eps, "norm_eps")

    def canonical_fields(self, encode: Callable[[object], _CanonicalValue]) -> dict[str, _CanonicalValue]:
        return {
            "head_dim": encode(self.head_dim),
            "kind": encode(self.kind),
            "norm_eps": encode(self.norm_eps),
            "num_kv_heads": encode(self.num_kv_heads),
            "num_q_heads": encode(self.num_q_heads),
            "q_output_gate": encode(self.q_output_gate),
            "qk_norm": encode(self.qk_norm),
            "rope_dim": encode(self.rope_dim),
            "sliding_window": encode(self.sliding_window),
            "v_head_dim": encode(self.v_head_dim),
        }


@dataclass(frozen=True, slots=True)
class MlaSpec:
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    index_topk: int | None
    index_head_dim: int | None
    index_num_heads: int | None
    key_pool_compression_ratio: int | None
    mla_use_nope: bool

    def __post_init__(self) -> None:
        require_nonneg_int(self.q_lora_rank, "q_lora_rank")
        require_pos_int(self.kv_lora_rank, "kv_lora_rank")
        require_pos_int(self.qk_nope_head_dim, "qk_nope_head_dim")
        require_pos_int(self.qk_rope_head_dim, "qk_rope_head_dim")
        require_pos_int(self.v_head_dim, "v_head_dim")
        indexer_fields = (self.index_topk, self.index_head_dim, self.index_num_heads)
        if any(x is not None for x in indexer_fields) and not all(
            x is not None for x in indexer_fields
        ):
            raise ValueError(
                "index_topk, index_head_dim, index_num_heads must be all present or all None"
            )
        for name, val in (
            ("index_topk", self.index_topk),
            ("index_head_dim", self.index_head_dim),
            ("index_num_heads", self.index_num_heads),
            ("key_pool_compression_ratio", self.key_pool_compression_ratio),
        ):
            if val is not None:
                require_pos_int(val, name)

    def canonical_fields(self, encode: Callable[[object], _CanonicalValue]) -> dict[str, _CanonicalValue]:
        return {
            "index_head_dim": encode(self.index_head_dim),
            "index_num_heads": encode(self.index_num_heads),
            "index_topk": encode(self.index_topk),
            "key_pool_compression_ratio": encode(self.key_pool_compression_ratio),
            "kv_lora_rank": encode(self.kv_lora_rank),
            "mla_use_nope": encode(self.mla_use_nope),
            "q_lora_rank": encode(self.q_lora_rank),
            "qk_nope_head_dim": encode(self.qk_nope_head_dim),
            "qk_rope_head_dim": encode(self.qk_rope_head_dim),
            "v_head_dim": encode(self.v_head_dim),
        }


@dataclass(frozen=True, slots=True)
class GdnSpec:
    """Gated DeltaNet linear-attention layer parameters (Qwen3.5 / Kimi-Linear / Qwen4)."""

    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    conv_kernel_size: int
    chunk_size: int
    use_gate: bool

    def __post_init__(self) -> None:
        require_pos_int(self.num_k_heads, "num_k_heads")
        require_pos_int(self.num_v_heads, "num_v_heads")
        require_pos_int(self.head_k_dim, "head_k_dim")
        require_pos_int(self.head_v_dim, "head_v_dim")
        require_pos_int(self.conv_kernel_size, "conv_kernel_size")
        require_pos_int(self.chunk_size, "chunk_size")

    def canonical_fields(self, encode: Callable[[object], _CanonicalValue]) -> dict[str, _CanonicalValue]:
        return {
            "chunk_size": encode(self.chunk_size),
            "conv_kernel_size": encode(self.conv_kernel_size),
            "head_k_dim": encode(self.head_k_dim),
            "head_v_dim": encode(self.head_v_dim),
            "num_k_heads": encode(self.num_k_heads),
            "num_v_heads": encode(self.num_v_heads),
            "use_gate": encode(self.use_gate),
        }


@dataclass(frozen=True, slots=True)
class MoeSpec:
    num_routed_experts: int
    top_k: int
    moe_intermediate_size: int
    num_shared_experts: int
    shared_intermediate_size: int
    routed_scaling_factor: float
    first_k_dense_replace: int

    def __post_init__(self) -> None:
        require_pos_int(self.num_routed_experts, "num_routed_experts")
        require_pos_int(self.top_k, "top_k")
        if self.top_k > self.num_routed_experts:
            raise ValueError("top_k must be <= num_routed_experts")
        require_pos_int(self.moe_intermediate_size, "moe_intermediate_size")
        require_nonneg_int(self.num_shared_experts, "num_shared_experts")
        if self.num_shared_experts > 0:
            require_pos_int(self.shared_intermediate_size, "shared_intermediate_size")
        else:
            require_nonneg_int(self.shared_intermediate_size, "shared_intermediate_size")
        require_finite_pos(self.routed_scaling_factor, "routed_scaling_factor")
        require_nonneg_int(self.first_k_dense_replace, "first_k_dense_replace")

    def canonical_fields(self, encode: Callable[[object], _CanonicalValue]) -> dict[str, _CanonicalValue]:
        return {
            "first_k_dense_replace": encode(self.first_k_dense_replace),
            "moe_intermediate_size": encode(self.moe_intermediate_size),
            "num_routed_experts": encode(self.num_routed_experts),
            "num_shared_experts": encode(self.num_shared_experts),
            "routed_scaling_factor": encode(self.routed_scaling_factor),
            "shared_intermediate_size": encode(self.shared_intermediate_size),
            "top_k": encode(self.top_k),
        }


@dataclass(frozen=True, slots=True)
class LayerPatternSpec:
    archetype_id: str
    layer_indices: tuple[int, ...]
    attention_kind: AttentionKind
    ffn_kind: FfnKind
    attention: AttentionSpec
    mla: MlaSpec | None
    gdn: GdnSpec | None
    moe: MoeSpec | None
    dense_intermediate_size: int | None
    precision: PrecisionSpec
    router_dtype: DType | None
    is_draft_layer: bool

    def __post_init__(self) -> None:
        require_nonempty_str(self.archetype_id, "archetype_id")
        require_sorted_unique_nonneg_ints(self.layer_indices, "layer_indices")
        if self.attention.kind is not self.attention_kind:
            raise ValueError("attention.kind must equal attention_kind")
        if (
            self.attention_kind in (AttentionKind.MLA, AttentionKind.DSA_SPARSE_MLA)
            and self.mla is None
        ):
            raise ValueError(f"attention_kind={cast(str, self.attention_kind.value)} requires mla: MlaSpec")
        if self.attention_kind is AttentionKind.GDN_LINEAR and self.gdn is None:
            raise ValueError("attention_kind=gdn_linear requires gdn: GdnSpec")
        if self.ffn_kind in (FfnKind.MOE_SWIGLU, FfnKind.SHARED_PLUS_ROUTED_MOE):
            if self.moe is None:
                raise ValueError(f"ffn_kind={cast(str, self.ffn_kind.value)} requires moe: MoeSpec")
            if self.router_dtype is None:
                raise ValueError(
                    f"ffn_kind={cast(str, self.ffn_kind.value)} requires explicit router_dtype (e.g. FP32/BF16)"
                )
        else:
            if self.dense_intermediate_size is None:
                raise ValueError(f"ffn_kind={cast(str, self.ffn_kind.value)} requires dense_intermediate_size")
            require_pos_int(self.dense_intermediate_size, "dense_intermediate_size")

    def canonical_fields(self, encode: Callable[[object], _CanonicalValue]) -> dict[str, _CanonicalValue]:
        return {
            "archetype_id": encode(self.archetype_id),
            "attention": encode(self.attention),
            "attention_kind": encode(self.attention_kind),
            "dense_intermediate_size": encode(self.dense_intermediate_size),
            "ffn_kind": encode(self.ffn_kind),
            "gdn": encode(self.gdn),
            "is_draft_layer": encode(self.is_draft_layer),
            "layer_indices": encode(self.layer_indices),
            "mla": encode(self.mla),
            "moe": encode(self.moe),
            "precision": encode(self.precision),
            "router_dtype": encode(self.router_dtype),
        }


@dataclass(frozen=True, slots=True)
class ModelSpec:
    model_id: str
    num_layers: int
    hidden_size: int
    vocab_size: int
    max_position_embeddings: int
    default_precision: PrecisionSpec
    kv_cache_dtype: DType
    layer_patterns: tuple[LayerPatternSpec, ...]
    tie_word_embeddings: bool

    def __post_init__(self) -> None:
        require_nonempty_str(self.model_id, "model_id")
        require_pos_int(self.num_layers, "num_layers")
        require_pos_int(self.hidden_size, "hidden_size")
        require_pos_int(self.vocab_size, "vocab_size")
        require_pos_int(self.max_position_embeddings, "max_position_embeddings")
        if not self.layer_patterns:
            raise ValueError("layer_patterns: must be non-empty")
        seen: list[int] = []
        arch_ids: list[str] = []
        for lp in self.layer_patterns:
            arch_ids.append(lp.archetype_id)
            seen.extend(lp.layer_indices)
        if len(set(arch_ids)) != len(arch_ids):
            raise ValueError("layer_patterns: archetype_id values must be unique")
        if sorted(seen) != list(range(self.num_layers)):
            raise ValueError(
                f"layer_patterns must partition 0..{self.num_layers - 1} exactly, got {sorted(seen)}"
            )

    def canonical_fields(self, encode: Callable[[object], _CanonicalValue]) -> dict[str, _CanonicalValue]:
        return {
            "default_precision": encode(self.default_precision),
            "hidden_size": encode(self.hidden_size),
            "kv_cache_dtype": encode(self.kv_cache_dtype),
            "layer_patterns": encode(self.layer_patterns),
            "max_position_embeddings": encode(self.max_position_embeddings),
            "model_id": encode(self.model_id),
            "num_layers": encode(self.num_layers),
            "tie_word_embeddings": encode(self.tie_word_embeddings),
            "vocab_size": encode(self.vocab_size),
        }


@dataclass(frozen=True, slots=True)
class RequestSpec:
    request_id: str
    prompt_tokens: int
    output_tokens: int
    prefix_cached_tokens: int
    arrival_ms: float

    def __post_init__(self) -> None:
        require_nonempty_str(self.request_id, "request_id")
        require_pos_int(self.prompt_tokens, "prompt_tokens")
        require_nonneg_int(self.output_tokens, "output_tokens")
        require_nonneg_int(self.prefix_cached_tokens, "prefix_cached_tokens")
        if self.prefix_cached_tokens > self.prompt_tokens:
            raise ValueError("prefix_cached_tokens must be <= prompt_tokens")
        require_finite_nonneg(self.arrival_ms, "arrival_ms")


@dataclass(frozen=True, slots=True)
class SloSpec:
    ttft_ms: float | None
    tpot_ms: float | None
    e2e_ms: float | None

    def __post_init__(self) -> None:
        for name, val in (
            ("ttft_ms", self.ttft_ms),
            ("tpot_ms", self.tpot_ms),
            ("e2e_ms", self.e2e_ms),
        ):
            if val is not None:
                require_finite_pos(val, name)


@dataclass(frozen=True, slots=True)
class WorkloadSpec:
    stage: StageKind
    concurrency: int
    seq_len: int
    prompt_tokens: int
    output_tokens: int
    kv_block_size: int
    prefix_hit_ratio: float
    requests: tuple[RequestSpec, ...]
    slo: SloSpec | None

    def __post_init__(self) -> None:
        require_pos_int(self.concurrency, "concurrency")
        require_pos_int(self.seq_len, "seq_len")
        require_nonneg_int(self.prompt_tokens, "prompt_tokens")
        require_nonneg_int(self.output_tokens, "output_tokens")
        require_pos_int(self.kv_block_size, "kv_block_size")
        require_finite_ratio(self.prefix_hit_ratio, "prefix_hit_ratio")
