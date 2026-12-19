# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exact useful contractions and compulsory traffic for one cold, unsharded region.

FMA counts as two FLOPs. Intermediate activations stay on chip. Explicit flash
attention never materializes the score matrix in HBM. Work is scoped to the
listed terms, excluding pointwise functions, synchronization and allocator padding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from mindie_agent.kernel.model_config import (
    Attention,
    CacheType,
    FeedForward,
    LayerGroup,
    Precision,
    RegionKind,
    StateAttention,
    WeightType,
)

_FLOATING_STATE_DTYPES: dict[str, WeightType] = {
    "BF16": WeightType.BF16,
    "BFLOAT16": WeightType.BF16,
    "FP16": WeightType.FP16,
    "FLOAT16": WeightType.FP16,
    "FP32": WeightType.FP32,
    "FLOAT32": WeightType.FP32,
}


def parse_state_dtype(raw: str | WeightType) -> WeightType:
    """Parse a floating recurrent state dtype string or WeightType (BF16/FP16/FP32)."""
    if isinstance(raw, WeightType):
        if raw not in (WeightType.BF16, WeightType.FP16, WeightType.FP32):
            raise ValueError(f"state_dtype_override must be floating (BF16/FP16/FP32), got {raw!r}")
        return raw
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"invalid state dtype {raw!r}; expected BF16, FP16, or FP32")
    key = raw.strip().removeprefix("torch.").upper()
    resolved = _FLOATING_STATE_DTYPES.get(key)
    if resolved is None:
        raise ValueError(f"unsupported state dtype {raw!r}; expected BF16, FP16, or FP32")
    return resolved


@dataclass(frozen=True, slots=True)
class Workload:
    phase: Literal["decode", "prefill"]
    tokens: int
    context: int
    sequences_override: int | None = None
    state_dtype_override: WeightType | None = None
    state_writes_per_step: int = 1

    def __post_init__(self) -> None:
        if (self.phase not in ("decode", "prefill") or type(self.tokens) is not int or self.tokens < 1
                or type(self.context) is not int or self.context < 0):
            raise ValueError("expected decode or prefill, positive tokens and nonnegative cached context")
        if self.sequences_override is not None and (
            type(self.sequences_override) is not int or not 1 <= self.sequences_override <= self.tokens
        ):
            raise ValueError("sequences_override must be an integer in [1, tokens]")
        if self.state_dtype_override is not None and (
            not isinstance(self.state_dtype_override, WeightType)
            or self.state_dtype_override not in (WeightType.BF16, WeightType.FP16, WeightType.FP32)
        ):
            raise ValueError("state_dtype_override must be a floating WeightType (BF16, FP16, FP32)")
        if type(self.state_writes_per_step) is not int or self.state_writes_per_step < 1:
            raise ValueError("state_writes_per_step must be an integer >= 1")

    @property
    def sequences(self) -> int:
        if self.sequences_override is not None:
            return self.sequences_override
        return self.tokens if self.phase == "decode" else 1

    @property
    def max_queries_per_sequence(self) -> int:
        return (self.tokens + self.sequences - 1) // self.sequences


@dataclass(frozen=True, slots=True)
class WorkTerm:
    component: str
    dtype: str
    flops: int
    read_bytes: int
    write_bytes: int = 0


def _ceil(n: int, group: int) -> int:
    return (n + group - 1) // group


def _native(dtype: WeightType) -> int:
    return {WeightType.BF16: 2, WeightType.FP16: 2, WeightType.FP32: 4}[dtype]


def weight_bytes(dtype: WeightType, rows: int, cols: int, precision: Precision) -> int:
    """Packed matrix [N, K], including per-output or grouped scale payloads."""
    if dtype in (WeightType.MX4, WeightType.MX8, WeightType.MX4_FLOAT):
        return rows * _ceil(cols, 32) * (33 if dtype is WeightType.MX8 else 17)
    if dtype is WeightType.FP8:
        n, k = precision.fp8_block
        return rows * cols + _ceil(rows, n) * _ceil(cols, k) * precision.fp8_scale_bytes
    if dtype in (WeightType.INT4, WeightType.INT8):
        payload = _ceil(cols, 2) if dtype is WeightType.INT4 else cols
        return rows * (payload + 4 * _ceil(cols, precision.group_size or cols))
    if dtype is WeightType.INT4_FLOAT:
        return rows * (_ceil(cols, 2) + 2 * _ceil(cols, precision.group_size or 32))
    return rows * cols * _native(dtype)


def _cache_bytes(dtype: CacheType, heads: int, key: int, value: int) -> int:
    if dtype is CacheType.MX8:
        # K scales are per token. The V scale vector is shared by all pages.
        return heads * (key + value + _ceil(key, 32))
    if dtype in (CacheType.INT8, CacheType.INDEX_INT8, CacheType.FP8):
        return heads * (key + value + 4)  # One dynamic K scale per token and head.
    if dtype in (CacheType.FA, CacheType.FAK, CacheType.C8):
        return heads * (key + value)
    return heads * (key + value) * _native(WeightType(dtype))


def _score_type(storage: CacheType, native: WeightType) -> WeightType:
    if storage is CacheType.MX8:
        return WeightType.MX8
    if storage is CacheType.FP8:
        return WeightType.FP8
    if storage in (CacheType.INT8, CacheType.INDEX_INT8):
        return WeightType.INT8
    return native


class _Region:
    def __init__(self, hidden: int, precision: Precision, work: Workload):
        self.h, self.p, self.work = hidden, precision, work
        self.tokens = work.tokens
        io = work.tokens * hidden * _native(precision.native)
        self.terms = [WorkTerm("hidden_io", precision.native, 0, io, io)]

    def matrix(self, name: str, inputs: int, outputs: int, *, repeats: int = 1, copies: int = 1) -> None:
        dtype = self.p.weight(name)
        traffic = weight_bytes(dtype, outputs, inputs, self.p)
        if dtype in (WeightType.INT4, WeightType.INT8):
            # Extra ModelSlim FP32 operands are present only on declared modules.
            stored = self.p.storage_module(name)
            if stored in self.p.offsets:
                traffic += 4 * outputs * _ceil(inputs, self.p.group_size or inputs)
            if stored in self.p.scale_biases:
                # TP1 folds serialized reduction partitions before the first launch.
                traffic += 4 * outputs
        self.terms.append(WorkTerm(
            name, dtype, 2 * self.tokens * inputs * outputs * repeats,
            traffic * copies,
        ))

    def ffn(self, s: FeedForward) -> None:
        def projections(name: str, hidden: int, width: int, top: int, active: int) -> None:
            if s.gated:
                self.matrix(name + ".gate_proj", hidden, width, repeats=top, copies=active)
            self.matrix(name + ".up_proj", hidden, width, repeats=top, copies=active)
            self.matrix(name + ".down_proj", width, hidden, repeats=top, copies=active)

        if s.kind is RegionKind.DENSE:
            projections("dense", self.h, s.width, 1, 1)
            return
        self.matrix("router.gate", self.h, s.experts)
        if s.routed_hidden != self.h:
            self.matrix("router.latent_in", self.h, s.routed_hidden)
            self.matrix("router.latent_out", s.routed_hidden, self.h)
        projections("routed", s.routed_hidden, s.width, s.top_k, min(s.experts, self.tokens * s.top_k))
        if s.shared_width:
            projections("shared", self.h, s.shared_width, 1, 1)
            if s.shared_gate:
                self.matrix("router.shared_expert_gate", self.h, 1)

    def state(self, s: StateAttention) -> None:
        k, v = s.key_heads * s.key_dim, s.value_heads * s.value_dim
        qkv = 2 * k + v
        if s.kind is RegionKind.GDN:
            self.matrix("linear.in_proj_qkv", self.h, qkv)
            self.matrix("linear.in_proj_z", self.h, v)
            self.matrix("linear.in_proj_a", self.h, s.value_heads)
            self.matrix("linear.in_proj_b", self.h, s.value_heads)
        else:
            for name, width in (("q", k), ("k", k), ("v", v), ("b", s.value_heads), ("f_a", s.key_dim)):
                self.matrix(f"linear.{name}_proj", self.h, width)
            self.matrix("linear.f_b_proj", s.key_dim, s.value_heads * s.key_dim)
            if s.full_rank_gate:
                self.matrix("linear.g_proj", self.h, v)
            else:
                self.matrix("linear.g_a_proj", self.h, s.key_dim)
                self.matrix("linear.g_b_proj", s.key_dim, v)
        self.matrix("linear.out_proj", v, self.h)
        batch = self.work.sequences
        prior = self.work.context
        if s.convolution > 1:
            row = qkv * _native(self.p.native)
            weights = s.convolution * row
            history = min(prior, s.convolution - 1) * batch
            new = min(self.tokens, batch * (s.convolution - 1))
            self.terms.append(WorkTerm("causal_conv", self.p.native, 2 * self.tokens * qkv * s.convolution,
                                       weights + row * history, row * new))
        # K @ S, outer-product update and Q @ S. Speculative verify may commit k+1 candidate states.
        entries = v * s.key_dim
        state_dtype = self.work.state_dtype_override or s.state_dtype
        state = batch * entries * _native(state_dtype)
        self.terms.append(WorkTerm(
            "recurrent_state", state_dtype, 6 * self.tokens * entries,
            state if prior else 0, state * self.work.state_writes_per_step,
        ))

    def attention(self, s: Attention) -> None:
        h, n, batch, prefix = self.h, self.tokens, self.work.sequences, self.work.context
        q, k, v = s.heads, s.key_dim, s.value_dim
        if s.q_rank:
            self.matrix("attention.q_a_proj", h, s.q_rank)
            self.matrix("attention.q_b_proj", s.q_rank, q * k)
        else:
            self.matrix("attention.q_proj", h, q * k)
        if s.output_gate:
            self.matrix("attention.gate_proj", h, q * v)
        if s.out_rank:
            self.matrix("attention.o_a_proj", q * v // s.out_groups, s.out_rank,
                        repeats=s.out_groups, copies=s.out_groups)
            self.matrix("attention.o_b_proj", s.out_groups * s.out_rank, h)
        else:
            self.matrix("attention.o_proj", q * v, h)

        cache_heads, cache_k, cache_v = s.kv_heads, k, v
        if s.kv_rank:
            self.matrix("attention.kv_a_proj_with_mqa", h, s.kv_rank + s.rope_dim)
            # Absorbed MLA contracts each query and output against the latent cache.
            self.matrix("attention.kv_b_proj", s.kv_rank, q * (k - s.rope_dim + v))
            cache_heads, cache_k, cache_v = 1, s.kv_rank + s.rope_dim, 0
            k, v = cache_k, s.kv_rank
        elif s.kind in (RegionKind.MLA, RegionKind.SPARSE_MLA):
            self.matrix("attention.kv_proj", h, k)
            cache_heads, cache_v = 1, 0  # Shared K/V latent in the local window.
        else:
            self.matrix("attention.k_proj", h, s.kv_heads * k)
            self.matrix("attention.v_proj", h, s.kv_heads * v)

        q_lo, q_rem = divmod(n, batch)
        seq_groups: tuple[tuple[int, int], ...] = (
            ((batch - q_rem, prefix + q_lo), (q_rem, prefix + q_lo + 1))
            if q_rem
            else ((batch, prefix + q_lo),)
        )

        def pairs(limit: int = 0, stride: int = 1, *, completed: bool = False) -> int:
            # Each sequence advances from prefix by its query count (equal or balanced-ragged).
            def cumulative(length: int) -> int:
                if completed:
                    # A compressed key becomes visible only after its last source row.
                    length = max(0, length - stride + 1)
                full, tail = divmod(min(length, limit * stride) if limit else length, stride)
                capped = max(0, length - limit * stride) * limit if limit else 0
                return stride * full * (full + 1) // 2 + (full + 1) * tail + capped

            return sum(count * (cumulative(end) - cumulative(prefix)) for count, end in seq_groups)

        combined = s.kind in (RegionKind.MLA, RegionKind.SPARSE_MLA) and not s.kv_rank
        grouped = s.kind is RegionKind.QSA
        row = _cache_bytes(self.p.kv, cache_heads, cache_k, cache_v)
        if combined:
            query_pairs = pairs(s.window)
            # The current key is still on chip and occupies one slot of a causal window.
            reads, writes = batch * (min(prefix, s.window - 1) if s.window else prefix), n
            if s.compression:
                query_pairs += pairs(s.budget, s.compression, completed=True)
                for count, end in seq_groups:
                    compressed = (prefix if s.kv_owner else end) // s.compression
                    reads += count * (min(compressed, s.budget) if s.budget else compressed)
                    if s.kv_owner:
                        writes += count * (end // s.compression - compressed)
        elif grouped:
            # Select complete compressed groups plus every token in the incomplete tail.
            stride = s.compression

            def residual_pairs(length: int) -> int:
                cycles, tail = divmod(length, stride)
                return cycles * stride * (stride - 1) // 2 + tail * (tail + 1) // 2

            query_pairs = stride * pairs(s.budget // stride, stride, completed=True)
            query_pairs += sum(count * (residual_pairs(end) - residual_pairs(prefix)) for count, end in seq_groups)
            # Minimum distinct prefix set under maximal causal reuse, including the group-closing query.
            reads, writes = batch * min(prefix, s.budget + (prefix + 1) % stride - 1), n
        else:
            limit = s.budget or s.window
            query_pairs = pairs(limit)
            reads, writes = batch * (min(prefix, limit - 1) if limit else prefix), n
        self.terms.append(WorkTerm("kv_cache", self.p.kv, 0, reads * row, writes * row))
        if cache_v and self.p.kv in (CacheType.MX8, CacheType.INT8):
            mx = self.p.kv is CacheType.MX8
            self.terms.append(WorkTerm("value_channel_scales", "E8M0" if mx else "FP32", 0,
                                       cache_heads * cache_v * (1 if mx else 4)))
        self.terms.append(WorkTerm("query_key", _score_type(self.p.kv, self.p.native), 2 * q * k * query_pairs, 0))
        self.terms.append(WorkTerm("probability_value", self.p.native, 2 * q * v * query_pairs, 0))
        if s.budget and s.index_owner:
            if grouped:
                self.matrix("attention.indexer.index_qk_proj", h, (s.index_heads + 1) * s.index_dim)
            else:
                self.matrix("attention.indexer.q_proj", s.q_rank or h, s.index_heads * s.index_dim)
                if s.kv_owner:
                    self.matrix("attention.indexer.k_proj", h, s.index_dim)
            size = _cache_bytes(self.p.indexer, 1, s.index_dim, 0)

            def index_rows(length: int) -> int:
                return length // s.compression if combined or grouped else _ceil(length, s.compression)

            old = sum(count * index_rows(prefix if s.kv_owner else end) for count, end in seq_groups)
            fresh = sum(count * (index_rows(end) - index_rows(prefix if s.kv_owner else end)) for count, end in seq_groups)
            self.terms.append(WorkTerm("index_cache", self.p.indexer, 0, old * size, fresh * size))
            self.terms.append(WorkTerm("index_scores", _score_type(self.p.indexer, self.p.native),
                                       2 * s.index_heads * s.index_dim *
                                       pairs(stride=s.compression, completed=combined or grouped), 0))


def region_terms(hidden: int, group: LayerGroup, work: Workload) -> tuple[WorkTerm, ...]:
    region = _Region(hidden, group.precision, work)
    shape = group.shape
    if isinstance(shape, FeedForward):
        region.ffn(shape)
    elif isinstance(shape, StateAttention):
        region.state(shape)
    else:
        region.attention(shape)
    return tuple(region.terms)
