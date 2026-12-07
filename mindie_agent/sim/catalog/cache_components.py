# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Per-layer KV and recurrent cache footprints."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_wire import wire_integer
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.parallel import ParallelSpec, local_kv_heads

from .cache_format import cache_format, gqa_kv_formats, packed_row_parts
from .cache_index import (
    INDEX_INTERLEAVE_TOKENS,
    completed_rows,
    index_k_capacity_rows,
    index_k_owned_block_rows,
    index_k_ownership_rows,
    index_row_bytes,
)
from .cache_sizes import LINEAR_ATTENTION_KINDS as _LINEAR_ATTENTION_KINDS
from .cache_sizes import _ceil_div, exact_element_bytes, gbsa_cache_layout
from .cache_traits import kv_producer_dtype
from .context_parallel import dcp_indexer_sharded, layer_dcp_degree

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software

C8_SCALE_RESERVED_BYTES = 4


FP32_ELEMENT_BYTES = 4


BF16_ELEMENT_BYTES = 2


DEFAULT_CACHE_BLOCK_SIZE = 128


def block_round(rows: int, block_size: int) -> int:
    """Exact integer ceiling multiple of ``block_size`` (immune to float53 rounding)."""
    count = int(rows)
    block = int(block_size)
    if count <= 0:
        return 0
    if block <= 1:
        return count
    return ((count + block - 1) // block) * block


def kv_element_bytes(model: ModelSpec) -> float:
    """Declared KV row width in bytes; the quant plan owns the swap axis."""
    dtype = model.quant.value.kv_dtype if model.quant.present else ""
    return dtype_bytes(str(dtype or model.kv_dtype))


def cache_row_parts(
    model: ModelSpec,
    region: str,
    width: int,
    *,
    plan: Slot[LayerPlan] = EMPTY_SLOT,
    phase: str = "",
) -> tuple[int, int, int]:
    """Exact integer ``(payload_bytes, scale_bytes, padding_bytes)`` per row."""
    packed = packed_row_parts(model, region, width, plan=plan, phase=phase)
    if packed.present:
        return packed.value
    return cache_format(model, region, plan=plan, phase=phase).row_parts(int(width))


def cache_row_split(
    model: ModelSpec,
    region: str,
    width: int,
    *,
    plan: Slot[LayerPlan] = EMPTY_SLOT,
    phase: str = "",
) -> tuple[float, float]:
    """Return materialized data and allocated scale-plane bytes (including pad).

    Callers that need trailing alignment padding separated from numerical scales
    use ``cache_row_parts`` directly.
    """
    data, scales, padding = cache_row_parts(
        model, region, width, plan=plan, phase=phase,
    )
    return float(data), float(scales + padding)


def packed_region_row_bytes(
    model: ModelSpec,
    region: str,
    width: int,
    *,
    plan: Slot[LayerPlan] = EMPTY_SLOT,
    phase: str = "",
) -> int:
    """Physical row width for ``region``, honoring per-layer ABI and MQSMLA modes."""
    data, scales, padding = cache_row_parts(
        model, region, width, plan=plan, phase=phase,
    )
    return int(data + scales + padding)


def _context_shard_blocks(seq: int, block: int, cp: int) -> int:
    rows = max(0, int(seq))
    blk = max(1, int(block))
    if cp <= 1:
        return block_round(rows, blk)
    blocks = _ceil_div(rows, blk)
    return _ceil_div(blocks, int(cp)) * blk


def owned_token_rows(rows: int, owner_spans: Slot[Sequence[tuple[int, int]]], rank: int, *,
                     start: int = 0) -> Slot[int]:
    """Rows owned by ``rank`` from an explicit half-open token partition."""
    if not owner_spans.present:
        return EMPTY_SLOT
    spans = tuple((int(lo), int(hi)) for lo, hi in owner_spans.value)
    rank = int(rank)
    if not 0 <= rank < len(spans):
        raise ModelingError(f"cache_owner_rank_out_of_range:{rank}")
    rows = max(0, int(rows))
    begin = max(0, int(start))
    end = begin + rows
    covered = sum(max(0, min(end, hi) - max(begin, lo)) for lo, hi in spans)
    lo, hi = spans[rank]
    owned = int(max(0, min(end, hi) - max(begin, lo)))
    if rows > covered and rank == len(spans) - 1:
        owned += rows - covered
    return Slot.of(owned)


def _runtime_recover_ssm(runtime: Slot[Software]) -> bool:
    if not runtime.present:
        return False
    return runtime.value.recover_ssm or declared_field(runtime.value.metadata, "recover_ssm").value_or(False) is True


def _active_state_components(model: ModelSpec, plan: LayerPlan, parallel: ParallelSpec, *,
                             runtime: Slot[Software], sequence_tokens: int,
                             query_tokens: Slot[int], phase: str,
                             capacity_padded: bool) -> dict[str, float]:
    del sequence_tokens
    from mindie_agent.sim.catalog.speculative_state import (
        resolve_speculative_query_tokens,
        speculative_state_plan,
    )
    q = 1
    if query_tokens.present:
        q = query_tokens.value
    elif runtime.present:
        q = resolve_speculative_query_tokens(runtime.value, phase=phase)
    state = speculative_state_plan(
        Slot.of(model), plan, parallel, query_tokens=q,
        recover_ssm=_runtime_recover_ssm(runtime),
        capacity_padded=capacity_padded,
        runtime=runtime,
    )
    result = {"recurrent_state": state.recurrent_bytes,
              "conv_state": state.conv_bytes}
    if state.replay_bytes > 0:
        result["replay_records"] = state.replay_bytes
    if state.transient_bytes > 0:
        result["state_transient"] = state.transient_bytes
    return result


def _local_cache_rows(
    plan: LayerPlan,
    parallel: ParallelSpec,
    rows: int,
    *,
    cp: int,
    cp_stride: int,
    alloc_block: int,
    capacity_padded: bool,
    rank: Slot[int],
    owner_spans: Slot[Sequence[tuple[int, int]]],
    start: int = 0,
    ratio: int = 1,
) -> float:
    """Compute rank-local or aggregate rows keeping CP stride and page block distinct."""
    stride = max(1, int(cp_stride))
    page_blk = max(1, int(alloc_block))
    if rank.present:
        spans = (
            Slot.of(tuple((lo // ratio, hi // ratio) for lo, hi in owner_spans.value))
            if owner_spans.present and ratio > 1 else owner_spans
        )
        owned = owned_token_rows(rows, spans, rank.value, start=start)
        if owned.present:
            return float(block_round(owned.value, page_blk) if capacity_padded else owned.value)
        if cp <= 1:
            return float(block_round(rows, page_blk) if capacity_padded else rows)
        if rows <= 0:
            return 0.0
        from mindie_agent.sim.catalog.context_parallel import layer_dcp_factors, owned_positions
        pcp_f, tp_g, dp_w = layer_dcp_factors(plan, parallel)
        tp_dim = max(1, int(parallel.tp))
        pcp_dim = max(1, int(parallel.pcp))
        pp_dim = max(1, int(parallel.pp))
        dp_dim = max(1, int(parallel.dp))
        r_int = rank.value
        tp_i = r_int % tp_dim
        pcp_i = (r_int // tp_dim) % pcp_dim
        dp_i = (r_int // (tp_dim * pcp_dim * pp_dim)) % dp_dim
        if dp_w > 1:
            cp_rank = ((dp_i % dp_w) * (pcp_f * tp_g) + (pcp_i % pcp_f) * tp_g + (tp_i % tp_g)) % cp
        else:
            cp_rank = ((tp_i % tp_g) * pcp_f + (pcp_i % pcp_f)) % cp
        exact = owned_positions(start, start + rows - 1, cp, stride, cp_rank)
        return float(block_round(exact, page_blk) if capacity_padded else exact)
    if capacity_padded:
        if cp <= 1:
            return float(block_round(rows, page_blk))
        if rows <= 0:
            return 0.0
        if stride == page_blk and start == 0:
            return float(_context_shard_blocks(rows, page_blk, cp))
        from mindie_agent.sim.catalog.context_parallel import owned_positions
        worst = max(owned_positions(start, start + rows - 1, cp, stride, r) for r in range(cp))
        return float(block_round(worst, page_blk))
    return float(rows) if cp <= 1 else rows / cp


def _window_cache_span(seq: int, window: int, *, padded: bool, block: int) -> tuple[int, int]:
    """Sliding-window ``(start, rows)`` span using monotonic page-aligned allocation."""
    if not window or window <= 0:
        return 0, seq
    if seq <= 0:
        return 0, 0
    if padded and seq > window:
        blk = max(1, int(block))
        pages = min(_ceil_div(seq, blk), _ceil_div(window - 1, blk) + 1)
        end_page = (seq - 1) // blk
        start_page = max(0, end_page - pages + 1)
        return start_page * blk, pages * blk
    live = min(seq, window)
    return max(0, seq - live), live


def _gqa_layer_row_bytes(
    model: ModelSpec, plan: LayerPlan, tp: int, *, int8_fa3: bool, phase: str, runtime: Slot[Software] = EMPTY_SLOT,
) -> int:
    heads = local_kv_heads(plan.num_kv_heads, tp)
    k_dim = int(plan.head_dim)
    v_dim = int(plan.v_head_dim or k_dim)
    key_fmt, val_fmt, is_shared = gqa_kv_formats(model, plan=Slot.of(plan), phase=phase)
    if int8_fa3 or key_fmt.dtype == val_fmt.dtype == "int8":
        fields = runtime.value.metadata if runtime.present else ()
        from mindie_agent.sim.schema.stack import stack_runtime_policy

        stack = str(declared_field(fields, "stack_id").value_or("") or "")
        overrides = stack and stack_runtime_policy(stack).quantized_kv_producer_overrides
        role = str(declared_field(fields, "deployment_role").value_or("") or "") if overrides else ""
        native = model.quant.value.native_format if model.quant.present else model.activation_dtype
        producer_dtype = kv_producer_dtype("int8", native, is_mla=False, role=role)
        if producer_dtype != "int8":
            return exact_element_bytes(heads * (k_dim + v_dim), producer_dtype)
    if int8_fa3:
        return heads * (k_dim + v_dim + 2 * C8_SCALE_RESERVED_BYTES)
    if is_shared and k_dim == v_dim:
        return int(key_fmt.row_bytes(2 * heads * k_dim))
    return int(key_fmt.row_bytes(heads * k_dim) + val_fmt.row_bytes(heads * v_dim))


def producer_kv_head_range(plan: LayerPlan, parallel: ParallelSpec, tp_rank: int) -> tuple[int, int]:
    if plan.attention == "mla":
        return 0, 1
    heads = int(plan.num_kv_heads)
    width = local_kv_heads(heads, parallel.tp)
    start = tp_rank * heads // parallel.tp if heads < parallel.tp else min(heads, tp_rank * width)
    return start, min(heads, start + width)


def recurrent_checkpoint_bytes(model: ModelSpec, plans: Sequence[LayerPlan], parallel: ParallelSpec) -> int:
    return math.ceil(sum(
        layer_cache_components(model, plan, parallel, 0)[component]
        for plan in plans if plan.attention in _LINEAR_ATTENTION_KINDS
        for component in ("recurrent_state", "conv_state")
    ))


class _LocalRows(Protocol):
    def __call__(self, rows: int, stride: int = INDEX_INTERLEAVE_TOKENS, *,
                 start: int = 0, ratio: int = 1) -> float: ...


def _add_index_components(
    result: dict[str, float], model: ModelSpec, plan: LayerPlan, parallel: ParallelSpec, seq: int, *,
    cp: int, interleave: int, page_block: int, int8_fa3: bool, local_rows: _LocalRows,
    runtime: Slot[Software], phase: str, rank: Slot[int], owner_spans: Slot[Sequence[tuple[int, int]]], capacity_padded: bool,
) -> None:
    index_ratio = max(1, plan.compress_ratio, plan.index_kpool)
    index_rows = completed_rows(seq, index_ratio)
    rows: float = index_rows
    index_block = max(1, page_block // index_ratio)
    if dcp_indexer_sharded(model, runtime) and cp > 1:
        rows = local_rows(index_rows, max(1, interleave // index_ratio), ratio=index_ratio)
    elif parallel.cp_plan == "dsa_cp" and cp > 1:
        if rank.present:
            cp_rank = (rank.value % max(1, int(cp))
                       if owner_spans.present else rank.value)
            if not 0 <= cp_rank < cp:
                raise ModelingError(f"cache_owner_rank_out_of_range:{rank}")
            rows = (
                index_k_owned_block_rows(index_rows, cp, index_ratio)[cp_rank]
                if capacity_padded else
                index_k_ownership_rows(index_rows, cp, index_ratio)[cp_rank]
            )
        else:
            rows = index_k_capacity_rows(index_rows, cp, index_ratio) if capacity_padded else rows / cp
    elif cp <= 1:
        rows = local_rows(index_rows, max(1, interleave // index_ratio), ratio=index_ratio)
    elif capacity_padded:
        rows = float(block_round(index_rows, index_block))
    if int8_fa3:
        result["index_k"] = rows * (plan.index_dim + C8_SCALE_RESERVED_BYTES)
    else:
        result["index_k"] = rows * index_row_bytes(
            model, plan.index_dim, plan=Slot.of(plan), phase=phase or "",
        )
    if plan.index_kpool > 1 and seq:
        if plan.attention == "gqa":
            ring_rows = 2 * plan.index_kpool if capacity_padded else min(seq, 2 * plan.index_kpool)
            result["index_pool_tail"] = ring_rows * plan.index_dim * BF16_ELEMENT_BYTES
        else:
            from .speculative_state import resolve_speculative_proposals

            caller = declared_field(model.metadata, "native_keypool_caller")
            record = caller.value_or(False)
            declared = wire_integer(record.get("tail_capacity", 0), "cache_tail_capacity_invalid") if isinstance(record, dict) else 0
            proposals = resolve_speculative_proposals(runtime.value) if runtime.present else 0
            capacity = max(declared, plan.index_kpool + proposals)
            rows = capacity if capacity_padded else min(seq, capacity)
            result["index_pool_tail"] = rows * 2 * plan.index_dim * FP32_ELEMENT_BYTES
    if plan.index_input == "hidden" and plan.compress_ratio and seq:
        idx_state_rows = (
            plan.compressor_state_rows if capacity_padded
            else min(seq, plan.compressor_state_rows)
        )
        result["index_compressor_state"] = (
            idx_state_rows
            * 2 * plan.compressor_width * plan.index_dim * FP32_ELEMENT_BYTES
        )


def _add_mla_components(
    result: dict[str, float], model: ModelSpec, plan: LayerPlan, seq: int, *,
    local_rows: _LocalRows, phase: str, page_block: int,
    interleave: int, capacity_padded: bool,
) -> None:
    if plan.cache_kind == "dense":
        start, rows = _window_cache_span(seq, plan.window, padded=capacity_padded, block=page_block)
        result["mla_kv"] = local_rows(rows, start=start) * _packed_mla_row_bytes(
            model, plan, phase=phase,
        )
    else:
        if plan.window:
            result["window"] = local_rows(
                min(seq, plan.window), start=max(0, seq - min(seq, plan.window))) * packed_region_row_bytes(
                model, "window", plan.cache_row_elements, plan=Slot.of(plan), phase=phase)
        if plan.owns_long_kv:
            ratio = max(1, plan.compress_ratio)
            compressed = local_rows(completed_rows(seq, plan.compress_ratio),
                                    max(1, interleave // ratio), ratio=ratio)
            result["compressed_kv"] = compressed * packed_region_row_bytes(
                model, "compressed_kv", plan.cache_row_elements, plan=Slot.of(plan), phase=phase)
            if plan.compressor_state_rows and seq:
                rows = plan.compressor_state_rows if capacity_padded else min(seq, plan.compressor_state_rows)
                result["compressor_state"] = rows * 2 * plan.compressor_width * plan.head_dim * FP32_ELEMENT_BYTES


def layer_cache_components(model: ModelSpec, plan: LayerPlan, parallel: ParallelSpec,
                           sequence_tokens: int, *, capacity_padded: bool = True,
                           interleave: int = INDEX_INTERLEAVE_TOKENS,
                           block_size: Slot[int] = EMPTY_SLOT,
                           rank: Slot[int] = EMPTY_SLOT, owner_spans: Slot[Sequence[tuple[int, int]]] = EMPTY_SLOT,
                           runtime: Slot[Software] = EMPTY_SLOT, query_tokens: Slot[int] = EMPTY_SLOT,
                           phase: str = "decode") -> dict[str, float]:
    seq = max(0, int(sequence_tokens))
    int8_fa3 = runtime.present and gbsa_cache_layout(runtime.value) == "int8_fa3"
    tp = parallel.tp
    cp = layer_dcp_degree(plan, parallel)
    page_block = int(
        block_size.value if block_size.present
        else ((runtime.value.kv_block_size if runtime.present else interleave) or interleave)  # ALLOWED_REFLECT: runtime or catalog view
    )
    result: dict[str, float] = {}

    def local_rows(rows: int, stride: int = interleave, *, start: int = 0, ratio: int = 1) -> float:
        alloc_blk = max(1, page_block // max(1, ratio))
        return _local_cache_rows(
            plan, parallel, rows, cp=cp, cp_stride=stride, alloc_block=alloc_blk,
            capacity_padded=capacity_padded, rank=rank, owner_spans=owner_spans,
            start=start, ratio=ratio,
        )

    if plan.attention in _LINEAR_ATTENTION_KINDS:
        if runtime.present or query_tokens.present:
            result = _active_state_components(
                model, plan, parallel, runtime=runtime,
                sequence_tokens=seq, query_tokens=query_tokens, phase=phase,
                capacity_padded=capacity_padded)
        else:
            pcp = max(1, int(parallel.pcp or 1))
            shards = tp * (pcp if plan.attention == "kda" else 1)
            result["recurrent_state"] = float(exact_element_bytes(
                _ceil_div(int(plan.recurrent_state_elements), shards),
                str(plan.recurrent_state_dtype),
            ))
            result["conv_state"] = float(exact_element_bytes(
                _ceil_div(int(plan.conv_state_elements), shards),
                str(plan.conv_state_dtype),
            ))
        if plan.engram and seq > 0:
            from mindie_agent.sim.catalog.qwen4_components import (
                is_qwen4_exp_ple,
                ple_conv_state_bytes,
            )
            if is_qwen4_exp_ple(model.engram):
                result["ple_conv_state"] = ple_conv_state_bytes(
                    model, runtime,
                    query_tokens=query_tokens,
                )
        return result
    if plan.attention == "unmodeled" or plan.cache_kind == "none":
        return result
    if plan.attention in {"gqa", "projection_only"}:
        if not 0 <= plan.kv_owner_layer_id < plan.index:
            start, rows = _window_cache_span(seq, plan.window, padded=capacity_padded, block=page_block)
            row_bytes = _gqa_layer_row_bytes(
                model, plan, tp, int8_fa3=int8_fa3, phase=phase, runtime=runtime,
            )
            result["gqa_kv"] = local_rows(rows, start=start) * row_bytes
    elif plan.attention != "mla":
        raise ModelingError(f"cache_attention_unknown:{plan.attention}")
    else:
        _add_mla_components(
            result, model, plan, seq, local_rows=local_rows, phase=phase,
            page_block=page_block, interleave=interleave, capacity_padded=capacity_padded,
        )
    if plan.engram and seq > 0:
        from mindie_agent.sim.catalog.qwen4_components import is_qwen4_exp_ple, ple_conv_state_bytes
        if is_qwen4_exp_ple(model.engram):
            result["ple_conv_state"] = ple_conv_state_bytes(
                model, runtime,
                query_tokens=query_tokens,
            )
    if plan.owns_index_k:
        _add_index_components(
            result, model, plan, parallel, seq, cp=cp, interleave=interleave, page_block=page_block,
            int8_fa3=int8_fa3, local_rows=local_rows, runtime=runtime, phase=phase, rank=rank,
            owner_spans=owner_spans, capacity_padded=capacity_padded,
        )
    return result


def layer_stage_map(
    model: ModelSpec, parallel: ParallelSpec, layer_counts: tuple[int, ...] = (),
) -> tuple[int, ...]:
    """Resolved physical PP stage for every declared layer."""
    pp = max(1, int(parallel.pp))
    layers = max(1, int(model.layers or len(
        model.layer_plans)))
    if layer_counts:
        if len(layer_counts) != pp or sum(layer_counts) != layers:
            raise ModelingError(
                f"pp_partition_layers:{sum(layer_counts)}!={layers}")
        return tuple(
            stage for stage, count in enumerate(layer_counts) for _ in range(count))
    if pp == 1:
        return (0,) * layers
    return tuple(min(pp - 1, index * pp // layers)
                 for index in range(layers))


def uses_inherited_draft_cache(model: ModelSpec, draft_kind: str) -> bool:
    """True when MTP draft KV/index/pool storage follows declared LayerPlans."""
    if draft_kind != "mtp" or not model.auxiliary.present:  # ALLOWED_REFLECT: runtime or catalog view
        return False
    if declared_field(model.metadata, "cache_allocator").value_or("") == "paired_sfa":  # ALLOWED_REFLECT: runtime or catalog view
        return False
    return any(
        layer.window > 0 or layer.compress_ratio > 0 or layer.owns_index_k
        for layer in model.layer_plans
    )


def _packed_mla_row_parts(
    model: ModelSpec, plan: LayerPlan, *, phase: str = "",
) -> Slot[tuple[int, int]]:
    """Delegate packed MLA row split ``(payload, scales)`` to canonical ``cache_format``.

    Returns an empty slot when the format carries no scales or carries explicit
    trailing alignment padding so ``cache.cache_component_parts`` preserves
    separate padding accounting.
    """
    from mindie_agent.sim.catalog.cache_format import cache_format

    width = int(plan.cache_row_elements or 0)
    if width <= 0:
        return EMPTY_SLOT
    fmt = cache_format(model, "mla_kv", plan=Slot.of(plan), phase=phase)
    payload, scales, padding = fmt.row_parts(width)
    if scales <= 0 or padding > 0:
        return EMPTY_SLOT
    return Slot.of((int(payload), int(scales)))


def _packed_mla_row_bytes(
    model: ModelSpec, plan: LayerPlan, *, phase: str = "",
) -> int:
    """Physical MLA row width from the declared per-layer cache representation."""
    parts = _packed_mla_row_parts(model, plan, phase=phase)
    if parts.present:
        return sum(parts.value)
    return int(packed_region_row_bytes(
        model, "mla_kv", int(plan.cache_row_elements), plan=Slot.of(plan), phase=phase,
    ))
