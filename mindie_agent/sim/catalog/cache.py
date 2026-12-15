# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compressed-cache, window, candidate and state geometry for catalog models.

[Role]
  Compute exact completed compressed rows, local-window rows, sparse candidate
  validity, TopK selection reads, C2 parity across chunks, owner-shared long
  KV/index storage, independent pool page pitches and per-rank per-request
  cache/state bytes.

[Invariants]
  * Completed rows are ``floor(committed_tokens / ratio)``; an odd residual
    remains in state across chunk boundaries instead of being rounded up.
  * Candidate block IDs expand to real valid rows; the final partial block is
    kept and block 0 is not silently treated as an extra candidate block.
  * Unique producer storage is counted once; every consumer still pays its own
    logical read.  Sharing is not a network collective by itself.
  * A DSA-CP index-K cache is owned in whole interleave blocks via
    ``cache_index``; per-rank rows sum strictly to total valid rows.
  * SWA windows saturate at the configured window while still receiving new
    rows.  A fixed C2 ring keeps capacity but updates contents.
  * KDA/GDN recurrent matrices are heads*Dk*Dv FP32 endpoints; convolution
    history is a separate bounded BF16 ring.  Neither grows per past token.
  * KV-head replication uses at least one local head.

[Timeouts & Locks]
  Pure integer/float arithmetic bounded by layer count.

[Side-Effect Policy]
  No filesystem/network/global mutation.
"""
from __future__ import annotations

from mindie_agent.sim.catalog.cache_format import gqa_kv_formats
from mindie_agent.sim.catalog.cache_index import (
    INDEX_INTERLEAVE_TOKENS,
    IndexReadCost,
    candidate_valid_rows,
    completed_rows,
    index_element_bytes,
    index_k_block_rows,
    index_k_capacity_rows,
    index_k_owned_block_rows,
    index_k_ownership_rows,
    index_k_store_rows,
    index_row_bytes,
    index_row_parts,
    index_scale_bytes,
    index_selection_cost,
    new_completed_rows,
    window_rows,
)
from mindie_agent.sim.catalog.cache_pools import (
    _draft_is_dcp_sharded,
    _draft_row_bytes_int,
    gbsa_cache_layout,
    request_pool_page_pitches,
    separate_pool_page_pitches,
    target_mla_page_bytes,
)
from mindie_agent.sim.catalog.context_parallel import (
    cp_interleave,
    cp_plan_kind,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.parallel import local_kv_heads as local_kv_heads
from mindie_agent.sim.schema.runtime_contracts import Software

from .cache_components import (
    BF16_ELEMENT_BYTES as BF16_ELEMENT_BYTES,
)
from .cache_components import (
    C8_SCALE_RESERVED_BYTES as C8_SCALE_RESERVED_BYTES,
)
from .cache_components import (
    DEFAULT_CACHE_BLOCK_SIZE as DEFAULT_CACHE_BLOCK_SIZE,
)
from .cache_components import (
    FP32_ELEMENT_BYTES as FP32_ELEMENT_BYTES,
)
from .cache_components import (
    _active_state_components as _active_state_components,
)
from .cache_components import (
    _context_shard_blocks,
)
from .cache_components import (
    _gqa_layer_row_bytes as _gqa_layer_row_bytes,
)
from .cache_components import (
    _local_cache_rows as _local_cache_rows,
)
from .cache_components import (
    _packed_mla_row_bytes as _packed_mla_row_bytes,
)
from .cache_components import (
    _packed_mla_row_parts as _packed_mla_row_parts,
)
from .cache_components import (
    _runtime_recover_ssm as _runtime_recover_ssm,
)
from .cache_components import (
    _window_cache_span as _window_cache_span,
)
from .cache_components import (
    block_round as block_round,
)
from .cache_components import (
    cache_row_parts as cache_row_parts,
)
from .cache_components import (
    cache_row_split as cache_row_split,
)
from .cache_components import (
    kv_element_bytes as kv_element_bytes,
)
from .cache_components import (
    layer_cache_components as layer_cache_components,
)
from .cache_components import (
    layer_stage_map as layer_stage_map,
)
from .cache_components import (
    owned_token_rows as owned_token_rows,
)
from .cache_components import (
    packed_region_row_bytes as packed_region_row_bytes,
)
from .cache_components import (
    uses_inherited_draft_cache as uses_inherited_draft_cache,
)


#: Reserved per-row scale/alignment bytes for INT8 FA3 C8 GQA/index rows.
def cache_component_parts(
    model: ModelSpec,
    plan: LayerPlan,
    parallel: ParallelSpec,
    component: str,
    total: float,
    *,
    phase: str = "",
) -> tuple[float, float, float]:
    """Decompose one ``layer_cache_components`` total into ``(payload, scale, padding)``."""
    total = float(total)
    if total <= 0.0:
        return 0.0, 0.0, 0.0
    if component in {"mla_kv", "window", "compressed_kv"}:
        packed_parts = (
            _packed_mla_row_parts(model, plan, phase=phase)
            if component == "mla_kv" else EMPTY_SLOT
        )
        if packed_parts.present:
            data_bytes, scale_bytes = packed_parts.value
            payload, scale, padding = float(data_bytes), float(scale_bytes), 0.0
        else:
            p_b, s_b, pad_b = cache_row_parts(
                model, component, plan.cache_row_elements, plan=Slot.of(plan), phase=phase,
            )
            payload, scale, padding = float(p_b), float(s_b), float(pad_b)
    elif component == "gqa_kv":
        heads = local_kv_heads(plan.num_kv_heads, parallel.tp)
        k_dim = int(plan.head_dim)
        v_dim = int(plan.v_head_dim or k_dim)
        key_fmt, val_fmt, is_shared = gqa_kv_formats(model, plan=Slot.of(plan), phase=phase)
        if is_shared and k_dim == v_dim:
            p_b, s_b, pad_b = cache_row_parts(
                model, "gqa_kv", 2 * heads * k_dim, plan=Slot.of(plan), phase=phase,
            )
            payload, scale, padding = float(p_b), float(s_b), float(pad_b)
        else:
            kp, ks, kpad = key_fmt.row_parts(heads * k_dim)
            vp, vs, vpad = val_fmt.row_parts(heads * v_dim)
            payload, scale, padding = float(kp + vp), float(ks + vs), float(kpad + vpad)
    elif component == "index_k":
        p_b, s_b, pad_b = index_row_parts(model, plan.index_dim, plan=Slot.of(plan), phase=phase)
        payload, scale, padding = float(p_b), float(s_b), float(pad_b)
    else:
        return total, 0.0, 0.0
    row_total = payload + scale + padding
    if row_total <= 0.0:
        return total, 0.0, 0.0
    return (
        total * (payload / row_total),
        total * (scale / row_total),
        total * (padding / row_total),
    )


def cache_component_split(
    model: ModelSpec, plan: LayerPlan, parallel: ParallelSpec, component: str, total: float,
    *, phase: str = "",
) -> tuple[float, float]:
    """Decompose one ``layer_cache_components`` value into ``(payload, scale+pad)``."""
    payload, scale, padding = cache_component_parts(
        model, plan, parallel, component, total, phase=phase,
    )
    return payload, scale + padding


def layer_cache_decomposition(
    model: ModelSpec, plan: LayerPlan, parallel: ParallelSpec, sequence_tokens: int, *,
    capacity_padded: bool = True, interleave: int = INDEX_INTERLEAVE_TOKENS,
    phase: str = "decode",
) -> dict[str, dict[str, float]]:
    """Per-component payload/scale/padding decomposition for one layer's cache."""
    components = layer_cache_components(
        model, plan, parallel, sequence_tokens,
        capacity_padded=capacity_padded, interleave=interleave, phase=phase,
    )
    result: dict[str, dict[str, float]] = {}
    for name, value in components.items():
        payload, scale, padding = cache_component_parts(
            model, plan, parallel, name, value, phase=phase,
        )
        result[name] = {
            "total": float(value),
            "payload": float(payload),
            "scale": float(scale),
            "padding": float(padding),
        }
    return result


def stage_cache_components(
    model: ModelSpec, parallel: ParallelSpec, sequence_tokens: int,
    *, capacity_padded: bool = True, draft_kind: str = "",
    interleave: int = INDEX_INTERLEAVE_TOKENS, block_size: Slot[int] = EMPTY_SLOT,
    runtime: Slot[Software] = EMPTY_SLOT, query_tokens: Slot[int] = EMPTY_SLOT, phase: str = "decode",
) -> list[dict[str, float]]:
    pp = max(1, parallel.pp)
    stages: list[dict[str, float]] = [{} for _ in range(pp)]
    software = runtime.value if runtime.present else None
    stage_map = layer_stage_map(
        model, parallel, software.pp_layer_partition.value_or(()) if software is not None else (),
    )
    for plan in model.layer_plans:
        stage = stage_map[plan.index] if plan.index < len(stage_map) else pp - 1
        for key, value in layer_cache_components(
            model, plan, parallel, sequence_tokens,
            capacity_padded=capacity_padded, interleave=interleave,
            block_size=block_size, runtime=Slot.of(software) if software is not None else EMPTY_SLOT,
            query_tokens=query_tokens, phase=phase,
        ).items():
            stages[stage][key] = stages[stage].get(key, 0.0) + value
    if draft_kind and model.auxiliary.present:
        from mindie_agent.sim.catalog.draft import optional_draft_spec
        from mindie_agent.sim.catalog.draft_spec import effective_draft_context_cap
        draft = optional_draft_spec(model, draft_kind)
        draft_seq = max(0, int(sequence_tokens))
        draft_cap_val = software.speculative_input.draft_max_model_len if software is not None else 0
        draft_cap = effective_draft_context_cap(
            draft, (("draft_max_model_len", draft_cap_val),) if draft_cap_val > 0 else (),
        )
        if draft_cap > 0:
            draft_seq = min(draft_seq, draft_cap)
        if uses_inherited_draft_cache(model, draft_kind):
            from mindie_agent.sim.catalog.cache_draft import draft_cache_components
            draft_values = draft_cache_components(
                model, parallel, draft_kind=draft_kind,
                sequence_tokens=draft_seq, capacity_padded=capacity_padded,
                runtime=Slot.of(software) if software is not None else EMPTY_SLOT,
                query_tokens=query_tokens, phase=phase,
            )
            stages[-1]["draft_kv"] = stages[-1].get("draft_kv", 0.0) + float(
                draft_values["draft_kv"])
            if draft_values.get("draft_state", 0.0) > 0.0:
                stages[-1]["draft_state"] = stages[-1].get(
                    "draft_state", 0.0) + float(draft_values["draft_state"])
        else:
            row_bytes = _draft_row_bytes_int(model, draft, tp=parallel.tp)
            default_block = (software.kv_block_size if software is not None else interleave) or interleave
            block = max(1, block_size.value_or(default_block))
            draft_sharded = _draft_is_dcp_sharded(
                model, parallel, draft_kind,
                dcp=int(parallel.cp or 1),
                draft_page=block * row_bytes,
            )
            draft_cp = int(parallel.cp) if draft_sharded else 1
            seq_rows = (
                _context_shard_blocks(draft_seq, block, draft_cp) if capacity_padded
                else draft_seq / draft_cp
            )
            stages[-1]["draft_kv"] = stages[-1].get("draft_kv", 0.0) + float(
                seq_rows * row_bytes * draft.layers
            )
    return stages


def _stage_size(stage: tuple[int, float]) -> float:
    return stage[1]


def request_cache_breakdown(
    model: ModelSpec, parallel: ParallelSpec, sequence_tokens: int,
    *, draft_kind: str = "", interleave: Slot[int] = EMPTY_SLOT,
    runtime: Slot[Software] = EMPTY_SLOT, query_tokens: Slot[int] = EMPTY_SLOT, phase: str = "decode",
) -> JsonObject:
    software = runtime.value if runtime.present else None
    default_block = software.kv_block_size if software is not None else INDEX_INTERLEAVE_TOKENS
    block_size = interleave.value_or(default_block or INDEX_INTERLEAVE_TOKENS)
    cp_stride = interleave.value if interleave.present else (
        cp_interleave(Slot.of(software)) if software is not None else block_size
    )
    stages = stage_cache_components(
        model, parallel, sequence_tokens, draft_kind=draft_kind,
        interleave=cp_stride, block_size=Slot.of(block_size),
        runtime=runtime, query_tokens=query_tokens, phase=phase,
    )
    totals: dict[str, float] = {}
    for stage in stages:
        for key, value in stage.items():
            totals[key] = totals.get(key, 0.0) + value
    stage_bytes = [float(sum(stage.values())) for stage in stages]
    from mindie_agent.sim.catalog.qwen4_exp import qwen4_exp_pool_breakdown
    qwen4_pool = qwen4_exp_pool_breakdown(
        model, parallel, sequence_tokens, runtime=Slot.of(software) if software is not None else EMPTY_SLOT, query_tokens=query_tokens,
    )
    largest_stage = max(enumerate(stage_bytes), key=_stage_size, default=(0, 0.0))[0]
    out: JsonObject = {
        "sequence_tokens": int(sequence_tokens),
        "by_component": {key: value for key, value in totals.items()},
        "stage_bytes": [*stage_bytes],
        "total_bytes": float(sum(stage_bytes)),
        "max_stage_bytes": float(max(stage_bytes) if stage_bytes else 0),
        "largest_stage": largest_stage,
    }
    if qwen4_pool.present:
        out["qwen4_exp_pool"] = qwen4_pool.value
    pool_page_pitches = request_pool_page_pitches(
        model, parallel, block_size=block_size, draft_kind=draft_kind,
        dcp=parallel.cp, runtime=Slot.of(software) if software is not None else EMPTY_SLOT,
    )
    if pool_page_pitches.present:
        out["pool_page_pitches"] = pool_page_pitches.value
    return out


def cache_bytes_per_token_estimate(
    model: ModelSpec, parallel: ParallelSpec, sequence_tokens: int,
    *, draft_kind: str = "", interleave: int = INDEX_INTERLEAVE_TOKENS,
) -> tuple[float, float]:
    """(max-stage cache bytes per token, total cache bytes at sequence)."""
    seq = max(1, int(sequence_tokens))
    stages = stage_cache_components(
        model, parallel, seq, draft_kind=draft_kind, interleave=interleave,
    )
    stage_bytes = [float(sum(stage.values())) for stage in stages]
    total = float(sum(stage_bytes))
    return (max(stage_bytes) / seq if stage_bytes else 0.0), total


__all__ = [
    "INDEX_INTERLEAVE_TOKENS",
    "IndexReadCost", "completed_rows", "new_completed_rows", "window_rows",
    "candidate_valid_rows", "block_round", "index_element_bytes",
    "index_k_block_rows", "index_k_capacity_rows", "index_k_owned_block_rows",
    "index_k_ownership_rows", "index_k_store_rows",
    "index_row_bytes", "index_row_parts", "index_scale_bytes", "kv_element_bytes",
    "local_kv_heads", "cp_plan_kind",
    "index_selection_cost", "cache_row_parts", "cache_row_split",
    "packed_region_row_bytes",
    "cache_component_parts", "cache_component_split", "layer_cache_components",
    "layer_cache_decomposition", "layer_stage_map", "stage_cache_components",
    "request_cache_breakdown",
    "gbsa_cache_layout", "target_mla_page_bytes", "separate_pool_page_pitches",
    "request_pool_page_pitches",
    "cache_bytes_per_token_estimate",
]
