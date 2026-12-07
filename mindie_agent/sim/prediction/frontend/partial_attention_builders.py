# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit projection-only and shared-KV attention graphs."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from math import ceil
from typing import TYPE_CHECKING

from mindie_agent.sim.catalog.attention_common import AttentionResult, _allreduce, comm_op
from mindie_agent.sim.catalog.cache import local_kv_heads
from mindie_agent.sim.catalog.cache_format import gqa_kv_formats
from mindie_agent.sim.catalog.context_parallel import (
    DEFAULT_CP_INTERLEAVE,
    layer_dcp_degree,
    owned_positions,
)
from mindie_agent.sim.catalog.ops import barrier_op, cache_store_op, gemm_op
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.ir.window_lag import (
    LogicalRegionTransfer,
    MemoryPoolTier,
    TransferOffloadSemantics,
    TransferPlaneKind,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

if TYPE_CHECKING:
    from typing import Protocol

    from mindie_agent.sim.catalog.cache_format import CacheFormat
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.prediction.operators.attention.leaf import AttentionPolicy
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _CacheIds(Protocol):
        def __contains__(self, layer: int, /) -> bool: ...

        def __getitem__(self, layer: int, /) -> str: ...

    _AttentionOption = (
        JsonValue | None | ModelSpec | ParallelSpec | QuantSpec | Software | AttentionPolicy | Hardware
        | _CacheIds | Mapping[int, Sequence[RequestView]] | Callable[[int], int]
    )


_MX_SCALE_GROUP_SIZE = 32


_MX_V_SCALE_TOKEN_GROUP = 32


_MX_SCALE_DTYPES = frozenset({"fp8_e8m0", "e8m0"})


_FP8_E4M3_DTYPES = frozenset({"fp8_e4m3", "mxfp8"})


def _is_mxfp8_fmt(fmt: CacheFormat | None) -> bool:
    if fmt is None:
        return False
    return (
        str(fmt.dtype or "").strip().lower() in _FP8_E4M3_DTYPES
        and int(fmt.group_size or 0) == _MX_SCALE_GROUP_SIZE
        and str(fmt.scale_dtype or "").strip().lower() in _MX_SCALE_DTYPES
        and int(fmt.suffix_elements or 0) == 0
        and int(fmt.packed_elements or 1) == 1
    )


def _gqa_kv_row_bytes(
    model: ModelSpec | None, plan: LayerPlan, kv_heads: int, v_dim: int, quant: QuantSpec, mode: str,
) -> float:
    """Resolve physical per-token GQA KV cache row bytes matching the cache producer."""
    if model is not None:
        key_fmt, value_fmt, shared_format = gqa_kv_formats(model, plan=Slot.of(plan), phase=mode)
        if shared_format:
            return float(key_fmt.row_bytes(kv_heads * (plan.head_dim + v_dim)))
        return float(
            key_fmt.row_bytes(kv_heads * plan.head_dim)
            + value_fmt.row_bytes(kv_heads * v_dim)
        )
    return float(kv_heads * (plan.head_dim + v_dim) * dtype_bytes(quant.kv_dtype))


def _gqa_kv_transfer_bytes(
    model: ModelSpec | None, plan: LayerPlan, kv_heads: int, v_dim: int, quant: QuantSpec, mode: str, tokens: int,
) -> float:
    """Physical bytes for ``tokens`` of GQA KV cache, preserving MXFP8 V token-group scales."""
    if tokens <= 0:
        return 0.0
    if model is not None:
        key_fmt, value_fmt, _shared = gqa_kv_formats(model, plan=Slot.of(plan), phase=mode)
        if _is_mxfp8_fmt(key_fmt) and _is_mxfp8_fmt(value_fmt):
            k_scale_groups = -(-plan.head_dim // _MX_SCALE_GROUP_SIZE)
            v_scale_groups = -(-tokens // _MX_V_SCALE_TOKEN_GROUP)
            return float(
                tokens * kv_heads * (plan.head_dim + v_dim + k_scale_groups)
                + v_scale_groups * kv_heads * v_dim
            )
    return float(tokens) * _gqa_kv_row_bytes(model, plan, kv_heads, v_dim, quant, mode)


def _max_dcp_rank_tokens(
    ranges: Sequence[tuple[int, int]], dcp: int, parallel: ParallelSpec, *,
    rank_candidates: Sequence[int] | None = None, interleave: int | None = None,
) -> int:
    """Rank-exact (when ``rank_candidates`` is given) or heaviest-rank owned KV row count."""
    if dcp <= 1:
        return sum(hi - lo + 1 for lo, hi in ranges if hi >= lo)
    eff_interleave = max(
        1,
        int(interleave)
        if interleave is not None
        else int(DEFAULT_CP_INTERLEAVE or DEFAULT_CP_INTERLEAVE),
    )
    ranks = (
        tuple(int(r) for r in rank_candidates if 0 <= int(r) < dcp)
        if rank_candidates is not None else tuple(range(dcp))
    )
    return max(
        (sum(owned_positions(lo, hi, dcp, eff_interleave, rank) for lo, hi in ranges if hi >= lo)
         for rank in ranks),
        default=0,
    )


def shared_kv_input(
    *, prefix: str, plan: LayerPlan, stage: int, views: Sequence[RequestView],
    cache_ids: _CacheIds, stage_of: Callable[[int], int], parallel: ParallelSpec,
    quant: QuantSpec, mode: str, model: ModelSpec | None = None,
    rank_candidates: Sequence[int] | None = None, cp_interleave_size: int | None = None,
) -> tuple[list[OpSpec], str]:
    owner = plan.kv_owner_layer_id
    if owner not in cache_ids:
        raise ModelingError(f"shared_kv_producer_missing:{plan.index}:{owner}")
    ready = cache_ids[owner]
    source_stage = stage_of(owner)
    if source_stage == stage:
        return [], ready
    v_dim = plan.v_head_dim or plan.head_dim
    kv_heads = local_kv_heads(plan.num_kv_heads, parallel.tp)
    dcp = max(1, layer_dcp_degree(plan, parallel))
    kv_tokens = sum(view.kv_len for view in views)
    rank_tokens = _max_dcp_rank_tokens(
        tuple((0, view.kv_len - 1) for view in views if view.kv_len > 0),
        dcp, parallel, rank_candidates=rank_candidates, interleave=cp_interleave_size,
    )
    owner_plans = (model.layer_plans if model is not None else ()) if model is not None else ()
    owner_plan = owner_plans[owner] if 0 <= owner < len(owner_plans) else plan
    volume = _gqa_kv_transfer_bytes(model, owner_plan, kv_heads, v_dim, quant, mode, rank_tokens)
    payload_dtype = (
        gqa_kv_formats(model, plan=Slot.of(owner_plan), phase=mode)[0].dtype
        if model is not None else quant.kv_dtype
    )
    op = comm_op(
        op_id=prefix + ".shared_kv_transfer", deps=(ready,), stage=stage, layer=plan.index,
        requests=tuple(view.request_id for view in views), family="cache_transfer",
        phase=mode, recipe="shared_kv_transfer", link_bytes=volume,
        dtype=payload_dtype,
        shape=(kv_tokens, kv_heads, plan.head_dim + v_dim),
    )
    op = op.with_sharding(replace(
        op.sharding, group_axis=Slot.of(AxisName("pp")), comm_axis=Slot.of(AxisName("pp")),
        source_stage=Slot.of(source_stage), destination_stage=Slot.of(stage),
    )).with_execution(replace(
        op.execution, attention=replace(op.execution.attention, v_head_dim=Slot.of(v_dim)),
    ))
    if volume > 0:
        op = op.with_semantics(TransferOffloadSemantics(logical_transfer=LogicalRegionTransfer(
            TransferPlaneKind.KV_CACHE, MemoryPoolTier.HBM, MemoryPoolTier.HBM, ceil(volume), 0, 0,
        )))
    return [op], op.op_id


def unmodeled(
    *, prefix: str, deps: str, stage: int, plan: LayerPlan, views: Sequence[RequestView],
    mode: str, **_: _AttentionOption,
) -> AttentionResult:
    marker = barrier_op(
        op_id=prefix + ".unmodeled_attention", deps=(deps,), stage=stage,
        layer=plan.index, requests=tuple(v.request_id for v in views), phase=mode,
        recipe="unmodeled_attention", shape=(),
    )
    marker = _mark_unmodeled(marker, plan.architecture)
    return AttentionResult(ops=[marker], last=marker.op_id)


def projection_only(
    *, prefix: str, deps: str, stage: int, plan: LayerPlan, views: Sequence[RequestView],
    mode: str, model: ModelSpec, parallel: ParallelSpec, quant: QuantSpec, padded_tokens: int,
    cache_ids: _CacheIds, stage_of: Callable[[int], int], **_: _AttentionOption,
) -> AttentionResult:
    requests = tuple(v.request_id for v in views)
    heads = plan.num_heads // parallel.tp
    kv = local_kv_heads(plan.num_kv_heads, parallel.tp)
    v_dim = plan.v_head_dim or plan.head_dim
    dcp = max(1, layer_dcp_degree(plan, parallel))
    shared = 0 <= plan.kv_owner_layer_id < plan.index
    q = plan.q_projection_width(heads, plan.head_dim)
    projected = gemm_op(
        op_id=prefix + ".known_qkv", deps=(deps,), stage=stage, layer=plan.index,
        requests=requests, m=padded_tokens, n=q + (0 if shared else kv * (plan.head_dim + v_dim)),
        k=model.hidden_size, quant=quant, category="attn.qkv", phase=mode,
        recipe="qkv_projection", family="qkv_projection",
    )
    ops, inputs, cache = [projected], [projected.op_id], None
    if plan.cache_kind == "dense":
        if shared:
            extra, cache = shared_kv_input(
                prefix=prefix, plan=plan, stage=stage, views=views, cache_ids=cache_ids,
                stage_of=stage_of, parallel=parallel, quant=quant, mode=mode, model=model)
            ops.extend(extra)
        else:
            store_rows = _max_dcp_rank_tokens(
                tuple((v.context, v.context + v.logical_q_len - 1) for v in views if v.logical_q_len > 0),
                dcp, parallel,
            )
            store = cache_store_op(
                op_id=prefix + ".known_cache", deps=(projected.op_id,), stage=stage,
                layer=plan.index, requests=requests, phase=mode, recipe="kv_store",
                rows=store_rows,
                row_bytes=_gqa_kv_row_bytes(model, plan, kv, v_dim, quant, mode),
                dtype=quant.kv_dtype, kind="gqa",
            )
            ops.append(store)
            cache = store.op_id
        inputs.append(cache)
    marker = barrier_op(
        op_id=prefix + ".unmodeled_attention_core", deps=tuple(inputs), stage=stage,
        layer=plan.index, requests=requests, phase=mode,
        recipe="unmodeled_attention_core", shape=(),
    )
    marker = _mark_unmodeled(marker, plan.architecture)
    ops.append(marker)
    output = gemm_op(
        op_id=prefix + ".known_attention_output", deps=(marker.op_id,),
        stage=stage, layer=plan.index, requests=requests, m=padded_tokens,
        n=model.hidden_size, k=heads * v_dim, quant=quant,
        category="attn.o", phase=mode, recipe="attention_output", family="output_projection",
    )
    ops.append(output)
    last = output.op_id
    if parallel.tp > 1:
        reduction = _allreduce(
            prefix=prefix, deps=(last,), stage=stage, layer=plan.index,
            requests=requests, model=model, parallel=parallel, mode=mode, tokens=padded_tokens)
        ops.append(reduction)
        last = reduction.op_id
    return AttentionResult(
        ops=ops, last=last, cache_store_id=Slot.of(cache) if cache is not None else EMPTY_SLOT,
    )


def _mark_unmodeled(op: OpSpec, architecture: str) -> OpSpec:
    return op.with_execution(replace(
        op.execution, runtime=replace(op.execution.runtime, unmodeled_component=Slot.of(architecture)),
    ))
