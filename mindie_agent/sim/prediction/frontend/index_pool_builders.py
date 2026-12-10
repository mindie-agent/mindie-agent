# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit index pooling and selection calls."""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from itertools import pairwise
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypedDict, TypeGuard

from mindie_agent.sim.catalog.cache import index_row_bytes
from mindie_agent.sim.catalog.index_pool import PoolSelection, pool_selection
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.conservation import DSA_INDEX_CARRY
from mindie_agent.sim.ir.leaf_specs import CompressionPoolParams
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_QUANT_CONTRACT,
    CacheRepresentation,
    ControlEdgeRecord,
    OpPortContract,
    OpQuantContract,
    PackedProjectionSlice,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    IntSpan,
    MemoryAccessDeclaration,
    RequestTokenCount,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.index_representation import (
    index_plane_store,
    index_representation,
)
from mindie_agent.sim.prediction.frontend.mla_tensor_declarations import index_layer_norm
from mindie_agent.sim.prediction.structure_groups import declare_group
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_codec import declared_field, freeze_json
from mindie_agent.sim.schema.json_wire import project_json

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.lowering import BuilderCoordinates
    from mindie_agent.sim.prediction.runtime.l2_residency import UsableL2Bytes
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.stack import StackValue
    from mindie_agent.sim.schema.workload import RequestView

    class _PoolBuilder(Protocol):
        model: ModelSpec
        plan: LayerPlan
        prefix: str
        common: BuilderCoordinates
        placement: BuilderCoordinates
        effective_l2_bytes: float

        @property
        def quant(self) -> QuantSpec: ...
        ops: list[OpSpec]

        def add(self, op: OpSpec, /) -> str: ...

        def work(
            self, name: str, deps: Iterable[str], shape: tuple[int, ...], /, *,
            flops: float = ..., matrix_flops: tuple[tuple[str, float], ...] = ...,
            vector: float = ..., read: float = ..., write: float = ...,
            hbm_read: float | None = ..., family: str = ..., dtype: str | None = ...,
            recipe: str | None = ..., execution: OpExecutionContract = ..., ports: OpPortContract = ...,
        ) -> str: ...

        def matrix(
            self, name: str, deps: Iterable[str], m: int, n: int, k: int, /, *,
            category: str = ..., activation_dtype: str = ..., output_dtype: str = ...,
            ports: OpPortContract = ..., execution: OpExecutionContract = ..., weight_bytes_override: Slot[float] = ...,
            weight_count: int = ..., family: str = ...,
        ) -> str: ...

        def vector(
            self, name: str, deps: Iterable[str], elements: int, operations: float, /, *,
            family: str = ..., dtype: str = ..., shape: Slot[tuple[int, ...]] = ...,
            vector_ops_override: Slot[float] = ..., read_bytes_override: Slot[float] = ...,
            write_bytes_override: Slot[float] = ..., execution: OpExecutionContract = ..., quant_contract: OpQuantContract = ...,
            returns: tuple[str, ...] = ...,
        ) -> str: ...

        def store(
            self, name: str, deps: Iterable[str], rows: int, row_bytes: float, dtype: str, /, *,
            cache_kind: op_enums.CacheKind,
        ) -> str: ...

    _RingSpans: TypeAlias = tuple[tuple[int, int], ...]

    class _TailAccess(TypedDict):
        occurrence: str
        producer: str
        request: str
        stage: int
        layer: int
        direction: str
        position: str
        output: str
        storage: str
        state_version: int | None
        span: _RingSpans
        rank: int | None
        scope: str
        bytes: float
        source: str
        reader: str | int
        grant: str
        last_use: str | int

    _StateValue: TypeAlias = str | int
    _StateValues: TypeAlias = Mapping[str, _StateValue | None] | Iterable[_StateValue | None]

class _IndexRepresentationContext:
    """Expose the phase field and the existing emission methods to index packing."""

    def __init__(self, builder: _PoolBuilder) -> None:
        self.model = builder.model
        self.plan = builder.plan
        self.common = {"phase": builder.placement["phase"]}
        self.ops = builder.ops
        self.matrix = builder.matrix
        self.vector = builder.vector


def _represent_index(
    builder: _PoolBuilder, name: str, value: str, rows: int, width: int, *,
    quant: QuantSpec | None, model: ModelSpec, rotate_basis: bool,
) -> str:
    return index_representation(_IndexRepresentationContext(builder), name, value, rows, width,
                                quant=quant, model=model, rotate_basis=rotate_basis)

_CALLER_ASCEND_CALLER_UPSTREAM = SourceRef('vllm-project/vllm-ascend', '', '', '')

_CALLER_ATTENTION_INDEXER_KPOOL_PY = SourceRef('', '', 'vllm_ascend/attention/indexer_kpool.py', '')

_CALLER_MODELS_GLM5NEXT_ATTENTION_PY = SourceRef('', '', 'vllm_ascend/models/glm5next/attention.py', '')

_CALLER_MODELS_GLM5NEXT_SPARSE_ATTN_INDEXER_KPOOL_PY = SourceRef('', '', 'vllm_ascend/models/glm5next/sparse_attn_indexer_kpool.py', '')

_CALLER_OPS_TRITON_GLM5_NEXT_KPOOL_TAIL_COMPRESS_PY = SourceRef('', '', 'vllm_ascend/ops/triton/glm5_next_kpool_tail_compress.py', '')

_CALLER_OPS_TRITON_GLM5_NEXT_LIGHTNING_INDEXER_PY = SourceRef('', '', 'vllm_ascend/ops/triton/glm5_next_lightning_indexer.py', '')


FP32_ELEMENT_BYTES = 4


POOL_ROW_PAIR_BYTES = 8




FLOPS_PER_FMA = 2


PER_HEAD_SCORE_REDUCE_OPS = 3


FP32_BYTES = int(dtype_bytes("fp32"))


INT32_BYTES = int(dtype_bytes("int32"))


def _op_dtype(b: _PoolBuilder, op_id: str, fallback: str) -> str:
    op = next((item for item in reversed(b.ops) if item.op_id == op_id), None)
    if op is None:
        return fallback
    return op.quant.output_format.text_or("") or op.dtype or fallback


def _op_row_bytes(b: _PoolBuilder, op_id: str, width: int, elem_bytes: float) -> float:
    op = next((item for item in reversed(b.ops) if item.op_id == op_id), None)
    if op is not None:
        return op.execution.memory.physical_row_bytes.value_or(float(width) * elem_bytes)
    return float(width) * elem_bytes


SOURCE: Mapping[str, str | tuple[str, ...]] = MappingProxyType({
    "repository": _CALLER_ASCEND_CALLER_UPSTREAM.repository,
    "revision": "8c30e4f491f73cba737a1dacc522894e437cdf3d",
    "paths": (
        _CALLER_ATTENTION_INDEXER_KPOOL_PY.relative_path,
        _CALLER_MODELS_GLM5NEXT_ATTENTION_PY.relative_path,
        _CALLER_MODELS_GLM5NEXT_SPARSE_ATTN_INDEXER_KPOOL_PY.relative_path,
        _CALLER_OPS_TRITON_GLM5_NEXT_KPOOL_TAIL_COMPRESS_PY.relative_path,
        _CALLER_OPS_TRITON_GLM5_NEXT_LIGHTNING_INDEXER_PY.relative_path,
    ),
    "scope": "Triton_backend_functional_semantics; not_captured_native_KeyPool_dispatch_or_binary",
})
_POOL_SOURCE = DeclarationSource(
    "analytical_index_pool",
    repository=_CALLER_ASCEND_CALLER_UPSTREAM.repository, revision="8c30e4f491f73cba737a1dacc522894e437cdf3d",
    path=_CALLER_ATTENTION_INDEXER_KPOOL_PY.relative_path,
)


ROW_SHARD_OPTION = "keypool_row_shard_tp"


ROW_SHARD_ALIAS = "row_shard_tp"


def _row_shard_value(source: Mapping[str, StackValue] | None) -> StackValue | None:
    if source is None:
        return None
    value = source.get(ROW_SHARD_OPTION)
    return source.get(ROW_SHARD_ALIAS) if value is None else value


def row_shard_tp(
    *, options: Mapping[str, StackValue] | None = None, runtime: Software | None = None,
) -> int:
    """Local-TP width that owns `AscendIndexerKPoolRowShard`, or `1`.

    The caller option wins; otherwise the declared local dense-projection width
    of this rank's `o_proj` / `linear_proj` owns the shard. A width of one keeps
    the replicated query plane, so both modes stay selectable.
    """
    explicit = _row_shard_value(options)
    if explicit is not None:
        if isinstance(explicit, bool) or not isinstance(explicit, int) or explicit < 1:
            raise ModelingError("index_pool_row_shard_tp_invalid")
        return explicit
    entries = runtime.metadata if runtime is not None else ()
    width = declared_field(entries, ROW_SHARD_OPTION)
    if not width.present:
        width = declared_field(entries, ROW_SHARD_ALIAS)
    if width.present:
        declared = width.value
        if isinstance(declared, bool) or not isinstance(declared, int) or declared < 1:
            raise ModelingError("index_pool_row_shard_tp_invalid")
        return declared
    parallel = (runtime.parallel if runtime is not None else None)
    if parallel is None:
        return 1
    plan = parallel.linear_sharding
    return max(plan.width("attention_output"), plan.width("linear_attention"))


def row_slice(views: Iterable[RequestView], start: int, stop: int) -> tuple[RequestView, ...]:
    """Slice flattened rows and retain each cut row's original causal position."""
    result, pos = [], 0
    for view in views:
        end = pos + view.q_len
        lo, hi = max(pos, start), min(end, stop)
        if hi > lo:
            if lo == pos and hi == end:
                result.append(view)
            elif view.query_ranges:
                ranges, offset = [], pos
                for left, right in view.query_ranges:
                    size = right - left
                    a, b = max(lo, offset), min(hi, offset + size)
                    if b > a:
                        ranges.append((left + a - offset, left + b - offset))
                    offset += size
                result.append(replace(view, q_len=hi-lo, query_ranges=tuple(ranges),
                                      global_q_len=view.global_q_len or view.q_len))
            else:
                shift = lo - pos
                new_context = view.context + shift
                new_q_len = hi - lo
                new_global_q = max(new_q_len, view.kv_len - new_context)
                result.append(replace(
                    view, q_len=new_q_len, context=new_context,
                    global_q_len=new_global_q,
                    prefix_tokens=min(view.prefix_tokens, view.context),
                ))
        pos = end
    return tuple(result)


MIN_SHARD_ROWS_PER_RANK = 1024


MIN_SHARD_SCORE_PAIRS = 16_777_216


def native_shard_sizes(views: Sequence[RequestView], pool: int, width: int) -> tuple[int, ...]:
    """Use the native zero-based searchsorted convention on cumulative row cost."""
    from bisect import bisect_left

    from mindie_agent.sim.catalog.index_pool import completed_prefix
    rows = sum(v.q_len for v in views)
    if width < 2 or rows < width * MIN_SHARD_ROWS_PER_RANK:
        return (rows,)
    ends, costs = [0], [0]
    for v in views:
        ends.append(ends[-1] + v.q_len)
        costs.append(costs[-1] + completed_prefix(v.context + v.q_len, pool)
                     - completed_prefix(v.context, pool))
    if costs[-1] < MIN_SHARD_SCORE_PAIRS:
        return (rows,)

    def cumulative(index: int) -> int:
        j = bisect_left(ends, index + 1) - 1
        ctx = views[j].context
        return costs[j] + completed_prefix(ctx + index + 1 - ends[j], pool) - completed_prefix(ctx, pool)

    cuts = [0]
    for rank in range(1, width):
        cut = bisect_left(range(rows), rank * costs[-1] // width, key=cumulative)
        cuts.append(min(rows - (width-rank), max(cuts[-1] + 1, cut)))
    cuts.append(rows)
    return tuple(b-a for a, b in pairwise(cuts))


def _selection_for(view: RequestView, plan: LayerPlan) -> PoolSelection:
    """One request ledger. PCP DualChunkSwap sums each owned query span."""
    tail = plan.index_kpool_always_select_tail
    noncausal = bool(plan.noncausal_attention)
    ranges = view.query_ranges or ()
    if not ranges:
        return pool_selection(view.q_len, view.context, plan.index_topk, plan.index_kpool,
                              always_select_tail=tail, noncausal=noncausal, kv_len=Slot.of(view.kv_len))
    parts = [pool_selection(end - start, view.context + start, plan.index_topk, plan.index_kpool,
                            always_select_tail=tail, noncausal=noncausal, kv_len=Slot.of(view.kv_len))
             for start, end in ranges]
    # The request-owned tail ring stays one pool, not one tail per span.
    retained = min(sum(end - start for start, end in ranges), plan.index_kpool)
    return PoolSelection(
        sum(part.scanned_pools for part in parts),
        sum(part.selected_pools for part in parts),
        sum(part.selected_tokens for part in parts),
        sum(part.causal_tail_tokens for part in parts),
        sum(part.completed_pools for part in parts),
        sum(part.historical_pool_rows for part in parts),
        retained)


def _geometry(views: Iterable[RequestView], plan: LayerPlan) -> tuple[PoolSelection, ...]:
    return tuple(_selection_for(view, plan) for view in views)


def _visited_pool_rows(
    views: Iterable[RequestView], plan: LayerPlan, *, runtime: Software | None = None,
) -> int:
    """Count visited private rows and the union of shared prefix rows."""
    from mindie_agent.sim.schema.runtime_features import canonical_prefix_cache_key

    pool = max(1, int(plan.index_kpool))
    shared = ((runtime.prefix_cache_mode if runtime is not None else "private") == "shared"
              and (runtime.prefix_read_mode if runtime is not None else "auto") != "per_sequence")
    groups: dict[str, int]
    groups, private_rows = {}, 0
    for view in views:
        if int(view.q_len) <= 0:
            continue
        ranges = tuple((start, end) for start, end in
                       (view.query_ranges or ()) if end > start)
        last = max((end for _, end in ranges), default=int(view.q_len))
        extent = (view.kv_len if plan.noncausal_attention
                  else int(view.context) + last)
        rows = max(0, int(extent) // pool)
        prefix = max(0, int(view.prefix_tokens or 0))
        shared_rows = min(rows, prefix // pool) if shared else 0
        private_rows += rows - shared_rows
        if shared_rows:
            key = canonical_prefix_cache_key(
                "shared", view.prefix_cache_key)
            groups[key] = max(groups.get(key, 0), shared_rows)
    return private_rows + sum(groups.values())


def _causal_token_pairs(views: Iterable[RequestView], *, noncausal: bool = False) -> int:
    """Visible token pairs. Owned spans use their global start, not q_len at context."""
    total = 0
    for view in views:
        ranges = view.query_ranges or ()
        if noncausal:
            q_cnt = sum(end - start for start, end in ranges if end > start) if ranges else view.q_len
            total += q_cnt * view.kv_len
        elif ranges:
            total += sum((end - start) * (view.context + start)
                         + (end - start) * (end - start + 1) // 2
                         for start, end in ranges)
        else:
            query = view.q_len
            total += query * view.context + query * (query + 1) // 2
    return total


def _ring_span(start: int, rows: int, pool: int) -> _RingSpans:
    """Contiguous/wrapped slot intervals actually touched by a tail write."""
    if rows <= 0:
        return ()
    if rows >= pool:
        return ((0, int(pool)),)
    start = int(start) % int(pool)
    stop = start + int(rows)
    if stop <= pool:
        return ((start, stop),)
    return ((start, int(pool)), (0, stop - int(pool)))


def _union_ring_spans(pieces: Iterable[tuple[int, int]], pool: int) -> _RingSpans:
    """Union of physical ring intervals from every query range of one request."""
    pool = int(pool)
    intervals = []
    for start, end in pieces:
        start, end = max(0, int(start)), min(pool, int(end))
        if end > start:
            intervals.append((start, end))
    if not intervals:
        return ()
    intervals.sort()
    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return tuple((start, end) for start, end in merged)


def _state_dict(mapping: _StateValues) -> TypeGuard[Mapping[str, _StateValue | None]]:
    return isinstance(mapping, dict)


def _lookup(
    mapping: _StateValues | None, request: str, index: int,
) -> _StateValue | None:
    if mapping is None:
        return None
    if _state_dict(mapping):
        value = mapping.get(str(request))
        return mapping.get(request) if value is None else value
    values = tuple(mapping)
    return values[index] if index < len(values) else None


def _state_int(value: int | str | None) -> int | None:
    return None if value is None else int(value)


def _tail_state_accesses(
    views: Iterable[RequestView], geometry: Iterable[PoolSelection], plan: LayerPlan,
    width: int, tail: str, versions: _StateValues | None = None,
    *, tail_op: OpSpec | None = None, owners: _StateValues | None = None,
    occurrences: _StateValues | None = None,
    grants: _StateValues | None = None, readers: _StateValues | None = None,
    last_uses: _StateValues | None = None, storage_prefix: str | None = None,
) -> list[_TailAccess]:
    """Per-request state access from the actual typed K/gate tail output.

    ``tail_op`` is the real ``index_pool_tail_store`` occurrence.  Its typed
    ``(retained, 2, width)`` output fixes the physical row count and width; the
    per-request ring interval is the union over *all* ``query_ranges`` physical
    write slots, including wrap and disjoint ranges.  Persistent storage is
    derived from the stable builder prefix, not from this call's occurrence;
    the occurrence/version/grant identifies the materialization.
    """
    pool = int(plan.index_kpool)
    if tail_op is None:
        raise AttributeError("'NoneType' object has no attribute 'op_id'")
    tail_id = str(tail_op.op_id)
    typed_rows = typed_width = None
    shape = tuple(tail_op.local_shape or ())
    if len(shape) == 3:
        typed_rows, planes, typed_width = int(shape[0]), int(shape[1]), int(shape[2])
        if planes != 2:
            raise ModelingError("index_pool_tail_typed_planes_invalid")
    state_owner = storage_prefix or "index_pool_tail"
    if typed_width is not None:
        width = int(typed_width)
    accesses: list[_TailAccess] = []
    for index, (view, g) in enumerate(zip(views, geometry, strict=True)):
        rows = min(int(g.retained_tail_rows), pool)
        if rows <= 0:
            continue
        if typed_rows is not None and rows > typed_rows:
            raise ModelingError("index_pool_tail_typed_rows_smaller_than_retained")
        ranges = tuple(view.query_ranges or ())
        if not ranges:
            ranges = ((0, int(view.q_len)),)
        span: _RingSpans
        if rows >= pool:
            # A full-ring overwrite touches every physical slot regardless of
            # how the logical query ranges are partitioned.
            span = ((0, int(pool)),)
        else:
            pieces: list[tuple[int, int]] = []
            remaining = rows
            for start, end in ranges:
                if remaining <= 0:
                    break
                take = min(max(0, int(end) - int(start)), remaining)
                if not take:
                    continue
                ring_start = (int(view.context) + int(start)) % pool
                pieces.extend(_ring_span(ring_start, take, pool))
                remaining -= take
            if remaining:
                # The retained ring can be longer than the declared query
                # ranges only when it already wraps the whole pool.
                last = int(ranges[-1][1])
                pieces.extend(_ring_span((int(view.context) + last) % pool,
                                         remaining, pool))
            span = _union_ring_spans(pieces, pool)
        declared_version: int | str | None = _lookup(versions, view.request_id, index)
        version = _state_int(view.state_version if declared_version is None else declared_version)
        owner: int | str | None = _lookup(owners, view.request_id, index)
        owner = _state_int(owner)
        storage = f"index_pool_tail:{state_owner}:{view.request_id}"
        grant: str | int | None = _lookup(grants, view.request_id, index)
        if grant is None:
            grant = storage
        occurrence_token: str | int | None = _lookup(occurrences, view.request_id, index)
        if occurrence_token is None:
            if version is not None:
                token = f"v{version}"
            else:
                token = "s" + "_".join(f"{start}-{end}" for start, end in span)
            occurrence = f"{tail_id}:{view.request_id}:{token}"
        else:
            occurrence = f"{tail_id}:{occurrence_token}"
        reader = _lookup(readers, view.request_id, index) or ""
        last_use = _lookup(last_uses, view.request_id, index) or ""
        accesses.append({
            "occurrence": occurrence, "producer": tail_id,
            "request": str(view.request_id),
            "stage": 0, "layer": 0,
            "direction": "write", "position": "tail",
            "output": "index_pool_tail",
            "storage": storage,
            "state_version": version,
            "span": span,
            "rank": owner,
            "scope": "target",
            "bytes": float(rows * width * POOL_ROW_PAIR_BYTES),
            "source": tail_id,
            "reader": reader,
            "grant": str(grant),
            "last_use": last_use,
        })
    return accesses


def _packed_cache_views(
    b: _PoolBuilder, values: str, quant: QuantSpec, width: int, completed: int,
) -> tuple[CacheRepresentation, tuple[TensorGeometry, ...]]:
    value = next((op for op in b.ops if op.op_id == values), None)
    precision = value.quant if value is not None else EMPTY_OP_QUANT_CONTRACT
    scale_count = precision.scale_count.value_or(0)
    output = value.ports.tensor_outputs[0] if value is not None and value.ports.tensor_outputs else None
    dtype = DTypeCode(output.dtype.text_or(quant.index_dtype) if output is not None
                      else precision.output_format.text_or(quant.index_dtype))
    scale = precision.scale_format.value_or("none")
    payload_bytes = width * dtype_bytes(dtype.value)
    row_bytes = int(value.execution.memory.physical_row_bytes.value_or(payload_bytes)
                    if value is not None else payload_bytes)
    scale_dtype = Slot.of(DTypeCode(scale)) if scale_count and scale not in {"", "none"} else EMPTY_SLOT
    cache = CacheRepresentation(
        "index_pool", dtype, scale_dtype=scale_dtype, suffix_elements=Slot.of(scale_count),
        packed_elements=Slot.of(precision.packed_elements.value_or(1) or 1), row_bytes=Slot.of(row_bytes),
        producer=Slot.of(NodeId(values)), layout=Slot.of("packed_k_plus_scale_suffix" if scale_dtype.present else "k_only"),
    )
    inputs = [TensorGeometry(
        PortName("index_k"), dtype=Slot.of(dtype), shape=Slot.of((completed, width)),
        producer=Slot.of(NodeId(values)),
        producer_port=Slot.of(PortName("payload" if value is not None and value.family == "quantize" else "output")),
    )]
    if scale_dtype.present:
        scale_shape = precision.native_scale_shape.value_or(precision.scale_shape.value_or(()))
        inputs.append(TensorGeometry(
            PortName("index_scales"), dtype=scale_dtype, shape=Slot.of(scale_shape),
            producer=Slot.of(NodeId(values)), producer_port=Slot.of(PortName("index_scales")),
        ))
    return cache, tuple(inputs)


def producer(
    b: _PoolBuilder, *, source: str, views: Sequence[RequestView], plan: LayerPlan,
    model: ModelSpec, quant: QuantSpec, padded_tokens: int,
    state_versions: _StateValues | None = None,
    state_owners: _StateValues | None = None,
    state_occurrences: _StateValues | None = None,
    state_grants: _StateValues | None = None,
    state_readers: _StateValues | None = None,
    state_last_uses: _StateValues | None = None,
) -> tuple[str, str | None]:
    """Complete pools before overwriting the bounded request-owned tail ring."""
    if (not plan.index_kpool_compress or plan.index_kpool <= 1
            or plan.index_input != "hidden" or plan.compress_ratio or plan.qk_rope_head_dim):
        raise ModelingError("index_pool_requires_hidden_nope_and_independent_token_kv")
    valid = sum(v.q_len for v in views)
    count, width, pool = padded_tokens, plan.index_dim, plan.index_kpool
    geometry = _geometry(views, plan)
    completed = sum(g.completed_pools for g in geometry)
    retained = sum(g.retained_tail_rows for g in geometry)
    start = len(b.ops)
    hidden = source
    if model.activation_dtype != "fp32":
        hidden = b.vector(
            "index_pool_hidden_fp32", (source,), count * model.hidden_size, 1,
            family="cast", dtype="fp32", shape=Slot.of((count, model.hidden_size)),
            read_bytes_override=Slot.of(count * model.hidden_size * dtype_bytes(model.activation_dtype)),
            write_bytes_override=Slot.of(count * model.hidden_size * FP32_ELEMENT_BYTES),
            quant_contract=OpQuantContract(input_format=Slot.of(op_enums.parse_numeric_format(model.activation_dtype)), output_format=Slot.of("fp32")))
    fused_weights = (b.quant.for_category("indexer.pool_projection")
                     == b.quant.for_category("indexer.weights"))
    rows = IntSpan(0, count)
    slices: tuple[PackedProjectionSlice, ...] = (PackedProjectionSlice(PortName("index_k"), rows, IntSpan(0, width)),)
    if fused_weights:
        slices += (PackedProjectionSlice(PortName("index_weights"), rows, IntSpan(width, width + plan.index_heads)),)
    common = OpExecutionContract(
        lowering=OpLoweringContract(native_source=Slot.of(_POOL_SOURCE)),
        attention=OpAttentionContract(compress_ratio=Slot.of(pool), query_rows=Slot.of(valid),
                                      physical_query_rows=Slot.of(count)),
    )
    key = b.matrix(
        "index_k_weights" if fused_weights else "index_k", (hidden,), count,
        width + (plan.index_heads if fused_weights else 0), model.hidden_size, category="indexer.pool_projection",
        ports=OpPortContract(packed_projection_slices=slices), execution=common,
    )
    normalized = index_layer_norm(
        b, source=key, rows=count, width=width, input_dtype="fp32", output_dtype="fp32",
    )
    gates = b.matrix("index_pool_gate", (hidden,), count, width, model.hidden_size,
                     category="indexer.pool_gate", execution=common)
    pool_geometry = CompressionPoolParams(completed, pool, width, index_pool=True)
    pooled = b.work(
        "index_pool_compress", (normalized, gates), (completed, pool, width),
        vector=pool_geometry.arithmetic(),
        read=completed * pool * width * POOL_ROW_PAIR_BYTES + (pool * width * FP32_ELEMENT_BYTES if completed else 0),
        write=completed * width * dtype_bytes(model.activation_dtype),
        family="index_pool", dtype="fp32", execution=replace(
            common, kernels=Slot.of(KernelExecutionDeclarations(compression_pool=Slot.of(pool_geometry))),
        ),
        ports=OpPortContract(tensor_outputs=(TensorGeometry(
            PortName("output"), dtype=Slot.of(DTypeCode(model.activation_dtype)), shape=Slot.of((completed, width)),
        ),)),
    )
    tail = b.work(
        "index_pool_tail_store", (pooled, normalized, gates), (retained, 2, width),
        read=retained * width * POOL_ROW_PAIR_BYTES, write=retained * width * POOL_ROW_PAIR_BYTES,
        family="cache_store", dtype="fp32",
        execution=replace(common, attention=replace(
            common.attention, cache_kind=Slot.of("index_pool_tail"), tail_rows=Slot.of(retained),
            cache_visible=Slot.of(True),
        )),
        ports=OpPortContract(primary_output=Slot.of(PortName("index_pool_tail"))),
    ) if retained else pooled
    # Per-request tail ring facts from the actual views/pool geometry.  The
    # aggregate retained count alone loses multiplicity; SERVICE-CORE can
    # consume this ordered set directly without rebuilding a token total.
    tail_accesses = _tail_state_accesses(
        views, geometry, plan, width, tail, versions=state_versions,
        tail_op=b.ops[-1], owners=state_owners,
        occurrences=state_occurrences, grants=state_grants,
        readers=state_readers, last_uses=state_last_uses,
        storage_prefix=b.prefix)
    if retained:
        tail_op = b.ops[-1]
        b.ops[-1] = tail_op.with_execution(replace(tail_op.execution, memory=OpMemoryContract(
            memory_accesses=tuple(MemoryAccessDeclaration(item["storage"], "write", item["bytes"])
                                  for item in tail_accesses),
        )))
    values = _represent_index(
        b, "index_key", pooled, completed, width, quant=quant, model=model, rotate_basis=False,
    )
    cache, inputs = _packed_cache_views(b, values, quant, width, completed)
    if completed:
        control = tail if retained else ""
        if len(inputs) == 2:
            scales = inputs[1]
            control = index_plane_store(
                b, name="index_scale_store", payload=scales, cache=CacheRepresentation("index_pool_scale", scales.dtype.value),
                kind="index_scale_store", control=control,
            )
        stored = index_plane_store(
            b, name="index_store", payload=inputs[0], cache=cache, kind="index_store", control=control,
        )
    else:
        stored = b.work(
            "index_store", (tail,), (0, width), family="view", dtype=cache.dtype.value, recipe=DSA_INDEX_CARRY,
            ports=OpPortContract(control_edges=Slot.of((ControlEdgeRecord(NodeId(tail)),)), materialized=Slot.of(False)),
            execution=OpExecutionContract(
                attention=OpAttentionContract(cache_kind=Slot.of("index_store"), valid_store_rows=Slot.of(0)),
                lowering=OpLoweringContract(launch_count=Slot.of(0))),
        )
    members = tuple(op.op_id for op in b.ops[start:])
    declare_group(
        b.ops, key=b.prefix + ".key_pool", role="key_pool", family="pooled_indexer",
        members=members, entries=(hidden,) if hidden != source else (key, gates), anchor=stored,
        view={"tokens": count, "valid_tokens": valid,
              "hidden": model.hidden_size, "width": width, "pool_size": pool,
              "completed_pools": completed, "tail_rows": retained,
              "cache_dtype": cache.dtype.value, "state_dtype": "fp32"},
        implementation={"native_kind": "KeyPool", "conditions": {
            "scope": "analytical_projection_norm_gate_pool_cache_phases",
            "native_dispatch_and_fusion_not_selected": True}},
        source=freeze_json(project_json(SOURCE)), coverage={"kind": "analytic_phase_decomposition"})
    return stored, key if fused_weights else None


def selection(
    b: _PoolBuilder, *, query: str, weights: str, cache: str,
    views: Sequence[RequestView], plan: LayerPlan, quant: QuantSpec, padded_tokens: int,
    score_mode: str = "linear_weighted_query", score_implementation: str = "declared",
    l2_bytes: UsableL2Bytes | float | None = None, runtime: Software | None = None,
) -> str:
    """Use source linear scoring; per-head MMA is an explicit alternative."""
    if score_mode not in {"per_head_relu", "linear_weighted_query"}:
        raise ModelingError("index_pool_unknown_score_mode")
    if score_implementation not in {"declared", "per_head_mma", "weighted_query"}:
        raise ModelingError("index_pool_unknown_score_implementation")
    geometry = _geometry(views, plan)
    valid = sum(v.q_len for v in views)
    tokens, heads, width = padded_tokens, plan.index_heads, plan.index_dim
    scanned = sum(g.scanned_pools for g in geometry)
    selected = sum(g.selected_pools for g in geometry)
    valid_indices = sum(g.selected_tokens for g in geometry)
    pool_topk = plan.index_topk // plan.index_kpool
    output_width = plan.index_topk + (plan.index_kpool - 1 if plan.index_kpool_always_select_tail else 0)
    row_bytes = float(index_row_bytes(b.model, width))
    unique_pool_rows = _visited_pool_rows(views, plan, runtime=runtime)
    l2_bounded_pool_read = float(unique_pool_rows) * row_bytes
    if l2_bytes is not None:
        cap = max(0.0, float(l2_bytes))
        if cap <= 0.0:
            l2_bounded_pool_read = float(scanned) * row_bytes
        elif l2_bounded_pool_read > cap:
            spill = max(0.0, 1.0 - cap / l2_bounded_pool_read)
            l2_bounded_pool_read += (
                max(0.0, float(scanned) * row_bytes - l2_bounded_pool_read)
                * spill)
    common = OpExecutionContract(
        attention=OpAttentionContract(
            compress_ratio=Slot.of(plan.index_kpool), query_rows=Slot.of(valid), physical_query_rows=Slot.of(tokens),
            logical_pairs=Slot.of(float(_causal_token_pairs(views, noncausal=plan.noncausal_attention))),
            sel_topk=Slot.of(plan.index_topk),
        ),
        lowering=OpLoweringContract(native_source=Slot.of(_POOL_SOURCE)),
        kernels=Slot.of(KernelExecutionDeclarations(score_dtype=Slot.of("fp32"), indexer_kind=Slot.of(op_enums.parse_index_kind(score_mode)))),
        memory=OpMemoryContract(physical_row_bytes=Slot.of(row_bytes)),
        token_work=OpTokenWorkContract(
            selected_token_rows=Slot.of(float(valid_indices)),
            selected_request_ids=tuple(view.request_id for view in views),
            selected_tokens_by_request=tuple(
                RequestTokenCount(view.request_id, item.selected_tokens)
                for view, item in zip(views, geometry, strict=True)
            ),
        ),
    )
    query_dtype = _op_dtype(b, query, quant.index_dtype)
    weights_dtype = _op_dtype(b, weights, quant.index_dtype)
    query_elem_b = dtype_bytes(query_dtype)
    weights_elem_b = dtype_bytes(weights_dtype)
    score_dtype = "fp32"
    score_elem_b = dtype_bytes(score_dtype)
    members: list[str]
    entries: list[str]
    members, entries = [], []
    runtime_entries = runtime.metadata if runtime is not None else ()
    policy = declared_field(runtime_entries, "execution_policy").value_or({})
    raw_eager = bool(declared_field(runtime_entries, "raw_eager").value_or(False) or (isinstance(policy, Mapping) and policy.get("raw_eager")))
    materialized_scores = False
    if score_mode == "linear_weighted_query":
        query_f32 = b.vector(
            "index_pool_query_fp32", (query,), tokens * heads * width, 1,
            family="cast", dtype="fp32", shape=Slot.of((tokens, heads, width)),
            read_bytes_override=Slot.of(tokens * heads * width * query_elem_b),
            write_bytes_override=Slot.of(tokens * heads * width * FP32_BYTES), execution=common)
        weights_f32 = b.vector(
            "index_pool_weights_fp32", (weights,), tokens * heads, 1,
            family="cast", dtype="fp32", shape=Slot.of((tokens, heads)),
            read_bytes_override=Slot.of(tokens * heads * weights_elem_b),
            write_bytes_override=Slot.of(tokens * heads * FP32_BYTES), execution=common)
        weighted = b.work(
            "index_pool_weighted_query", (query_f32, weights_f32), (tokens, width),
            vector=tokens * heads * width * FLOPS_PER_FMA,
            read=tokens * heads * (width + 1) * FP32_BYTES,
            write=tokens * width * FP32_BYTES, family="indexer", dtype="fp32",
            execution=common)
        members.extend((query_f32, weights_f32, weighted))
        entries.extend((query_f32, weights_f32))
        # Non-eager scoring and online TopK retain their tile in UB.
        # Raw eager execution materializes the FP32 scores between calls.
        materialized_scores = raw_eager
        scores = b.work(
            "index_pool_scores", (weighted, cache), (tokens, width),
            flops=0.0,
            matrix_flops=(),
            vector=FLOPS_PER_FMA * scanned * width,
            read=float(scanned) * row_bytes + tokens * width * FP32_BYTES,
            hbm_read=l2_bounded_pool_read + tokens * width * FP32_BYTES,
            write=scanned * score_elem_b if materialized_scores else 0.0,
            family="indexer", dtype=score_dtype,
            execution=common, ports=OpPortContract(materialized=Slot.of(materialized_scores)))
        entries.append(scores)
    else:
        score_flops = float(FLOPS_PER_FMA * scanned * heads * width)
        matrix = ((query_dtype, score_flops),) if score_flops else ()
        materialized_scores = raw_eager and score_implementation != "per_head_mma"
        query_row_b = _op_row_bytes(b, query, width, query_elem_b)
        qw_bytes = tokens * heads * (query_row_b + weights_elem_b)
        scores = b.work(
            "index_pool_scores", (query, weights, cache), (tokens, heads, width),
            flops=score_flops, matrix_flops=matrix,
            vector=scanned * max(1, PER_HEAD_SCORE_REDUCE_OPS * heads - 1),
            read=float(scanned) * row_bytes + qw_bytes,
            hbm_read=l2_bounded_pool_read + qw_bytes,
            write=scanned * score_elem_b if materialized_scores else 0.0,
            family="indexer", dtype=query_dtype,
            execution=common, ports=OpPortContract(materialized=Slot.of(materialized_scores)))
        entries.append(scores)
    members.append(scores)
    topk_score_read = scanned * score_elem_b if materialized_scores else 0.0
    topk = b.work(
        "index_pool_topk", (scores,), (tokens, pool_topk),
        vector=scanned * math.log2(max(2, pool_topk)),
        read=topk_score_read,
        write=tokens * pool_topk * INT32_BYTES if raw_eager else 0.0,
        family="topk", dtype=score_dtype, execution=common,
        ports=OpPortContract(tensor_outputs=(TensorGeometry(
            PortName("output"), dtype=Slot.of(DTypeCode.INT32), shape=Slot.of((tokens, pool_topk)),
        ),)),
    )
    tail_rows = sum(g.causal_tail_tokens for g in geometry)
    has_output = (selected > 0 or tail_rows > 0) and tokens > 0
    packed = b.work(
        "index_topk", (topk,), (tokens, output_width),
        vector=selected * plan.index_kpool * 2 + (tokens * output_width if has_output else 0),
        read=tokens * pool_topk * INT32_BYTES if (raw_eager and selected > 0 and tokens > 0) else 0,
        write=tokens * output_width * INT32_BYTES if has_output else 0,
        family="topk", dtype="int32",
        execution=replace(
            common, operands=Slot.of(OperandExecutionDeclaration(selection_capacity=Slot.of(output_width))),
            attention=replace(common.attention, tail_rows=Slot.of(tail_rows)),
        ),
    )
    members.extend((topk, packed))
    declare_group(
        b.ops, key=b.prefix + ".pool_key_indexer", role="pool_key_indexer", family="pooled_indexer",
        members=tuple(members), entries=tuple(entries), anchor=packed,
        view={"tokens": tokens, "valid_tokens": valid,
              "heads": heads, "width": width, "pool_size": plan.index_kpool,
              "pool_topk": pool_topk, "output_width": output_width,
              "query_dtype": quant.index_dtype, "cache_dtype": quant.index_dtype,
              "score_mode": score_mode, "scanned_pools": scanned},
        implementation={"native_kind": "PoolKeyIndexer", "conditions": {
            "scope": "analytical_score_topk_expand_phases", "score_mode": score_mode,
            "captured_native_algebra_and_owner_schedule": "not_established"}},
        source=freeze_json(project_json(SOURCE)), coverage={"kind": "analytic_phase_decomposition"})
    return packed
