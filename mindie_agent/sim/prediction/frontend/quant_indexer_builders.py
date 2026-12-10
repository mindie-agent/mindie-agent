# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit quantized indexer declarations."""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from math import prod
from typing import TYPE_CHECKING, NotRequired, Protocol, TypeAlias, TypedDict

from mindie_agent.contracts.abi_registry.symbols import CANN_QUANT_LIGHTNING_INDEXER_V2_ARCH35
from mindie_agent.sim.catalog.attention_common import _floor_sum
from mindie_agent.sim.catalog.config import config_mapping
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import DTypeFlops, SymbolName
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import (
    QuantIndexerV2Reduction,
    SparseIndexerKernelSpec,
    visible_index_pairs,
)
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpQuantContract, SequenceLengthPair
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.native_indexer_work import (
    INDEXER_WAVE_ROWS,
    arch35_indexer_work,
    indexer_waves,
    key_blocks,
    wave_key_ranges_from_spans,
)
from mindie_agent.sim.prediction.values.typed import LoweringValue, typed_value
from mindie_agent.sim.schema.common import ModelingError

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.mechanism import Work
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _IndexerBuilder(Protocol):
        ops: list[OpSpec]

        @property
        def model(self) -> ModelSpec: ...

        def work(
            self, name: str, deps: Sequence[str], shape: tuple[int, ...], /, *,
            family: str, dtype: str, flops: float = 0, vector: float = 0,
            read: float = 0, write: float = 0,
        ) -> str: ...

    _RequestKeySpan: TypeAlias = tuple[tuple[tuple[int, int], ...], int, str]

    class _Arch35Ledger(TypedDict):
        query_rows: int
        wave_rows: int
        waves: int
        blocks: int
        heads: int
        width: int
        keys: int
        keys_padded: int
        completed_keys: NotRequired[int]
        payload_keys: NotRequired[int]
        row_completed_keys: NotRequired[Sequence[int] | Sequence[tuple[int, int]] | None]
        key_row_bytes: int
        wave_key_ranges: NotRequired[Sequence[Sequence[tuple[int, int]]] | None]
        request_key_spans: tuple[_RequestKeySpan, ...]
        output_bytes: float

FP32_SCALE_WEIGHT_BYTES = 4


FP32_SCORE_BYTES = 4


HEAD_REDUCTION_CUBE_TILE_ROWS = 16


INDEX_ELEMENT_BYTES = 4


QUANT_WEIGHT_OPS_PER_HEAD = 17


IMPLEMENTATION = "cann_quant_lightning_indexer_v2_complete"


RECIPE = "quant_lightning_indexer_v2"


ARCH35_IMPLEMENTATION = CANN_QUANT_LIGHTNING_INDEXER_V2_ARCH35


ARCH35_RECIPE = CANN_QUANT_LIGHTNING_INDEXER_V2_ARCH35


ARCH35_INDEX_DTYPE = "fp8_e4m3"


ARCH35_SCALE_DTYPE = "fp32"


ARCH35_HEAD_COUNT_MAX = 64


ARCH35_TOPK_MAX = 8192


ARCH35_COMPRESSION_MAX = 128


FP32_BYTES = 4


INT32_BYTES = 4


SOURCE = DeclarationSource(
    name=IMPLEMENTATION, repository="ops-transformer",
    revision="a3925fd49cd256ad478d2faf983bf2961b8ae2c8",
    path="attention/quant_lightning_indexer_v2/op_kernel/arch22/quant_lightning_indexer_v2_service_cube_arch22.h",
    line=Slot.of(492), sha256="87a50714932a4e8e7bd65a230c7bb32476456ac4aaa029e63c1f660244b9c4a6",
)
_ARCH35_SOURCE = DeclarationSource(
    name=ARCH35_IMPLEMENTATION, repository="ops-transformer",
    revision="2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
    path="attention/quant_lightning_indexer_v2/op_kernel/arch35/quant_lightning_indexer_v2_kernel_arch35.h",
    sha256="37b78aab1ddb5eb0139e8a8c710610bbbccdc32359c4352ec302057153ed8945",
)


def _indexer_contracts(
    op: OpSpec, *, source: DeclarationSource, native_kind: str, tokens: int, heads: int,
    width: int, plan: LayerPlan, views: Sequence[RequestView], scanned_rows: int,
    dtype: DTypeCode, scale_dtype: DTypeCode, weight_dtype: DTypeCode, work: ResourceWorkTerms,
    block_size: int | None, shared_prefix: bool, reduction: Slot[QuantIndexerV2Reduction] = EMPTY_SLOT,
) -> OpSpec:
    query = TensorGeometry(PortName("query"), Slot.of(dtype), Slot.of((tokens, heads, width)))
    cache = TensorGeometry(PortName("cache"), Slot.of(dtype), Slot.of((1, width)))
    output = TensorGeometry(PortName("indices"), Slot.of(DTypeCode.INT32), Slot.of((tokens, 1, plan.index_topk)))
    int8 = dtype == DTypeCode.INT8
    native_inputs: tuple[TensorGeometry, ...] = (query, cache)
    native_outputs: tuple[TensorGeometry, ...] = (output,)
    if int8:
        cache_rows = sum((view.context + view.q_len) // max(1, plan.compress_ratio) for view in views)
        native_inputs = (
            replace(query, port=PortName("q")),
            replace(cache, port=PortName("k"), shape=Slot.of((cache_rows, width))),
            TensorGeometry(PortName("w"), Slot.of(weight_dtype), Slot.of((tokens, heads))),
            TensorGeometry(PortName("q_descale"), Slot.of(scale_dtype), Slot.of((tokens, heads))),
            TensorGeometry(PortName("k_descale"), Slot.of(scale_dtype), Slot.of((cache_rows,))),
        )
        native_outputs = (
            replace(output, port=PortName("sparse_indices")),
            replace(output, port=PortName("sparse_values"), dtype=Slot.of(DTypeCode.FP32)),
        )
    geometry = SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk", batch_size=len(views), query_tokens=tokens,
        scanned_rows=scanned_rows, index_heads=heads, index_dim=width,
        block_size=block_size if block_size is not None else SparseIndexerKernelSpec().block_size,
        topk_items=plan.index_topk, fused_topk=True, causal=not plan.noncausal_attention,
        compress_ratio=plan.compress_ratio, query_dtype=dtype, cache_dtype=dtype,
        head_weight_dtype=weight_dtype, return_values=int8,
        shared_prefix=shared_prefix, quant_v2_reduction=reduction, request_spans=tuple(
            (end - start, view.context + start) for view in views for start, end in _owned_spans(view)
        ),
    )
    native_call = NativeCallDeclaration(
        implementation=Slot.of(source.name), source=Slot.of(source), inputs=native_inputs, outputs=native_outputs,
        native_kinds=(native_kind,), query_rows=Slot.of(tokens),
    )
    return replace(
        op, source_boundary="kernel",
        ports=OpPortContract(tensor_inputs=(query, cache),
                             tensor_outputs=(output, native_outputs[1]) if int8 else (output,),
                             native_tensor_view=Slot.of(output),
                             source_views=native_inputs if int8 else ()),
        quant=OpQuantContract(query_dtype=Slot.of(dtype), kv_cache_dtype=Slot.of(dtype),
                              scale_dtype=Slot.of(scale_dtype), weight_dtype=Slot.of(weight_dtype),
                              selection_output_dtype=Slot.of(DTypeCode.INT32)),
        execution=OpExecutionContract(
            attention=OpAttentionContract(
                query_rows=Slot.of(tokens), heads=Slot.of(heads), head_dim=Slot.of(width),
                compress_ratio=Slot.of(plan.compress_ratio), sel_topk=Slot.of(plan.index_topk),
                kv_block_size=Slot.of(block_size) if block_size is not None else EMPTY_SLOT,
                noncausal=Slot.of(plan.noncausal_attention), quant_indexer_work=Slot.of(work),
                sequences=tuple(SequenceLengthPair(view.q_len, view.context) for view in views),
            ),
            lowering=OpLoweringContract(
                implementation=Slot.of(source.name), native_kind=Slot.of(SymbolName(native_kind)),
                native_source=Slot.of(source), native_implementation=Slot.of(native_call), resource_work=Slot.of(work),
            ),
            kernels=Slot.of(KernelExecutionDeclarations(sparse_indexer=Slot.of(geometry))),
            memory=OpMemoryContract(mte1_bytes=Slot.of(work.mte1_bytes)),
        ),
    )


def bind_indexer_v2_operands(
    op: OpSpec, inputs: tuple[LoweringValue, ...],
    produced: Mapping[str, tuple[LoweringValue, ...]], rank: int,
) -> tuple[LoweringValue, ...]:
    query, weights, *_ = inputs
    source = produced[query["producer"]]
    q_scale = next((value for value in source if value["output"] == "index_scales"), None)
    if q_scale is None:
        raise ModelingError(f"quant_indexer_v2_query_descale_required:{op.op_id}")
    cache = f"r{rank}:index.l{op.layer}"
    bound: list[LoweringValue] = []
    for view, value, buffer in zip(
        op.ports.source_views, (query, None, weights, q_scale, None),
        ("", f"{cache}.key_cache", "", "", f"{cache}.scale_cache"), strict=True,
    ):
        role, dtype, shape = view.port.value, view.dtype.value.value, view.shape.value
        if value is not None and (value["dtype"] != dtype or prod(shape) != prod(value["logical_shape"])):
            raise ModelingError(f"quant_indexer_v2_operand_mismatch:{op.op_id}:{role}")
        port = typed_value(
            producer=value["producer"] if value is not None else buffer,
            output=value["output"] if value is not None else role,
            dtype=dtype, shape=shape, role="input", source="quant_indexer_v2_operand", layout_name="ND",
        )
        bound.append({**port, "consumer_field": role})
    return tuple(bound)


def _span_metrics(
    spans: Sequence[tuple[int, int, int]], ratio: int, topk: int, *, noncausal: bool = False,
) -> tuple[int, int, int, float]:
    """Return ``(pairs, visible_rows, sentinel_fills, topk_comparisons)`` for spans."""
    pairs = visible_rows = sentinel_fills = 0
    for q_i, ctx_i, kv_i in spans:
        if q_i <= 0:
            continue
        if noncausal:
            k_vis = max(0, kv_i) // ratio
            pairs += q_i * k_vis
            if k_vis > 0:
                visible_rows += q_i
            sentinel_fills += q_i * max(0, topk - k_vis)
        else:
            pairs += visible_index_pairs(q_i, ctx_i + q_i, ratio, (ctx_i + q_i) // ratio, causal=True)
            visible_rows += max(0, q_i - max(0, ratio - ctx_i - 1))
            short = max(0, min(q_i, topk * ratio - (ctx_i + 1)))
            if short:
                sentinel_fills += short * topk - _floor_sum(short, ratio, 1, ctx_i + 1)
    return pairs, visible_rows, sentinel_fills, _selection_comparisons(pairs, topk, visible_rows)


def _owned_spans(view: RequestView) -> tuple[tuple[int, int], ...]:
    """Owned query spans. Empty ``query_ranges`` is the whole local query."""
    ranges = view.query_ranges
    if not ranges:
        return ((0, view.q_len),)
    return tuple((start, end) for start, end in ranges if end > start)


NATIVE_HEAD_DIM = 128


NATIVE_HEAD_COUNT = 64


NATIVE_TOPK_MAX = 2048


NATIVE_COMPRESSION_MAX = 128


NATIVE_BLOCK_ROWS_FACTOR = 16


NATIVE_BLOCK_ROWS_MAX = 1024


def _check_representation(plan: LayerPlan, quant: QuantSpec, parallel: ParallelSpec) -> None:
    """Validate the representation and single-call boundary shared by both paths."""
    if (parallel.cp != 1 or parallel.pcp < 1 or plan.candidate_filter
            or plan.index_kpool != 1
            or quant.index_dtype != "int8" or quant.index_scale_dtype != "fp16"):
        raise ModelingError("quant_lightning_indexer_v2_complete_domain_mismatch")
    for value in (plan.index_heads, plan.index_dim,
                  plan.index_topk, plan.compress_ratio):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ModelingError("quant_lightning_indexer_v2_complete_domain_mismatch")


def _check_domain(
    plan: LayerPlan, quant: QuantSpec, parallel: ParallelSpec, block_size: int | None = None,
) -> None:
    """Validate the selected arch22 native implementation's legal domain.

    The generic analytic path remains available for other legal geometry; this
    check only guards the named ``VllmAscendQuantLightningIndexerV2`` selection.
    """
    _check_representation(plan, quant, parallel)
    if (plan.index_dim != NATIVE_HEAD_DIM
            or plan.index_heads != NATIVE_HEAD_COUNT
            or plan.index_topk > NATIVE_TOPK_MAX
            or plan.compress_ratio > NATIVE_COMPRESSION_MAX
            or (plan.compress_ratio & (plan.compress_ratio - 1))):
        raise ModelingError("quant_lightning_indexer_v2_complete_domain_mismatch")
    if block_size is not None and (type(block_size) is not int or block_size <= 0
            or block_size % NATIVE_BLOCK_ROWS_FACTOR
            or block_size > NATIVE_BLOCK_ROWS_MAX):
        raise ModelingError("quant_lightning_indexer_v2_complete_domain_mismatch")


def _selection_comparisons(pairs: int, topk: int, visible_rows: int) -> float:
    """TopK selection work; Top1 is a maximum reduction, not zero work."""
    if topk == 1:
        return max(0, pairs - visible_rows)
    return pairs * math.log2(topk)


def _rle_encode(values: Iterable[int]) -> tuple[tuple[int, int], ...]:
    runs: list[tuple[int, int]] = []
    for value in values:
        if runs and runs[-1][1] == value:
            runs[-1] = (runs[-1][0] + 1, value)
        else:
            runs.append((1, value))
    return tuple(runs)


def _wave_key_ranges_from_spans(
    request_spans: Sequence[_RequestKeySpan], wave_rows: int,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Derive per-wave distinct interval fragments for an explicit core count."""
    return wave_key_ranges_from_spans(request_spans, wave_rows)


def _check_arch35_domain(
    plan: LayerPlan, quant: QuantSpec, parallel: ParallelSpec, keys: int, tokens: int = 1,
) -> None:
    if (parallel.cp != 1 or parallel.pcp < 1 or plan.candidate_filter
            or plan.index_kpool != 1
            or quant.index_dtype != ARCH35_INDEX_DTYPE
            or quant.index_scale_dtype != ARCH35_SCALE_DTYPE):
        raise ModelingError("quant_lightning_indexer_v2_arch35_domain_mismatch")
    if (plan.index_heads < 1
            or plan.index_heads > ARCH35_HEAD_COUNT_MAX
            or plan.index_dim != NATIVE_HEAD_DIM
            or plan.index_topk < 1
            or plan.index_topk > ARCH35_TOPK_MAX
            or plan.compress_ratio < 1
            or plan.compress_ratio > ARCH35_COMPRESSION_MAX):
        raise ModelingError("quant_lightning_indexer_v2_arch35_domain_mismatch")
    if keys < 0 or tokens < 1:
        raise ModelingError("quant_lightning_indexer_v2_arch35_domain_mismatch")


def _view_owned_ranges(view: RequestView) -> tuple[tuple[int, int], ...]:
    """Owned query offsets; empty ``query_ranges`` is the whole local query."""
    ranges = tuple((int(start), int(end))
                   for start, end in (view.query_ranges or ())
                   if int(end) > int(start))
    return ranges or ((0, max(0, int(view.q_len or 0))),)


def _view_row_keys(view: RequestView, ratio: int, noncausal: bool = False) -> tuple[int, ...]:
    """Completed compressed keys visible to every owned query row."""
    context = max(0, int(view.context or 0))
    rows = []
    for start, end in _view_owned_ranges(view):
        for offset in range(start, end):
            visible = (max(0, int(view.kv_len or 0))
                       if noncausal else context + offset + 1)
            rows.append(max(0, visible) if ratio <= 1
                        else max(0, visible) // ratio)
    return tuple(rows)


def _view_completed_keys(view: RequestView, ratio: int) -> int:
    """Largest completed key count any owned query row of this view sees."""
    return max(_view_row_keys(view, ratio), default=0)


def _candidate_keys(
    views: Sequence[RequestView], ratio: int, maxima: Sequence[int] | None = None,
) -> tuple[int, int]:
    """Completed keys of the arch35 scan and of its physical cache payload.

    The scan walks the largest populated cache in one owner wave; the payload
    is every distinct cache row. Each private request owns its own rows, so
    two requests with 1,024 keys each fetch 2,048 rows, not the larger of the
    two. Requests naming the same shared prefix key read one physical union.
    """
    shared: dict[str, int] = {}
    private = 0
    largest = 0
    for index, view in enumerate(views):
        keys = (int(maxima[index]) if maxima is not None
                else _view_completed_keys(view, ratio))
        largest = max(largest, keys)
        context = max(0, int(view.context or 0))
        prefix = max(0, min(int(view.prefix_tokens or 0), context))
        token = str(view.prefix_cache_key or "")
        if prefix and token:
            shared_keys = min(keys, prefix if ratio <= 1 else (prefix // ratio))
            shared[token] = max(shared.get(token, 0), shared_keys)
            private += max(0, keys - shared_keys)
        else:
            private += keys
    payload = sum(shared.values()) + private
    scan = max(largest, max(shared.values(), default=0))
    return scan, payload


def _request_key_spans(
    row_sets: Iterable[Iterable[int]], views: Sequence[RequestView], ratio: int, shared: bool,
) -> tuple[_RequestKeySpan, ...]:
    """Compact per-request (rle_row_keys, prefix_extent, prefix_key) spans."""
    spans = []
    for values, view in zip(row_sets, views, strict=True):
        key = view.prefix_cache_key if shared else ""
        extent = min(view.prefix_tokens, view.context) // max(1, ratio) if key else 0
        spans.append((_rle_encode(values), extent, key))
    return tuple(spans)


def declare_arch35(
    builder: _IndexerBuilder, *, deps: Sequence[str], views: Sequence[RequestView], plan: LayerPlan,
    quant: QuantSpec, parallel: ParallelSpec, block_size: int | None = None,
    prefix_cache_mode: str = "private",
) -> str:
    """Declare the CANN 9.2.1 arch35 FP8 (`quant_mode=1`) indexer planner.

    `W_T = ceil(T / C_AIC)` owners each walk `ceil(K / 1024)` valid key blocks:
    one FP8 Cube dot of `2 * H * 128 * valid_keys`, then the `H`-independent
    rolling per-token AIV TopK merge of that block. Only the final INT32 token
    indices reach GM; the score plane stays on chip.
    """
    del block_size
    ratio = plan.compress_ratio
    noncausal = bool(plan.noncausal_attention if plan is not None else False)
    row_sets = tuple(_view_row_keys(v, ratio, noncausal) for v in views)
    row_completed = tuple(n for values in row_sets for n in values)
    view_max = tuple(max(values, default=0) for values in row_sets)
    shared = prefix_cache_mode == "shared"
    keys = max(view_max, default=0)
    payload_keys = _candidate_keys(views, ratio, view_max)[1] if shared else sum(view_max)
    request_spans = _request_key_spans(row_sets, views, ratio, shared)
    wave_ranges = _wave_key_ranges_from_spans(request_spans, INDEXER_WAVE_ROWS)
    tokens = len(row_completed)
    _check_arch35_domain(plan, quant, parallel, keys, tokens)
    heads, width = plan.index_heads, plan.index_dim
    width = width if isinstance(width, int) and width > 0 else NATIVE_HEAD_DIM
    from mindie_agent.sim.catalog.cache_format import CacheFormat, cache_format
    declared = config_mapping({key: value for key, value in builder.model.metadata}.get("cache_representations", {}))
    if "index_k" in declared and cache_format(builder.model, "index_k") != CacheFormat(
            ARCH35_INDEX_DTYPE, width, ARCH35_SCALE_DTYPE):
        raise ModelingError("quant_lightning_indexer_v2_arch35_domain_mismatch")
    key_row_bytes = width + FP32_BYTES
    blocks = 0
    if keys > 0:
        blocks = key_blocks(keys)
    keys_padded = blocks * 1024
    runs = _rle_encode(row_completed)
    waves: int = indexer_waves(tokens)
    ledger: _Arch35Ledger = {
        "query_rows": int(tokens), "wave_rows": INDEXER_WAVE_ROWS,
        "waves": waves, "blocks": blocks,
        "heads": heads, "width": width, "keys": keys_padded,
        "keys_padded": keys_padded,
        "completed_keys": keys, "payload_keys": payload_keys,
        "row_completed_keys": runs,
        "key_row_bytes": key_row_bytes, "wave_key_ranges": wave_ranges,
        "request_key_spans": request_spans,
        "output_bytes": float(tokens) * plan.index_topk * INT32_BYTES,
    }
    # Hardware-independent compulsory lower bound (single wave over all rows)
    # guarantees OpSpec floor <= physical plan for every active AIC count.
    floor_wave_rows = max(1, int(tokens))
    floor_ledger: _Arch35Ledger = {
        **ledger,
        "wave_rows": floor_wave_rows,
        "waves": 1 if tokens else 0,
        "wave_key_ranges": _wave_key_ranges_from_spans(request_spans, floor_wave_rows),
    }
    work: Work = arch35_indexer_work(floor_ledger)
    result = builder.work(ARCH35_RECIPE, deps, (tokens, heads, width), family="indexer", dtype=ARCH35_INDEX_DTYPE)
    floor = work.apply(builder.ops[-1])
    resources = ResourceWorkTerms(
        aic_flops=(("fp8_e4m3", floor.flops),), aiv_ops=floor.vector_ops,
        mte2_aic_bytes=floor.mte2_bytes, mte3_bytes=floor.mte3_bytes,
        hbm_read_bytes=floor.hbm_bytes - floor.mte3_bytes, hbm_write_bytes=floor.mte3_bytes,
    )
    builder.ops[-1] = _indexer_contracts(
        replace(floor, coverage="arch35_fp8_wave_block_indexer_program"), source=_ARCH35_SOURCE,
        native_kind=ARCH35_IMPLEMENTATION, tokens=tokens, heads=heads, width=width,
        plan=plan, views=views, scanned_rows=keys, dtype=DTypeCode.FP8_E4M3,
        scale_dtype=DTypeCode.FP32, weight_dtype=DTypeCode.FP32, work=resources,
        block_size=None, shared_prefix=shared,
    )
    return result


def declare(
    builder: _IndexerBuilder, *, deps: Sequence[str], views: Sequence[RequestView], plan: LayerPlan,
    quant: QuantSpec, parallel: ParallelSpec, block_size: int | None = None,
    prefix_cache_mode: str = "private",
) -> str:
    """Declare the supported complete boundary without inferring native owners.

    ``block_size`` is the actual KV/index key block size from the runtime. The
    host tiler requires a multiple of 16 in (0, 1024]; T14 must pass it through
    the normal builder option when available. When absent, the domain is not
    silently assumed: the ledger records that the runtime parameter was not
    supplied.
    """
    if quant.index_dtype == ARCH35_INDEX_DTYPE:
        return declare_arch35(builder, deps=deps, views=views, plan=plan,
                              quant=quant, parallel=parallel,
                              block_size=block_size, prefix_cache_mode=prefix_cache_mode)
    _check_domain(plan, quant, parallel, block_size)
    tokens = sum(view.q_len for view in views)
    # Compressed-key counts follow each owned span (causal or noncausal).
    # PCP chunks pass query_ranges; padding and cache allocation do not create index work.
    ratio = plan.compress_ratio
    noncausal = bool(plan.noncausal_attention if plan is not None else False)
    spans = tuple((view, start, end) for view in views for start, end in _owned_spans(view))
    span_geometry = tuple((end - start, view.context + start, int(view.kv_len)) for view, start, end in spans)
    heads, width = plan.index_heads, plan.index_dim
    pairs, visible_rows, sentinel_fills, topk_comparisons = _span_metrics(
        span_geometry, ratio, plan.index_topk, noncausal=noncausal,
    )
    # QueryNd2Nz, ProcessVec0 and WeightDmaCopy all execute under the same
    # isFirstS2InnerLoop guard strictly for query rows with >= 1 visible compressed key.
    active_query_rows = visible_rows
    query_bytes = active_query_rows * heads * width
    key_bytes = pairs * width
    scale_weight_bytes = active_query_rows * heads * FP32_SCALE_WEIGHT_BYTES + pairs * 2
    # Source Vec0 broadcasts (weight * query_scale) over the M=16 matrix
    # axis once per active query owner on isFirstS2InnerLoop, and writes/reads
    # that small operand through GM. Only the reduced FP32 score is materialized
    # in GM per pair, not the 64-head INT32 QK result.
    weight_workspace_bytes = active_query_rows * heads * HEAD_REDUCTION_CUBE_TILE_ROWS * 2
    score_workspace_bytes = pairs * FP32_SCORE_BYTES
    output_bytes = tokens * plan.index_topk * (INDEX_ELEMENT_BYTES + FP32_SCORE_BYTES)
    aic_read_bytes = query_bytes + key_bytes + weight_workspace_bytes
    aiv_read_bytes = scale_weight_bytes + score_workspace_bytes
    read_bytes = aic_read_bytes + aiv_read_bytes
    mte3_write_bytes = weight_workspace_bytes + output_bytes
    # ProcessQk loads query/key from L1 to L0A/L0B; ProcessWs loads the FP16
    # score tensor (written to L1 by FixpSToL1) and broadcasted FP16 weights.
    mte1_bytes = (aic_read_bytes + 2 * pairs * heads) if pairs else 0
    reduction = QuantIndexerV2Reduction(
        HEAD_REDUCTION_CUBE_TILE_ROWS, active_query_rows, QUANT_WEIGHT_OPS_PER_HEAD, topk_comparisons, sentinel_fills,
    )
    reduce_flops, vector = reduction.arithmetic(pairs, heads)
    matrix = (DTypeFlops(DTypeCode.INT8, 2 * pairs * heads * width),
              DTypeFlops(DTypeCode.FP16, reduce_flops))
    fixpipe = 2 * pairs * heads + FP32_SCORE_BYTES * pairs
    result = builder.work(
        RECIPE, deps, (tokens, 1, plan.index_topk), flops=sum(item.flops for item in matrix),
        vector=vector, read=read_bytes, write=mte3_write_bytes, family="indexer", dtype="int8",
    )
    # Reduced scores are written by Fixpipe directly to GM.
    resources = ResourceWorkTerms(
        aic_flops=(("int8", matrix[0].flops), ("fp16", matrix[1].flops)), aiv_ops=vector,
        mte1_bytes=mte1_bytes, mte2_aic_bytes=aic_read_bytes, mte2_aiv_bytes=aiv_read_bytes,
        mte3_bytes=mte3_write_bytes, fixpipe_bytes=fixpipe, hbm_read_bytes=read_bytes,
        hbm_write_bytes=mte3_write_bytes + score_workspace_bytes,
    )
    op = replace(
        builder.ops[-1], matrix_flops_typed=matrix, hbm_bytes=read_bytes + resources.hbm_write_bytes,
        coverage="tiled_quantized_indexer_service_pipeline",
    )
    builder.ops[-1] = _indexer_contracts(
        op, source=SOURCE, native_kind="VllmAscendQuantLightningIndexerV2", tokens=tokens,
        heads=heads, width=width, plan=plan, views=views, scanned_rows=pairs, dtype=DTypeCode.INT8,
        scale_dtype=DTypeCode.FP16, weight_dtype=DTypeCode.FP16, work=resources, block_size=block_size,
        shared_prefix=prefix_cache_mode == "shared", reduction=Slot.of(reduction),
    )
    op = builder.ops[-1]
    builder.ops[-1] = op.with_quant(replace(op.quant, fixpipe_bytes=Slot.of(fixpipe)))
    return result
