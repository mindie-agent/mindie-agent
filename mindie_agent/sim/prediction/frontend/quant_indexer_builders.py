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
from typing import TYPE_CHECKING, NotRequired, TypeAlias, TypedDict

from mindie_agent.contracts.abi_registry.symbols import CANN_QUANT_LIGHTNING_INDEXER_V2_ARCH35
from mindie_agent.sim.catalog.attention_common import _floor_sum
from mindie_agent.sim.catalog.implementation_evidence import ASCEND_CALLER_REPOSITORY
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import (
    QuantIndexerV2Reduction,
    SparseIndexerKernelSpec,
    visible_index_pairs,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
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
from mindie_agent.sim.prediction.fusion_regions import lookup_or
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.values.typed import LoweringValue, typed_value
from mindie_agent.sim.schema.common import ModelingError

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.mechanism import Work
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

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
INT8_RANKING_KEY_BYTES = 2
INT8_HEAD_VECTOR_OPS = 4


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


INT8_QLI_OPERANDS = ("q", "k", "w", "q_descale", "k_descale")


_ARCH35_INT8_SOURCE = DeclarationSource(
    name=IMPLEMENTATION, repository=ASCEND_CALLER_REPOSITORY.reference,
    revision="a28bbccfd85bd09d749ba6ce3a644a9f6b14a022",
    path="csrc/attention/quant_lightning_indexer_v2/op_kernel/arch35/quant_lightning_indexer_v2_service_cube_arch35.h",
    line=Slot.of(673), sha256="335ed4f409314a45581994abbb076cb7e7b36a0389c0dbc4c7a12dbe7f2534f0",
)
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


def _logical_role(phase: str) -> LogicalRole:
    match phase:
        case "draft_prefill":
            return "draft"
        case "denoise_step":
            return "denoise"
        case (
            "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode"
            | "vision_encode" | "draft" | "verify"
        ):
            return phase
        case _:
            raise ModelingError(f"unsupported_quant_indexer_phase:{phase}")


def _indexer_contracts_logical(
    node: LogicalOpNode, *, source: DeclarationSource, native_kind: str, tokens: int, heads: int,
    width: int, plan: LayerPlan, views: Sequence[RequestView], scanned_rows: int,
    dtype: DTypeCode, scale_dtype: DTypeCode, weight_dtype: DTypeCode, work: ResourceWorkTerms,
    block_size: int | None, shared_prefix: bool, reduction: Slot[QuantIndexerV2Reduction] = EMPTY_SLOT,
) -> LogicalOpNode:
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
        quant_v2_vector_reduction=int8 and not reduction.present,
        shared_prefix=shared_prefix, quant_v2_reduction=reduction, request_spans=tuple(
            (end - start, max(0, int(view.kv_len)) if plan.noncausal_attention else view.context + end)
            for view in views for start, end in _owned_spans(view)
        ),
    )
    native_call = NativeCallDeclaration(
        implementation=Slot.of(source.name), source=Slot.of(source), inputs=native_inputs, outputs=native_outputs,
        native_kinds=(native_kind,), query_rows=Slot.of(tokens),
    )
    return replace(
        node, source_boundary="kernel",
        ports=OpPortContract(
            tensor_inputs=(query, cache),
            tensor_outputs=(output, native_outputs[1]) if int8 else (output,),
            native_tensor_view=Slot.of(output),
            source_views=native_inputs if int8 else (),
        ),
        quant=OpQuantContract(
            query_dtype=Slot.of(dtype), kv_cache_dtype=Slot.of(dtype),
            scale_dtype=Slot.of(scale_dtype), weight_dtype=Slot.of(weight_dtype),
            selection_output_dtype=Slot.of(DTypeCode.INT32),
        ),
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


def bind_indexer_cache_logical(
    value: LoweringValue, source: LogicalOpNode, spec: Slot[SparseIndexerKernelSpec], *, rank: int, draft: bool,
) -> LoweringValue:
    """A carry view supplies historical keys even when the current group is incomplete."""
    attn = source.execution.attention
    prefix = f"r{rank}:" + ("draft." if draft else "") + "index"
    if (spec.present and source.semantic_kind == "view" and attn.cache_kind == Slot.of("index_store")
            and attn.valid_store_rows == Slot.of(0)):
        geo = spec.value
        rows = sum(kv // geo.compress_ratio for _, kv in geo.request_spans)
        cache = typed_value(
            producer=f"{prefix}.l{source.layer_idx}.key_cache", output="key_cache", dtype=value["dtype"],
            shape=(rows, geo.index_dim), role="input", source="index_cache_carry",
        )
        return {**cache, "consumer_field": "key_cache"}
    if source.semantic_kind == "indexer_quant_cache" and value["output"] in {"key_cache", "scale_cache"}:
        plane = ".scale" if value["output"] == "scale_cache" else ""
        return {**value, "producer": f"{prefix}{plane}.l{source.layer_idx}.{value['output']}"}
    return value


def bind_indexer_v2_operands_logical(
    node: LogicalOpNode, inputs: tuple[LoweringValue, ...],
    produced: Mapping[str, tuple[LoweringValue, ...]], rank: int,
) -> tuple[LoweringValue, ...]:
    """Bind quant_lightning_indexer_v2 physical inputs purely from SSA ``LogicalOpNode`` source views."""
    query, weights, *_ = inputs
    source = produced[query["producer"]]
    q_scale = next((value for value in source if value["output"] == "index_scales"), None)
    if q_scale is None:
        raise ModelingError(f"quant_indexer_v2_query_descale_required:{node.op_id}")
    cache = f"r{rank}:index.l{node.layer_idx}"
    bound: list[LoweringValue] = []
    for view, value, buffer in zip(
        node.ports.source_views, (query, None, weights, q_scale, None),
        ("", f"{cache}.key_cache", "", "", f"{cache}.scale_cache"), strict=True,
    ):
        role, dtype, shape = view.port.value, view.dtype.value.value, view.shape.value
        if value is not None and (value["dtype"] != dtype or prod(shape) != prod(value["logical_shape"])):
            raise ModelingError(f"quant_indexer_v2_operand_mismatch:{node.op_id}:{role}")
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
    """Validate the adapter's selected INT8 recipe on either architecture.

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


def _declare_arch35_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: str,
    model: ModelSpec, deps: Sequence[str], views: Sequence[RequestView], plan: LayerPlan,
    quant: QuantSpec, parallel: ParallelSpec, block_size: int | None = None,
    prefix_cache_mode: str = "private",
) -> LogicalOpNode:
    """Emit CANN 9.2.1 arch35 FP8 (``quant_mode=1``) indexer planner as a pure SSA ``LogicalOpNode``."""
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
    wave_ranges = wave_key_ranges_from_spans(request_spans, INDEXER_WAVE_ROWS)
    tokens = len(row_completed)
    _check_arch35_domain(plan, quant, parallel, keys, tokens)
    heads, width = plan.index_heads, plan.index_dim
    width = width if isinstance(width, int) and width > 0 else NATIVE_HEAD_DIM
    from mindie_agent.sim.catalog.cache_format import CacheFormat, cache_format
    if model.cache_policy.region_spec("index_k").present and cache_format(model, "index_k") != CacheFormat(
            ARCH35_INDEX_DTYPE, width, ARCH35_SCALE_DTYPE):
        raise ModelingError("quant_lightning_indexer_v2_arch35_domain_mismatch")
    key_row_bytes = width + FP32_BYTES
    blocks = key_blocks(keys) if keys > 0 else 0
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
    floor_wave_rows = max(1, int(tokens))
    floor_ledger: _Arch35Ledger = {
        **ledger,
        "wave_rows": floor_wave_rows,
        "waves": 1 if tokens else 0,
        "wave_key_ranges": wave_key_ranges_from_spans(request_spans, floor_wave_rows),
    }
    work: Work = arch35_indexer_work(floor_ledger)
    total_flops = sum(v for v in work.matrix.values() if v)
    res_map = work.resources
    hbm_total = float(lookup_or(res_map, "hbm", 0.0))
    mte2_total = float(lookup_or(res_map, "mte2", 0.0))
    mte3_total = float(lookup_or(res_map, "mte3", 0.0))
    vec_total = float(lookup_or(res_map, "vector", 0.0))
    resources = ResourceWorkTerms(
        aic_flops=(("fp8_e4m3", total_flops),), aiv_ops=vec_total,
        mte2_aic_bytes=mte2_total, mte3_bytes=mte3_total,
        hbm_read_bytes=hbm_total - mte3_total, hbm_write_bytes=mte3_total,
    )
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    x_val = ssa.input("x", (tokens, heads, width), DTypeCode.FP8_E4M3, producer=NodeId(deps[0]) if deps else None)
    ssa.native_vector(
        ((PortName("x"), x_val),), family=OpFamilyId("indexer"), output_dtype=Slot.of(DTypeCode.FP8_E4M3),
        extra_deps=tuple(NodeId(dep) for dep in deps), name=ARCH35_RECIPE,
    )
    (node,) = ssa.emit_logical_nodes()
    return _indexer_contracts_logical(
        replace(node, data_deps=tuple(deps)), source=_ARCH35_SOURCE,
        native_kind=ARCH35_IMPLEMENTATION, tokens=tokens, heads=heads, width=width,
        plan=plan, views=views, scanned_rows=keys, dtype=DTypeCode.FP8_E4M3,
        scale_dtype=DTypeCode.FP32, weight_dtype=DTypeCode.FP32, work=resources,
        block_size=None, shared_prefix=shared,
    )


def _declare_logical(
    *, arch: str, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: str,
    model: ModelSpec, deps: Sequence[str], views: Sequence[RequestView], plan: LayerPlan,
    quant: QuantSpec, parallel: ParallelSpec, block_size: int | None = None,
    prefix_cache_mode: str = "private",
) -> LogicalOpNode:
    """Emit complete quant_lightning_indexer_v2 boundary as a pure SSA ``LogicalOpNode``."""
    if arch not in {"A2", "A3", "A5"} or (arch != "A5" and quant.index_dtype == ARCH35_INDEX_DTYPE):
        raise ModelingError(f"quant_lightning_indexer_v2_arch_mismatch:{arch}:{quant.index_dtype}")
    if quant.index_dtype == ARCH35_INDEX_DTYPE:
        return _declare_arch35_logical(
            prefix=prefix, stage=stage, layer=layer, requests=requests, phase=phase, model=model,
            deps=deps, views=views, plan=plan, quant=quant, parallel=parallel,
            block_size=block_size, prefix_cache_mode=prefix_cache_mode,
        )
    _check_domain(plan, quant, parallel, block_size)
    tokens = sum(view.q_len for view in views)
    ratio = plan.compress_ratio
    noncausal = bool(plan.noncausal_attention if plan is not None else False)
    spans = tuple((view, start, end) for view in views for start, end in _owned_spans(view))
    span_geometry = tuple((end - start, view.context + start, int(view.kv_len)) for view, start, end in spans)
    heads, width = plan.index_heads, plan.index_dim
    pairs, visible_rows, sentinel_fills, topk_comparisons = _span_metrics(
        span_geometry, ratio, plan.index_topk, noncausal=noncausal,
    )
    active_query_rows = visible_rows
    query_bytes = active_query_rows * heads * width
    key_bytes = pairs * width
    scale_weight_bytes = active_query_rows * heads * FP32_SCALE_WEIGHT_BYTES + pairs * 2
    output_bytes = tokens * plan.index_topk * (INDEX_ELEMENT_BYTES + FP32_SCORE_BYTES)
    int8_flops = 2 * pairs * heads * width
    reduction: Slot[QuantIndexerV2Reduction] = EMPTY_SLOT
    if arch == "A5":
        # The per-token INT8 mode sends QK from L0C to UB. Vec1 applies both
        # descales, ReLU and head weighting/reduction. Only the ranking keys
        # visit GM. Actual tiles, padding, reloads and L2 hits belong to the leaf.
        source = _ARCH35_INT8_SOURCE
        fixpipe = FP32_SCORE_BYTES * pairs * heads
        score_bytes = pairs * INT8_RANKING_KEY_BYTES
        vector: float = INT8_HEAD_VECTOR_OPS * pairs * heads + sentinel_fills
        aic_read_bytes = query_bytes + key_bytes
        aiv_read_bytes = scale_weight_bytes + score_bytes
        resources = ResourceWorkTerms(
            aic_flops=(("int8", int8_flops),), aiv_ops=vector, fixpipe_bytes=fixpipe,
            mte1_bytes=aic_read_bytes, mte2_aic_bytes=aic_read_bytes, mte2_aiv_bytes=aiv_read_bytes,
            mte3_bytes=output_bytes + score_bytes, hbm_read_bytes=aic_read_bytes + aiv_read_bytes,
            hbm_write_bytes=output_bytes + score_bytes,
        )
    else:
        source = SOURCE
        weight_workspace_bytes = active_query_rows * heads * HEAD_REDUCTION_CUBE_TILE_ROWS * 2
        score_workspace_bytes = pairs * FP32_SCORE_BYTES
        aic_read_bytes = query_bytes + key_bytes + weight_workspace_bytes
        aiv_read_bytes = scale_weight_bytes + score_workspace_bytes
        mte3_write_bytes = weight_workspace_bytes + output_bytes
        mte1_bytes = (aic_read_bytes + 2 * pairs * heads) if pairs else 0
        reduction = Slot.of(QuantIndexerV2Reduction(
            HEAD_REDUCTION_CUBE_TILE_ROWS, active_query_rows, QUANT_WEIGHT_OPS_PER_HEAD,
            topk_comparisons, sentinel_fills,
        ))
        reduce_flops, vector = reduction.value.arithmetic(pairs, heads)
        fixpipe = 2 * pairs * heads + FP32_SCORE_BYTES * pairs
        resources = ResourceWorkTerms(
            aic_flops=(("int8", int8_flops), ("fp16", reduce_flops)), aiv_ops=vector,
            mte1_bytes=mte1_bytes, mte2_aic_bytes=aic_read_bytes, mte2_aiv_bytes=aiv_read_bytes,
            mte3_bytes=mte3_write_bytes, fixpipe_bytes=fixpipe, hbm_read_bytes=aic_read_bytes + aiv_read_bytes,
            hbm_write_bytes=mte3_write_bytes + score_workspace_bytes,
        )
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    x_val = ssa.input("x", (tokens, 1, plan.index_topk), DTypeCode.INT8, producer=NodeId(deps[0]) if deps else None)
    ssa.native_vector(
        ((PortName("x"), x_val),), family=OpFamilyId("indexer"), output_dtype=Slot.of(DTypeCode.INT8),
        extra_deps=tuple(NodeId(dep) for dep in deps), name=RECIPE,
    )
    (node,) = ssa.emit_logical_nodes()
    bound = _indexer_contracts_logical(
        replace(node, data_deps=tuple(deps)), source=source, native_kind="VllmAscendQuantLightningIndexerV2",
        tokens=tokens, heads=heads, width=width, plan=plan, views=views, scanned_rows=pairs,
        dtype=DTypeCode.INT8, scale_dtype=DTypeCode.FP16, weight_dtype=DTypeCode.FP16,
        work=resources, block_size=block_size, shared_prefix=prefix_cache_mode == "shared",
        reduction=reduction,
    )
    return replace(bound, quant=replace(bound.quant, fixpipe_bytes=Slot.of(fixpipe)))


declare_arch35_logical = _declare_arch35_logical
declare_logical = _declare_logical
