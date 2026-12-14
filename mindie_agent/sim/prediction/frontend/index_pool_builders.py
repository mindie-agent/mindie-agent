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

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from itertools import pairwise
from types import MappingProxyType
from typing import TYPE_CHECKING

from mindie_agent.sim.catalog.cache import index_row_bytes
from mindie_agent.sim.catalog.index_pool import PoolSelection, pool_selection
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId
from mindie_agent.sim.ir.leaf_specs import CompressionPoolParams
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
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
    NativeCallDeclaration,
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
    index_plane_store_logical,
    index_representation_logical,
)
from mindie_agent.sim.prediction.frontend.mla_compression_builders import (
    resolve_quant_matmul_contracts_logical,
)
from mindie_agent.sim.prediction.frontend.mla_tensor_declarations import (
    index_layer_norm_logical,
)
from mindie_agent.sim.prediction.fusion_regions import node_primary_shape
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.structure_groups import declare_group
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_codec import freeze_json
from mindie_agent.sim.schema.json_wire import project_json

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.workload import RequestView


_CALLER_ASCEND_CALLER_UPSTREAM = SourceRef("vllm-project/vllm-ascend", "", "", "")
_CALLER_ATTENTION_INDEXER_KPOOL_PY = SourceRef("", "", "vllm_ascend/attention/indexer_kpool.py", "")
_CALLER_MODELS_GLM5NEXT_ATTENTION_PY = SourceRef("", "", "vllm_ascend/models/glm5next/attention.py", "")
_CALLER_MODELS_GLM5NEXT_SPARSE_ATTN_INDEXER_KPOOL_PY = SourceRef("", "", "vllm_ascend/models/glm5next/sparse_attn_indexer_kpool.py", "")
_CALLER_OPS_TRITON_GLM5_NEXT_KPOOL_TAIL_COMPRESS_PY = SourceRef("", "", "vllm_ascend/ops/triton/glm5_next_kpool_tail_compress.py", "")
_CALLER_OPS_TRITON_GLM5_NEXT_LIGHTNING_INDEXER_PY = SourceRef("", "", "vllm_ascend/ops/triton/glm5_next_lightning_indexer.py", "")

POOL_ROW_PAIR_BYTES = 8
_TAIL_PLANES = 2
_TAIL_RANK = 3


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
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


def _node_dtype(nodes: Sequence[LogicalOpNode], op_id: str, fallback: str) -> str:
    node = next((item for item in reversed(nodes) if item.op_id == op_id), None)
    if node is None:
        return fallback
    return node.quant.output_format.text_or("") or (
        node.logical_outputs[0].dtype.value if node.logical_outputs else fallback
    )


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
                result.append(replace(
                    view, q_len=hi - lo, query_ranges=tuple(ranges),
                    global_q_len=view.global_q_len or view.q_len,
                ))
            else:
                shift = lo - pos
                new_context = view.context + shift
                new_q_len = hi - lo
                new_global_q = max(new_q_len, view.kv_len - new_context)
                result.append(replace(
                    view, q_len=new_q_len, context=new_context, global_q_len=new_global_q,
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
        costs.append(costs[-1] + completed_prefix(v.context + v.q_len, pool) - completed_prefix(v.context, pool))
    if costs[-1] < MIN_SHARD_SCORE_PAIRS:
        return (rows,)

    def cumulative(index: int) -> int:
        j = bisect_left(ends, index + 1) - 1
        ctx = views[j].context
        return costs[j] + completed_prefix(ctx + index + 1 - ends[j], pool) - completed_prefix(ctx, pool)

    cuts = [0]
    for rank in range(1, width):
        cut = bisect_left(range(rows), rank * costs[-1] // width, key=cumulative)
        cuts.append(min(rows - (width - rank), max(cuts[-1] + 1, cut)))
    cuts.append(rows)
    return tuple(b - a for a, b in pairwise(cuts))


def _selection_for(view: RequestView, plan: LayerPlan) -> PoolSelection:
    """One request ledger. PCP DualChunkSwap sums each owned query span."""
    tail = plan.index_kpool_always_select_tail
    noncausal = bool(plan.noncausal_attention)
    ranges = view.query_ranges or ()
    if not ranges:
        return pool_selection(
            view.q_len, view.context, plan.index_topk, plan.index_kpool,
            always_select_tail=tail, noncausal=noncausal, kv_len=Slot.of(view.kv_len),
        )
    parts = [
        pool_selection(
            end - start, view.context + start, plan.index_topk, plan.index_kpool,
            always_select_tail=tail, noncausal=noncausal, kv_len=Slot.of(view.kv_len),
        )
        for start, end in ranges
    ]
    retained = min(sum(end - start for start, end in ranges), plan.index_kpool)
    return PoolSelection(
        sum(part.scanned_pools for part in parts),
        sum(part.selected_pools for part in parts),
        sum(part.selected_tokens for part in parts),
        sum(part.causal_tail_tokens for part in parts),
        sum(part.completed_pools for part in parts),
        sum(part.historical_pool_rows for part in parts),
        retained,
    )


def _geometry(views: Iterable[RequestView], plan: LayerPlan) -> tuple[PoolSelection, ...]:
    return tuple(_selection_for(view, plan) for view in views)


def _causal_token_pairs(views: Iterable[RequestView], *, noncausal: bool = False) -> int:
    """Visible token pairs. Owned spans use their global start, not q_len at context."""
    total = 0
    for view in views:
        ranges = view.query_ranges or ()
        if noncausal:
            q_cnt = sum(end - start for start, end in ranges if end > start) if ranges else view.q_len
            total += q_cnt * view.kv_len
        elif ranges:
            total += sum(
                (end - start) * (view.context + start) + (end - start) * (end - start + 1) // 2
                for start, end in ranges
            )
        else:
            query = view.q_len
            total += query * view.context + query * (query + 1) // 2
    return total


def _tail_memory_accesses_logical(
    views: Iterable[RequestView], geometry: Iterable[PoolSelection], plan: LayerPlan,
    width: int, *, tail_node: LogicalOpNode, storage_prefix: str = "",
) -> tuple[MemoryAccessDeclaration, ...]:
    """Derive typed per-request tail ring ``MemoryAccessDeclaration``s from ``tail_node``."""
    pool = int(plan.index_kpool)
    typed_rows: int | None = None
    typed_width: int | None = None
    shape = node_primary_shape(tail_node)
    if len(shape) == _TAIL_RANK:
        typed_rows, planes, typed_width = int(shape[0]), int(shape[1]), int(shape[2])
        if planes != _TAIL_PLANES:
            raise ModelingError("index_pool_tail_typed_planes_invalid")
    state_owner = storage_prefix or "index_pool_tail"
    eff_width = int(typed_width) if typed_width is not None else width
    accesses: list[MemoryAccessDeclaration] = []
    for view, g in zip(views, geometry, strict=True):
        rows = min(int(g.retained_tail_rows), pool)
        if rows <= 0:
            continue
        if typed_rows is not None and rows > typed_rows:
            raise ModelingError("index_pool_tail_typed_rows_smaller_than_retained")
        storage = f"index_pool_tail:{state_owner}:{view.request_id}"
        accesses.append(MemoryAccessDeclaration(storage, "write", float(rows * eff_width * POOL_ROW_PAIR_BYTES)))
    return tuple(accesses)


def _packed_cache_views_logical(
    nodes: Sequence[LogicalOpNode], values: str, quant: QuantSpec, width: int, completed: int,
) -> tuple[CacheRepresentation, tuple[TensorGeometry, ...]]:
    value = next((node for node in nodes if node.op_id == values), None)
    precision = value.quant if value is not None else EMPTY_OP_QUANT_CONTRACT
    scale_count = precision.scale_count.value_or(0)
    output = value.ports.tensor_outputs[0] if value is not None and value.ports.tensor_outputs else None
    dtype = DTypeCode(
        output.dtype.text_or(quant.index_dtype) if output is not None
        else precision.output_format.text_or(quant.index_dtype)
    )
    scale = precision.scale_format.value_or("none")
    payload_bytes = width * dtype_bytes(dtype.value)
    row_bytes = int(
        value.execution.memory.physical_row_bytes.value_or(payload_bytes)
        if value is not None else payload_bytes
    )
    scale_dtype = Slot.of(DTypeCode(scale)) if scale_count and scale not in {"", "none"} else EMPTY_SLOT
    cache = CacheRepresentation(
        "index_pool", dtype, scale_dtype=scale_dtype, suffix_elements=Slot.of(scale_count),
        packed_elements=Slot.of(precision.packed_elements.value_or(1) or 1), row_bytes=Slot.of(row_bytes),
        producer=Slot.of(NodeId(values)), layout=Slot.of("packed_k_plus_scale_suffix" if scale_dtype.present else "k_only"),
    )
    inputs = [TensorGeometry(
        PortName("index_k"), dtype=Slot.of(dtype), shape=Slot.of((completed, width)),
        producer=Slot.of(NodeId(values)),
        producer_port=Slot.of(PortName("payload" if value is not None and value.semantic_kind == "quantize" else "output")),
    )]
    if scale_dtype.present:
        scale_shape = precision.native_scale_shape.value_or(precision.scale_shape.value_or(()))
        inputs.append(TensorGeometry(
            PortName("index_scales"), dtype=scale_dtype, shape=Slot.of(scale_shape),
            producer=Slot.of(NodeId(values)), producer_port=Slot.of(PortName("index_scales")),
        ))
    return cache, tuple(inputs)


def _merge_matmul_exec(base: OpExecutionContract, extra: OpExecutionContract) -> OpExecutionContract:
    return replace(
        base,
        attention=extra.attention,
        lowering=replace(base.lowering, native_source=extra.lowering.native_source),
    )


def _emit_matmul_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], role: LogicalRole,
    source: str, m: int, n: int, k: int, name: str, category: str, matmul_quant: QuantSpec,
    common: OpExecutionContract, ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
) -> LogicalOpNode:
    act, w, out, comp, qc, ex = resolve_quant_matmul_contracts_logical(matmul_quant, category, m, n, k)
    ssa = LogicalGraphBuilder(prefix=prefix, layer_idx=layer, role=role, stage=stage, requests=requests)
    ssa.matmul(
        ssa.input("x", (m, k), act, producer=NodeId(source)), weight_shape=(n, k), transpose_b=True,
        output_dtype=Slot.of(out), weight_dtype=Slot.of(w), compute_dtype=Slot.of(comp), name=name,
    )
    (node,) = ssa.emit_logical_nodes()
    return replace(node, data_deps=(source,), ports=ports, quant=qc, execution=_merge_matmul_exec(ex, common))


def _emit_vec_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], role: LogicalRole,
    inputs: tuple[tuple[str, tuple[int, ...], DTypeCode, str], ...],
    family: str, out_dt: DTypeCode, name: str, out_port: tuple[str, tuple[int, ...]] | None = None,
    extra_deps: tuple[str, ...] = (),
) -> LogicalOpNode:
    ssa = LogicalGraphBuilder(prefix=prefix, layer_idx=layer, role=role, stage=stage, requests=requests)
    args = tuple((PortName(p), ssa.input(p, sh, dt, producer=NodeId(src))) for p, sh, dt, src in inputs)
    nc = (
        Slot.of(NativeCallDeclaration(outputs=(TensorGeometry(PortName(out_port[0]), Slot.of(out_dt), Slot.of(out_port[1])),)))
        if out_port is not None else EMPTY_SLOT
    )
    ssa.native_vector(args, family=OpFamilyId(family), output_dtype=Slot.of(out_dt), native_call=nc, extra_deps=tuple(NodeId(d) for d in extra_deps), name=name)
    (node,) = ssa.emit_logical_nodes()
    return node


def producer_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: str,
    source: str, views: Sequence[RequestView], plan: LayerPlan, model: ModelSpec,
    quant: QuantSpec, matmul_quant: QuantSpec, padded_tokens: int,
) -> tuple[tuple[LogicalOpNode, ...], str, str | None, str, tuple[str, ...]]:
    """Emit pure SSA KeyPool producer ``LogicalOpNode``s."""
    if (not plan.index_kpool_compress or plan.index_kpool <= 1
            or plan.index_input != "hidden" or plan.compress_ratio or plan.qk_rope_head_dim):
        raise ModelingError("index_pool_requires_hidden_nope_and_independent_token_kv")
    valid, count, width, pool = sum(v.q_len for v in views), padded_tokens, plan.index_dim, plan.index_kpool
    geometry = _geometry(views, plan)
    completed, retained = sum(g.completed_pools for g in geometry), sum(g.retained_tail_rows for g in geometry)
    role, act_dt = _logical_role(phase), parse_dtype_code(canonical_format(model.activation_dtype))
    emitted_all: list[LogicalOpNode] = []
    hidden = source
    if model.activation_dtype != "fp32":
        h_node = _emit_vec_logical(
            prefix=prefix, stage=stage, layer=layer, requests=requests, role=role,
            inputs=(("x", (count, model.hidden_size), act_dt, source),), family="cast", out_dt=DTypeCode.FP32,
            name="index_pool_hidden_fp32",
        )
        emitted_all.append(replace(
            h_node, data_deps=(source,), ports=EMPTY_OP_PORT_CONTRACT,
            quant=OpQuantContract(
                input_format=Slot.of(op_enums.parse_numeric_format(model.activation_dtype)),
                output_format=Slot.of(DTypeCode.FP32),
            ),
            execution=OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("cast")))),
        ))
        hidden = h_node.op_id
    fused_weights = matmul_quant.for_category("indexer.pool_projection") == matmul_quant.for_category("indexer.weights")
    rows = IntSpan(0, count)
    slices: tuple[PackedProjectionSlice, ...] = (PackedProjectionSlice(PortName("index_k"), rows, IntSpan(0, width)),)
    if fused_weights:
        slices += (PackedProjectionSlice(PortName("index_weights"), rows, IntSpan(width, width + plan.index_heads)),)
    common = OpExecutionContract(
        lowering=OpLoweringContract(native_source=Slot.of(_POOL_SOURCE)),
        attention=OpAttentionContract(compress_ratio=Slot.of(pool), query_rows=Slot.of(valid), physical_query_rows=Slot.of(count)),
    )
    key_node = _emit_matmul_logical(
        prefix=prefix, stage=stage, layer=layer, requests=requests, role=role, source=hidden,
        m=count, n=width + (plan.index_heads if fused_weights else 0), k=model.hidden_size,
        name="index_k_weights" if fused_weights else "index_k", category="indexer.pool_projection",
        matmul_quant=matmul_quant, common=common, ports=OpPortContract(packed_projection_slices=slices),
    )
    emitted_all.append(key_node)
    key = key_node.op_id
    (norm_node,) = index_layer_norm_logical(
        prefix=prefix, model=model, stage=stage, layer=layer, requests=requests, phase=phase,
        source=key, rows=count, width=width, input_dtype="fp32", output_dtype="fp32",
    )
    emitted_all.append(norm_node)
    normalized = norm_node.op_id
    gate_node = _emit_matmul_logical(
        prefix=prefix, stage=stage, layer=layer, requests=requests, role=role, source=hidden,
        m=count, n=width, k=model.hidden_size, name="index_pool_gate", category="indexer.pool_gate",
        matmul_quant=matmul_quant, common=common,
    )
    emitted_all.append(gate_node)
    gates = gate_node.op_id
    pool_geometry = CompressionPoolParams(completed, pool, width, index_pool=True)
    pooled_node = replace(
        _emit_vec_logical(
            prefix=prefix, stage=stage, layer=layer, requests=requests, role=role,
            inputs=(("norm", (count, width), DTypeCode.FP32, normalized), ("gates", (count, width), DTypeCode.FP32, gates)),
            family="index_pool", out_dt=DTypeCode.FP32, name="index_pool_compress", out_port=("output", (completed, pool, width)),
        ),
        data_deps=(normalized, gates),
        execution=replace(common, kernels=Slot.of(KernelExecutionDeclarations(compression_pool=Slot.of(pool_geometry)))),
        ports=OpPortContract(tensor_outputs=(TensorGeometry(PortName("output"), dtype=Slot.of(DTypeCode(model.activation_dtype)), shape=Slot.of((completed, width))),)),
    )
    emitted_all.append(pooled_node)
    pooled = pooled_node.op_id
    if retained:
        tail_raw = _emit_vec_logical(
            prefix=prefix, stage=stage, layer=layer, requests=requests, role=role,
            inputs=(("pooled", (completed, width), DTypeCode.FP32, pooled),), family="cache_store",
            out_dt=DTypeCode.FP32, name="index_pool_tail_store",
            out_port=("index_pool_tail", (retained, _TAIL_PLANES, width)), extra_deps=(normalized, gates),
        )
        tail_accesses = _tail_memory_accesses_logical(views, geometry, plan, width, tail_node=tail_raw, storage_prefix=prefix)
        tail_node = replace(
            tail_raw, data_deps=(pooled, normalized, gates), ports=OpPortContract(primary_output=Slot.of(PortName("index_pool_tail"))),
            execution=replace(
                common,
                attention=replace(common.attention, cache_kind=Slot.of("index_pool_tail"), tail_rows=Slot.of(retained), cache_visible=Slot.of(True)),
                memory=OpMemoryContract(memory_accesses=tail_accesses),
            ),
        )
        emitted_all.append(tail_node)
        tail = tail_node.op_id
    else:
        tail = pooled
    repr_nodes, values = index_representation_logical(
        prefix=prefix, stage=stage, layer=layer, requests=requests, phase=phase, name="index_key", value=pooled,
        rows=completed, width=width, quant=quant, model=model, plan=plan, rotate_basis=False, producer_node=pooled_node, matmul_quant=matmul_quant,
    )
    emitted_all.extend(repr_nodes)
    cache, inputs = _packed_cache_views_logical(emitted_all, values, quant, width, completed)
    if completed:
        control = tail if retained else ""
        if len(inputs) == _TAIL_PLANES:
            scales = inputs[1]
            (scale_store,) = index_plane_store_logical(
                prefix=prefix, stage=stage, layer=layer, requests=requests, phase=phase, name="index_scale_store",
                payload=scales, cache=CacheRepresentation("index_pool_scale", scales.dtype.value), kind="index_scale_store", control=control,
            )
            emitted_all.append(scale_store)
            control = scale_store.op_id
        (idx_store,) = index_plane_store_logical(
            prefix=prefix, stage=stage, layer=layer, requests=requests, phase=phase, name="index_store",
            payload=inputs[0], cache=cache, kind="index_store", control=control,
        )
        emitted_all.append(idx_store)
        stored = idx_store.op_id
    else:
        carry_node = replace(
            _emit_vec_logical(
                prefix=prefix, stage=stage, layer=layer, requests=requests, role=role, inputs=(),
                family="view", out_dt=cache.dtype, name="index_store", out_port=("output", (0, width)), extra_deps=(tail,),
            ),
            data_deps=(tail,), control_deps=(tail,),
            ports=OpPortContract(control_edges=Slot.of((ControlEdgeRecord(NodeId(tail)),)), materialized=Slot.of(False)),
            execution=OpExecutionContract(
                attention=OpAttentionContract(cache_kind=Slot.of("index_store"), valid_store_rows=Slot.of(0)),
                lowering=OpLoweringContract(launch_count=Slot.of(0)),
            ),
        )
        emitted_all.append(carry_node)
        stored = carry_node.op_id
    entries = (hidden,) if hidden != source else (key, gates)
    return tuple(emitted_all), stored, (key if fused_weights else None), cache.dtype.value, entries


def declare_producer_group_logical(
    nodes: list[LogicalOpNode], *, prefix: str, emitted: Sequence[LogicalOpNode],
    entries: Sequence[str], anchor: str, views: Sequence[RequestView], plan: LayerPlan,
    model: ModelSpec, padded_tokens: int, cache_dtype: str,
) -> None:
    """Attach the analytical ``key_pool`` subgraph declaration onto pure SSA nodes."""
    geometry = _geometry(views, plan)
    declare_group(
        nodes, key=prefix + ".key_pool", role="key_pool", family="pooled_indexer",
        members=tuple(n.op_id for n in emitted), entries=entries, anchor=anchor,
        view={"tokens": padded_tokens, "valid_tokens": sum(v.q_len for v in views),
              "hidden": model.hidden_size, "width": plan.index_dim, "pool_size": plan.index_kpool,
              "completed_pools": sum(g.completed_pools for g in geometry),
              "tail_rows": sum(g.retained_tail_rows for g in geometry),
              "cache_dtype": cache_dtype, "state_dtype": "fp32"},
        implementation={"native_kind": "KeyPool", "conditions": {
            "scope": "analytical_projection_norm_gate_pool_cache_phases",
            "native_dispatch_and_fusion_not_selected": True}},
        source=freeze_json(project_json(SOURCE)), coverage={"kind": "analytic_phase_decomposition"},
    )


def selection_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: str,
    query: str, weights: str, cache: str, prior_nodes: Sequence[LogicalOpNode],
    views: Sequence[RequestView], plan: LayerPlan, model: ModelSpec, quant: QuantSpec,
    padded_tokens: int, score_mode: str = "linear_weighted_query",
    score_implementation: str = "declared", runtime: Software | None = None,
) -> tuple[tuple[LogicalOpNode, ...], str, tuple[str, ...]]:
    """Emit pure SSA analytical KeyPool selection ``LogicalOpNode``s."""
    if score_mode not in {"per_head_relu", "linear_weighted_query"}:
        raise ModelingError("index_pool_unknown_score_mode")
    if score_implementation not in {"declared", "per_head_mma", "weighted_query"}:
        raise ModelingError("index_pool_unknown_score_implementation")
    geometry = _geometry(views, plan)
    valid = sum(v.q_len for v in views)
    tokens, heads, width = padded_tokens, plan.index_heads, plan.index_dim
    valid_indices = sum(g.selected_tokens for g in geometry)
    pool_topk = plan.index_topk // plan.index_kpool
    output_width = plan.index_topk + (plan.index_kpool - 1 if plan.index_kpool_always_select_tail else 0)
    row_bytes = float(index_row_bytes(model, width))
    common = OpExecutionContract(
        attention=OpAttentionContract(
            compress_ratio=Slot.of(plan.index_kpool), query_rows=Slot.of(valid), physical_query_rows=Slot.of(tokens),
            logical_pairs=Slot.of(float(_causal_token_pairs(views, noncausal=plan.noncausal_attention))),
            sel_topk=Slot.of(plan.index_topk),
        ),
        lowering=OpLoweringContract(native_source=Slot.of(_POOL_SOURCE)),
        kernels=Slot.of(KernelExecutionDeclarations(
            score_dtype=Slot.of(DTypeCode.FP32),
            indexer_kind=Slot.of(op_enums.parse_index_kind(score_mode)),
        )),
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
    query_dtype = _node_dtype(prior_nodes, query, quant.index_dtype)
    weights_dtype = _node_dtype(prior_nodes, weights, quant.index_dtype)
    q_dt = parse_dtype_code(canonical_format(query_dtype))
    w_dt = parse_dtype_code(canonical_format(weights_dtype))
    exec_policy = runtime.execution_overrides.execution_policy if runtime is not None else EMPTY_SLOT
    raw_eager = bool(
        (runtime.stack_context.raw_eager if runtime is not None else False)
        or (exec_policy.present and exec_policy.value.raw_eager.value_or(False))
    )
    ssa = LogicalGraphBuilder(prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests)
    patches: dict[str, tuple[tuple[str, ...], OpPortContract, OpQuantContract, OpExecutionContract]] = {}
    entries: list[str] = []
    if score_mode == "linear_weighted_query":
        (qf32_v,) = ssa.native_vector(((PortName("x"), ssa.input("x", (tokens, heads, width), q_dt, producer=NodeId(query))),), family=OpFamilyId("cast"), output_dtype=Slot.of(DTypeCode.FP32), name="index_pool_query_fp32")
        (wf32_v,) = ssa.native_vector(((PortName("x"), ssa.input("x", (tokens, heads), w_dt, producer=NodeId(weights))),), family=OpFamilyId("cast"), output_dtype=Slot.of(DTypeCode.FP32), name="index_pool_weights_fp32")
        (weighted_v,) = ssa.native_vector(
            ((PortName("q"), qf32_v), (PortName("w"), wf32_v)), family=OpFamilyId("indexer"), output_dtype=Slot.of(DTypeCode.FP32),
            native_call=Slot.of(NativeCallDeclaration(outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.FP32), Slot.of((tokens, width))),))),
            name="index_pool_weighted_query",
        )
        (scores_v,) = ssa.native_vector(((PortName("q"), weighted_v),), family=OpFamilyId("indexer"), output_dtype=Slot.of(DTypeCode.FP32), extra_deps=(NodeId(cache),), name="index_pool_scores")
        cast_exec = replace(common, lowering=replace(common.lowering, semantic_family=Slot.of(OpFamilyId("cast"))))
        patches[qf32_v.producer] = (
            (query,), EMPTY_OP_PORT_CONTRACT,
            OpQuantContract(input_format=Slot.of(op_enums.parse_numeric_format(query_dtype)), output_format=Slot.of(DTypeCode.FP32)),
            cast_exec,
        )
        patches[wf32_v.producer] = (
            (weights,), EMPTY_OP_PORT_CONTRACT,
            OpQuantContract(input_format=Slot.of(op_enums.parse_numeric_format(weights_dtype)), output_format=Slot.of(DTypeCode.FP32)),
            cast_exec,
        )
        patches[weighted_v.producer] = ((qf32_v.producer, wf32_v.producer), EMPTY_OP_PORT_CONTRACT, EMPTY_OP_QUANT_CONTRACT, common)
        patches[scores_v.producer] = ((weighted_v.producer, cache), OpPortContract(materialized=Slot.of(raw_eager)), EMPTY_OP_QUANT_CONTRACT, common)
        entries.extend((qf32_v.producer, wf32_v.producer, scores_v.producer))
    else:
        materialized = raw_eager and score_implementation != "per_head_mma"
        (scores_v,) = ssa.native_vector(((PortName("q"), ssa.input("q", (tokens, heads, width), q_dt, producer=NodeId(query))),), family=OpFamilyId("indexer"), output_dtype=Slot.of(q_dt), extra_deps=(NodeId(weights), NodeId(cache)), name="index_pool_scores")
        patches[scores_v.producer] = ((query, weights, cache), OpPortContract(materialized=Slot.of(materialized)), EMPTY_OP_QUANT_CONTRACT, common)
        entries.append(scores_v.producer)
    (topk_v,) = ssa.native_vector(
        ((PortName("scores"), scores_v),), family=OpFamilyId("topk"), output_dtype=Slot.of(DTypeCode.FP32),
        native_call=Slot.of(NativeCallDeclaration(outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.FP32), Slot.of((tokens, pool_topk))),))),
        name="index_pool_topk",
    )
    patches[topk_v.producer] = ((scores_v.producer,), OpPortContract(tensor_outputs=(TensorGeometry(PortName("output"), dtype=Slot.of(DTypeCode.INT32), shape=Slot.of((tokens, pool_topk))),)), EMPTY_OP_QUANT_CONTRACT, common)
    tail_rows = sum(g.causal_tail_tokens for g in geometry)
    (packed_v,) = ssa.native_vector(
        ((PortName("topk"), topk_v),), family=OpFamilyId("topk"), output_dtype=Slot.of(DTypeCode.INT32),
        native_call=Slot.of(NativeCallDeclaration(outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of((tokens, output_width))),))),
        name="index_topk",
    )
    patches[packed_v.producer] = ((topk_v.producer,), EMPTY_OP_PORT_CONTRACT, EMPTY_OP_QUANT_CONTRACT, replace(common, operands=Slot.of(OperandExecutionDeclaration(selection_capacity=Slot.of(output_width))), attention=replace(common.attention, tail_rows=Slot.of(tail_rows))))
    emitted = tuple(replace(n, data_deps=patches[n.op_id][0], ports=patches[n.op_id][1], quant=patches[n.op_id][2], execution=patches[n.op_id][3]) for n in ssa.emit_logical_nodes())
    return emitted, packed_v.producer, tuple(entries)


def declare_selection_group_logical(
    nodes: list[LogicalOpNode], *, prefix: str, emitted: Sequence[LogicalOpNode],
    entries: Sequence[str], anchor: str, views: Sequence[RequestView], plan: LayerPlan,
    quant: QuantSpec, padded_tokens: int, score_mode: str = "linear_weighted_query",
) -> None:
    """Attach the analytical ``pool_key_indexer`` subgraph declaration onto pure SSA nodes."""
    geometry = _geometry(views, plan)
    valid = sum(v.q_len for v in views)
    scanned = sum(g.scanned_pools for g in geometry)
    pool_topk = plan.index_topk // plan.index_kpool
    output_width = plan.index_topk + (plan.index_kpool - 1 if plan.index_kpool_always_select_tail else 0)
    declare_group(
        nodes, key=prefix + ".pool_key_indexer", role="pool_key_indexer", family="pooled_indexer",
        members=tuple(n.op_id for n in emitted), entries=entries, anchor=anchor,
        view={"tokens": padded_tokens, "valid_tokens": valid, "heads": plan.index_heads,
              "width": plan.index_dim, "pool_size": plan.index_kpool, "pool_topk": pool_topk,
              "output_width": output_width, "query_dtype": quant.index_dtype,
              "cache_dtype": quant.index_dtype, "score_mode": score_mode, "scanned_pools": scanned},
        implementation={"native_kind": "PoolKeyIndexer", "conditions": {
            "scope": "analytical_score_topk_expand_phases", "score_mode": score_mode,
            "captured_native_algebra_and_owner_schedule": "not_established"}},
        source=freeze_json(project_json(SOURCE)), coverage={"kind": "analytic_phase_decomposition"},
    )
