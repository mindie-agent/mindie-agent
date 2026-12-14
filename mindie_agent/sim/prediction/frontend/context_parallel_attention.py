# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build sparse attention views and expand DCP merge calls via pure SSA LogicalOpNode cores."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.catalog.cache_format import CacheFormat, cache_format
from mindie_agent.sim.catalog.context_parallel import (
    SparseDcpSequence,
    cp_interleave,
    owned_positions,
    split_sparse_dcp_batch_per_sequence,
)
from mindie_agent.sim.catalog.paired_sfa import PAIRED_SFA_FLOAT_RECIPE
from mindie_agent.sim.ir import (
    leaf_specs,
    op_contracts,
    op_domain_contracts,
    op_enums,
    op_execution_contracts,
)
from mindie_agent.sim.ir.affine_legalize import (
    AffinePortRealization,
    AffinePortReference,
    is_contiguous_slice,
)
from mindie_agent.sim.ir.bindings import NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.context_parallel_builders import (
    pcp_uniform_peer_rows as pcp_uniform_peer_rows,
)
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    _resolve_arch,
    native_fusion_active,
)
from mindie_agent.sim.prediction.frontend.sparse_mla_builders import (
    bind_nope_a5_sparse_mla_logical,
    bind_nope_c8_attention_logical,
)
from mindie_agent.sim.prediction.fusion_regions import (
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.tensors import affine_index
from mindie_agent.sim.prediction.values.typed import produced_values_logical
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.tensors import TensorLayout
from mindie_agent.sim.schema.workload import RequestView

from . import context_parallel_geometry as _geo
from .context_parallel_ops import emit_dcp_output_exchange_combine_logical

if TYPE_CHECKING:
    from mindie_agent.sim.schema.model import ModelSpec


_SFA_PAGED_INPUTS = frozenset({"key", "value", "key_rope"})
_SFA_FLOAT_INPUTS = _SFA_PAGED_INPUTS | {"query", "query_rope"}
_SFA_INT_INPUTS = frozenset({"sparse_indices", "block_table", "actual_seq_lengths_query", "actual_seq_lengths_kv"})
_SFA_SKUS = frozenset({"A2", "A3", "A5"})
_CUSTOM_SFA_RELEASES = frozenset({
    StackReleasePin.ASCEND_V0340RC1.value, StackReleasePin.ASCEND_NIGHTLY.value, "v0.34.0rc1", "nightly-main",
})
_CUSTOM_SFA_CALLER = cann_symbols.SparseFlashAttentionVllm
_CACHE_WRITE_PORTS = frozenset({"k_cache", "ckv_cache"})
_SFA_PORT_ALIASES = {
    "q_nope": "query", "query_nope": "query", "ql_nope": "query", "q_rope": "query_rope",
    "q_pe": "query_rope", "k_nope": "key", "k_rope": "key_rope",
}
_REMAP_KERNEL_SYM = SymbolName("_remap_sort")


def paired_sfa_calls(heads: int) -> tuple[int, ...]:
    """Declared sequential native calls of one gathered-head C8 SFA decode."""
    if heads < _geo.PAIRED_SFA_CALLS or heads % _geo.PAIRED_SFA_CALLS:
        raise ModelingError("paired_sfa_requires_even_gathered_heads")
    return (heads // _geo.PAIRED_SFA_CALLS,) * _geo.PAIRED_SFA_CALLS


def _round_per_query_selected_rows(owned_per_q: Sequence[int], raw_sel_per_q: Sequence[float]) -> list[int]:
    """Largest-remainder integer rounding capped by ``owned_per_q`` conserving sequence total."""
    qv = len(owned_per_q)
    target_total = min(sum(owned_per_q), int(round(sum(raw_sel_per_q))))
    sel_ints = [min(owned_per_q[i], int(math.floor(raw_sel_per_q[i]))) for i in range(qv)]
    rem = target_total - sum(sel_ints)
    if rem > 0:
        def _rem_key(index: int) -> tuple[float, int]:
            return (raw_sel_per_q[index] - sel_ints[index], owned_per_q[index] - sel_ints[index])

        for idx_r in sorted(range(qv), key=_rem_key, reverse=True):
            if rem <= 0:
                break
            if sel_ints[idx_r] < owned_per_q[idx_r]:
                sel_ints[idx_r] += 1
                rem -= 1
    return sel_ints


def _packed_sfa_dcp_critical_sequences(
    views: Sequence[RequestView], *, degree: int, raw_topk: int, eff_interleave: int,
    pool_size: int, pool_tail: bool, runtime: Software | None,
) -> tuple[int, int, float, tuple[tuple[int, int], ...], tuple[int, ...], tuple[int, ...], tuple[str, ...], tuple[tuple[tuple[int, float], ...], ...]]:
    """Compute exact per-rank sparse DCP selection and critical-rank local horizons."""
    per_rank_totals = [0.0] * degree
    per_rank_by_seq: list[list[float]] = [[0.0] * len(views) for _ in range(degree)]
    per_seq_q_counts: list[int] = []
    per_seq_query_horizons: list[list[int]] = []
    per_seq_query_selected: list[list[tuple[float, ...]]] = []
    active_coords: list[tuple[int, int]] = []
    batch_seqs: list[SparseDcpSequence] = []
    for seq_idx, v in enumerate(views):
        qv = max(0, int(v.q_len))
        per_seq_q_counts.append(qv)
        q_horizons, q_sels = list[int](), list[tuple[float, ...]]()
        for offset in range(qv):
            horizon = min(int(v.kv_len), int(v.context) + offset + 1)
            q_horizons.append(horizon)
            q_sels.append((0.0,) * degree)
            if horizon > 0:
                tail_rows = horizon % pool_size if pool_size > 1 and pool_tail else 0
                active_coords.append((seq_idx, offset))
                batch_seqs.append(SparseDcpSequence(
                    kv_len=horizon, selected_rows=float(min(horizon, raw_topk)),
                    q_weight=1.0, compress_ratio=1, always_select_tail=tail_rows,
                ))
        per_seq_query_horizons.append(q_horizons)
        per_seq_query_selected.append(q_sels)
    if batch_seqs:
        _, per_query_splits = split_sparse_dcp_batch_per_sequence(
            batch_seqs, degree, eff_interleave, runtime=Slot.of(runtime) if runtime is not None else EMPTY_SLOT, unit="rows",
        )
        for (seq_idx, offset), split_vals in zip(active_coords, per_query_splits, strict=True):
            vals = tuple(float(split_vals[r]) for r in range(degree))
            per_seq_query_selected[seq_idx][offset] = vals
            for r in range(degree):
                per_rank_by_seq[r][seq_idx] += vals[r]
                per_rank_totals[r] += vals[r]
    r_star = max(range(degree), key=per_rank_totals.__getitem__)
    mean_rank = sum(per_rank_totals) / float(degree)
    cp_sparse_imb = (per_rank_totals[r_star] / mean_rank) if mean_rank > 0.0 else 1.0
    per_query_selected_rows_by_rank = tuple(
        tuple((per_seq_q_counts[idx], round(per_rank_by_seq[r][idx], 4)) for idx in range(len(views)))
        for r in range(degree)
    )
    seq_entries, topk_entries, extent_entries, key_entries = list[tuple[int, int]](), list[int](), list[int](), list[str]()
    for seq_idx, v in enumerate(views):
        qv, prefix_cap = per_seq_q_counts[seq_idx], min(int(v.prefix_tokens or 0), int(v.context))
        ext = owned_positions(0, prefix_cap - 1, degree, eff_interleave, r_star) if prefix_cap > 0 else 0
        pkey = str(v.prefix_cache_key or "")
        if qv <= 0:
            seq_entries.append((0, 0))
            topk_entries.append(0)
            extent_entries.append(ext)
            key_entries.append(pkey)
            continue
        owned_per_q = [owned_positions(0, h - 1, degree, eff_interleave, r_star) if h > 0 else 0 for h in per_seq_query_horizons[seq_idx]]
        sel_ints = _round_per_query_selected_rows(owned_per_q, [per_seq_query_selected[seq_idx][off][r_star] for off in range(qv)])
        exact_compact = all(owned_per_q[j] == owned_per_q[0] + j for j in range(qv)) and owned_per_q[0] >= 1 and owned_per_q == sel_ints
        if exact_compact:
            seq_entries.append((qv, owned_per_q[-1]))
            topk_entries.append(max(sel_ints, default=0))
            extent_entries.append(ext)
            key_entries.append(pkey)
        else:
            for off in range(qv):
                seq_entries.append((1, sel_ints[off]))
                topk_entries.append(sel_ints[off])
                extent_entries.append(ext)
                key_entries.append(pkey)
    return (
        r_star, max(topk_entries, default=0), cp_sparse_imb,
        tuple(seq_entries), tuple(topk_entries), tuple(extent_entries), tuple(key_entries), per_query_selected_rows_by_rank,
    )


@dataclass(frozen=True, slots=True)
class _PackedSfaGeometry:
    sequences: tuple[op_contracts.SequenceLengthPair, ...]
    topk: int
    critical_rank: int


def packed_sfa_geometry(
    heads: int, plan: LayerPlan, views: Sequence[RequestView], cp: int,
    *, cache_dtype: str = "", cache_fmt: CacheFormat | None = None, runtime: Software | None = None,
    interleave: int | None = None,
) -> _PackedSfaGeometry | None:
    """Packed-C8 geometry of the declared paired calls, or ``None``."""
    if cache_dtype not in _geo.PACKED_CACHE_DTYPES:
        return None
    if cache_fmt is not None and not (
        cache_fmt.dtype == "int8" and cache_fmt.packed_elements == 1 and cache_fmt.group_size == _geo.PACKED_C8_GROUP_SIZE
        and cache_fmt.scale_dtype == "fp32" and cache_fmt.suffix_elements == int(plan.qk_rope_head_dim) and cache_fmt.suffix_dtype == "bf16"
    ):
        return None
    if (heads <= 0 or heads > _geo.MAX_HEADS or plan.cache_row_elements <= 0
            or int(plan.kv_lora_rank) != _geo.PACKED_C8_LATENT or int(plan.qk_rope_head_dim) not in _geo.PACKED_C8_ROPE):
        return None
    degree, raw_topk = max(1, int(cp)), int(plan.index_topk)
    if degree > 1 and raw_topk > 0 and views:
        eff_interleave = cp_interleave(Slot.of(runtime) if runtime is not None else EMPTY_SLOT) if interleave is None else max(1, int(interleave))
        r_star, sharded_topk, _, sequences, _, _, _, _ = _packed_sfa_dcp_critical_sequences(
            views, degree=degree, raw_topk=raw_topk, eff_interleave=eff_interleave,
            pool_size=max(1, int(plan.index_kpool or 1)), pool_tail=plan.index_kpool_always_select_tail, runtime=runtime,
        )
    else:
        r_star = 0
        sharded_topk = max(1, -(-raw_topk // degree)) if raw_topk > 0 else 0
        sequences = tuple((int(v.q_len), max(0, -(-int(v.context) // degree)) + int(v.q_len)) for v in views)
    return _PackedSfaGeometry(tuple(op_contracts.SequenceLengthPair(q, c) for q, c in sequences), sharded_topk, r_star)


def sparse_attention_affine_port(
    caller: str, sku: str, port: str, layout: TensorLayout, *,
    format_name: str, dtype: str, release: str, consumer_field: str = "",
    write_target: Slot[AffinePortReference] = EMPTY_SLOT, operand_port: str = "",
) -> Slot[AffinePortRealization]:
    """Apply the ND input policy of the selected SFA operator definition."""
    if sku not in _SFA_SKUS or format_name != "ND" or not layout.elements:
        return EMPTY_SLOT
    index = Slot.of(affine_index(layout, dtype))
    if caller == cann_symbols.KvRmsNormRopeCacheV2:
        if port not in _CACHE_WRITE_PORTS or dtype not in {"bf16", "fp16"} or not write_target.present:
            return EMPTY_SLOT
        return Slot.of(AffinePortRealization(
            consumer_field or port, index, index, required_dtype=parse_dtype_code(dtype),
            intent="view_write", write_target=write_target, operand_port=operand_port,
        ))
    if caller == cann_symbols.KvQuantSparseFlashAttentionVllm and port == "key" and dtype in _geo.PACKED_CACHE_DTYPES:
        return Slot.of(AffinePortRealization(consumer_field or port, index, required_dtype=parse_dtype_code(dtype), operand_port=operand_port))
    if not ((port in _SFA_FLOAT_INPUTS and dtype in {"bf16", "fp16"}) or (port in _SFA_INT_INPUTS and dtype == "int32")):
        return EMPTY_SLOT
    if caller == cann_symbols.SparseFlashAttention and release.split(".")[:2] == ["9", "3"]:
        accepts_strided = port in _SFA_PAGED_INPUTS
    elif caller == _CUSTOM_SFA_CALLER and release in _CUSTOM_SFA_RELEASES:
        accepts_strided = False
    else:
        return EMPTY_SLOT
    as_strided = (
        caller == _CUSTOM_SFA_CALLER and sku == "A5" and port in {"key", "value"}
        and not layout.is_contiguous
        and not is_contiguous_slice(layout.shape, layout.strides, layout.offset, math.prod(layout.storage_shape), 1)
    )
    return Slot.of(AffinePortRealization(
        consumer_field or port, index, accepts_strided=accepts_strided, materialize_as_strided=as_strided, operand_port=operand_port,
    ))


def _is_sparse_index_producer_logical(producer: LogicalOpNode) -> bool:
    return (
        producer.semantic_kind in {"indexer", "sparse_indexer", "topk"}
        or producer.execution.lowering.kernel == Slot.of(_REMAP_KERNEL_SYM)
        or _REMAP_KERNEL_SYM in producer.execution.lowering.native_kinds
        or (producer.execution.kernels.present and producer.execution.kernels.value.candidate_merge.present)
    )


def _float_sfa_ports_logical(
    node: LogicalOpNode, nodes: Sequence[LogicalOpNode], runtime: Software | None, *, caller: str,
) -> tuple[AffinePortRealization, ...]:
    if runtime is None:
        return ()
    release = runtime.stack_version if caller == _CUSTOM_SFA_CALLER else runtime.environment_declaration.cann_version
    if caller == _CUSTOM_SFA_CALLER and not runtime.stack_impl and release in {"", "shipping"}:
        release = StackReleasePin.ASCEND_V0340RC1.value
    sku, predecessors = _resolve_arch(runtime), set(node.data_deps)
    bindings: defaultdict[str, set[str]] = defaultdict(set)
    for binding in node.ports.input_bindings.value_or(()):
        bindings[binding.producer.value].add(binding.port.value)
    candidates: defaultdict[str, list[Slot[AffinePortRealization]]] = defaultdict(list)
    for producer in nodes:
        if producer.op_id not in predecessors:
            continue
        outputs = produced_values_logical(producer)
        selected = bindings.get(producer.op_id)
        if selected is None or not any(str(value["output"]) in selected for value in outputs):
            outputs = outputs[:1]
        else:
            outputs = tuple(value for value in outputs if str(value["output"]) in selected)
        for value in outputs:
            field = str(value["output"])
            port = _SFA_PORT_ALIASES.get(field) or field
            if value["dtype"] == "int32" and _is_sparse_index_producer_logical(producer):
                port = field = "sparse_indices"
            format_name = value.get("layout_name")
            layout_kind = value.get("layout_kind") or "ND"
            if not format_name and layout_kind in {"ND", "contiguous", "strided"}:
                format_name = "ND"
            geometry = value.get("layout")
            declaration: Slot[AffinePortRealization] = EMPTY_SLOT
            if geometry is not None and format_name is not None:
                layout = TensorLayout(tuple(geometry["shape"]), tuple(geometry["strides"]), geometry["offset"], tuple(geometry["storage_shape"]))
                declaration = sparse_attention_affine_port(
                    caller, sku, port, layout, format_name=format_name, dtype=canonical_format(value["dtype"]),
                    release=release, consumer_field=field,
                )
            candidates[field].append(declaration)
    return tuple(ports[0].value for ports in candidates.values() if len(ports) == 1 and ports[0].present)


def bind_float_sparse_attention_logical(
    nodes: Sequence[LogicalOpNode], outputs: Sequence[str], *, model: ModelSpec, plan: LayerPlan,
    views: Sequence[RequestView], runtime: Software | None,
) -> tuple[LogicalOpNode, ...]:
    """Bind local indexed decode/draft SSA nodes to the shipping NoPE / floating sparse-attention caller."""
    arch = _resolve_arch(runtime)
    if (not native_fusion_active(runtime) or arch not in {"A3", "A5"} or plan.cache_kind != "dense"
            or plan.mla_variant != "latent_mla" or plan.noncausal_attention or plan.window):
        return tuple(nodes)
    resolved_fmt = cache_format(model, "mla_kv", plan=Slot.of(plan), phase="decode")
    cache_dtype = canonical_format(resolved_fmt.dtype)
    nope_sparse = plan.qk_rope_head_dim == 0 and bool(plan.indexer)
    is_float_cache = cache_dtype in {"bf16", "fp16"} and cache_dtype == canonical_format(model.kv_dtype)
    is_nope_c8 = nope_sparse and cache_dtype == "int8" and resolved_fmt.group_size == _geo.PACKED_C8_GROUP_SIZE
    if not (is_float_cache or is_nope_c8):
        return tuple(nodes)
    by_request, output_ids = {view.request_id: view for view in views}, set(outputs)
    updated = list(nodes)
    insertions: list[tuple[int, LogicalOpNode]] = []
    allowed_roles: frozenset[str] = frozenset({"decode", "draft"} if nope_sparse else {"decode"})
    for index, node in enumerate(updated):
        if (node.op_id not in output_ids or node.role not in allowed_roles or node.source_boundary
                or (not is_nope_c8 and node.sharding.cp.value_or(1) != 1)):
            continue
        attention = node.execution.attention
        geometry = attention.indexed_attention_geometry
        if not geometry.present or not geometry.value.top_k.value_or(0):
            continue
        node_dtype = canonical_format(node_primary_dtype(node).value)
        if is_float_cache and cache_dtype != node_dtype:
            continue
        rows, heads = attention.query_rows.value_or(0), attention.heads.value_or(0)
        if not rows or not heads or not (heads <= _geo.SFA_MAX_GENERIC_QUERY_GROUP_SIZE or heads == _geo.SFA_PADDED_QUERY_GROUP_SIZE):
            continue
        request_shapes = tuple(op_contracts.RequestShapeRecord(r, (by_request[r].q_len, by_request[r].context)) for r in node.requests if r in by_request)
        sequences = tuple(op_contracts.SequenceLengthPair(by_request[r].q_len, by_request[r].context + by_request[r].q_len) for r in node.requests if r in by_request) or attention.sequences
        topk = geometry.value.top_k.value_or(int(plan.index_topk))
        if is_nope_c8:
            updated[index] = bind_nope_c8_attention_logical(
                node, model=model, plan=plan, rows=rows, heads=heads, topk=topk, sequences=sequences, request_shapes=request_shapes,
            )
            continue
        if nope_sparse and arch == "A5":
            meta_node, bound_node = bind_nope_a5_sparse_mla_logical(
                node, plan=plan, rows=rows, heads=heads, topk=topk, sequences=sequences, request_shapes=request_shapes,
            )
            insertions.append((index, meta_node))
            updated[index] = bound_node
            continue
        float_caller = cann_symbols.SparseFlashAttentionVllm
        query_tokens = sum(seq.query for seq in sequences) or rows
        out_shape = (query_tokens, heads, plan.kv_lora_rank)
        out_layout = op_domain_contracts.TensorLayoutDeclaration(
            shape=Slot.of(out_shape), storage_shape=Slot.of((max(rows, query_tokens), heads, plan.kv_lora_rank)),
        )
        out_geom = op_domain_contracts.TensorGeometry(
            PortName("output"), Slot.of(node_primary_dtype(node)), Slot.of(out_shape), layout=Slot.of(out_layout),
        )
        updated[index] = replace(
            node,
            ports=replace(
                node.ports, request_shapes=request_shapes,
                tensor_outputs=node.ports.tensor_outputs or (out_geom,),
                output_layout=node.ports.output_layout if node.ports.output_layout.present else Slot.of(out_layout),
                affine_realizations=_float_sfa_ports_logical(node, updated, runtime, caller=float_caller),
            ),
            execution=replace(
                node.execution,
                lowering=replace(node.execution.lowering, native_kind=Slot.of(SymbolName(float_caller))),
                kernels=Slot.of(replace(node.execution.kernels.value_or(KernelExecutionDeclarations()), paired_float_sfa=Slot.of(True))),
            ),
        )
    for offset, (idx, meta_node) in enumerate(insertions):
        updated.insert(idx + offset, meta_node)
    return tuple(updated)


def paired_sfa_attention_batch_logical(
    nodes: Sequence[LogicalOpNode], outputs: Sequence[str], views: Sequence[RequestView], *,
    prefix: str, model: ModelSpec, plan: LayerPlan, heads: int, local_heads: int, cp: int, rows: int,
    stage: int, requests: tuple[str, ...], phase: str, runtime: Software | None = None,
    pcp_factor: int = 1, tp_gather: int = 1, dp_width: int = 1,
    peer_rows: Sequence[int] | None = None, local_dp_pos: int = 0, interleave: int | None = None,
) -> tuple[tuple[LogicalOpNode, ...], list[str]]:
    """Batch paired-SFA decode SSA nodes and emit fused DCP output exchange + LSE combine."""
    ids = set(outputs)
    members = [node for node in nodes if node.op_id in ids]
    if not members:
        return tuple(nodes), list(outputs)
    anchor = members[0]
    resolved = cache_format(model, "mla_kv")
    fp8 = resolved.dtype in _geo.FP8_FORMATS and plan.indexer
    packed = packed_sfa_geometry(heads, plan, views, cp, cache_dtype=resolved.dtype, cache_fmt=resolved, runtime=runtime, interleave=interleave) if plan.indexer else None
    native_packed = fp8 or packed is not None
    if native_packed and (model.activation_dtype != "bf16" or not 1 <= heads <= _geo.MAX_HEADS):
        raise ModelingError("fp8_qsfa_requires_bf16_queries_and_native_head_domain")
    shape = (sum(view.q_len for view in views), heads, plan.kv_lora_rank)
    phys_rows = max(shape[0], sum(peer_rows) if peer_rows is not None else rows * max(1, dp_width))
    pad_bf16_heads = not native_packed and bool(plan.indexer) and _geo.SFA_MAX_GENERIC_QUERY_GROUP_SIZE < heads < _geo.SFA_PADDED_QUERY_GROUP_SIZE
    launch_heads = _geo.SFA_PADDED_QUERY_GROUP_SIZE if pad_bf16_heads else heads
    physical_shape = (phys_rows, launch_heads, plan.kv_lora_rank)
    statistics = phys_rows * heads * 2 * _geo.FP32_BYTES if native_packed or cp > 1 else 0
    sequences = packed.sequences if packed is not None else tuple(op_contracts.SequenceLengthPair(v.q_len, v.context + v.q_len) for v in views)
    index_geometry = op_domain_contracts.AttentionIndexGeometry(
        query_rows=Slot.of(shape[0]), logical_heads=Slot.of(heads), physical_heads=Slot.of(launch_heads),
        head_dim=Slot.of(plan.kv_lora_rank), context_partitions=Slot.of(cp),
        top_k=Slot.of(packed.topk if packed is not None else int(plan.index_topk)),
        kv_lengths=tuple(pair.context for pair in sequences),
    )
    attention = anchor.execution.attention
    act_code = parse_dtype_code(model.activation_dtype)
    attention_view = replace(
        attention.attention_tensor_view.value_or(op_contracts.AttentionTensorView()),
        query_layout=Slot.of("TND"), kv_layout=Slot.of("PA_BSND"),
        output=Slot.of(op_domain_contracts.TensorGeometry(PortName("output"), Slot.of(act_code), Slot.of(physical_shape))),
    )
    source_name = _geo.PAIRED_INT8_C8_SFA_IMPLEMENTATION if packed is not None else _geo.PAIRED_FP8_QSFA_IMPLEMENTATION if fp8 else PAIRED_SFA_FLOAT_RECIPE
    kernel = SymbolName(_geo.PACKED_KERNEL if native_packed else "mla_attention")
    native_contract = Slot.of(op_execution_contracts.NativeAttentionContract(
        abi=kernel,
        geometry=leaf_specs.AttentionKernelSpec(
            variant="mla_decode", query_tokens=shape[0], num_q_heads=launch_heads,
            head_dim=plan.kv_lora_rank + plan.qk_rope_head_dim, v_head_dim=plan.kv_lora_rank,
            sequences=tuple((pair.query, pair.context) for pair in sequences), batch_size=len(sequences),
            return_lse=bool(statistics), kv_dtype=parse_dtype_code(resolved.dtype),
            query_dtype=act_code, output_dtype=act_code,
            fa_quant_mode="int8_c8" if packed is not None else "fp8" if fp8 else "none",
            mla=Slot.of(leaf_specs.MlaParams(
                plan.kv_lora_rank, q_lora_rank=plan.q_lora_rank, qk_nope_head_dim=plan.qk_nope_head_dim,
                qk_rope_head_dim=plan.qk_rope_head_dim, v_head_dim=plan.kv_lora_rank, head_padding_to=launch_heads,
            )),
            paged=Slot.of(leaf_specs.PagedAttentionParams(selected_tokens=index_geometry.top_k)),
            cp=Slot.of(leaf_specs.ContextParallelParams(
                pcp_degree=pcp_factor, dcp_degree=cp, cp_rank=packed.critical_rank if packed is not None else 0,
                cp_mode="dcp_gather" if cp > 1 else "none",
            )),
        ),
    ))
    geometry = native_contract.value.geometry
    local_pairs = geometry.visible_pairs()
    if local_pairs is None:
        raise ModelingError("paired_sfa_requires_sequence_geometry")
    qk_width, value_width = geometry.arithmetic_widths()
    score_flops = 2 * local_pairs * launch_heads * (qk_width + value_width)
    traffic = attention.attention_traffic_plan.map(lambda tp: replace(
        tp, sequences=sequences, local_pairs=Slot.of(local_pairs), score_flops=Slot.of(score_flops),
        physical_query_rows=Slot.of(phys_rows), physical_heads=Slot.of(launch_heads),
    ))
    batch_builder = LogicalGraphBuilder(prefix=prefix, layer_idx=anchor.layer_idx, role=anchor.role, stage=anchor.stage, requests=anchor.requests)
    batch_builder.attention(
        batch_builder.input("q", (shape[0], heads, plan.kv_lora_rank + plan.qk_rope_head_dim), act_code),
        kind="mla", v_head_dim=plan.kv_lora_rank, output_dtype=Slot.of(act_code), kv_layout="PA_BSND",
        attention_contract=native_contract, physical_query_rows=Slot.of(phys_rows), physical_heads=Slot.of(launch_heads),
        name="latent_attention_batch", stream=anchor.stream, capture=anchor.capture,
    )
    (emitted_batch,) = batch_builder.emit_logical_nodes()
    extra_anchor_inputs = tuple(p for p in anchor.ports.tensor_inputs if p.port.value not in {"q", "query"})
    use_tnd = attention_view.kind.text_or("") in {"", "paged_gqa"}
    batch_outputs = tuple(replace(p, layout=p.layout.map(lambda lay: replace(lay, format=lay.format or "TND"))) for p in emitted_batch.ports.tensor_outputs) if use_tnd else emitted_batch.ports.tensor_outputs
    batch_out_layout = emitted_batch.ports.output_layout.map(lambda lay: replace(lay, format=lay.format or "TND")) if use_tnd else emitted_batch.ports.output_layout
    batch_node = replace(
        emitted_batch, semantic_kind=anchor.semantic_kind, quant=anchor.quant, semantics=anchor.semantics,
        provenance=anchor.provenance, source_boundary="kernel" if native_packed else "",
        data_deps=tuple(dict.fromkeys((dep for n in members for dep in n.data_deps), False)),
        ports=replace(anchor.ports, tensor_inputs=(*emitted_batch.ports.tensor_inputs, *extra_anchor_inputs), tensor_outputs=batch_outputs, output_layout=batch_out_layout),
        execution=replace(
            anchor.execution,
            lowering=replace(
                anchor.execution.lowering,
                program_kind=Slot.of(op_enums.parse_program_kind("indexed_attention" if packed is not None else "paired_latent_attention")),
                kernel=Slot.of(kernel),
                source=Slot.of(op_domain_contracts.DeclarationSource(
                    name=source_name, repository=_geo._PAIRED_SFA_DEVICE_SOURCE.repository,
                    revision=_geo._PAIRED_SFA_DEVICE_SOURCE.revision, path=_geo._PAIRED_SFA_DEVICE_SOURCE.relative_path,
                    sha256=_geo._PAIRED_SFA_DEVICE_SOURCE.source_sha256,
                )),
            ),
            attention=replace(
                attention, sequences=sequences, physical_query_rows=Slot.of(phys_rows), local_pairs=Slot.of(local_pairs),
                attention_traffic_plan=traffic, paired_sfa=Slot.of(index_geometry) if packed is not None else EMPTY_SLOT,
                indexed_attention_geometry=Slot.of(index_geometry) if native_packed else EMPTY_SLOT,
                attention_tensor_view=Slot.of(attention_view), attention_contract=native_contract,
            ),
            kernels=Slot.of(replace(
                anchor.execution.kernels.value_or(KernelExecutionDeclarations()),
                paired_float_sfa=Slot.of(bool(plan.indexer and not native_packed)), lse_write_bytes=Slot.of(float(statistics)),
            )),
        ),
        sharding=replace(anchor.sharding, cp=Slot.of(cp), local_heads=Slot.of(local_heads)),
    )
    if not native_packed:
        batch_node = replace(batch_node, ports=replace(batch_node.ports, affine_realizations=_float_sfa_ports_logical(batch_node, nodes, runtime, caller=_CUSTOM_SFA_CALLER)))
    result = [node for node in nodes if node.op_id not in ids]
    result.append(batch_node)
    if cp <= 1:
        return tuple(result), [batch_node.op_id]
    exact_split = pcp_factor * tp_gather * dp_width == cp
    combine_nodes, merged_id = emit_dcp_output_exchange_combine_logical(
        prefix=prefix, stage=stage, layer=plan.index, requests=requests, mode=phase, deps=(batch_node.op_id,),
        rows=rows, local_heads=local_heads, v_dim=plan.kv_lora_rank, act_dtype=model.activation_dtype,
        pcp_factor=pcp_factor if exact_split else 1, tp_gather=tp_gather if exact_split else cp,
        dp_width=dp_width if exact_split else 1, peer_rows=peer_rows, local_dp_pos=local_dp_pos,
    )
    result.extend(combine_nodes)
    return tuple(result), [merged_id]


def _dcp_lse_eager_chain(
    op_id: str, base_deps: tuple[str, ...], cp: int, shape: tuple[int, ...], op_dtype: str,
    *, include_stack: bool, local_ids: bool,
) -> list[tuple[str, tuple[str, ...], str, int, int, tuple[tuple[str, int | float], ...], tuple[str, int | float, bool, bool], tuple[str, ...], str]]:
    if len(shape) >= 3:
        rows, heads, dim = max(1, shape[0]), max(1, shape[1]), max(1, shape[2])
    elif len(shape) == 2:
        rows, heads, dim = 1, max(1, shape[0]), max(1, shape[1])
    else:
        rows, heads, dim = 1, 1, max(1, shape[0])
    out_b = dtype_bytes(op_dtype)
    n_lse, n_out = cp * rows * heads, cp * rows * heads * dim
    lse_b, red_b = n_lse * _geo.FP32_BYTES, rows * heads * _geo.FP32_BYTES
    ol_in_b, ol_32_b = n_out * out_b, n_out * _geo.FP32_BYTES
    res_32_b, res_out_b = rows * heads * dim * _geo.FP32_BYTES, rows * heads * dim * out_b

    def cid(suffix: str) -> str:
        return suffix if local_ids else f"{op_id}.{suffix}"

    specs: list[tuple[str, tuple[str, ...], str, int, int, tuple[tuple[str, int | float], ...], tuple[str, int | float, bool, bool], tuple[str, ...], str]] = []
    amax_deps: tuple[str, ...]
    if include_stack:
        specs.append(("lse_stack", base_deps, "fp32", n_lse, n_lse, (("lse_in", lse_b),), ("lse_buf", lse_b, True, False), (), ""))
        amax_deps, lse_key = (cid("lse_stack"),), "lse_buf"
    else:
        amax_deps, lse_key = base_deps, "lse_in"
    specs.extend((
        ("amax", amax_deps, "fp32", n_lse, n_lse, ((lse_key, lse_b),), ("red_lse", red_b, True, False), (), ""),
        ("sub", (cid("amax"),), "fp32", n_lse, n_lse, ((lse_key, lse_b), ("red_lse", red_b)), ("sub_lse", lse_b, True, False), ("red_lse", *(() if lse_key == "lse_in" else ("lse_buf",))), ""),
        ("exp", (cid("sub"),), "fp32", n_lse, _geo.ATTENTION_UPDATE_LSE_EXP_OPS * n_lse, (("sub_lse", lse_b),), ("exp_lse", lse_b, True, False), ("sub_lse",), ""),
        ("wsum", (cid("exp"),), "fp32", n_lse, n_lse, (("exp_lse", lse_b),), ("wsum_lse", red_b, True, False), (), ""),
        ("wdiv", (cid("wsum"),), "fp32", n_lse, n_lse, (("exp_lse", lse_b), ("wsum_lse", red_b)), ("weights", lse_b, True, False), ("exp_lse", "wsum_lse"), ""),
        ("cast32", (cid("wdiv"),), "fp32", n_out, n_out, (("ol_in", ol_in_b),), ("ol_fp32", ol_32_b, True, False), (), ""),
    ))
    if include_stack:
        specs.append(("o_stack", (cid("cast32"),), "fp32", n_out, n_out, (("ol_fp32", ol_32_b),), ("ol_stacked", ol_32_b, True, False), ("ol_fp32",), ""))
        mul_deps, ol_key = (cid("o_stack"),), "ol_stacked"
    else:
        mul_deps, ol_key = (cid("cast32"),), "ol_fp32"
    specs.extend((
        ("mul", mul_deps, "fp32", n_out, n_out, ((ol_key, ol_32_b), ("weights", lse_b)), ("mul_out", ol_32_b, True, False), (ol_key, "weights"), "broadcast_elementwise"),
        ("osum", (cid("mul"),), "fp32", n_out, n_out, (("mul_out", ol_32_b),), ("res_fp32", res_32_b, True, False), ("mul_out",), "outer_axis_reduction"),
        ("cast16", (cid("osum"),), op_dtype, rows * heads * dim, rows * heads * dim, (("res_fp32", res_32_b),), ("res_out", res_out_b, False, True), ("res_fp32",), ""),
    ))
    return specs


def expand_dcp_lse_eager_kernels_logical(
    node: LogicalOpNode, *, include_stack: bool = False, local_ids: bool = False,
) -> tuple[LogicalOpNode, ...]:
    """Expand a ``dcp_lse_merge`` SSA node into pure SSA eager LSE combine ``LogicalOpNode`` chain."""
    cp = max(2, node.sharding.cp.value_or(2))
    shape = tuple(int(d) for d in (node_primary_shape(node) or node.sharding.assembled_shape.value_or(()) or (1, 1, 1)))
    op_dtype = node_primary_dtype(node).value
    base_deps = () if local_ids else tuple(node.data_deps)
    specs = _dcp_lse_eager_chain(node.op_id, base_deps, cp, shape, op_dtype, include_stack=include_stack, local_ids=local_ids)
    builder = LogicalGraphBuilder(layer_idx=node.layer_idx, role=node.role, stage=node.stage, requests=node.requests)
    for suffix, deps, dt, numel, _, _, _, _, _ in specs:
        dt_code = parse_dtype_code(dt)
        builder.native_vector(
            ((PortName("x"), builder.input("x", (numel,), dt_code)),), family=OpFamilyId("vector"),
            output_dtype=Slot.of(dt_code), extra_deps=tuple(NodeId(d) for d in deps),
            name=suffix if local_ids else f"{node.op_id}.{suffix}", stream=node.stream,
        )
    sharding = replace(node.sharding, cp=Slot.of(cp))
    return tuple(
        replace(
            emitted, data_deps=deps, sharding=sharding,
            execution=replace(node.execution, lowering=op_execution_contracts.OpLoweringContract(
                program_execution=Slot.of(op_execution_contracts.NativeProgramExecution(execution_class=Slot.of("aiv_only"))),
                vector_submode=Slot.of(op_enums.parse_vector_submode(vsub)) if vsub else EMPTY_SLOT,
            )),
        )
        for emitted, (_, deps, _, _, _, _, _, _, vsub) in zip(builder.emit_logical_nodes(), specs, strict=True)
    )


def expand_dcp_merge_call_logical(node: LogicalOpNode) -> tuple[LogicalOpNode, ...]:
    """Expand a ``dcp_lse_merge`` SSA node with local kernel identifiers."""
    return expand_dcp_lse_eager_kernels_logical(node, local_ids=True)
