# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compute per-request GQA work and context-parallel ownership."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias

from mindie_agent.sim.catalog.attention_common import _causal_pairs, _long_selected_pairs
from mindie_agent.sim.catalog.cache import local_kv_heads
from mindie_agent.sim.catalog.context_parallel import (
    owned_positions,
    round_sparse_dcp_matrix,
    sparse_dcp_capacities,
    sparse_dcp_sequence_for_total,
    split_causal_pairs,
    split_sparse_dcp_batch_per_sequence,
)
from mindie_agent.sim.catalog.index_pool import selected_tokens as pool_selected_tokens
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import NodeId, OpFamilyId, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    AttentionTrafficPlan,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    RequestShapeRecord,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    MemoryAccessDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.op_extended_contracts import OperandExecutionDeclaration, PortByteCount
from mindie_agent.sim.ir.op_semantics import (
    AttentionSemantics,
    QuantPlaneSpec,
    ReductionOrderKind,
    ReductionTreeSpec,
    RoundingMode,
    SaturationMode,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.fia_host_policy import FIA_PREFILL_NATIVE_KIND
from mindie_agent.sim.prediction.frontend.gqa_cache_access import gqa_kv_memory_accesses
from mindie_agent.sim.prediction.frontend.gqa_cache_builders import (
    DEFAULT_KV_SECTOR_BYTES as DEFAULT_KV_SECTOR_BYTES,
)
from mindie_agent.sim.prediction.frontend.gqa_cache_builders import (
    KV_MATERIALIZE_BRIDGE_KIND as KV_MATERIALIZE_BRIDGE_KIND,
)
from mindie_agent.sim.prediction.frontend.gqa_cache_builders import (
    KV_SUPPORTED_CONTAINERS as KV_SUPPORTED_CONTAINERS,
)
from mindie_agent.sim.prediction.frontend.gqa_cache_builders import (
    KvApiStrideCapability as KvApiStrideCapability,
)
from mindie_agent.sim.prediction.frontend.gqa_cache_builders import (
    KvMaterializationDecision as KvMaterializationDecision,
)
from mindie_agent.sim.prediction.frontend.gqa_cache_builders import (
    KvViewDescriptor as KvViewDescriptor,
)
from mindie_agent.sim.prediction.frontend.gqa_cache_builders import (
    _KvPolicy,
    _view_store_q,
)
from mindie_agent.sim.prediction.frontend.gqa_cache_builders import (
    contiguous_inner_split as contiguous_inner_split,
)
from mindie_agent.sim.prediction.frontend.gqa_cache_builders import (
    contiguous_strides as contiguous_strides,
)
from mindie_agent.sim.prediction.frontend.gqa_cache_builders import (
    is_contiguous_view as is_contiguous_view,
)
from mindie_agent.sim.prediction.frontend.gqa_cache_builders import (
    is_first_axis_only_non_contiguous as is_first_axis_only_non_contiguous,
)
from mindie_agent.sim.prediction.frontend.gqa_fia_geometry import noncausal_window_pairs_and_span
from mindie_agent.sim.prediction.frontend.gqa_sparse_attention import (
    INT32_BYTES,
    _sparse_gqa_native_kind,
)
from mindie_agent.sim.prediction.frontend.gqa_tensor_declarations import (
    _attention_tensor_view,
    _prefill_request_spans,
    _typed_attention_view,
)
from mindie_agent.sim.prediction.frontend.indexer_call_geometry import (
    is_qsa_pooled_indexer,
    is_region_csa_indexer,
)
from mindie_agent.sim.prediction.frontend.partial_attention_builders import _logical_role
from mindie_agent.sim.prediction.frontend.sparse_attention_geometry import sparse_attention_traffic
from mindie_agent.sim.prediction.frontend.sparse_builders import is_block_msa_indexer
from mindie_agent.sim.prediction.fusion_regions import lookup_or
from mindie_agent.sim.prediction.memory_traffic import (
    AttentionAccessSpec,
    AttentionSchedule,
    plan_attention_traffic,
)
from mindie_agent.sim.prediction.prefix_reads import _merged_interval_rows, owned_window_intervals
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.values.rewrite import set_input_ports_logical
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.stack import StackPairs

if TYPE_CHECKING:
    from mindie_agent.sim.catalog.cache_format import CacheFormat
    from mindie_agent.sim.prediction.frontend.software_bindings import Selection
    from mindie_agent.sim.prediction.frontend.sparse_attention_geometry import (
        SparseAttentionTraffic,
    )
    from mindie_agent.sim.prediction.operators.attention.leaf import AttentionPolicy
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
    from mindie_agent.sim.schema.workload import RequestView

    _Range: TypeAlias = tuple[int, int]

    class _RequestNode(Protocol):
        def __call__(
            self, orig_idx: int, view: RequestView, pairs: float, v_pairs: Sequence[float],
            v_sweeps: Sequence[int], local_pairs: float, view_sweeps: int, local_rows: int,
            eff_cp: int, /, *, chunked_pf_pcp: bool, cp_rank: int, physical_rank: int | None,
            selected_rows: int, min_union_rows: int,
        ) -> tuple[LogicalOpNode, float, float]: ...

DEFAULT_CP_INTERLEAVE = 128
KV_MATERIALIZE_OP_FAMILY: Final[str] = "slice_view"
KV_MATERIALIZE_REASON: Final[Literal["layout_conversion"]] = "layout_conversion"
KV_MATERIALIZE_ROLE_PREFIX: Final[str] = "kv_view_materialize"


def kv_slice_sector_union_bytes(
    *, base_offset_bytes: int, outer_axes: Sequence[tuple[int, int]],
    contiguous_span_bytes: int, sector_bytes: int = DEFAULT_KV_SECTOR_BYTES,
) -> int:
    """Exact byte size of the sector union touched by a strided KV view slice."""
    if sector_bytes <= 0:
        raise ModelingError(f"kv_sector_bytes_invalid:{sector_bytes}")
    if contiguous_span_bytes <= 0:
        return 0
    axes = [(int(ext), int(st)) for ext, st in outer_axes if int(ext) > 0]
    span, base = contiguous_span_bytes, base_offset_bytes
    if not axes:
        return (((base + span + sector_bytes - 1) // sector_bytes) - (base // sector_bytes)) * sector_bytes
    while len(axes) > 1:
        ext, st = axes[-1]
        if ext == 1:
            axes.pop()
        elif abs(st) <= span + sector_bytes - 1:
            base, span = base + ((ext - 1) * st if st < 0 else 0), span + (ext - 1) * abs(st)
            axes.pop()
        else:
            break
    if len(axes) == 1:
        rows, stride_b = axes[0]
        step, start = abs(stride_b), (base if stride_b >= 0 else base + (rows - 1) * stride_b)
        if rows == 1 or step == 0:
            return (((start + span + sector_bytes - 1) // sector_bytes) - (start // sector_bytes)) * sector_bytes
        if step <= span + sector_bytes - 1:
            return (((start + (rows - 1) * step + span + sector_bytes - 1) // sector_bytes) - (start // sector_bytes)) * sector_bytes
        period = sector_bytes // math.gcd(step, sector_bytes)
        full_cycles, rem = divmod(rows, period)
        per_row = [((start + i * step + span + sector_bytes - 1) // sector_bytes) - ((start + i * step) // sector_bytes) for i in range(period if full_cycles > 0 else rem)]
        return (full_cycles * sum(per_row) + sum(per_row[:rem])) * sector_bytes
    offsets = [base]
    for ext, st in axes:
        offsets = [pos + i * st for pos in offsets for i in range(ext)]
    ordered = sorted((pos // sector_bytes, (pos + span + sector_bytes - 1) // sector_bytes) for pos in offsets)
    cur_lo, cur_hi, total = ordered[0][0], ordered[0][1], 0
    for lo, hi in ordered[1:]:
        if lo <= cur_hi:
            cur_hi = max(cur_hi, hi)
        else:
            total, cur_lo, cur_hi = total + (cur_hi - cur_lo), lo, hi
    return (total + cur_hi - cur_lo) * sector_bytes


def decide_kv_view_materialization(view: KvViewDescriptor, capability: KvApiStrideCapability) -> KvMaterializationDecision:
    """Derive forced KV contiguous materialization strictly from layout, stride, and API capability."""
    if not view.storage_shape or any(d < 0 for d in view.storage_shape) or any(d < 0 for d in view.view_shape) or view.offset < 0 or capability.sector_bytes <= 0:
        raise ModelingError(f"kv_view_geometry_invalid:{view.role}:{view.storage_shape}:{view.view_shape}:{view.offset}")
    warnings = (f"dtype_source_conflict:{view.role}:view={view.dtype.value}:declared={view.declared_cache_dtype.value}",) if view.declared_cache_dtype is not None and view.declared_cache_dtype != view.dtype else ()
    elem_bytes = dtype_bytes(view.dtype.value)
    contiguous, dim0_only = is_contiguous_view(view.view_shape, view.strides), is_first_axis_only_non_contiguous(view.view_shape, view.strides)
    _, span_elems, outer_axes = contiguous_inner_split(view.view_shape, view.strides)
    full_rows = math.prod(ext for ext, _ in outer_axes) if outer_axes else (1 if span_elems > 0 else 0)
    active_rows = max(0, int(view.active_view_rows)) if view.active_view_rows is not None else full_rows
    span_bytes, payload = int(round(span_elems * elem_bytes)), (int(round(math.prod(view.view_shape) * elem_bytes)) if view.view_shape else 0)
    outer_stride_b, container_ok = (int(round(abs(outer_axes[0][1]) * elem_bytes)) if outer_axes else span_bytes), view.container in capability.supported_containers

    def _mk(req: bool, pol: _KvPolicy, reason: str, read_b: int = 0, write_b: int = 0, rows_out: int = active_rows) -> KvMaterializationDecision:
        return KvMaterializationDecision(
            view.role, req, pol, KV_MATERIALIZE_BRIDGE_KIND if req else "none", reason, contiguous, dim0_only,
            rows_out, span_elems, span_bytes, outer_stride_b, payload, read_b, write_b, capability.sector_bytes, warnings,
        )

    if view.zero_copy_transform and container_ok and (contiguous or capability.supports_native_stride):
        return _mk(False, "zero_copy_transform", "zero_copy_view_transform")
    if contiguous and container_ok:
        return _mk(False, "keep_contiguous", "already_contiguous")
    if capability.supports_native_stride and container_ok:
        return _mk(False, "keep_native_stride", "api_supports_native_stride")
    if capability.supports_tensor_v2 and capability.is_cache_scene and dim0_only and container_ok:
        if capability.supports_dim0_stride_arch22_mla:
            return _mk(False, "keep_arch22_mla_kv_rope_dim0", "tensor_v2_arch22_mla_dim0_stride")
        if capability.supports_dim0_stride_fai:
            return _mk(False, "keep_fai_kv_dim0", "tensor_v2_fai_dim0_stride")
    if payload <= 0 or active_rows <= 0:
        return _mk(False, "keep_contiguous", "empty_kv_view", rows_out=0)
    byte_axes = [(ext, int(round(st * elem_bytes))) for ext, st in outer_axes]
    if view.active_view_rows is not None and byte_axes:
        if len(byte_axes) == 1:
            byte_axes[0] = (active_rows, byte_axes[0][1])
        else:
            inner_prod = math.prod(ext for ext, _ in byte_axes[1:])
            byte_axes[0] = (min(byte_axes[0][0], max(1, math.ceil(active_rows / max(1, inner_prod)))), byte_axes[0][1])
    read_bytes = kv_slice_sector_union_bytes(base_offset_bytes=int(round(view.offset * elem_bytes)), outer_axes=byte_axes, contiguous_span_bytes=span_bytes, sector_bytes=capability.sector_bytes)
    reason = f"unsupported_kv_container:{view.container}" if not container_ok else "api_lacks_tensor_v2_stride_support" if not capability.supports_tensor_v2 else "inner_axis_non_contiguous_stride" if not dim0_only else "api_routing_requires_contiguous_kv"
    return _mk(True, "make_contiguous", reason, read_bytes, active_rows * span_bytes)


def materialize_non_contiguous_kv_views_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: str,
    kv_views: Sequence[KvViewDescriptor], capability: KvApiStrideCapability, base_deps: tuple[str, ...],
) -> tuple[tuple[LogicalOpNode, ...], tuple[KvMaterializationDecision, ...], tuple[str, ...]]:
    """Emit explicit read -> write -> consume SSA materialization nodes for strided KV views."""
    emitted: list[LogicalOpNode] = []
    decisions: list[KvMaterializationDecision] = []
    consumer_deps: list[str] = list(base_deps)
    for view in kv_views:
        dec = decide_kv_view_materialization(view, capability)
        decisions.append(dec)
        if not dec.requires_materialization:
            continue
        op_id = f"{prefix}.{KV_MATERIALIZE_ROLE_PREFIX}.{view.role}"
        src_lay = TensorLayoutDeclaration(
            Slot.of(view.view_shape), view.strides, Slot.of(view.storage_shape), "ND", view.offset, Slot.of(math.prod(view.storage_shape)),
        )
        dst_lay = TensorLayoutDeclaration(
            Slot.of(view.view_shape), contiguous_strides(view.view_shape), Slot.of(view.view_shape), "ND", 0, Slot.of(math.prod(view.view_shape)),
        )
        builder = LogicalGraphBuilder(layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests)
        src_val = builder.input(view.producer_port, view.view_shape, view.dtype)
        builder.native_vector(((PortName(view.role), src_val),), family=OpFamilyId(KV_MATERIALIZE_OP_FAMILY), output_dtype=Slot.of(view.dtype), name=op_id)
        (raw_node,) = builder.emit_logical_nodes()
        emitted.append(replace(
            raw_node, data_deps=(view.producer_op_id,),
            logical_outputs=(TensorSpec("output", view.view_shape, view.dtype, dec.materialized_write_bytes),),
            ports=OpPortContract(
                tensor_inputs=(TensorGeometry(PortName(view.role), Slot.of(view.dtype), Slot.of(view.view_shape), layout=Slot.of(src_lay), producer=Slot.of(NodeId(view.producer_op_id)), producer_port=Slot.of(PortName(view.producer_port))),),
                tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(view.dtype), Slot.of(view.view_shape), layout=Slot.of(dst_lay), storage_bytes=Slot.of(dec.materialized_write_bytes)),),
                source_layout=Slot.of(src_lay), output_layout=Slot.of(dst_lay), materialized=Slot.of(True), materialization_reason=Slot.of(KV_MATERIALIZE_REASON),
            ),
            quant=OpQuantContract(kv_cache_dtype=Slot.of(view.dtype), input_dtype=Slot.of(view.dtype), output_dtype=Slot.of(view.dtype)),
            execution=OpExecutionContract(memory=OpMemoryContract(
                cert_hbm_bytes=Slot.of(float(dec.sector_union_read_bytes + dec.materialized_write_bytes)),
                memory_accesses=(
                    MemoryAccessDeclaration(f"{view.producer_op_id}:{view.role}", "read", float(dec.sector_union_read_bytes)),
                    MemoryAccessDeclaration(f"{op_id}:output", "write", float(dec.materialized_write_bytes)),
                ),
            )),
        ))
        consumer_deps.append(op_id)
    seen: set[str] = set()
    ordered: list[str] = []
    for dep in consumer_deps:
        if dep not in seen:
            seen.add(dep)
            ordered.append(dep)
    return tuple(emitted), tuple(decisions), tuple(ordered)


def _gqa_sparse_dcp_split(
    indexed_views: Sequence[tuple[int, RequestView]], eff_cp: int, eff_window: int,
    plan: LayerPlan, policy: AttentionPolicy, cp_interleave_size: int, runtime: Software | None,
    *, block_size: int = DEFAULT_CP_INTERLEAVE, use_global_q: bool = False,
) -> tuple[list[float], list[list[float]], list[list[int]], list[list[int]]]:
    """Batch-pooled sparse Top-K DCP rank partition for GQA views."""
    pool_size = max(1, int((plan.index_kpool if plan is not None else 1) or 1))
    pool_tail = bool(plan.index_kpool_always_select_tail if plan is not None else False)
    block_shared = (
        is_block_msa_indexer(plan)
        or is_region_csa_indexer(plan)
        or is_qsa_pooled_indexer(plan)
    )
    tile_step = max(1, int(block_size or 1), int(policy.query_tile or 1))
    use_pool = pool_size > 1 and eff_window > 0 and eff_window % pool_size == 0
    pairs_totals: list[float] = []
    gathers_totals: list[int] = []
    max_single_tiles: list[int] = []
    tile_counts: list[int] = []
    pairs_seqs = []
    sweeps_seqs = []
    for _, view in indexed_views:
        q = _view_store_q(view) if use_global_q else int(view.logical_q_len)
        context = int(view.context) if q > 0 else 0
        kv_len = ((context + q) if use_global_q else int(view.kv_len)) if q > 0 else 0
        ranges = () if q <= 0 else (((0, q),) if use_global_q else (view.query_ranges or ((0, q),)))
        selected_q = sum(end - start for start, end in ranges if end > start)
        pairs = float(sum(
            _long_selected_pairs(
                end - start, context + start, 1, eff_window,
                noncausal=bool(plan.noncausal_attention), kv_len=Slot.of(kv_len))
            for start, end in ranges if end > start
        ))
        gathers = 0
        max_tile = 0
        n_tiles = 0
        if block_shared:
            for begin, end in ranges:
                if end <= begin:
                    continue
                for start in range(begin, end, tile_step):
                    tile_end = min(end, start + tile_step)
                    visible = kv_len if plan.noncausal_attention else min(kv_len, context + tile_end)
                    if use_pool:
                        rows = min(visible, pool_selected_tokens(visible, eff_window, pool_size, pool_tail))
                    else:
                        rows = min(visible, eff_window)
                    gathers += rows
                    max_tile = max(max_tile, rows)
                    n_tiles += 1
        else:
            for start, end in ranges:
                if end <= start:
                    continue
                seg_q = end - start
                seg_traffic: SparseAttentionTraffic = sparse_attention_traffic(
                    seg_q, context + start, eff_window,
                    query_tile=policy.query_tile,
                    index_pool_size=pool_size if use_pool else 1,
                    index_pool_tail=pool_tail if use_pool else False,
                    noncausal=bool(plan.noncausal_attention),
                    kv_len=kv_len,
                )
                gathers += seg_traffic.gather_rows
                visible = kv_len if plan.noncausal_attention else min(kv_len, context + end)
                seg_max = (
                    min(visible, pool_selected_tokens(visible, eff_window, pool_size, pool_tail))
                    if use_pool else min(visible, eff_window)
                )
                max_tile = max(max_tile, seg_max)
                n_tiles += seg_q
        always_tail = kv_len % pool_size if pool_size > 1 and pool_tail else 0
        pairs_totals.append(pairs)
        gathers_totals.append(gathers)
        max_single_tiles.append(min(kv_len, max_tile, gathers))
        tile_counts.append(max(1, n_tiles))
        pairs_seqs.append(sparse_dcp_sequence_for_total(
            kv_len, pairs, selected_q, compress_ratio=1,
            always_select_tail=always_tail))
        sweeps_seqs.append(sparse_dcp_sequence_for_total(
            kv_len, gathers, selected_q, compress_ratio=1,
            always_select_tail=always_tail))
    if eff_cp <= 1:
        return (
            pairs_totals,
            [[p] for p in pairs_totals],
            [[g] for g in gathers_totals],
            [[m] for m in max_single_tiles],
        )
    _, per_seq_pairs = split_sparse_dcp_batch_per_sequence(
        pairs_seqs, eff_cp, cp_interleave_size, runtime=Slot.of(runtime) if runtime is not None else EMPTY_SLOT, unit="pairs")
    _, per_seq_sweeps = split_sparse_dcp_batch_per_sequence(
        sweeps_seqs, eff_cp, cp_interleave_size, runtime=Slot.of(runtime) if runtime is not None else EMPTY_SLOT, unit="sweeps")
    seq_caps = [sparse_dcp_capacities(seq, eff_cp, cp_interleave_size) for seq in sweeps_seqs]
    sweeps_matrix = round_sparse_dcp_matrix(per_seq_sweeps, gathers_totals, seq_caps)
    min_union_matrix = [
        [
            min(sweeps_matrix[pos][r], math.ceil(sweeps_matrix[pos][r] / tile_counts[pos]))
            if sweeps_matrix[pos][r] > 0 else 0
            for r in range(eff_cp)
        ]
        for pos in range(len(indexed_views))
    ]
    return (
        pairs_totals,
        [list(row) for row in per_seq_pairs],
        sweeps_matrix,
        min_union_matrix,
    )


def _noncausal_window_cp_pairs(
    ranges: Sequence[_Range], context: int, kv_len: int, dense_win: int, eff_cp: int, cp_interleave_size: int,
) -> list[float]:
    """Per-rank noncausal SWA pairs under symmetric ``(W-1, W-1)`` band."""
    radius = dense_win - 1
    out = [0.0] * eff_cp
    for start, end in ranges:
        for pos in range(start, end):
            p = context + pos
            lo = max(0, p - radius)
            hi = min(kv_len, p + radius + 1)
            if hi > lo:
                for r in range(eff_cp):
                    out[r] += float(owned_positions(lo, hi - 1, eff_cp, cp_interleave_size, r))
    return out


def _gqa_rank_work(
    indexed_views: Sequence[tuple[int, RequestView]], eff_cp: int, eff_topk: int, eff_window: int,
    plan: LayerPlan, policy: AttentionPolicy, dense_win: int, cp_interleave_size: int,
    block_size: int, runtime: Software | None = None, *, use_global_q: bool = False,
) -> tuple[
    list[float], list[int], list[int], list[tuple[float, list[float]]], list[list[int]],
    list[list[int]], list[list[int]], list[list[int]], list[tuple[list[_Range], list[_Range]]],
    int, int,
]:
    rank_pairs = [0.0] * eff_cp
    rank_sweeps = [0] * eff_cp
    rank_rows = [0] * eff_cp
    per_view_pairs: list[tuple[float, list[float]]] = []
    per_view_sweeps: list[list[int]] = []
    per_view_shared: list[list[int]] = []
    per_view_rows: list[list[int]] = []
    per_view_min_union: list[list[int]] = []
    per_view_spans: list[tuple[list[tuple[int, int]], list[tuple[int, int]]]] = []
    sparse_totals: list[float] = []
    sparse_v_pairs: list[list[float]] = []
    sparse_v_sweeps: list[list[int]] = []
    sparse_v_min_union: list[list[int]] = []
    if eff_topk > 0:
        sparse_totals, sparse_v_pairs, sparse_v_sweeps, sparse_v_min_union = _gqa_sparse_dcp_split(
            indexed_views, eff_cp, eff_window, plan, policy, cp_interleave_size, runtime,
            block_size=block_size, use_global_q=use_global_q)
    for pos, (_, view) in enumerate(indexed_views):
        q = _view_store_q(view) if use_global_q else int(view.logical_q_len)
        context = int(view.context) if q > 0 else 0
        kv_len = ((context + q) if use_global_q else int(view.kv_len)) if q > 0 else 0
        ranges = () if q <= 0 else (((0, q),) if use_global_q else (view.query_ranges or ((0, q),)))
        selected_q = sum(end - start for start, end in ranges if end > start)
        win_spans: list[tuple[int, int]] = []
        sh_spans: list[tuple[int, int]] = []
        if eff_topk > 0:
            pairs = sparse_totals[pos]
            v_pairs = sparse_v_pairs[pos]
            v_sweeps = sparse_v_sweeps[pos]
            v_shared = [0] * eff_cp
        elif q <= 0:
            pairs = 0.0
            v_pairs = [0.0] * eff_cp
            v_sweeps = [0] * eff_cp
            v_shared = [0] * eff_cp
        else:
            if plan.noncausal_attention:
                pairs = float(sum(
                    noncausal_window_pairs_and_span(end - start, context + start, kv_len, dense_win)[0]
                    for start, end in ranges if end > start
                ))
            else:
                pairs = sum(
                    _causal_pairs(end - start, context + start, dense_win)
                    for start, end in ranges if end > start
                )
            if eff_cp == 1:
                v_pairs = [float(pairs)]
            elif plan.noncausal_attention and dense_win > 0:
                v_pairs = _noncausal_window_cp_pairs(
                    ranges, context, kv_len, dense_win, eff_cp, cp_interleave_size,
                )
            elif plan.noncausal_attention:
                v_pairs = list(split_causal_pairs(
                    selected_q, kv_len - selected_q, eff_cp, cp_interleave_size,
                    window=0, noncausal=True).per_rank)
            else:
                v_pairs = [
                    sum(split_causal_pairs(
                        end - start, context + start, eff_cp, cp_interleave_size,
                        window=dense_win, noncausal=False).per_rank[r]
                        for start, end in ranges if end > start)
                    for r in range(eff_cp)
                ]
            v_sweeps = [0] * eff_cp
            v_shared = [0] * eff_cp
            raw_prefix = max(0, min(int(view.prefix_tokens or 0), int(context)))
            aligned_prefix = (raw_prefix // block_size) * block_size
            for begin, end in ranges:
                for start in range(begin, end, policy.query_tile):
                    tile_end = min(end, start + policy.query_tile)
                    if plan.noncausal_attention:
                        if dense_win > 0:
                            radius = dense_win - 1
                            lo = max(0, context + start - radius)
                            hi = min(kv_len, context + tile_end + radius)
                        else:
                            lo, hi = 0, kv_len
                    else:
                        hi = context + tile_end
                        lo = max(0, context + start + 1 - dense_win) if dense_win > 0 else 0
                    shared_hi = min(hi, aligned_prefix)
                    if hi > lo:
                        win_spans.append((lo, hi))
                    if shared_hi > lo:
                        sh_spans.append((lo, shared_hi))
                    for rank in range(eff_cp):
                        v_sweeps[rank] += owned_positions(
                            lo, hi - 1, eff_cp, cp_interleave_size, rank)
                        if shared_hi > lo:
                            v_shared[rank] += owned_positions(
                                lo, shared_hi - 1, eff_cp, cp_interleave_size, rank)
        if q <= 0:
            v_rows = [0] * eff_cp
        elif dense_win > 0 and win_spans and not (eff_topk > 0 and plan.index_topk > 0):
            u_lo = min(lo for lo, _ in win_spans)
            u_hi = max(hi for _, hi in win_spans)
            v_rows = (
                [owned_positions(u_lo, u_hi - 1, eff_cp, cp_interleave_size, r)
                 for r in range(eff_cp)]
                if eff_cp > 1 else [max(0, u_hi - u_lo)]
            )
        else:
            v_rows = (
                [owned_positions(0, kv_len - 1, eff_cp, cp_interleave_size, r)
                 for r in range(eff_cp)]
                if eff_cp > 1 else [kv_len]
            )
        for r in range(eff_cp):
            rank_pairs[r] += v_pairs[r]
            rank_sweeps[r] += v_sweeps[r]
            rank_rows[r] += v_rows[r]
        per_view_pairs.append((float(pairs), v_pairs))
        per_view_sweeps.append(v_sweeps)
        per_view_shared.append(v_shared)
        per_view_rows.append(v_rows)
        if sparse_v_min_union:
            per_view_min_union.append([
                min(v_rows[r], v_sweeps[r], sparse_v_min_union[pos][r])
                for r in range(eff_cp)
            ])
        else:
            per_view_min_union.append([min(v_rows[r], v_sweeps[r]) for r in range(eff_cp)])
        per_view_spans.append((win_spans, sh_spans))

    def pair_key(rank: int) -> tuple[float, int]:
        return rank_pairs[rank], rank_sweeps[rank]

    def sweep_key(rank: int) -> tuple[int, float]:
        return rank_sweeps[rank], rank_pairs[rank]

    worst_r = max(range(eff_cp), key=pair_key)
    worst_sweeps_r = max(range(eff_cp), key=sweep_key)
    return (rank_pairs, rank_sweeps, rank_rows, per_view_pairs, per_view_sweeps,
            per_view_shared, per_view_rows, per_view_min_union, per_view_spans,
            worst_r, worst_sweeps_r)


def _gqa_request_node_logical(
    orig_idx: int, view: RequestView, pairs: float, v_pairs: Sequence[float],
    v_sweeps: Sequence[int], local_pairs: float, view_sweeps: int, local_rows: int, eff_cp: int, *,
    kv_heads: int, local_heads: int, dcp_heads: int, dp_width: int, width: int, kv_row_bytes: float,
    plan: LayerPlan, mode: str, hierarchy: MemoryHierarchySpec, policy: AttentionPolicy,
    model: ModelSpec, sel_topk: int, topk_id: str | None, eff_topk: int, prefix: str, stage: int,
    local_attn_deps: tuple[str, ...], dcp_attn_deps: tuple[str, ...],
    streams: int, quant: QuantSpec, parallel: ParallelSpec, eff_window: int, dense_win: int,
    runtime: Software | None, cacheless: bool, selected: Selection | None, query_producer: str,
    dcp_query_producer: str, key_fmt: CacheFormat, value_fmt: CacheFormat, shared_format: bool,
    cp_interleave_size: int, block_size: int, chunked_pf_pcp: bool = False, cp_rank: int | None = None,
    physical_rank: int | None = None, selected_rows: int | None = None, min_union_rows: int | None = None,
    local_fia_attn_deps: tuple[str, ...] | None = None, dcp_fia_attn_deps: tuple[str, ...] | None = None,
    op_id_override: str | None = None,
    deps_override: tuple[str, ...] | None = None,
    selection_bytes_override: float | None = None,
    native_kind_override: str | None = None,
    topk_override: int | None = None,
    extra_metadata: StackPairs = (),
    kv_views: Sequence[KvViewDescriptor] = (),
    kv_stride_capability: KvApiStrideCapability | None = None,
    kv_materialization_nodes: list[LogicalOpNode] | None = None,
) -> tuple[LogicalOpNode, float, float]:
    """Assemble one GQA/sparse-attention request ``LogicalOpNode`` via ``emit_logical_nodes``."""
    heads = dcp_heads if eff_cp > 1 else local_heads
    del v_pairs, v_sweeps, dp_width, eff_window
    q_logical = int(view.logical_q_len)
    q_phys = int(view.physical_q_len)
    q_eff = _view_store_q(view) if chunked_pf_pcp else q_logical
    kv_eff = ((int(view.context) + q_eff) if chunked_pf_pcp else int(view.kv_len)) if q_eff > 0 else 0
    phys_kv = int(view.physical_kv_len)
    eff_local_pairs = float(local_pairs)
    q_prod = dcp_query_producer if eff_cp > 1 else query_producer
    sparse_nk = (
        native_kind_override
        if native_kind_override is not None
        else _sparse_gqa_native_kind(plan, view=view, mode=mode, eff_topk=eff_topk, topk_id=topk_id)
    )
    attention_deps: tuple[str, ...] | None
    if deps_override is not None:
        attention_deps = deps_override
    elif sparse_nk == FIA_PREFILL_NATIVE_KIND and local_fia_attn_deps is not None:
        attention_deps = dcp_fia_attn_deps if eff_cp > 1 else local_fia_attn_deps
    else:
        attention_deps = dcp_attn_deps if eff_cp > 1 else local_attn_deps
    if TYPE_CHECKING:
        assert attention_deps is not None
    if kv_views and kv_stride_capability is not None:
        mat_nodes, _mat_decisions, attention_deps = materialize_non_contiguous_kv_views_logical(
            prefix=op_id_override or f"{prefix}.attention.{orig_idx}",
            stage=stage,
            layer=plan.index,
            requests=(view.request_id,),
            phase=mode,
            kv_views=kv_views,
            capability=kv_stride_capability,
            base_deps=attention_deps,
        )
        if kv_materialization_nodes is not None and mat_nodes:
            kv_materialization_nodes.extend(mat_nodes)
    qk_width = width
    v_width = int((plan.v_head_dim if plan is not None else 0) or width)
    traffic_topk = int((plan.index_topk if plan is not None else 0) or 0) if topk_override is None else int(topk_override)
    eff_rank = int(physical_rank if physical_rank is not None else (cp_rank or 0))
    eff_min_union = (
        int(max(0, min_union_rows))
        if (traffic_topk > 0 and min_union_rows is not None)
        else 0
    )
    traffic = plan_attention_traffic(
        AttentionAccessSpec(
            q_lengths=(q_eff,),
            context_lengths=(int(max(0, kv_eff - q_eff)) if q_eff > 0 else 0,),
            kv_heads=int(kv_heads), q_heads=int(heads),
            key_dim=int(qk_width), value_dim=int(v_width),
            row_bytes=float(kv_row_bytes),
            unique_rows=int(max(0, local_rows)),
            refill_rows=int(max(0, view_sweeps)),
            selected_rows=(int(max(0, view_sweeps)) if traffic_topk > 0 else 0),
            unique_rows_known=True, refill_rows_known=True,
            min_union_rows=eff_min_union, phase=mode, topk=traffic_topk,
            representation="gqa", cache_identity="", rank=eff_rank,
        ),
        hierarchy,
        AttentionSchedule(query_tile=policy.query_tile),
    )
    kv_bytes = float(traffic.hbm_read_bytes)
    cert_kv_bytes = (traffic.cert_hbm_read_bytes if traffic.cert_hbm_read_bytes is not None
                     else traffic.hbm_read_bytes)
    kv_refill_bytes = float(traffic.private_refill_bytes)
    element_bytes = dtype_bytes(model.activation_dtype)
    query_bytes = q_eff * heads * qk_width * element_bytes
    output_bytes = q_eff * heads * v_width * element_bytes
    idx_q_heads = (
        local_kv_heads(max(1, int(plan.index_heads or 1)), max(1, int(parallel.tp or 1)))
        if is_block_msa_indexer(plan)
        else 1
    )
    if selection_bytes_override is not None:
        selection_bytes = float(selection_bytes_override)
    else:
        selection_bytes = (
            float(q_eff * sel_topk * idx_q_heads * INT32_BYTES)
            if topk_id and eff_topk > 0 else 0.0
        )
    cert_hbm_bytes = cert_kv_bytes + query_bytes + output_bytes + selection_bytes
    op_id = op_id_override or f"{prefix}.attention.{orig_idx}"
    pad_q = max(q_eff, q_phys)
    pad_kv = max(local_rows, kv_eff, phys_kv)
    history_only = chunked_pf_pcp and traffic_topk <= 0 and not plan.noncausal_attention
    sequences = (
        ((q_eff, local_rows),)
        if parallel.pcp > 1 and (mode in {"decode", "draft", "verify"} or history_only)
        else ((q_logical, int(view.context) if q_logical > 0 else 0),)
        if mode in {"decode", "draft"} and plan.cache_kind != "none" else _prefill_request_spans((view,))
    )
    overrides = dict(extra_metadata)
    selected_pairs = lookup_or(overrides, "logical_selected_pairs", pairs)
    logical_pairs = float(selected_pairs) if isinstance(selected_pairs, (int, float)) else pairs
    declared_sequences = overrides.get("sequences")
    if isinstance(declared_sequences, (tuple, list)):
        sequences = tuple(
            (row[0], row[1]) for row in declared_sequences
            if isinstance(row, (tuple, list)) and len(row) == 2
            and isinstance(row[0], int) and isinstance(row[1], int)
        )
    noncausal = bool(plan.noncausal_attention or history_only or overrides.get("causal") is False)
    view_fields = dict(_attention_tensor_view(
        (view,), heads, kv_heads, width, model, quant, parallel, policy, runtime,
        causal=not plan.noncausal_attention, cacheless=cacheless, plan=plan, phase=mode,
    ))
    tensor_view = view_fields.get("attention_tensor_view")
    access = gqa_kv_memory_accesses(
        (view,), op_id=op_id, stage=stage, layer=plan.index,
        kv_heads=kv_heads, width=qk_width, v_width=v_width,
        key_fmt=key_fmt, value_fmt=value_fmt, shared_format=shared_format,
        mode=mode, window=dense_win, cp=eff_cp,
        cp_interleave=cp_interleave_size, cp_rank=cp_rank, physical_rank=physical_rank,
        block_size=block_size,
        prefix_cache_mode=str((runtime.prefix_cache_mode if runtime is not None else "private") or "private"),
        cacheless=cacheless, noncausal=bool(plan.noncausal_attention), allow_shared_prefix=False,
        use_global_q=chunked_pf_pcp, selected_topk=eff_topk,
        selected_rows_by_view=((int(selected_rows),) if selected_rows is not None else None),
    )
    sequence_pairs = tuple(SequenceLengthPair(query, context) for query, context in sequences)
    score_flops = FLOPS_PER_FMA * eff_local_pairs * heads * (qk_width + v_width)
    execution = OpExecutionContract(
        attention=OpAttentionContract(
            sequences=sequence_pairs, noncausal=Slot.of(noncausal), kv_sweeps=Slot.of(view_sweeps),
            logical_pairs=Slot.of(logical_pairs), local_pairs=Slot.of(int(eff_local_pairs)),
            cert_kv_hbm_read_bytes=Slot.of(cert_kv_bytes),
            query_rows=Slot.of(q_eff), context_rows=Slot.of(kv_eff),
            heads=Slot.of(heads), kv_heads=Slot.of(kv_heads), head_dim=Slot.of(qk_width), v_head_dim=Slot.of(v_width),
            attention_tensor_view=Slot.of(_typed_attention_view(tensor_view)) if isinstance(tensor_view, Mapping) else EMPTY_SLOT,
            attention_traffic_plan=Slot.of(AttentionTrafficPlan(
                sequences=sequence_pairs, query_bytes=Slot.of(query_bytes),
                cache_read_bytes=Slot.of(kv_bytes), output_bytes=Slot.of(output_bytes),
                score_flops=Slot.of(score_flops), physical_query_rows=Slot.of(pad_q),
                physical_heads=Slot.of(heads), kv_splits=Slot.of(streams),
            )),
        ),
        memory=OpMemoryContract(cert_hbm_bytes=Slot.of(cert_hbm_bytes), memory_accesses=tuple(record.access for record in access)),
        operands=Slot.of(OperandExecutionDeclaration(operand_read_bytes=Slot.of((
            PortByteCount(PortName("query"), query_bytes),
            PortByteCount(PortName("cache"), kv_refill_bytes),
            PortByteCount(PortName("selection"), selection_bytes),
        )))),
        lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(sparse_nk)) if sparse_nk and not selected else EMPTY_SLOT),
    )
    semantics: Slot[AttentionSemantics] = EMPTY_SLOT
    if (mode == "draft" and dense_win > 0 and eff_cp == 1 and not cacheless
            and key_fmt == value_fmt and not key_fmt.group_size):
        cache_plane = QuantPlaneSpec("unquantized", DTypeCode(canonical_format(key_fmt.dtype)))
        semantics = Slot.of(AttentionSemantics(
            "mha_gqa", heads, kv_heads, qk_width, 0, v_width, EMPTY_SLOT, 1 / math.sqrt(qk_width),
            ReductionTreeSpec((-1,), ReductionOrderKind.PAIRWISE_TREE, 1,
                              DTypeCode.FP32, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW),
            "none" if noncausal else "sliding_window", Slot.of(dense_win), False,
            "paged_slot_index", cache_plane, cache_plane,
            plan.kv_owner_layer_id if plan.kv_owner_layer_id >= 0 else plan.index, EMPTY_SLOT,
        ))
    q_dtype = DTypeCode(canonical_format(model.activation_dtype))
    kv_dtype = DTypeCode(canonical_format(key_fmt.dtype))
    out_dtype = parse_dtype_code(model.compute_dtype)
    ssa = LogicalGraphBuilder(
        layer_idx=plan.index, role=_logical_role(mode),
        stage=stage, requests=(view.request_id,),
    )
    q_val = ssa.input("q", (q_eff, heads, qk_width), q_dtype)
    k_val = ssa.input("k", (local_rows, kv_heads, qk_width), kv_dtype)
    v_val = ssa.input("v", (local_rows, kv_heads, v_width), kv_dtype)
    ssa.attention(
        q_val, k_val, v_val, kind="attention", v_head_dim=v_width,
        output_dtype=Slot.of(out_dtype), global_kv_rows=Slot.of(kv_eff),
        physical_query_rows=Slot.of(pad_q), physical_kv_rows=Slot.of(pad_kv),
        semantics=semantics, name=op_id,
    )
    (bridged,) = ssa.emit_logical_nodes()
    attn_view = execution.attention.attention_tensor_view
    has_view_output = (
        attn_view.present and attn_view.value.output.present
        and attn_view.value.output.value.shape.present
    )
    req_shapes = (RequestShapeRecord(view.request_id, (q_eff, max(0, kv_eff - q_eff))),)
    ports = (
        OpPortContract(
            tensor_inputs=bridged.ports.tensor_inputs,
            output_layout=bridged.ports.output_layout,
            request_shapes=req_shapes,
        )
        if has_view_output
        else OpPortContract(
            tensor_inputs=bridged.ports.tensor_inputs,
            tensor_outputs=bridged.ports.tensor_outputs,
            output_layout=bridged.ports.output_layout,
            request_shapes=req_shapes,
        )
    )
    node = replace(
        bridged,
        data_deps=attention_deps,
        execution=execution,
        semantics=semantics,
        ports=ports,
        quant=OpQuantContract(query_dtype=Slot.of(q_dtype), kv_cache_dtype=Slot.of(kv_dtype)),
        sharding=OpShardingContract(cp=Slot.of(eff_cp), cp_interleave=Slot.of(cp_interleave_size)),
    )
    if selected:
        sparse_layer = eff_topk > 0 or int((plan.index_topk if plan is not None else 0) or 0) > 0
        if sparse_layer and not _selected_supports_sparse_selection(selected):
            raise ModelingError(
                f"gqa_attention_lowering_ignores_sparse_selection:{selected.name}"
            )
        if selected.has_frontend:
            lower_op = selected.logical_lower_op
            if lower_op is None:
                raise ModelingError(f"gqa_attention_lowering_requires_logical_entrypoint:{selected.name}")
            # Geometry is already sealed on the SSA node. Only declared
            # implementation options cross the logical operator boundary.
            lowered = lower_op(node, **selected.options)
            if not isinstance(lowered, LogicalOpNode):
                raise ModelingError(f"gqa_attention_lowering_requires_single_logical_node:{selected.name}")
            lowered_traffic = lowered.execution.attention.attention_traffic_plan
            lowered_flops = (
                lowered_traffic.value.score_flops.value_or(score_flops)
                if lowered_traffic.present else score_flops
            )
            if sparse_layer and float(lowered_flops) > float(score_flops) * (1.0 + _SPARSE_FLOP_TOLERANCE):
                raise ModelingError(
                    f"gqa_attention_lowering_violated_sparse_topk_flops:{selected.name}"
                )
            node = lowered
    if q_prod == query_producer:
        node = set_input_ports_logical(node, ({"op": query_producer, "output": "query"},))
    return node, kv_bytes, kv_refill_bytes


def _build_gqa_requests_logical(
    indexed_views: Sequence[tuple[int, RequestView]], per_view_pairs: Sequence[tuple[float, Sequence[float]]],
    per_view_sweeps: Sequence[Sequence[int]], per_view_rows: Sequence[Sequence[int]],
    per_view_min_union: Sequence[Sequence[int]], per_view_spans: Sequence[tuple[Sequence[_Range], Sequence[_Range]]],
    per_view_shared: Sequence[Sequence[int]], worst_r: int, worst_sweeps_r: int, eff_cp: int,
    cp_interleave_size: int, request_node: _RequestNode, *, chunked_pf_pcp: bool = False,
    physical_rank: int | None = None,
) -> tuple[
    list[LogicalOpNode], list[int], list[int], list[int], list[tuple[_Range, ...]],
    float, int, float, float, list[tuple[float, float]],
]:
    batches: list[LogicalOpNode] = []
    sweeps_by_view: list[int] = []
    shared_sweeps_by_view: list[int] = []
    unique_win_by_view: list[int] = []
    shared_iv_by_view: list[tuple[tuple[int, int], ...]] = []
    total_pairs_sum = 0.0
    total_rows_sum = 0
    kv_hbm_total = 0.0
    kv_mte2_total = 0.0
    kv_components: list[tuple[float, float]] = []
    for v_pos, (orig_idx, view) in enumerate(indexed_views):
        pairs, v_pairs = per_view_pairs[v_pos]
        local_pairs = v_pairs[worst_r]
        view_sweeps = per_view_sweeps[v_pos][worst_sweeps_r]
        local_rows = per_view_rows[v_pos][worst_r]
        min_union = per_view_min_union[v_pos][worst_r]
        win_spans, sh_spans = per_view_spans[v_pos]
        owned_win = owned_window_intervals(win_spans, eff_cp, cp_interleave_size, worst_sweeps_r)
        owned_sh = owned_window_intervals(sh_spans, eff_cp, cp_interleave_size, worst_sweeps_r)
        sweeps_by_view.append(view_sweeps)
        shared_sweeps_by_view.append(min(view_sweeps, per_view_shared[v_pos][worst_sweeps_r]))
        unique_win_by_view.append(_merged_interval_rows(owned_win))
        shared_iv_by_view.append(owned_sh)
        total_pairs_sum += pairs
        q_act = _view_store_q(view) if chunked_pf_pcp else int(view.logical_q_len)
        total_rows_sum += ((int(view.context) + q_act) if chunked_pf_pcp else int(view.kv_len)) if q_act > 0 else 0
        node, kv_bytes, kv_refill_bytes = request_node(
            orig_idx, view, pairs, v_pairs, per_view_sweeps[v_pos], local_pairs,
            view_sweeps, local_rows, eff_cp, chunked_pf_pcp=chunked_pf_pcp,
            cp_rank=worst_r, physical_rank=physical_rank,
            selected_rows=per_view_sweeps[v_pos][worst_r],
            min_union_rows=min_union)
        kv_hbm_total += kv_bytes
        kv_mte2_total += kv_refill_bytes
        kv_components.append((float(kv_bytes), float(kv_refill_bytes)))
        batches.append(node)
    return (batches, sweeps_by_view, shared_sweeps_by_view, unique_win_by_view,
            shared_iv_by_view, total_pairs_sum, total_rows_sum, kv_hbm_total,
            kv_mte2_total, kv_components)


FLOPS_PER_FMA = 2
SOFTMAX_VECTOR_OPS_PER_PAIR = 5
_SPARSE_FLOP_TOLERANCE: float = 1e-6

_SPARSE_SELECTION_BINDINGS = frozenset({
    "mindie_sd_custom_ops",
    "mindie_sd_rainfusion",
    "mindie_sd_ada_bsa",
    "mindie_sd_eagle_bsa",
    "mindie_sd_eagle_qbsa",
})


def _selected_supports_sparse_selection(selected: Selection | None) -> bool:
    """Check the bindings that declare block-sparse GQA support."""
    return selected is not None and selected.name in _SPARSE_SELECTION_BINDINGS
