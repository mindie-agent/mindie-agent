# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Assemble GQA batches and bind their caller declarations."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Literal, Protocol

from mindie_agent.sim.catalog.context_parallel import owned_positions
from mindie_agent.sim.ir.bindings import parse_dtype_code
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, PagedAttentionParams
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import (
    AttentionTrafficPlan,
    RequestShapeRecord,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import FragmentRequestSpans, IntSpan, NativeSelection
from mindie_agent.sim.ir.op_execution_contracts import NativeAttentionContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.attention_prefix_reads import (
    annotate_sparse_prefix_unknown_logical,
    apply_attention_prefix_reads_logical,
)
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import (
    CP_CHUNKED_PREFILL_STREAM,
    CP_DECODE_COMM_STREAM,
    resolve_cp_rank_candidates,
    should_split_mtp_dcp,
)
from mindie_agent.sim.prediction.frontend.context_parallel_ops import (
    emit_dcp_output_exchange_combine_logical,
    emit_mtp_current_attention_logical,
)
from mindie_agent.sim.prediction.frontend.fia_call_builders import make_attention_node_logical
from mindie_agent.sim.prediction.frontend.fia_host_policy import (
    _dense_fia_prefill_tiling_key_logical,
)
from mindie_agent.sim.prediction.frontend.gqa_batch_geometry import (
    _collect_input_ports_logical,
    _gqa_history_pairs,
    _group_gqa_phase_views,
    _reconcile_prefix_cert_metadata_logical,
)
from mindie_agent.sim.prediction.frontend.gqa_cache_access import gqa_kv_memory_accesses
from mindie_agent.sim.prediction.frontend.gqa_cache_builders import _view_store_q
from mindie_agent.sim.prediction.frontend.gqa_request_geometry import (
    _build_gqa_requests_logical,
    _gqa_rank_work,
)
from mindie_agent.sim.prediction.frontend.gqa_sparse_attention import _emit_qsa_fia_group_logical
from mindie_agent.sim.prediction.fusion_regions import (
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.prediction.operators.attention.leaf import (
    FIA_ABI,
    PAGED_LAYOUTS,
    QUANT_MODE_BF16,
    AttentionContract,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.values.rewrite import set_input_ports_logical

if TYPE_CHECKING:
    from mindie_agent.sim.catalog.cache_format import CacheFormat
    from mindie_agent.sim.prediction.frontend.software_bindings import Selection
    from mindie_agent.sim.prediction.operators.attention.leaf import AttentionPolicy
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
    from mindie_agent.sim.schema.stack import StackPairs
    from mindie_agent.sim.schema.workload import RequestView

    class _RequestNode(Protocol):
        def __call__(
            self, orig_idx: int, view: RequestView, pairs: float, v_pairs: Sequence[float],
            v_sweeps: Sequence[int], local_pairs: float, view_sweeps: int, local_rows: int,
            eff_cp: int, /, *, mode: str = ..., chunked_pf_pcp: bool = ...,
            cp_rank: int | None = ..., physical_rank: int | None = ...,
            selected_rows: int | None = ..., min_union_rows: int | None = ...,
            op_id_override: str | None = ..., deps_override: tuple[str, ...] | None = ...,
            selection_bytes_override: float | None = ..., native_kind_override: str | None = ...,
            topk_override: int | None = ..., extra_metadata: StackPairs = (),
        ) -> tuple[LogicalOpNode, float, float]: ...

    _IndexedViews = Sequence[tuple[int, RequestView]]
    _Spans = list[tuple[int, int]]
    _ViewPairs = list[tuple[float, list[float]]]
    _RankWork = tuple[
        list[float], list[int], list[int], _ViewPairs,
        list[list[int]], list[list[int]], list[list[int]], list[list[int]],
        list[tuple[_Spans, _Spans]], int, int,
    ]
    _RequestBatches = tuple[
        list[LogicalOpNode], list[int], list[int], list[int], list[tuple[tuple[int, int], ...]],
        float, int, float, float, list[tuple[float, float]],
    ]


def _lower_gqa_dcp_combine_logical(
    nodes: list[LogicalOpNode], *, grp_prefix: str, stage: int, plan: LayerPlan,
    grp_reqs: tuple[str, ...], mode: str, grp_attn: list[str], grp_views: tuple[RequestView, ...],
    grp_valid: int, grp_hist_valid: int, local_heads: int, width: int, v_width: int,
    model: ModelSpec, pcp_factor: int, tp_gather: int, dp_width: int,
    local_attn_deps: tuple[str, ...], split_curr: bool, chunked_pf: bool, chunked_pf_pcp: bool,
    dense_win: int, peer_decode_rows: Sequence[int] | None, local_dp_pos: int, cp_interleave_size: int,
) -> str:
    emitted_current: tuple[LogicalOpNode, ...] = ()
    current_dep: str | None = None
    if split_curr and (not chunked_pf or grp_valid > 0):
        current_deps = (
            local_attn_deps if chunked_pf
            else tuple({dep: None for dep in (*grp_attn, *local_attn_deps)})
        )
        current_node = emit_mtp_current_attention_logical(
            prefix=grp_prefix, stage=stage, layer=plan.index,
            requests=grp_reqs, mode=mode, deps=current_deps,
            views=grp_views, local_heads=local_heads, qk_dim=width,
            v_dim=v_width, act_dtype=model.activation_dtype,
            stream=("" if chunked_pf else CP_DECODE_COMM_STREAM),
            allow_q1=chunked_pf, window=dense_win,
        )
        emitted_current = (current_node,)
        current_dep = current_node.op_id
    mixed_split_rows = (
        sum(int(v.logical_q_len) for v in grp_views if int(v.logical_q_len) > 1)
        if (split_curr and not chunked_pf and any(int(v.logical_q_len) == 1 for v in grp_views))
        else None
    )
    eff_merge_rows = (
        grp_valid if chunked_pf_pcp
        else mixed_split_rows if (mixed_split_rows is not None and mixed_split_rows > 0)
        else None
    )
    combine_nodes, last = emit_dcp_output_exchange_combine_logical(
        prefix=grp_prefix, stage=stage, layer=plan.index,
        requests=grp_reqs, mode=mode, deps=tuple(grp_attn),
        rows=max(1, grp_hist_valid), local_heads=local_heads, v_dim=v_width,
        act_dtype=model.activation_dtype, pcp_factor=pcp_factor,
        tp_gather=tp_gather, dp_width=dp_width,
        local_current_dep=current_dep,
        peer_rows=(peer_decode_rows if (dp_width > 1 and not chunked_pf) else None),
        local_dp_pos=local_dp_pos,
        stream=(CP_CHUNKED_PREFILL_STREAM if chunked_pf else ""),
        merge_rows=eff_merge_rows,
        meta_extra=(
            ("cp_interleave", int(cp_interleave_size)),
            ("gqa_chunked_prefill_dcp", int(bool(chunked_pf))),
        ),
        prior_nodes=emitted_current,
    )
    nodes.extend(emitted_current)
    nodes.extend(combine_nodes)
    return last


def _subtract_current_chunk_history_traffic(
    indexed_views: _IndexedViews, per_view_rows: list[list[int]], per_view_sweeps: list[list[int]],
    per_view_spans: list[tuple[_Spans, _Spans]], rank_rows: list[int], rank_sweeps: list[int],
    *, eff_cp: int, cp_interleave_size: int, chunked_pf: bool, use_global_q: bool = False,
) -> None:
    """Clip history-only unique/sweep KV spans strictly to ``[0, context)`` (D2 §2.1.1)."""
    for v_pos, (_, view) in enumerate(indexed_views):
        q_eff = _view_store_q(view) if use_global_q else int(view.logical_q_len)
        kv_eff = (int(view.context) + q_eff) if use_global_q else int(view.kv_len)
        if not ((chunked_pf or q_eff > 1) and q_eff > 0 and kv_eff > int(view.context)):
            continue
        ctx = int(view.context)
        win_spans, sh_spans = per_view_spans[v_pos]
        clipped_win = [(lo, min(hi, ctx)) for lo, hi in win_spans if min(hi, ctx) > lo]
        clipped_sh = [(lo, min(hi, ctx)) for lo, hi in sh_spans if min(hi, ctx) > lo]
        per_view_spans[v_pos] = (clipped_win, clipped_sh)
        u_lo = min((lo for lo, _ in clipped_win), default=0)
        u_hi = max((hi for _, hi in clipped_win), default=0)
        for r in range(eff_cp):
            old_rows = per_view_rows[v_pos][r]
            new_rows = (
                owned_positions(u_lo, u_hi - 1, eff_cp, cp_interleave_size, r)
                if u_hi > u_lo else 0
            )
            new_rows = min(old_rows, new_rows)
            per_view_rows[v_pos][r] = new_rows
            rank_rows[r] = max(0, rank_rows[r] - (old_rows - new_rows))
            old_sw = per_view_sweeps[v_pos][r]
            new_sw = sum(
                owned_positions(lo, hi - 1, eff_cp, cp_interleave_size, r)
                for lo, hi in clipped_win
            )
            new_sw = min(old_sw, new_sw)
            per_view_sweeps[v_pos][r] = new_sw
            rank_sweeps[r] = max(0, rank_sweeps[r] - (old_sw - new_sw))


def _bind_dense_fia_prefill_node_logical(
    base_node: LogicalOpNode, views: Sequence[RequestView], *, heads: int, kv_heads: int,
    width: int, v_width: int, plan: LayerPlan, policy: AttentionPolicy, cacheless: bool,
    block_size: int, chunked_pf_pcp: bool, tiling_key: str, fia_dtype: str,
) -> LogicalOpNode:
    """Bind a finalized single or batched dense GQA prefill ``LogicalOpNode`` via ``make_attention_node_logical``."""
    sequences: list[tuple[int, int]] = []
    q_spans_list: list[tuple[tuple[int, int], ...]] = []
    has_q_spans = False
    for view in views:
        if view.padding:
            sequences.append((0, 0))
            q_spans_list.append(())
            continue
        q_i = _view_store_q(view) if chunked_pf_pcp else int(view.logical_q_len)
        kv_i = ((int(view.context) + q_i) if chunked_pf_pcp else int(view.kv_len)) if q_i > 0 else 0
        sequences.append((q_i, kv_i))
        raw_ranges = () if chunked_pf_pcp else (view.query_ranges or ())
        if q_i > 0 and raw_ranges:
            v_spans = tuple(
                (int(view.context) + int(lo), int(view.context) + int(hi))
                for lo, hi in raw_ranges if int(hi) > int(lo)
            )
            if v_spans and sum(hi - lo for lo, hi in v_spans) == q_i and all(0 <= lo <= hi <= kv_i for lo, hi in v_spans):
                has_q_spans = True
                q_spans_list.append(v_spans)
            else:
                q_spans_list.append(())
        else:
            q_spans_list.append(())
    if not sequences:
        return base_node
    native_attention = base_node.execution.attention.attention_contract
    kv_layout: Literal["TND", "PA_BLK_BSND"] = "TND" if (cacheless or policy.kv_storage != "paged") else "PA_BLK_BSND"
    prior_paged = native_attention.value.geometry.paged if native_attention.present else EMPTY_SLOT
    block_table = prior_paged.value.block_table if prior_paged.present and kv_layout in PAGED_LAYOUTS else ()
    kv_tensor = native_attention.value.kv_tensor_id if native_attention.present else EMPTY_SLOT
    kv_version = native_attention.value.kv_version if native_attention.present else EMPTY_SLOT
    return_lse = any(spec.name == "lse" for spec in base_node.logical_outputs[1:])
    shared_prefix = native_attention.present and native_attention.value.shared_prefix
    contract = AttentionContract(
        query_tokens=sum(q for q, _ in sequences),
        num_heads=int(heads), num_kv_heads=int(kv_heads),
        head_dim=int(width), v_head_dim=int(v_width),
        sequences=tuple(sequences), phase="prefill",
        causal=not bool(plan.noncausal_attention), window_size=0,
        kv_layout=kv_layout, quant_mode=QUANT_MODE_BF16, abi=FIA_ABI,
        block_size=max(1, int(block_size or 1)), return_lse=return_lse,
        batch_size=max(1, len(sequences)), shared_prefix=shared_prefix,
        kv_tensor_id=kv_tensor.value.value if kv_tensor.present else "",
        kv_version=kv_version.value_or(0), block_table=block_table,
        sequence_query_spans=tuple(q_spans_list) if has_q_spans else (),
    )
    fia_node = make_attention_node_logical(
        contract, op_id=base_node.op_id, deps=base_node.data_deps,
        stage=base_node.stage, layer=base_node.layer_idx, requests=base_node.requests,
        dtype=fia_dtype,
    )
    native = NativeAttentionContract(
        abi=SymbolName(FIA_ABI),
        geometry=AttentionKernelSpec(
            variant="gqa_prefill", phase="prefill", batch_size=contract.batch_size,
            query_tokens=contract.query_tokens, num_q_heads=contract.num_heads, num_kv_heads=contract.num_kv_heads,
            head_dim=contract.head_dim, v_head_dim=contract.v_head_dim, sequences=contract.sequences,
            causal=contract.causal, kv_layout="TND" if kv_layout == "TND" else "PA_BSND",
            return_lse=contract.return_lse,
            kv_dtype=parse_dtype_code(fia_dtype), query_dtype=parse_dtype_code(fia_dtype),
            output_dtype=parse_dtype_code(fia_dtype),
            paged=Slot.of(PagedAttentionParams(page_size=contract.block_size, block_table=block_table))
            if block_table else EMPTY_SLOT,
        ),
        quant_mode=Slot.of(QUANT_MODE_BF16), kv_tensor_id=kv_tensor, kv_version=kv_version,
        shared_prefix=shared_prefix, sequence_query_spans=tuple(
            FragmentRequestSpans(spans=tuple(IntSpan(lo, hi) for lo, hi in spans))
            for spans in contract.sequence_query_spans
        ),
    )
    seen_out = {spec.name for spec in base_node.logical_outputs}
    merged_outputs = (
        *base_node.logical_outputs,
        *(spec for spec in fia_node.logical_outputs if spec.name not in seen_out),
    )
    base_execution = base_node.execution
    return replace(
        base_node,
        role=fia_node.role,
        source_boundary=fia_node.source_boundary,
        logical_outputs=merged_outputs,
        quant=fia_node.quant,
        semantics=fia_node.semantics,
        execution=replace(
            base_execution,
            attention=replace(
                base_execution.attention,
                attention_contract=Slot.of(native),
                kv_layout=fia_node.execution.attention.kv_layout,
            ),
            lowering=replace(
                base_execution.lowering, native_kind=Slot.of(SymbolName(FIA_ABI)),
                selection=Slot.of(NativeSelection(implementation=FIA_ABI, selection_evidence=tiling_key)),
            ),
        ),
    )


def _batch_sequence_pair_logical(node: LogicalOpNode) -> SequenceLengthPair:
    k_port = next((p for p in node.ports.tensor_inputs if p.port.value in {"k", "key"} and p.shape.present and p.shape.value), None)
    shape = node_primary_shape(node)
    if k_port is not None:
        q_rows = node.execution.attention.query_rows.value_or(shape[0] if shape else 0)
        return SequenceLengthPair(q_rows, k_port.shape.value[0])
    return SequenceLengthPair(shape[0], shape[1])


def _finalize_gqa_group_batches_logical(
    nodes: list[LogicalOpNode], batches: list[LogicalOpNode], *, grp_prefix: str, grp_reqs: tuple[str, ...],
    grp_views: tuple[RequestView, ...], grp_hist_valid: int, indexed_views: _IndexedViews,
    sweeps_by_view: list[int], shared_sweeps_by_view: list[int], unique_win_by_view: list[int],
    shared_iv_by_view: list[tuple[tuple[int, int], ...]], kv_hbm_total: float, kv_mte2_total: float,
    kv_components: list[tuple[float, float]], rank_pairs: list[float],
    rank_rows: list[int], sel_r: int, split_curr: bool,
    heads: int, kv_heads: int, width: int, v_width: int,
    kv_row_bytes: float, eff_topk: int, eff_window: int, dense_win: int, eff_cp: int,
    cp_interleave_size: int, block_size: int, key_fmt: CacheFormat | None, value_fmt: CacheFormat | None,
    shared_format: bool, policy: AttentionPolicy, model: ModelSpec, quant: QuantSpec,
    plan: LayerPlan, mode: str, hierarchy: MemoryHierarchySpec | None,
    runtime: Software | None, cacheless: bool, selected: Selection | None, user_pinned_attn: bool,
    has_explicit_prefill_recipe: bool, prefix_rebound_ids: set[str],
    chunked_pf_pcp: bool = False, physical_rank: int | None = None,
    selected_rows_by_view: tuple[int, ...] | None = None, machine: Hardware | None = None,
) -> list[str]:
    """Fuse or annotate per-group GQA attention batch ``LogicalOpNode``s with prefix-read and FIA binding."""
    read_mode = str((runtime.prefix_read_mode if runtime is not None else "auto") or "auto")
    if policy.fused_batch and not selected and batches:
        batched_ports = _collect_input_ports_logical(batches)
        batched_deps = tuple({dep: None for item in batches for dep in item.data_deps})
        has_lse = any(spec.name == "lse" for item in batches for spec in item.logical_outputs[1:])
        batched_op_id = grp_prefix + ".attention"
        grp_phys = sum(int(v.physical_q_len) for v in grp_views)
        max_kv = max(
            (((int(v.context) + _view_store_q(v)) if chunked_pf_pcp else int(v.kv_len))
             for v in grp_views
             if (_view_store_q(v) if chunked_pf_pcp else int(v.logical_q_len)) > 0),
            default=0,
        )
        max_phys_kv = max((int(v.physical_kv_len) for v in grp_views), default=0)
        pad_q = max(grp_hist_valid, grp_phys)
        pad_kv = max(rank_rows[sel_r], max_kv, max_phys_kv)
        if TYPE_CHECKING:
            assert key_fmt is not None and value_fmt is not None
        base = batches[0]
        tensor_view = base.execution.attention.attention_tensor_view
        if tensor_view.present and tensor_view.value.query_layout.text_or("") == "TND":
            batch_view = tensor_view.value
            if batch_view.query.present and batch_view.output.present:
                tensor_view = Slot.of(replace(
                    batch_view,
                    query=Slot.of(replace(batch_view.query.value, shape=Slot.of((grp_hist_valid, heads, width)))),
                    output=Slot.of(replace(batch_view.output.value, shape=Slot.of((grp_hist_valid, heads, v_width)))),
                ))
        accesses = gqa_kv_memory_accesses(
            grp_views, op_id=batched_op_id, stage=base.stage, layer=plan.index,
            kv_heads=kv_heads, width=width, v_width=v_width, key_fmt=key_fmt, value_fmt=value_fmt,
            shared_format=shared_format, mode=mode, window=dense_win, cp=eff_cp,
            cp_interleave=cp_interleave_size, cp_rank=sel_r, physical_rank=physical_rank,
            block_size=block_size,
            prefix_cache_mode=str((runtime.prefix_cache_mode if runtime is not None else "private") or "private"),
            cacheless=cacheless, noncausal=plan.noncausal_attention, allow_shared_prefix=eff_topk <= 0,
            use_global_q=chunked_pf_pcp, selected_topk=eff_topk,
            selected_rows_by_view=selected_rows_by_view,
        )
        sequences = tuple(_batch_sequence_pair_logical(item) for item in batches)
        query_bytes = sum(
            item.execution.attention.attention_traffic_plan.value.query_bytes.value_or(0.0)
            for item in batches if item.execution.attention.attention_traffic_plan.present
        )
        output_bytes = sum(
            item.execution.attention.attention_traffic_plan.value.output_bytes.value_or(0.0)
            for item in batches if item.execution.attention.attention_traffic_plan.present
        )
        score_flops = sum(
            item.execution.attention.attention_traffic_plan.value.score_flops.value_or(0.0)
            for item in batches if item.execution.attention.attention_traffic_plan.present
        )
        total_cert_hbm = sum(
            item.execution.memory.cert_hbm_bytes.value
            for item in batches if item.execution.memory.cert_hbm_bytes.present
        )
        total_cert_kv = sum(
            item.execution.attention.cert_kv_hbm_read_bytes.value
            for item in batches if item.execution.attention.cert_kv_hbm_read_bytes.present
        )
        has_cert_hbm = all(item.execution.memory.cert_hbm_bytes.present for item in batches)
        has_cert_kv = all(item.execution.attention.cert_kv_hbm_read_bytes.present for item in batches)
        traffic = AttentionTrafficPlan(
            sequences=sequences, local_pairs=Slot.of(int(rank_pairs[sel_r])),
            physical_query_rows=Slot.of(grp_phys), physical_heads=Slot.of(heads),
            query_bytes=Slot.of(query_bytes), cache_read_bytes=Slot.of(kv_hbm_total),
            output_bytes=Slot.of(output_bytes),
            score_flops=Slot.of(score_flops), cpa_sharded=Slot.of(eff_cp > 1),
        )
        out_dtype = node_primary_dtype(base)
        q_dtype = base.quant.query_dtype.value_or(out_dtype)
        kv_dtype = base.quant.kv_cache_dtype.value_or(out_dtype)
        ssa = LogicalGraphBuilder(
            layer_idx=base.layer_idx, role=base.role, stage=base.stage, requests=grp_reqs,
        )
        q_val = ssa.input("q", (grp_hist_valid, heads, width), q_dtype)
        k_val = ssa.input("k", (rank_rows[sel_r], kv_heads, width), kv_dtype)
        v_val = ssa.input("v", (rank_rows[sel_r], kv_heads, v_width), kv_dtype)
        ssa.attention(
            q_val, k_val, v_val, kind="attention", v_head_dim=v_width,
            output_dtype=Slot.of(out_dtype), return_lse=has_lse,
            global_kv_rows=Slot.of(max_kv), physical_query_rows=Slot.of(pad_q),
            physical_kv_rows=Slot.of(pad_kv), name=batched_op_id,
        )
        (bridged,) = ssa.emit_logical_nodes()
        has_view_output = (
            tensor_view.present and tensor_view.value.output.present
            and tensor_view.value.output.value.shape.present
        )
        req_shapes = tuple(
            RequestShapeRecord(
                view.request_id,
                (_view_store_q(view) if chunked_pf_pcp else int(view.logical_q_len), int(view.context)),
            )
            for view in grp_views
        )
        batched_port_contract = (
            replace(base.ports, tensor_inputs=bridged.ports.tensor_inputs,
                    output_layout=bridged.ports.output_layout, request_shapes=req_shapes)
            if has_view_output
            else replace(base.ports, tensor_inputs=bridged.ports.tensor_inputs,
                         tensor_outputs=bridged.ports.tensor_outputs,
                         output_layout=bridged.ports.output_layout, request_shapes=req_shapes)
        )
        batched = replace(
            bridged,
            data_deps=batched_deps, stream=base.stream, source_boundary=base.source_boundary,
            semantics=base.semantics, capture=base.capture, provenance=base.provenance,
            quant=base.quant, sharding=base.sharding, ports=batched_port_contract,
            execution=replace(
                base.execution,
                attention=replace(
                    base.execution.attention, sequences=sequences, query_rows=Slot.of(grp_hist_valid),
                    context_rows=Slot.of(max_kv), attention_tensor_view=tensor_view,
                    physical_query_rows=Slot.of(grp_phys), heads=Slot.of(heads), head_dim=Slot.of(width),
                    v_head_dim=Slot.of(v_width), kv_sweeps=Slot.of(sum(sweeps_by_view)),
                    local_pairs=Slot.of(int(rank_pairs[sel_r])),
                    noncausal=Slot.of(plan.noncausal_attention or (chunked_pf_pcp and split_curr)),
                    attention_traffic_plan=Slot.of(traffic),
                    cert_kv_hbm_read_bytes=Slot.of(total_cert_kv) if has_cert_kv else base.execution.attention.cert_kv_hbm_read_bytes,
                ),
                memory=replace(
                    base.execution.memory,
                    cert_hbm_bytes=Slot.of(total_cert_hbm) if has_cert_hbm else base.execution.memory.cert_hbm_bytes,
                    memory_accesses=tuple(access.access for access in accesses),
                ),
            ),
        )
        if batched_ports:
            batched = set_input_ports_logical(batched, batched_ports)
        prefix_rebound = False
        if eff_topk > 0:
            batched = annotate_sparse_prefix_unknown_logical(batched, runtime)
        elif not cacheless:
            reuse_kind = (
                ("native_per_sequence" if read_mode == "batch_shared" else "paged_l2")
                if user_pinned_attn else "tile"
            )
            batched, reuse_applied = apply_attention_prefix_reads_logical(
                batched, views=grp_views, sweeps_by_view=sweeps_by_view,
                shared_sweeps_by_view=shared_sweeps_by_view, row_bytes=float(kv_row_bytes),
                layer_index=plan.index, runtime=runtime, kernel_reuse=reuse_kind,
                kv_hbm_bytes=kv_hbm_total, unique_rows_by_view=unique_win_by_view,
                shared_intervals_by_view=shared_iv_by_view, geometry=hierarchy,
            )
            batched = _reconcile_prefix_cert_metadata_logical(batched)
            prefix_rebound = bool(reuse_applied and (not user_pinned_attn) and read_mode != "per_sequence")
            if prefix_rebound:
                prefix_rebound_ids.add(batched.op_id)
        fia_match = _dense_fia_prefill_tiling_key_logical(
            batched, grp_views, mode=mode, selected=selected,
            user_pinned_attn=user_pinned_attn, eff_topk=eff_topk,
            eff_window=eff_window, dense_win=dense_win, eff_cp=eff_cp,
            width=width, v_width=v_width, model=model, quant=quant,
            cacheless=cacheless, plan=plan, machine=machine,
            prefix_rebound=prefix_rebound,
            has_explicit_prefill_recipe=has_explicit_prefill_recipe,
        )
        if fia_match is not None:
            batched = _bind_dense_fia_prefill_node_logical(
                batched, grp_views, heads=heads, kv_heads=kv_heads, width=width, v_width=v_width,
                plan=plan, policy=policy, cacheless=cacheless, block_size=block_size,
                chunked_pf_pcp=chunked_pf_pcp, tiling_key=fia_match[0], fia_dtype=fia_match[1],
            )
        nodes.append(batched)
        return [batched.op_id]
    if not batches:
        return []
    if eff_topk > 0:
        batches = [annotate_sparse_prefix_unknown_logical(item, runtime) for item in batches]
    elif not cacheless:
        for pos, item in enumerate(batches):
            view = indexed_views[pos][1]
            kv_hbm_b, _ = kv_components[pos]
            updated, _ = apply_attention_prefix_reads_logical(
                item, views=(view,), sweeps_by_view=(sweeps_by_view[pos],),
                shared_sweeps_by_view=(shared_sweeps_by_view[pos],),
                row_bytes=float(kv_row_bytes), layer_index=plan.index, runtime=runtime,
                kernel_reuse="native_per_sequence", kv_hbm_bytes=kv_hbm_b,
                unique_rows_by_view=(unique_win_by_view[pos],),
                shared_intervals_by_view=(shared_iv_by_view[pos],),
            )
            batches[pos] = _reconcile_prefix_cert_metadata_logical(updated)
    for pos, item in enumerate(batches):
        view = indexed_views[pos][1]
        # Non-fused branch never rebinds recipe (allow_recipe_rebind=False), so prefix_rebound=False.
        fia_match = _dense_fia_prefill_tiling_key_logical(
            item, (view,), mode=mode, selected=selected,
            user_pinned_attn=user_pinned_attn, eff_topk=eff_topk,
            eff_window=eff_window, dense_win=dense_win, eff_cp=eff_cp,
            width=width, v_width=v_width, model=model, quant=quant,
            cacheless=cacheless, plan=plan, machine=machine,
            prefix_rebound=False,
            has_explicit_prefill_recipe=has_explicit_prefill_recipe,
        )
        if fia_match is not None:
            batches[pos] = _bind_dense_fia_prefill_node_logical(
                item, (view,), heads=heads, kv_heads=kv_heads, width=width, v_width=v_width,
                plan=plan, policy=policy, cacheless=cacheless, block_size=block_size,
                chunked_pf_pcp=chunked_pf_pcp, tiling_key=fia_match[0], fia_dtype=fia_match[1],
            )
    nodes.extend(batches)
    return [item.op_id for item in batches]


def _bottleneck_rank(
    candidates: Iterable[int], primary: Sequence[float], secondary: Sequence[float],
) -> int:
    def work(rank: int) -> tuple[float, float]:
        return primary[rank], secondary[rank]

    return max(candidates, key=work)


def _append_gqa_attention_logical(
    nodes: list[LogicalOpNode], views: Sequence[RequestView], parallel: ParallelSpec, prefix: str,
    eff_topk: int, eff_window: int, plan: LayerPlan, policy: AttentionPolicy, dense_win: int,
    cp_interleave_size: int, block_size: int, kv_heads: int, local_heads: int, dcp_heads: int,
    width: int, kv_row_bytes: float, mode: str, hierarchy: MemoryHierarchySpec | None,
    model: ModelSpec, stage: int, streams: int, quant: QuantSpec, runtime: Software | None,
    cacheless: bool, selected: Selection | None, user_pinned_attn: bool,
    request_node: _RequestNode, *, pcp_factor: int, tp_gather: int,
    dp_width: int, local_attn_deps: tuple[str, ...],
    has_explicit_prefill_recipe: bool, prefix_rebound_ids: set[str],
    cohort_decode_views: Sequence[RequestView] | None = None,
    peer_decode_rows: Sequence[int] | None = None, local_dp_pos: int = 0,
    physical_rank: int | None = None, explicit_dp_cohort: bool = False, explicit_physical_rank: bool = False,
    qsa_dispatch: bool = False, sel_topk: int = 0, topk_id: str | None = None,
    store_ids: tuple[str, ...] = (), query_producer: str = "", dcp_query_producer: str = "",
    key_fmt: CacheFormat | None = None, value_fmt: CacheFormat | None = None,
    shared_format: bool = True, machine: Hardware | None = None,
) -> list[str]:
    """Assemble all GQA attention phase groups directly into ``nodes: list[LogicalOpNode]``."""
    del streams
    split_fia_phases = mode == "mixed" and qsa_dispatch
    if (mode == "mixed" and not qsa_dispatch and not cacheless and eff_topk <= 0
            and machine is not None and machine.arch_family == "A5"):
        if TYPE_CHECKING:
            assert runtime is not None
        split_fia_phases = runtime.effective_capture_scope("mixed") == "none"
    phase_groups: list[tuple[int, bool, bool, list[tuple[int, RequestView]]]] = _group_gqa_phase_views(
        views, plan, parallel, dp_width=dp_width, cacheless=cacheless,
        cohort_decode_views=cohort_decode_views or (), qsa_dispatch=qsa_dispatch,
        split_fia_phases=split_fia_phases,
    )
    attention: list[str] = []
    multi_group = len(phase_groups) > 1
    v_width = int((plan.v_head_dim if plan is not None else 0) or width)
    for grp_idx, (eff_cp, chunked_pf, qsa_fia, indexed_views) in enumerate(phase_groups):
        grp_views = tuple(v for _, v in indexed_views)
        grp_reqs = tuple(v.request_id for v in grp_views)
        grp_valid = sum(int(v.logical_q_len) for v in grp_views)
        grp_prefix = f"{prefix}.phase{grp_idx}" if multi_group else prefix
        group_mode = grp_views[0].phase if split_fia_phases else mode
        group_request_node: _RequestNode = partial(request_node, mode=group_mode) if qsa_dispatch and split_fia_phases else request_node
        heads = dcp_heads if eff_cp > 1 else local_heads
        split_curr = (
            (chunked_pf and eff_topk <= 0 and not bool(plan.noncausal_attention))
            or should_split_mtp_dcp(plan, grp_views, layer_dcp=eff_cp, sparse=bool(eff_topk > 0))
        )
        chunked_pf_pcp = bool(chunked_pf and parallel.pcp > 1)
        grp_hist_valid = (
            sum(0 if v.padding else int(v.global_q_len or v.logical_q_len) for v in grp_views)
            if chunked_pf_pcp else grp_valid
        )
        rank_work: _RankWork = _gqa_rank_work(
            indexed_views, eff_cp, eff_topk, eff_window, plan, policy, dense_win,
            cp_interleave_size, block_size, runtime=runtime, use_global_q=chunked_pf_pcp)
        (rank_pairs, rank_sweeps, rank_rows, per_view_pairs, per_view_sweeps,
         per_view_shared, per_view_rows, per_view_min_union, per_view_spans,
         _worst_r, _worst_sweeps_r) = rank_work
        if split_curr and eff_cp > 1:
            history_work: tuple[list[float], _ViewPairs] = _gqa_history_pairs(
                indexed_views, per_view_pairs, eff_cp, cp_interleave_size, dense_win,
                chunked_pf=chunked_pf, use_global_q=chunked_pf_pcp)
            rank_pairs, per_view_pairs = history_work
            _subtract_current_chunk_history_traffic(
                indexed_views, per_view_rows, per_view_sweeps, per_view_spans,
                rank_rows, rank_sweeps, eff_cp=eff_cp,
                cp_interleave_size=cp_interleave_size, chunked_pf=chunked_pf,
                use_global_q=chunked_pf_pcp,
            )
        cand_ranks = resolve_cp_rank_candidates(
            parallel, eff_cp=eff_cp, pcp_factor=pcp_factor, tp_gather=tp_gather,
            dp_width=dp_width, local_dp_pos=local_dp_pos, physical_rank=physical_rank,
            explicit_dp_cohort=explicit_dp_cohort,
            explicit_physical_rank=explicit_physical_rank)
        sel_r = _bottleneck_rank(cand_ranks, rank_pairs, rank_sweeps)
        sel_sweeps_r = _bottleneck_rank(cand_ranks, rank_sweeps, rank_pairs)
        eff_phys_rank = (
            int(physical_rank) if (explicit_physical_rank and physical_rank is not None) else None
        )
        if qsa_fia and not selected:
            q_prod = dcp_query_producer if eff_cp > 1 else query_producer
            grp_attn = _emit_qsa_fia_group_logical(
                nodes, grp_prefix=grp_prefix, indexed_views=indexed_views,
                per_view_pairs=tuple((pairs,) for pairs, _ in per_view_pairs),
                per_view_sweeps=per_view_sweeps, per_view_rows=per_view_rows,
                sel_r=sel_r, sel_sweeps_r=sel_sweeps_r, eff_cp=eff_cp, eff_window=eff_window,
                cp_interleave_size=cp_interleave_size, chunked_pf_pcp=chunked_pf_pcp,
                eff_phys_rank=eff_phys_rank, stage=stage, plan=plan, policy=policy,
                mode=group_mode, model=model, heads=heads, v_width=v_width,
                sel_topk=sel_topk, topk_id=topk_id, store_ids=store_ids, q_prod=q_prod,
                runtime=runtime, request_node=group_request_node,
            )
        else:
            sel_sparse_rows = (
                tuple(int(per_view_sweeps[pos][sel_r]) for pos in range(len(indexed_views)))
                if eff_topk > 0 else None
            )
            request_batches: _RequestBatches = _build_gqa_requests_logical(
                indexed_views, per_view_pairs, per_view_sweeps, per_view_rows,
                per_view_min_union, per_view_spans,
                per_view_shared, sel_r, sel_sweeps_r, eff_cp, cp_interleave_size,
                group_request_node, chunked_pf_pcp=chunked_pf_pcp, physical_rank=eff_phys_rank)
            (batches, sweeps_by_view, shared_sweeps_by_view, unique_win_by_view,
             shared_iv_by_view, _total_pairs, _total_rows, kv_hbm_total,
             kv_mte2_total, kv_components) = request_batches
            grp_attn = _finalize_gqa_group_batches_logical(
                nodes, batches, grp_prefix=grp_prefix, grp_reqs=grp_reqs, grp_views=grp_views,
                grp_hist_valid=grp_hist_valid, indexed_views=indexed_views,
                sweeps_by_view=sweeps_by_view, shared_sweeps_by_view=shared_sweeps_by_view,
                unique_win_by_view=unique_win_by_view, shared_iv_by_view=shared_iv_by_view,
                kv_hbm_total=kv_hbm_total, kv_mte2_total=kv_mte2_total, kv_components=kv_components,
                rank_pairs=rank_pairs, rank_rows=rank_rows, sel_r=sel_r, split_curr=split_curr,
                heads=heads, kv_heads=kv_heads, width=width, v_width=v_width,
                kv_row_bytes=kv_row_bytes, eff_topk=eff_topk, eff_window=eff_window,
                dense_win=dense_win, eff_cp=eff_cp, cp_interleave_size=cp_interleave_size,
                block_size=block_size, key_fmt=key_fmt, value_fmt=value_fmt,
                shared_format=shared_format, policy=policy, model=model, quant=quant, plan=plan,
                mode=group_mode, hierarchy=hierarchy, runtime=runtime, cacheless=cacheless,
                selected=selected, user_pinned_attn=user_pinned_attn,
                has_explicit_prefill_recipe=has_explicit_prefill_recipe,
                prefix_rebound_ids=prefix_rebound_ids,
                chunked_pf_pcp=chunked_pf_pcp, physical_rank=eff_phys_rank,
                selected_rows_by_view=sel_sparse_rows, machine=machine,
            )
        if eff_cp > 1 and grp_attn:
            grp_attn = [_lower_gqa_dcp_combine_logical(
                nodes, grp_prefix=grp_prefix, stage=stage, plan=plan, grp_reqs=grp_reqs,
                mode=group_mode, grp_attn=grp_attn, grp_views=grp_views, grp_valid=grp_valid,
                grp_hist_valid=grp_hist_valid, local_heads=local_heads, width=width,
                v_width=v_width, model=model,
                pcp_factor=pcp_factor, tp_gather=tp_gather, dp_width=dp_width,
                local_attn_deps=local_attn_deps, split_curr=split_curr,
                chunked_pf=chunked_pf, chunked_pf_pcp=chunked_pf_pcp,
                dense_win=dense_win, peer_decode_rows=peer_decode_rows,
                local_dp_pos=local_dp_pos, cp_interleave_size=cp_interleave_size)]
        attention.extend(grp_attn)
    return attention
