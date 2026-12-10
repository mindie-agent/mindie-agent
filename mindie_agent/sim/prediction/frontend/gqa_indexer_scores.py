# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit GQA index scoring, sorting, and selection calls."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import DTypeFlops, SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    SparseIndexerKernelSpec,
    index_score_selection_work,
    sort32_topk_work,
)
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpQuantContract, SequenceLengthPair
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE, OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.gqa_indexer_geometry import (
    _is_block_msa_indexer,
    _is_qsa_pooled_indexer,
    _is_region_csa_indexer,
    _qsa_pack_read_groups,
    _region_csa_reload_rows,
    causal_owned_compressed_pairs,
)
from mindie_agent.sim.prediction.frontend.indexer_prefix_reads import apply_indexer_prefix_reads
from mindie_agent.sim.prediction.program.primitive_lowering import plan_sort32_mrgsort4
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.operators import OpSpec

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.workload import RequestView

FP32_SCORE_BYTES: int = 4


def sort32_mrgsort4_topk_work(
    *, row_count: int, row_width: int, elem_bytes: int = FP32_SCORE_BYTES,
) -> tuple[float, OpaqueProvenance]:
    """Derive exact AscendC ``Sort32 + MrgSort4`` vector work and record its tiling evidence."""
    rows = max(0, int(row_count))
    width = max(0, int(row_width))
    if rows <= 0 or width <= 0:
        return 0.0, EMPTY_PROVENANCE
    plan = plan_sort32_mrgsort4(width, elem_bytes=int(elem_bytes))
    vector_ops = float(sort32_topk_work(rows, width))
    return vector_ops, OpaqueProvenance.from_pairs((
        ("sort_algorithm", "sort32_mrgsort4"),
        ("sort_row_count", str(rows)),
        ("sort_row_width", str(plan.raw_n)),
        ("sort_padded_width", str(plan.padded_n)),
        ("sort32_blocks", str(plan.sort32_blocks)),
        ("sort_merge_passes", str(plan.merge_passes)),
        ("sort_mrgsort4_beats", str(plan.mrgsort4_beats)),
        ("sort_needs_copyback", str(plan.needs_copyback)),
        ("sort_tail_passes", str(plan.tail_passes)),
        ("sort_sub_32b_aligned", str(plan.sub_32b_aligned)),
        ("sort_aligned_row_bytes", str(plan.aligned_row_bytes or 0)),
    ))


def _resolve_minimax_abi(runtime: Software | None, mode: str) -> str:
    entries = runtime.metadata if runtime is not None else ()
    raw = str(declared_field(entries, "minimax_indexer_abi").value_or("ascendc") or "ascendc").strip().lower()
    if raw not in MSA_SUPPORTED_ABIS:
        raise ModelingError(f"unsupported_minimax_indexer_abi:{raw}")
    if raw == "legacy_triton_prefill" and mode != "prefill":
        return "legacy_triton_decode"
    return raw


def _msa_block_score_sizing(
    views: Sequence[RequestView], *, cand_blk: int, sel_topk: int, idx_heads: int, abi: str, mode: str,
    phys_q: int,
) -> tuple[int, int, int, int, int]:
    """Exact 4-ABI rectangular MiniMax FP32 block-score allocation & separate TopK read sizing."""
    # Upstream minimax_m3/msa_m3.py:520 slices index queries to num_actual_tokens (excludes padding).
    actual_views = [v for v in views if not v.padding]
    logical_cols = [math.ceil(max(1, int(v.kv_len)) / max(1, cand_blk)) for v in actual_views]
    max_blocks = max(logical_cols, default=0)
    logical_pitch = align_up(max_blocks, MSA_SCORE_ALIGN_COLS) if max_blocks > 0 else 0
    alloc_pitch = (
        align_up(max(max_blocks, sel_topk), MSA_SCORE_ALIGN_COLS)
        if (abi == "fp8_triton" and mode != "prefill")
        else logical_pitch
    )
    valid_q = sum(int(v.q_len) for v in actual_views)
    launch_q = max(valid_q, int(phys_q))
    alloc_elems = idx_heads * launch_q * alloc_pitch
    if abi == "legacy_triton_decode":
        topk_read_elems = idx_heads * valid_q * max_blocks
    elif mode == "prefill":
        topk_read_elems = idx_heads * valid_q * logical_pitch
    else:
        topk_read_elems = idx_heads * valid_q * alloc_pitch
    return alloc_elems, topk_read_elems, alloc_pitch, launch_q, valid_q


def _build_msa_phase_pair(
    *, op_suffix: str, prefix: str, plan: LayerPlan, phase_views: Sequence[RequestView],
    stage: int, quant: QuantSpec,
    phase_mode: str, phys_q: int, idx_heads: int, idx_dim: int, row_bytes: float,
    phase_rows_by_view: list[int], phase_shared_by_view: list[int],
    phase_scored_rows: int, idx_wq_id: str, idx_ready: str, idx_ratio: int,
    sel_topk: int, user_pinned_idx: bool, runtime: Software | None,
) -> tuple[OpSpec, OpSpec, OpSpec]:
    abi = _resolve_minimax_abi(runtime, phase_mode)
    cand_blk = max(1, int((plan.candidate_block_size if plan is not None else 1) or 1))
    alloc_elems, topk_read_elems, w_alloc, launch_q, valid_q = _msa_block_score_sizing(
        phase_views, cand_blk=cand_blk, sel_topk=sel_topk,
        idx_heads=idx_heads, abi=abi, mode=phase_mode, phys_q=phys_q,
    )
    reqs = tuple(v.request_id for v in phase_views)
    q_idx_bytes = launch_q * idx_heads * idx_dim * dtype_bytes(quant.index_dtype)
    unique_idx_rows = sum(phase_rows_by_view)
    l2_bounded_read = float(min(phase_scored_rows, unique_idx_rows)) * row_bytes
    score_bytes = float(alloc_elems * FP32_SCORE_BYTES)
    topk_read_bytes = float(topk_read_elems * FP32_SCORE_BYTES)
    shape = (phase_scored_rows, idx_heads, idx_dim)
    score_geometry = SparseIndexerKernelSpec(
        variant="minimax_indexer", batch_size=len(phase_views),
        query_tokens=valid_q, scanned_rows=phase_scored_rows,
        index_heads=idx_heads, index_dim=idx_dim, block_size=cand_blk,
        topk_items=sel_topk, compress_ratio=idx_ratio,
        query_dtype=parse_dtype_code(quant.index_dtype), cache_dtype=parse_dtype_code(quant.index_dtype),
        output_dtype=DTypeCode.FP32,
        request_spans=tuple((view.q_len, view.kv_len) for view in phase_views),
    )
    idx_scores = OpSpec(
        op_id=f"{prefix}.index_scores{op_suffix}",
        family="indexer", phase=phase_mode, stage=stage, layer=plan.index,
        requests=reqs, semantic_shape=shape, local_shape=shape,
        padded_shape=shape, launch_shape=shape,
        flops=float(2 * phase_scored_rows * idx_heads * idx_dim),
        vector_ops=score_geometry.block_max_work(*score_geometry.block_max_visibility()),
        hbm_bytes=float(l2_bounded_read + q_idx_bytes + score_bytes),
        mte2_bytes=float(phase_scored_rows * row_bytes + q_idx_bytes),
        mte3_bytes=score_bytes,
        deps=(idx_wq_id, idx_ready), recipe="index_scores",
        dtype=quant.index_dtype, precision_abi=EMPTY_SLOT,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                native_kind=Slot.of(SymbolName(cann_symbols.MsaIndexScore if abi == "ascendc" else abi)),
                implementation=Slot.of(abi),
            ),
            attention=OpAttentionContract(query_rows=Slot.of(valid_q), physical_query_rows=Slot.of(launch_q)),
            kernels=Slot.of(KernelExecutionDeclarations(
                indexer_kind=Slot.of("msa_block_score"), score_dtype=Slot.of("fp32"),
                workspace_bytes=Slot.of(score_bytes), sparse_indexer=Slot.of(score_geometry),
            )),
        ),
        ports=OpPortContract(output_shape=Slot.of((idx_heads, launch_q, w_alloc))),
        quant=OpQuantContract(output_dtype=Slot.of(DTypeCode.FP32)),
    )
    idx_scores = apply_indexer_prefix_reads(
        idx_scores, views=phase_views, rows_by_view=phase_rows_by_view,
        shared_rows_by_view=phase_shared_by_view, row_bytes=float(row_bytes),
        layer_index=plan.index, runtime=runtime, compression_ratio=idx_ratio,
        kernel_reuse=("native_per_sequence" if user_pinned_idx or plan.candidate_filter else "tile"),
        allow_recipe_rebind=not user_pinned_idx,
        hbm_component=l2_bounded_read, mte2_component=float(phase_scored_rows) * row_bytes,
    )
    topk_row_count = idx_heads * valid_q
    topk_row_width = (topk_read_elems // topk_row_count) if topk_row_count > 0 else 0
    topk_vec_ops, sort_provenance = sort32_mrgsort4_topk_work(
        row_count=topk_row_count, row_width=topk_row_width, elem_bytes=FP32_SCORE_BYTES,
    )
    selected_shape = (idx_heads, valid_q, sel_topk)
    selected_elements = topk_row_count * sel_topk
    index_bytes = float(selected_elements * dtype_bytes("int64"))
    idx_topk = vector_op(
        op_id=f"{prefix}.index_topk{op_suffix}",
        deps=(idx_scores.op_id,), stage=stage, layer=plan.index, requests=reqs,
        elements=topk_read_elems, ops_per_element=0.0,
        vector_ops_override=Slot.of(topk_vec_ops) if topk_vec_ops is not None else EMPTY_SLOT,
        dtype="fp32", family="topk", phase=phase_mode, recipe="index_topk",
        read_bytes_override=Slot.of(topk_read_bytes),
        write_bytes_override=Slot.of(selected_elements * FP32_SCORE_BYTES + index_bytes),
        shape=Slot.of(selected_shape),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(cann_symbols.Topk))),
            attention=OpAttentionContract(query_rows=Slot.of(valid_q), physical_query_rows=Slot.of(launch_q)),
            pointwise=OpPointwiseContract(reduction_width=Slot.of(topk_row_width)),
        ),
        ports=OpPortContract(
            input_shape=Slot.of((idx_heads, launch_q, w_alloc)),
            tensor_outputs=(
                TensorGeometry(PortName("values"), Slot.of(DTypeCode.FP32), Slot.of(selected_shape)),
                TensorGeometry(PortName("indices"), Slot.of(DTypeCode.INT64), Slot.of(selected_shape)),
            ),
        ),
        provenance=sort_provenance,
    )
    # The sparse attention caller consumes INT32 block IDs.
    index_bytes_int32 = float(selected_elements * INT32_INDEX_BYTES)
    cast_indices = vector_op(
        op_id=f"{idx_topk.op_id}_indices_cast", deps=(idx_topk.op_id,),
        stage=stage, layer=plan.index, requests=reqs, phase=phase_mode,
        family="cast", recipe="cast", dtype="int32",
        elements=selected_elements, ops_per_element=1.0, shape=Slot.of(selected_shape),
        ports=OpPortContract(source_output=Slot.of(PortName("indices"))),
        quant_contract=OpQuantContract(
            input_format=Slot.of("int64"), selection_output_dtype=Slot.of(DTypeCode.INT32),
        ),
        read_bytes_override=Slot.of(index_bytes), write_bytes_override=Slot.of(index_bytes_int32),
        provenance=EMPTY_PROVENANCE.with_entry("msa_id_write_bytes", str(index_bytes_int32)),
    )
    return idx_scores, idx_topk, cast_indices


def _build_qsa_fused_indexer_op(
    *, prefix: str, stage: int, plan: LayerPlan, requests: tuple[str, ...],
    views: Sequence[RequestView], quant: QuantSpec, mode: str,
    valid: int, idx_heads: int, idx_dim: int, row_bytes: float, rows_by_view: list[int],
    shared_idx_by_view: list[int], scored_rows: int, idx_wq_id: str, idx_ready: str,
    idx_ratio: int, sel_topk: int, user_pinned_idx: bool, runtime: Software | None,
    q_idx_bytes: float, l2_bounded_index_read: float, shape: tuple[int, int, int],
) -> OpSpec:
    """Fused QSA aclnnLightningIndexerV2 op (scores + TopK in one kernel, zero TopKV2)."""
    id_write_bytes = float(valid * sel_topk * INT32_INDEX_BYTES)
    weights_read_bytes = float(valid * idx_heads * FP32_SCORE_BYTES)
    # The issued score shape counts Q/K pairs. Prefill replay also needs the
    # query row partition and its uncompressed visible KV lengths.
    prefill_spans = tuple((view.q_len, view.kv_len) for view in views) if mode in {"prefill", "mixed"} else ()
    idx_scores = OpSpec(
        op_id=prefix + ".index_scores",
        precision_abi=EMPTY_SLOT,
        family="indexer",
        phase=mode,
        stage=stage,
        layer=plan.index,
        requests=requests,
        semantic_shape=shape,
        local_shape=shape,
        padded_shape=shape,
        launch_shape=shape,
        flops=float(2 * scored_rows * idx_heads * idx_dim),
        vector_ops=float(index_score_selection_work(scored_rows, idx_heads, scored_rows)),
        hbm_bytes=float(l2_bounded_index_read + q_idx_bytes + weights_read_bytes + id_write_bytes),
        mte2_bytes=float(scored_rows * row_bytes + q_idx_bytes + weights_read_bytes),
        mte3_bytes=id_write_bytes,
        deps=(idx_wq_id, idx_ready),
        recipe="index_scores",
        dtype=quant.index_dtype,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(cann_symbols.LightningIndexerV2))),
            attention=OpAttentionContract(
                sel_topk=Slot.of(sel_topk), compress_ratio=Slot.of(idx_ratio),
                sequences=tuple(SequenceLengthPair(query, max(0, kv - query)) for query, kv in prefill_spans),
            ),
            kernels=Slot.of(KernelExecutionDeclarations(
                indexer_kind=Slot.of("qsa_lightning_indexer_v2"),
                sparse_indexer=Slot.of(SparseIndexerKernelSpec(
                    variant="lightning_indexer_fused_topk", batch_size=len(views), query_tokens=valid,
                    scanned_rows=scored_rows, index_heads=idx_heads, index_dim=idx_dim, topk_items=sel_topk,
                    fused_topk=True, compress_ratio=idx_ratio, request_spans=prefill_spans,
                    selection_scan_rows=Slot.of(scored_rows),
                    query_dtype=parse_dtype_code(quant.index_dtype), cache_dtype=parse_dtype_code(quant.index_dtype),
                    head_weight_dtype=DTypeCode.FP32,
                )),
            )),
        ),
        quant=OpQuantContract(selection_output_dtype=Slot.of(DTypeCode("int32"))),
    )
    return apply_indexer_prefix_reads(
        idx_scores, views=views, rows_by_view=rows_by_view,
        shared_rows_by_view=shared_idx_by_view, row_bytes=float(row_bytes),
        layer_index=plan.index, runtime=runtime, compression_ratio=idx_ratio,
        kernel_reuse=("native_per_sequence" if user_pinned_idx or plan.candidate_filter else "tile"),
        allow_recipe_rebind=not user_pinned_idx,
        hbm_component=l2_bounded_index_read, mte2_component=float(scored_rows) * row_bytes,
    )


def _build_msa_score_and_topk_ops(
    *, prefix: str, plan: LayerPlan, views: Sequence[RequestView], stage: int,
    requests: tuple[str, ...], quant: QuantSpec,
    mode: str, valid: int, padded_tokens: int, idx_heads: int, idx_dim: int,
    row_bytes: float, rows_by_view: list[int], shared_idx_by_view: list[int],
    scored_rows: int, idx_wq_id: str, idx_ready: str, idx_ratio: int,
    sel_topk: int, user_pinned_idx: bool, runtime: Software | None,
    pairs_by_view: Sequence[int] | None = None,
    eff_dcp: int = 1,
    cp_stride: int = 1,
) -> tuple[tuple[OpSpec, ...], str, str, bool]:
    pre_idx = [i for i, v in enumerate(views) if v.phase == "prefill"]
    dec_idx = [i for i, v in enumerate(views) if v.phase != "prefill"]
    if pre_idx and dec_idx:
        cand_cap = (
            plan.candidate_topk_blocks * plan.candidate_block_size
            if plan.candidate_filter else 0
        )
        dec_views = tuple(views[i] for i in dec_idx)
        pre_views = tuple(views[i] for i in pre_idx)
        dec_valid = sum(int(v.q_len) for v in dec_views)
        pre_valid = sum(int(v.q_len) for v in pre_views)
        pad_extra = max(0, int(padded_tokens) - (dec_valid + pre_valid))
        dec_phys = max(sum(v.physical_q_len for v in dec_views), dec_valid + pad_extra)
        pre_phys = sum(v.physical_q_len for v in pre_views)
        if eff_dcp > 1:
            dec_scored = max(
                causal_owned_compressed_pairs(
                    dec_views, ratio=idx_ratio, dcp=eff_dcp, interleave=cp_stride,
                    rank=rk, noncausal=bool(plan.noncausal_attention), cand_cap=cand_cap,
                )
                for rk in range(eff_dcp)
            )
            pre_scored = max(
                causal_owned_compressed_pairs(
                    pre_views, ratio=idx_ratio, dcp=eff_dcp, interleave=cp_stride,
                    rank=rk, noncausal=bool(plan.noncausal_attention), cand_cap=cand_cap,
                )
                for rk in range(eff_dcp)
            )
        elif pairs_by_view is not None and len(pairs_by_view) == len(views):
            dec_scored = int(sum(pairs_by_view[i] for i in dec_idx))
            pre_scored = int(sum(pairs_by_view[i] for i in pre_idx))
        else:
            dec_scored = causal_owned_compressed_pairs(
                dec_views, ratio=idx_ratio, dcp=1, interleave=1, rank=0,
                noncausal=bool(plan.noncausal_attention), cand_cap=cand_cap,
            )
            pre_scored = causal_owned_compressed_pairs(
                pre_views, ratio=idx_ratio, dcp=1, interleave=1, rank=0,
                noncausal=bool(plan.noncausal_attention), cand_cap=cand_cap,
            )
        dec_s, dec_t, dec_ids = _build_msa_phase_pair(
            op_suffix=".decode", prefix=prefix, plan=plan, phase_views=dec_views,
            stage=stage, quant=quant, phase_mode="decode", phys_q=dec_phys,
            idx_heads=idx_heads, idx_dim=idx_dim, row_bytes=row_bytes,
            phase_rows_by_view=[rows_by_view[i] for i in dec_idx],
            phase_shared_by_view=[shared_idx_by_view[i] for i in dec_idx],
            phase_scored_rows=dec_scored, idx_wq_id=idx_wq_id, idx_ready=idx_ready,
            idx_ratio=idx_ratio, sel_topk=sel_topk,
            user_pinned_idx=user_pinned_idx, runtime=runtime,
        )
        pre_s, pre_t, pre_ids = _build_msa_phase_pair(
            op_suffix=".prefill", prefix=prefix, plan=plan, phase_views=pre_views,
            stage=stage, quant=quant, phase_mode="prefill", phys_q=pre_phys,
            idx_heads=idx_heads, idx_dim=idx_dim, row_bytes=row_bytes,
            phase_rows_by_view=[rows_by_view[i] for i in pre_idx],
            phase_shared_by_view=[shared_idx_by_view[i] for i in pre_idx],
            phase_scored_rows=pre_scored, idx_wq_id=idx_wq_id, idx_ready=idx_ready,
            idx_ratio=idx_ratio, sel_topk=sel_topk,
            user_pinned_idx=user_pinned_idx, runtime=runtime,
        )
        join = vector_op(
            op_id=f"{prefix}.index_topk",
            deps=(dec_ids.op_id, pre_ids.op_id), stage=stage, layer=plan.index,
            requests=requests, elements=0, ops_per_element=0, dtype="int32",
            family="tensor_view", phase=mode, recipe="index_topk_merge",
            read_bytes_override=Slot.of(0.0), write_bytes_override=Slot.of(0.0),
            shape=Slot.of((idx_heads, valid, sel_topk)),
            quant_contract=OpQuantContract(selection_output_dtype=Slot.of(DTypeCode('int32'))),
        )
        return (dec_s, dec_t, dec_ids, pre_s, pre_t, pre_ids, join), dec_s.op_id, join.op_id, False
    phase_mode = "prefill" if (pre_idx and not dec_idx) else ("decode" if dec_idx else mode)
    phys_q = max(sum(v.physical_q_len for v in views), int(padded_tokens))
    idx_s, idx_t, index_ids = _build_msa_phase_pair(
        op_suffix="", prefix=prefix, plan=plan, phase_views=views,
        stage=stage, quant=quant, phase_mode=phase_mode, phys_q=phys_q,
        idx_heads=idx_heads, idx_dim=idx_dim, row_bytes=row_bytes,
        phase_rows_by_view=rows_by_view, phase_shared_by_view=shared_idx_by_view,
        phase_scored_rows=scored_rows, idx_wq_id=idx_wq_id, idx_ready=idx_ready,
        idx_ratio=idx_ratio, sel_topk=sel_topk,
        user_pinned_idx=user_pinned_idx, runtime=runtime,
    )
    return (idx_s, idx_t, index_ids), idx_s.op_id, index_ids.op_id, False


def _build_region_csa_score_op(
    *,
    prefix: str,
    plan: LayerPlan,
    views: Sequence[RequestView],
    stage: int,
    requests: tuple[str, ...],
    mode: str,
    valid: int,
    idx_heads: int,
    idx_dim: int,
    row_bytes: float,
    rows_by_view: list[int],
    shared_idx_by_view: list[int],
    scored_rows: int,
    idx_wq_id: str,
    idx_ready: str,
    idx_ratio: int,
    sel_topk: int,
    user_pinned_idx: bool,
    runtime: Software | None,
    idx_weights_id: str | None,
    l2_bounded_index_read: float,
    topk_write_bytes: float,
    shape: tuple[int, int, int],
    region_dtype: str = "fp8_e4m3",
    native_region_supported: bool = True,
) -> tuple[tuple[OpSpec, ...], str, str, bool]:
    # Upstream indexer_region_score.cpp:52-70 + select.h:474-503 allocates a
    # minimum 8-float stride workspace, writes FP32 scores, and reloads for
    # radix TopK only on rows with history > topk (FillUnderKIds otherwise).
    region_q_bytes = float(valid * idx_heads * idx_dim) * dtype_bytes(region_dtype) if scored_rows else 0.0
    weights_read_bytes = float(valid * idx_heads * FP32_SCORE_BYTES) if scored_rows else 0.0
    max_req_regions, reload_score_rows = _region_csa_reload_rows(
        views, idx_ratio=idx_ratio, sel_topk=sel_topk,
    )
    ws_stride = max(REGION_WS_MIN_STRIDE, align_up(max_req_regions, REGION_WS_MIN_STRIDE))
    score_ws_capacity = float(valid * ws_stride * FP32_SCORE_BYTES)
    score_write_bytes = float(scored_rows * FP32_SCORE_BYTES)
    score_reload_bytes = float(reload_score_rows * FP32_SCORE_BYTES)
    score_flops = float(2 * scored_rows * idx_heads * idx_dim)
    score_deps = tuple(dep for dep in (idx_wq_id, idx_weights_id, idx_ready) if dep)
    idx_scores = OpSpec(
        op_id=prefix + ".index_scores", family="indexer", phase=mode, stage=stage,
        precision_abi=EMPTY_SLOT,
        layer=plan.index, requests=requests, semantic_shape=shape, local_shape=shape,
        padded_shape=shape, launch_shape=shape,
        flops=score_flops,
        matrix_flops_typed=(DTypeFlops(DTypeCode(region_dtype), score_flops),) if score_flops else (),
        vector_ops=float(index_score_selection_work(scored_rows, idx_heads, reload_score_rows)),
        hbm_bytes=float(
            l2_bounded_index_read + region_q_bytes + weights_read_bytes
            + score_write_bytes + score_reload_bytes + topk_write_bytes
        ),
        mte2_bytes=float(
            scored_rows * row_bytes + region_q_bytes + weights_read_bytes + score_reload_bytes
        ),
        mte3_bytes=float(score_write_bytes + topk_write_bytes),
        deps=score_deps, recipe="index_scores",
        dtype=region_dtype,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                native_kind=Slot.of(SymbolName("npu_indexer_region_score")) if native_region_supported else EMPTY_SLOT,
            ),
            attention=OpAttentionContract(region_csa=Slot.of(True), sel_topk=Slot.of(sel_topk)),
            kernels=Slot.of(KernelExecutionDeclarations(
                indexer_kind=Slot.of("region_csa_score"), workspace_bytes=Slot.of(score_ws_capacity),
                sparse_indexer=Slot.of(SparseIndexerKernelSpec(
                    variant="lightning_indexer_fused_topk", batch_size=len(views), query_tokens=valid,
                    scanned_rows=scored_rows, index_heads=idx_heads, index_dim=idx_dim,
                    topk_items=sel_topk, fused_topk=True, compress_ratio=idx_ratio,
                    selection_scan_rows=Slot.of(reload_score_rows),
                    query_dtype=parse_dtype_code(region_dtype), cache_dtype=parse_dtype_code(region_dtype),
                    head_weight_dtype=DTypeCode.FP32,
                )),
            )),
        ),
        quant=OpQuantContract(
            selection_output_dtype=Slot.of(DTypeCode("int32")),
            output_format=Slot.of("int32") if native_region_supported else EMPTY_SLOT,
        ),
        ports=OpPortContract(output_shape=Slot.of((valid, sel_topk))) if native_region_supported else OpPortContract(),
    )
    idx_scores = apply_indexer_prefix_reads(
        idx_scores, views=views, rows_by_view=rows_by_view,
        shared_rows_by_view=shared_idx_by_view, row_bytes=float(row_bytes),
        layer_index=plan.index, runtime=runtime, compression_ratio=idx_ratio,
        kernel_reuse=("native_per_sequence" if user_pinned_idx or plan.candidate_filter else "tile"),
        allow_recipe_rebind=not user_pinned_idx,
        hbm_component=l2_bounded_index_read, mte2_component=float(scored_rows) * row_bytes,
    )
    return (idx_scores,), idx_scores.op_id, idx_scores.op_id, True


def _build_index_score_and_topk_ops(
    *,
    prefix: str,
    plan: LayerPlan,
    views: Sequence[RequestView],
    stage: int,
    requests: tuple[str, ...],
    quant: QuantSpec,
    mode: str,
    valid: int,
    padded_tokens: int,
    idx_heads: int,
    idx_dim: int,
    row_bytes: float,
    rows_by_view: list[int],
    shared_idx_by_view: list[int],
    scored_rows: int,
    idx_wq_id: str,
    idx_ready: str,
    idx_ratio: int,
    sel_topk: int,
    user_pinned_idx: bool,
    runtime: Software | None,
    idx_weights_id: str | None = None,
    pairs_by_view: Sequence[int] | None = None,
    eff_dcp: int = 1,
    cp_stride: int = 1,
    region_dtype: str | None = None,
    native_region_supported: bool = True,
) -> tuple[tuple[OpSpec, ...], str, str, bool]:
    """Construct the sparse indexer score sweep and TopK selection OpSpecs."""
    q_idx_bytes = valid * idx_heads * idx_dim * dtype_bytes(quant.index_dtype)
    unique_idx_rows = sum(rows_by_view)
    l2_bounded_index_read = float(min(scored_rows, unique_idx_rows)) * row_bytes
    shape = (scored_rows, idx_heads, idx_dim)
    is_region = _is_region_csa_indexer(plan)
    if _is_qsa_pooled_indexer(plan):
        fused = _build_qsa_fused_indexer_op(
            prefix=prefix, stage=stage, plan=plan, requests=requests, views=views,
            quant=quant, mode=mode, valid=valid, idx_heads=idx_heads, idx_dim=idx_dim,
            row_bytes=row_bytes, rows_by_view=rows_by_view,
            shared_idx_by_view=shared_idx_by_view, scored_rows=scored_rows,
            idx_wq_id=idx_wq_id, idx_ready=idx_ready, idx_ratio=idx_ratio,
            sel_topk=sel_topk, user_pinned_idx=user_pinned_idx, runtime=runtime,
            q_idx_bytes=q_idx_bytes, l2_bounded_index_read=l2_bounded_index_read, shape=shape,
        )
        packed_width = sel_topk + max(1, idx_ratio) - 1
        read_groups = _qsa_pack_read_groups(views, idx_ratio=idx_ratio, sel_topk=sel_topk)
        metadata_read_bytes = valid * (dtype_bytes("int64") + 2 * dtype_bytes("int32"))
        pack_read_bytes = read_groups * INT32_INDEX_BYTES + metadata_read_bytes
        packed_write_bytes = float(valid * packed_width * INT32_INDEX_BYTES)
        pack = vector_op(
            op_id=prefix + ".index_pack",
            deps=(fused.op_id,),
            stage=stage,
            layer=plan.index,
            requests=requests,
            elements=valid * packed_width,
            ops_per_element=1.0,
            dtype="int32",
            family="elementwise",
            phase=mode,
            recipe="index_pack",
            read_bytes_override=Slot.of(float(pack_read_bytes)),
            write_bytes_override=Slot.of(packed_write_bytes),
            shape=Slot.of((valid, packed_width)),
            execution=OpExecutionContract(
                lowering=OpLoweringContract(
                    native_kind=Slot.of(SymbolName('_pack_qsa_group_indices_kernel')),
                ),
                attention=OpAttentionContract(
                    compress_ratio=Slot.of(idx_ratio),
                    sel_topk=Slot.of(sel_topk),
                ),
            ),
            quant_contract=OpQuantContract(selection_output_dtype=Slot.of(DTypeCode('int32'))),
        )
        return (fused, pack), fused.op_id, pack.op_id, True
    if _is_block_msa_indexer(plan):
        return _build_msa_score_and_topk_ops(
            prefix=prefix, plan=plan, views=views, stage=stage, requests=requests,
            quant=quant, mode=mode, valid=valid, padded_tokens=padded_tokens,
            idx_heads=idx_heads, idx_dim=idx_dim, row_bytes=row_bytes,
            rows_by_view=rows_by_view, shared_idx_by_view=shared_idx_by_view,
            scored_rows=scored_rows, idx_wq_id=idx_wq_id, idx_ready=idx_ready,
            idx_ratio=idx_ratio, sel_topk=sel_topk,
            user_pinned_idx=user_pinned_idx, runtime=runtime,
            pairs_by_view=pairs_by_view, eff_dcp=eff_dcp, cp_stride=cp_stride,
        )
    topk_write_bytes = float(valid * sel_topk * INT32_INDEX_BYTES)
    if is_region:
        if region_dtype is None:
            raise ModelingError("region_csa_dtype_required")
        return _build_region_csa_score_op(
            prefix=prefix, plan=plan, views=views, stage=stage, requests=requests,
            mode=mode, valid=valid, idx_heads=idx_heads, idx_dim=idx_dim,
            row_bytes=row_bytes, rows_by_view=rows_by_view,
            shared_idx_by_view=shared_idx_by_view, scored_rows=scored_rows,
            idx_wq_id=idx_wq_id, idx_ready=idx_ready, idx_ratio=idx_ratio,
            sel_topk=sel_topk, user_pinned_idx=user_pinned_idx, runtime=runtime,
            idx_weights_id=idx_weights_id,
            l2_bounded_index_read=l2_bounded_index_read,
            topk_write_bytes=topk_write_bytes, shape=shape,
            region_dtype=region_dtype,
            native_region_supported=native_region_supported,
        )
    score_bytes = float(scored_rows * FP32_SCORE_BYTES)
    topk_read_bytes = score_bytes
    idx_scores = OpSpec(
        op_id=prefix + ".index_scores", family="indexer", phase=mode, stage=stage,
        layer=plan.index, requests=requests, semantic_shape=shape, local_shape=shape,
        padded_shape=shape, launch_shape=shape,
        flops=float(2 * scored_rows * idx_heads * idx_dim),
        vector_ops=float(INDEX_SCORE_VECTOR_OPS_PER_ROW * scored_rows * idx_heads),
        hbm_bytes=float(l2_bounded_index_read + q_idx_bytes + score_bytes),
        mte2_bytes=float(scored_rows * row_bytes + q_idx_bytes),
        mte3_bytes=score_bytes, deps=(idx_wq_id, idx_ready), recipe="index_scores",
        dtype=quant.index_dtype, precision_abi=EMPTY_SLOT,
        execution=OpExecutionContract(kernels=Slot.of(KernelExecutionDeclarations(score_dtype=Slot.of("fp32")))),
    )
    idx_scores = apply_indexer_prefix_reads(
        idx_scores, views=views, rows_by_view=rows_by_view,
        shared_rows_by_view=shared_idx_by_view, row_bytes=float(row_bytes),
        layer_index=plan.index, runtime=runtime, compression_ratio=idx_ratio,
        kernel_reuse=("native_per_sequence" if user_pinned_idx or plan.candidate_filter else "tile"),
        allow_recipe_rebind=not user_pinned_idx,
        hbm_component=l2_bounded_index_read, mte2_component=float(scored_rows) * row_bytes,
    )
    row_width = math.ceil(scored_rows / valid) if (valid > 0 and scored_rows > 0) else 0
    topk_vec_ops, sort_provenance = sort32_mrgsort4_topk_work(
        row_count=valid, row_width=row_width, elem_bytes=FP32_SCORE_BYTES,
    )
    idx_topk = vector_op(
        op_id=prefix + ".index_topk", deps=(idx_scores.op_id,), stage=stage,
        layer=plan.index, requests=requests, elements=scored_rows,
        ops_per_element=0.0, vector_ops_override=Slot.of(topk_vec_ops) if topk_vec_ops is not None else EMPTY_SLOT,
        dtype="fp32", family="topk",
        phase=mode, recipe="index_topk", shape=Slot.of((valid, sel_topk)),
        read_bytes_override=Slot.of(topk_read_bytes) if topk_read_bytes is not None else EMPTY_SLOT, write_bytes_override=Slot.of(topk_write_bytes) if topk_write_bytes is not None else EMPTY_SLOT,
        quant_contract=OpQuantContract(selection_output_dtype=Slot.of(DTypeCode("int32"))),
        execution=OpExecutionContract(pointwise=OpPointwiseContract(reduction_width=Slot.of(row_width))),
        provenance=sort_provenance,
    )
    return (idx_scores, idx_topk), idx_scores.op_id, idx_topk.op_id, False


INDEX_SCORE_VECTOR_OPS_PER_ROW: int = 3




REGION_WS_MIN_STRIDE: int = 8


INT32_INDEX_BYTES: int = 4


MSA_SCORE_ALIGN_COLS: int = 16


MSA_SUPPORTED_ABIS: frozenset[str] = frozenset({
    "legacy_triton_prefill", "legacy_triton_decode", "fp8_triton", "ascendc",
})
