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
from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.backends.abi_registry import ProbedAbiRegistry, default_abi_registry
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    SparseIndexerKernelSpec,
    sort32_topk_work,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    OpPortContract,
    OpQuantContract,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import NativeCallDeclaration, TensorGeometry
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
    _region_csa_reload_rows,
    causal_owned_compressed_pairs,
)
from mindie_agent.sim.prediction.frontend.indexer_prefix_reads import (
    apply_indexer_prefix_reads_logical,
)
from mindie_agent.sim.prediction.program.primitive_lowering import plan_sort32_mrgsort4
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, align_up
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.prefix_reads import PrefixReadPlan
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.workload import RequestView

FP32_SCORE_BYTES: int = 4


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


def _msa_int32_output_admitted(
    runtime: Software | None, *, registry: ProbedAbiRegistry | None = None,
) -> bool:
    """True when the sealed ABI snapshot admits INT32 output on ``MsaIndexScore``."""
    raw_arch = str(runtime.stack_context.target_arch if runtime is not None else "").strip().upper()
    archs = (raw_arch,) if raw_arch in {"A2", "A3", "A5"} else ("A3", "A5")
    reg = registry if registry is not None else default_abi_registry()
    for arch in archs:
        snapshot = reg.get_snapshot(arch)
        admitted = any(
            cann_symbols.MsaIndexScore in {entry.abi_id, entry.symbol_or_kernel}
            and any(
                port.split(":", 2)[1].strip().lower() == "int32"
                for tup in entry.allowed_output_tuples
                for port in tup
                if ":" in port
            )
            for entry in snapshot.entries
        )
        if not admitted:
            return False
    return True


def _resolve_minimax_abi(runtime: Software | None, mode: str) -> str:
    raw_val = runtime.attention_policy.get("minimax_indexer_abi") if runtime is not None else None
    raw = str(raw_val if raw_val is not None else "ascendc").strip().lower() or "ascendc"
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


def _build_msa_phase_pair_logical(
    *, op_suffix: str, prefix: str, plan: LayerPlan, phase_views: Sequence[RequestView],
    stage: int, quant: QuantSpec,
    phase_mode: str, phys_q: int, idx_heads: int, idx_dim: int, row_bytes: float,
    phase_rows_by_view: list[int], phase_shared_by_view: list[int],
    phase_scored_rows: int, idx_wq_id: str, idx_ready: str, idx_ratio: int,
    sel_topk: int, user_pinned_idx: bool, runtime: Software | None,
) -> tuple[tuple[LogicalOpNode, ...], dict[str, PrefixReadPlan | None]]:
    abi = _resolve_minimax_abi(runtime, phase_mode)
    fused_ascendc = abi == "ascendc"
    cand_blk = max(1, int((plan.candidate_block_size if plan is not None else 1) or 1))
    alloc_elems, topk_read_elems, w_alloc, launch_q, valid_q = _msa_block_score_sizing(
        phase_views, cand_blk=cand_blk, sel_topk=sel_topk,
        idx_heads=idx_heads, abi=abi, mode=phase_mode, phys_q=phys_q,
    )
    reqs = tuple(v.request_id for v in phase_views)
    score_bytes = float(alloc_elems * FP32_SCORE_BYTES)
    topk_row_count = idx_heads * valid_q
    topk_row_width = (topk_read_elems // topk_row_count) if topk_row_count > 0 else 0
    _, sort_provenance = sort32_mrgsort4_topk_work(
        row_count=topk_row_count, row_width=topk_row_width, elem_bytes=FP32_SCORE_BYTES,
    )
    selected_shape = (idx_heads, valid_q, sel_topk)
    selected_elements = topk_row_count * sel_topk
    index_bytes_int32 = float(selected_elements * INT32_INDEX_BYTES)
    idx_dtype = parse_dtype_code(quant.index_dtype)
    score_geometry = SparseIndexerKernelSpec(
        variant="minimax_indexer", batch_size=len(phase_views),
        query_tokens=valid_q, scanned_rows=phase_scored_rows,
        index_heads=idx_heads, index_dim=idx_dim, block_size=cand_blk,
        topk_items=sel_topk, fused_topk=fused_ascendc, compress_ratio=idx_ratio,
        query_dtype=idx_dtype, cache_dtype=idx_dtype, output_dtype=DTypeCode.FP32,
        request_spans=tuple((view.q_len, view.kv_len) for view in phase_views),
    )
    msa_out_dtype = (
        DTypeCode.INT32 if (fused_ascendc and _msa_int32_output_admitted(runtime)) else DTypeCode.FP32
    )
    ssa = LogicalGraphBuilder(
        layer_idx=plan.index, role=_logical_role(phase_mode), stage=stage, requests=reqs,
    )
    q_val = ssa.input("q", (launch_q, idx_heads, idx_dim), idx_dtype)
    k_val = ssa.input("k", (phase_scored_rows, idx_heads, idx_dim), idx_dtype)
    msa_out_layout = (
        Slot.of(replace(
            TensorLayout.contiguous((idx_heads, valid_q, sel_topk)),
            storage_shape=(idx_heads, launch_q, sel_topk),
        ))
        if fused_ascendc else EMPTY_SLOT
    )
    ssa.sparse_indexer(
        q_val, k_val, kind="indexer", spec=score_geometry,
        output_dtype=Slot.of(msa_out_dtype), output_layout=msa_out_layout,
        msa_head_major=fused_ascendc, name=f"{prefix}.index_scores{op_suffix}",
    )
    (emitted_msa,) = ssa.emit_logical_nodes()
    msa_out_geom = TensorGeometry(
        PortName("sparse_indices" if fused_ascendc else "scores"),
        Slot.of(msa_out_dtype),
        Slot.of((idx_heads, launch_q, sel_topk) if fused_ascendc else (idx_heads, launch_q, w_alloc)),
    )
    idx_scores = replace(
        emitted_msa,
        data_deps=(idx_wq_id, idx_ready),
        semantics=EMPTY_SLOT,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                native_kind=Slot.of(SymbolName(cann_symbols.MsaIndexScore if fused_ascendc else abi)),
                implementation=Slot.of(abi),
            ),
            attention=OpAttentionContract(query_rows=Slot.of(valid_q), physical_query_rows=Slot.of(launch_q)),
            kernels=Slot.of(KernelExecutionDeclarations(
                indexer_kind=Slot.of("msa_block_score"), score_dtype=Slot.of(DTypeCode.FP32),
                workspace_bytes=Slot.of(score_bytes), sparse_indexer=Slot.of(score_geometry),
            )),
        ),
        ports=OpPortContract(
            tensor_inputs=emitted_msa.ports.tensor_inputs,
            tensor_outputs=(msa_out_geom,),
            output_layout=emitted_msa.ports.output_layout,
        ),
        quant=OpQuantContract(
            output_dtype=Slot.of(msa_out_dtype),
            selection_output_dtype=Slot.of(DTypeCode.INT32) if fused_ascendc else EMPTY_SLOT,
        ),
    )
    idx_scores, prefix_plan = apply_indexer_prefix_reads_logical(
        idx_scores, views=phase_views, rows_by_view=phase_rows_by_view,
        shared_rows_by_view=phase_shared_by_view, row_bytes=float(row_bytes),
        layer_index=plan.index, runtime=runtime, compression_ratio=idx_ratio,
        kernel_reuse=("native_per_sequence" if user_pinned_idx or plan.candidate_filter else "tile"),
        mte2_component=float(phase_scored_rows) * row_bytes,
    )
    plans: dict[str, PrefixReadPlan | None] = {idx_scores.op_id: prefix_plan}
    if fused_ascendc:
        return (idx_scores,), plans
    tail_ssa = LogicalGraphBuilder(
        layer_idx=plan.index, role=_logical_role(phase_mode), stage=stage, requests=reqs,
    )
    scores_in = tail_ssa.input(
        "scores", (idx_heads, launch_q, w_alloc), DTypeCode.FP32, producer=NodeId(idx_scores.op_id),
    )
    (topk_val,) = tail_ssa.native_vector(
        ((PortName("scores"), scores_in),), family=OpFamilyId("topk"), output_dtype=Slot.of(DTypeCode.FP32),
        native_call=Slot.of(NativeCallDeclaration(outputs=(
            TensorGeometry(PortName("output"), Slot.of(DTypeCode.FP32), Slot.of(selected_shape)),
        ))),
        name=f"{prefix}.index_topk{op_suffix}",
    )
    tail_ssa.native_vector(
        ((PortName("indices"), tail_ssa.input("indices", selected_shape, DTypeCode.INT64, producer=NodeId(topk_val.producer))),),
        family=OpFamilyId("cast"), output_dtype=Slot.of(DTypeCode.INT32),
        native_call=Slot.of(NativeCallDeclaration(outputs=(
            TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of(selected_shape)),
        ))),
        name=f"{topk_val.producer}_indices_cast",
    )
    emitted_topk, emitted_cast = tail_ssa.emit_logical_nodes()
    idx_topk = replace(
        emitted_topk,
        data_deps=(idx_scores.op_id,),
        quant=OpQuantContract(input_format=Slot.of(DTypeCode.FP32), output_format=Slot.of(DTypeCode.FP32)),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                semantic_family=Slot.of(OpFamilyId("topk")),
                native_kind=Slot.of(SymbolName(cann_symbols.Topk)),
            ),
            attention=OpAttentionContract(query_rows=Slot.of(valid_q), physical_query_rows=Slot.of(launch_q)),
            pointwise=OpPointwiseContract(reduction_width=Slot.of(topk_row_width)),
        ),
        ports=OpPortContract(
            tensor_inputs=(TensorGeometry(
                PortName("scores"), Slot.of(DTypeCode.FP32), Slot.of((idx_heads, launch_q, w_alloc)),
                producer=Slot.of(NodeId(idx_scores.op_id)),
            ),),
            tensor_outputs=(
                TensorGeometry(PortName("values"), Slot.of(DTypeCode.FP32), Slot.of(selected_shape)),
                TensorGeometry(PortName("indices"), Slot.of(DTypeCode.INT64), Slot.of(selected_shape)),
            ),
        ),
        provenance=sort_provenance,
    )
    cast_indices = replace(
        emitted_cast,
        data_deps=(idx_topk.op_id,),
        ports=OpPortContract(source_output=Slot.of(PortName("indices"))),
        quant=OpQuantContract(
            input_format=Slot.of(DTypeCode.INT64), output_format=Slot.of(DTypeCode.INT32),
            selection_output_dtype=Slot.of(DTypeCode.INT32),
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("cast"))),
        ),
        provenance=EMPTY_PROVENANCE.with_entry("msa_id_write_bytes", str(index_bytes_int32)),
    )
    return (idx_scores, idx_topk, cast_indices), plans


def _build_qsa_fused_indexer_node_logical(
    *, prefix: str, stage: int, plan: LayerPlan, requests: tuple[str, ...],
    views: Sequence[RequestView], quant: QuantSpec, mode: str,
    valid: int, idx_heads: int, idx_dim: int, row_bytes: float, rows_by_view: list[int],
    shared_idx_by_view: list[int], scored_rows: int, idx_wq_id: str, idx_ready: str,
    idx_ratio: int, sel_topk: int, user_pinned_idx: bool, runtime: Software | None,
) -> tuple[LogicalOpNode, PrefixReadPlan | None]:
    """Fused QSA aclnnLightningIndexerV2 SSA ``LogicalOpNode`` (scores + TopK in one kernel)."""
    prefill_spans = tuple((view.q_len, view.kv_len) for view in views) if mode in {"prefill", "mixed"} else ()
    qsa_dtype = parse_dtype_code(quant.index_dtype)
    qsa_spec = SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk", batch_size=len(views), query_tokens=valid,
        scanned_rows=scored_rows, index_heads=idx_heads, index_dim=idx_dim, topk_items=sel_topk,
        fused_topk=True, compress_ratio=idx_ratio, request_spans=prefill_spans,
        selection_scan_rows=Slot.of(scored_rows),
        query_dtype=qsa_dtype, cache_dtype=qsa_dtype, head_weight_dtype=DTypeCode.FP32,
    )
    ssa = LogicalGraphBuilder(
        layer_idx=plan.index, role=_logical_role(mode), stage=stage, requests=requests,
    )
    q_val = ssa.input("q", (valid, idx_heads, idx_dim), qsa_dtype)
    k_val = ssa.input("k", (scored_rows, idx_heads, idx_dim), qsa_dtype)
    ssa.sparse_indexer(
        q_val, k_val, kind="indexer", spec=qsa_spec, output_dtype=Slot.of(DTypeCode.INT32),
        name=prefix + ".index_scores",
    )
    (emitted_qsa,) = ssa.emit_logical_nodes()
    idx_scores = replace(
        emitted_qsa,
        data_deps=(idx_wq_id, idx_ready),
        semantics=EMPTY_SLOT,
        ports=OpPortContract(
            tensor_inputs=emitted_qsa.ports.tensor_inputs,
            tensor_outputs=emitted_qsa.ports.tensor_outputs,
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(cann_symbols.LightningIndexerV2))),
            attention=OpAttentionContract(
                sel_topk=Slot.of(sel_topk), compress_ratio=Slot.of(idx_ratio),
                query_rows=Slot.of(valid), heads=Slot.of(idx_heads), head_dim=Slot.of(idx_dim),
                sequences=tuple(SequenceLengthPair(query, max(0, kv - query)) for query, kv in prefill_spans),
            ),
            kernels=Slot.of(KernelExecutionDeclarations(
                indexer_kind=Slot.of("qsa_lightning_indexer_v2"),
                sparse_indexer=Slot.of(qsa_spec),
            )),
        ),
        quant=OpQuantContract(selection_output_dtype=Slot.of(DTypeCode.INT32)),
    )
    return apply_indexer_prefix_reads_logical(
        idx_scores, views=views, rows_by_view=rows_by_view,
        shared_rows_by_view=shared_idx_by_view, row_bytes=float(row_bytes),
        layer_index=plan.index, runtime=runtime, compression_ratio=idx_ratio,
        kernel_reuse=("native_per_sequence" if user_pinned_idx or plan.candidate_filter else "tile"),
        mte2_component=float(scored_rows) * row_bytes,
    )


def _build_msa_score_and_topk_logical(
    *, prefix: str, plan: LayerPlan, views: Sequence[RequestView], stage: int,
    requests: tuple[str, ...], quant: QuantSpec,
    mode: str, valid: int, padded_tokens: int, idx_heads: int, idx_dim: int,
    row_bytes: float, rows_by_view: list[int], shared_idx_by_view: list[int],
    scored_rows: int, idx_wq_id: str, idx_ready: str, idx_ratio: int,
    sel_topk: int, user_pinned_idx: bool, runtime: Software | None,
    pairs_by_view: Sequence[int] | None = None,
    eff_dcp: int = 1, cp_stride: int = 1,
) -> tuple[tuple[LogicalOpNode, ...], str, str, bool, dict[str, PrefixReadPlan | None]]:
    pre_idx = [i for i, v in enumerate(views) if v.phase == "prefill"]
    dec_idx = [i for i, v in enumerate(views) if v.phase != "prefill"]
    if pre_idx and dec_idx:
        cand_cap = plan.candidate_topk_blocks * plan.candidate_block_size if plan.candidate_filter else 0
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
        dec_nodes, dec_plans = _build_msa_phase_pair_logical(
            op_suffix=".decode", prefix=prefix, plan=plan, phase_views=dec_views,
            stage=stage, quant=quant, phase_mode="decode", phys_q=dec_phys,
            idx_heads=idx_heads, idx_dim=idx_dim, row_bytes=row_bytes,
            phase_rows_by_view=[rows_by_view[i] for i in dec_idx],
            phase_shared_by_view=[shared_idx_by_view[i] for i in dec_idx],
            phase_scored_rows=dec_scored, idx_wq_id=idx_wq_id, idx_ready=idx_ready,
            idx_ratio=idx_ratio, sel_topk=sel_topk,
            user_pinned_idx=user_pinned_idx, runtime=runtime,
        )
        pre_nodes, pre_plans = _build_msa_phase_pair_logical(
            op_suffix=".prefill", prefix=prefix, plan=plan, phase_views=pre_views,
            stage=stage, quant=quant, phase_mode="prefill", phys_q=pre_phys,
            idx_heads=idx_heads, idx_dim=idx_dim, row_bytes=row_bytes,
            phase_rows_by_view=[rows_by_view[i] for i in pre_idx],
            phase_shared_by_view=[shared_idx_by_view[i] for i in pre_idx],
            phase_scored_rows=pre_scored, idx_wq_id=idx_wq_id, idx_ready=idx_ready,
            idx_ratio=idx_ratio, sel_topk=sel_topk,
            user_pinned_idx=user_pinned_idx, runtime=runtime,
        )
        join_ssa = LogicalGraphBuilder(
            layer_idx=plan.index, role=_logical_role(mode), stage=stage, requests=requests,
        )
        join_ssa.native_vector(
            (), family=OpFamilyId("tensor_view"), output_dtype=Slot.of(DTypeCode.INT32),
            native_call=Slot.of(NativeCallDeclaration(outputs=(
                TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of((idx_heads, valid, sel_topk))),
            ))),
            extra_deps=(NodeId(dec_nodes[-1].op_id), NodeId(pre_nodes[-1].op_id)),
            name=f"{prefix}.index_topk",
        )
        (emitted_join,) = join_ssa.emit_logical_nodes()
        join = replace(
            emitted_join,
            data_deps=(dec_nodes[-1].op_id, pre_nodes[-1].op_id),
            ports=EMPTY_OP_PORT_CONTRACT,
            quant=OpQuantContract(
                input_format=Slot.of(DTypeCode.INT32), output_format=Slot.of(DTypeCode.INT32),
                selection_output_dtype=Slot.of(DTypeCode.INT32),
            ),
            execution=OpExecutionContract(
                lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("tensor_view"))),
            ),
        )
        return (
            (*dec_nodes, *pre_nodes, join), dec_nodes[0].op_id, join.op_id,
            len(dec_nodes) == 1 and len(pre_nodes) == 1, {**dec_plans, **pre_plans},
        )
    phase_mode = "prefill" if (pre_idx and not dec_idx) else ("decode" if dec_idx else mode)
    phys_q = max(sum(v.physical_q_len for v in views), int(padded_tokens))
    phase_nodes, phase_plans = _build_msa_phase_pair_logical(
        op_suffix="", prefix=prefix, plan=plan, phase_views=views,
        stage=stage, quant=quant, phase_mode=phase_mode, phys_q=phys_q,
        idx_heads=idx_heads, idx_dim=idx_dim, row_bytes=row_bytes,
        phase_rows_by_view=rows_by_view, phase_shared_by_view=shared_idx_by_view,
        phase_scored_rows=scored_rows, idx_wq_id=idx_wq_id, idx_ready=idx_ready,
        idx_ratio=idx_ratio, sel_topk=sel_topk,
        user_pinned_idx=user_pinned_idx, runtime=runtime,
    )
    return phase_nodes, phase_nodes[0].op_id, phase_nodes[-1].op_id, len(phase_nodes) == 1, phase_plans


def _build_region_csa_score_logical(
    *, prefix: str, plan: LayerPlan, views: Sequence[RequestView], stage: int,
    requests: tuple[str, ...], mode: str, valid: int, idx_heads: int, idx_dim: int,
    row_bytes: float, rows_by_view: list[int], shared_idx_by_view: list[int],
    scored_rows: int, idx_wq_id: str, idx_ready: str, idx_ratio: int,
    sel_topk: int, user_pinned_idx: bool, runtime: Software | None,
    idx_weights_id: str | None, region_dtype: str = "fp8_e4m3",
    native_region_supported: bool = True,
) -> tuple[tuple[LogicalOpNode, ...], str, str, bool, dict[str, PrefixReadPlan | None]]:
    max_req_regions, reload_score_rows = _region_csa_reload_rows(
        views, idx_ratio=idx_ratio, sel_topk=sel_topk,
    )
    ws_stride = max(REGION_WS_MIN_STRIDE, align_up(max_req_regions, REGION_WS_MIN_STRIDE))
    score_ws_capacity = float(valid * ws_stride * FP32_SCORE_BYTES)
    score_deps = tuple(dep for dep in (idx_wq_id, idx_weights_id, idx_ready) if dep)
    region_code = parse_dtype_code(region_dtype)
    region_spec = SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk", batch_size=len(views), query_tokens=valid,
        scanned_rows=scored_rows, index_heads=idx_heads, index_dim=idx_dim,
        topk_items=sel_topk, fused_topk=True, compress_ratio=idx_ratio,
        selection_scan_rows=Slot.of(reload_score_rows),
        query_dtype=region_code, cache_dtype=region_code, head_weight_dtype=DTypeCode.FP32,
    )
    ssa = LogicalGraphBuilder(
        layer_idx=plan.index, role=_logical_role(mode), stage=stage, requests=requests,
    )
    q_val = ssa.input("q", (valid, idx_heads, idx_dim), region_code)
    k_val = ssa.input("k", (scored_rows, idx_heads, idx_dim), region_code)
    ssa.sparse_indexer(
        q_val, k_val, kind="indexer", spec=region_spec, output_dtype=Slot.of(DTypeCode.INT32),
        name=prefix + ".index_scores",
    )
    (emitted_region,) = ssa.emit_logical_nodes()
    idx_scores = replace(
        emitted_region,
        data_deps=score_deps,
        semantics=EMPTY_SLOT,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                native_kind=Slot.of(SymbolName("npu_indexer_region_score")) if native_region_supported else EMPTY_SLOT,
            ),
            attention=OpAttentionContract(
                region_csa=Slot.of(True), sel_topk=Slot.of(sel_topk),
                query_rows=Slot.of(valid), heads=Slot.of(idx_heads), head_dim=Slot.of(idx_dim),
            ),
            kernels=Slot.of(KernelExecutionDeclarations(
                indexer_kind=Slot.of("region_csa_score"), workspace_bytes=Slot.of(score_ws_capacity),
                sparse_indexer=Slot.of(region_spec),
            )),
        ),
        quant=OpQuantContract(
            selection_output_dtype=Slot.of(DTypeCode.INT32),
            output_format=Slot.of(DTypeCode.INT32) if native_region_supported else EMPTY_SLOT,
        ),
        ports=emitted_region.ports if native_region_supported else OpPortContract(),
    )
    idx_scores, prefix_plan = apply_indexer_prefix_reads_logical(
        idx_scores, views=views, rows_by_view=rows_by_view,
        shared_rows_by_view=shared_idx_by_view, row_bytes=float(row_bytes),
        layer_index=plan.index, runtime=runtime, compression_ratio=idx_ratio,
        kernel_reuse=("native_per_sequence" if user_pinned_idx or plan.candidate_filter else "tile"),
        mte2_component=float(scored_rows) * row_bytes,
    )
    return (idx_scores,), idx_scores.op_id, idx_scores.op_id, True, {idx_scores.op_id: prefix_plan}


def build_index_score_and_topk_logical(
    *, prefix: str, plan: LayerPlan, views: Sequence[RequestView], stage: int,
    requests: tuple[str, ...], quant: QuantSpec, mode: str, valid: int,
    padded_tokens: int, idx_heads: int, idx_dim: int, row_bytes: float,
    rows_by_view: list[int], shared_idx_by_view: list[int], scored_rows: int,
    idx_wq_id: str, idx_ready: str, idx_ratio: int, sel_topk: int,
    user_pinned_idx: bool, runtime: Software | None,
    idx_weights_id: str | None = None, pairs_by_view: Sequence[int] | None = None,
    eff_dcp: int = 1, cp_stride: int = 1, region_dtype: str | None = None,
    native_region_supported: bool = True,
) -> tuple[tuple[LogicalOpNode, ...], str, str, bool, dict[str, PrefixReadPlan | None]]:
    """Construct pure SSA sparse indexer score sweep and TopK ``LogicalOpNode``s."""
    is_region = _is_region_csa_indexer(plan)
    if _is_qsa_pooled_indexer(plan):
        fused, prefix_plan = _build_qsa_fused_indexer_node_logical(
            prefix=prefix, stage=stage, plan=plan, requests=requests, views=views,
            quant=quant, mode=mode, valid=valid, idx_heads=idx_heads, idx_dim=idx_dim,
            row_bytes=row_bytes, rows_by_view=rows_by_view,
            shared_idx_by_view=shared_idx_by_view, scored_rows=scored_rows,
            idx_wq_id=idx_wq_id, idx_ready=idx_ready, idx_ratio=idx_ratio,
            sel_topk=sel_topk, user_pinned_idx=user_pinned_idx, runtime=runtime,
        )
        packed_width = sel_topk + max(1, idx_ratio) - 1
        pack_ssa = LogicalGraphBuilder(
            layer_idx=plan.index, role=_logical_role(mode), stage=stage, requests=requests,
        )
        pack_in = pack_ssa.input("indices", (valid, sel_topk), DTypeCode.INT32, producer=NodeId(fused.op_id))
        pack_ssa.native_vector(
            ((PortName("indices"), pack_in),), family=OpFamilyId("elementwise"),
            output_dtype=Slot.of(DTypeCode.INT32),
            native_call=Slot.of(NativeCallDeclaration(outputs=(
                TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of((valid, packed_width))),
            ))),
            name=prefix + ".index_pack",
        )
        (emitted_pack,) = pack_ssa.emit_logical_nodes()
        pack = replace(
            emitted_pack,
            data_deps=(fused.op_id,),
            ports=EMPTY_OP_PORT_CONTRACT,
            quant=OpQuantContract(
                input_format=Slot.of(DTypeCode.INT32), output_format=Slot.of(DTypeCode.INT32),
                selection_output_dtype=Slot.of(DTypeCode.INT32),
            ),
            execution=OpExecutionContract(
                lowering=OpLoweringContract(
                    semantic_family=Slot.of(OpFamilyId("elementwise")),
                    native_kind=Slot.of(SymbolName("_pack_qsa_group_indices_kernel")),
                ),
                attention=OpAttentionContract(compress_ratio=Slot.of(idx_ratio), sel_topk=Slot.of(sel_topk)),
            ),
        )
        return (fused, pack), fused.op_id, pack.op_id, True, {fused.op_id: prefix_plan}
    if _is_block_msa_indexer(plan):
        return _build_msa_score_and_topk_logical(
            prefix=prefix, plan=plan, views=views, stage=stage, requests=requests,
            quant=quant, mode=mode, valid=valid, padded_tokens=padded_tokens,
            idx_heads=idx_heads, idx_dim=idx_dim, row_bytes=row_bytes,
            rows_by_view=rows_by_view, shared_idx_by_view=shared_idx_by_view,
            scored_rows=scored_rows, idx_wq_id=idx_wq_id, idx_ready=idx_ready,
            idx_ratio=idx_ratio, sel_topk=sel_topk,
            user_pinned_idx=user_pinned_idx, runtime=runtime,
            pairs_by_view=pairs_by_view, eff_dcp=eff_dcp, cp_stride=cp_stride,
        )
    if is_region:
        if region_dtype is None:
            raise ModelingError("region_csa_dtype_required")
        return _build_region_csa_score_logical(
            prefix=prefix, plan=plan, views=views, stage=stage, requests=requests,
            mode=mode, valid=valid, idx_heads=idx_heads, idx_dim=idx_dim,
            row_bytes=row_bytes, rows_by_view=rows_by_view,
            shared_idx_by_view=shared_idx_by_view, scored_rows=scored_rows,
            idx_wq_id=idx_wq_id, idx_ready=idx_ready, idx_ratio=idx_ratio,
            sel_topk=sel_topk, user_pinned_idx=user_pinned_idx, runtime=runtime,
            idx_weights_id=idx_weights_id, region_dtype=region_dtype,
            native_region_supported=native_region_supported,
        )
    idx_code = parse_dtype_code(quant.index_dtype)
    dense_spec = SparseIndexerKernelSpec(
        variant="lightning_indexer_score", batch_size=len(views), query_tokens=valid,
        scanned_rows=scored_rows, index_heads=idx_heads, index_dim=idx_dim, topk_items=sel_topk,
        fused_topk=False, compress_ratio=idx_ratio, query_dtype=idx_code, cache_dtype=idx_code, output_dtype=DTypeCode.FP32,
    )
    ssa = LogicalGraphBuilder(layer_idx=plan.index, role=_logical_role(mode), stage=stage, requests=requests)
    ssa.sparse_indexer(
        ssa.input("q", (valid, idx_heads, idx_dim), idx_code), ssa.input("k", (scored_rows, idx_heads, idx_dim), idx_code),
        kind="indexer", spec=dense_spec, output_dtype=Slot.of(DTypeCode.FP32), msa_head_major=False, name=prefix + ".index_scores",
    )
    (emitted_dense,) = ssa.emit_logical_nodes()
    idx_scores, prefix_plan = apply_indexer_prefix_reads_logical(
        replace(
            emitted_dense, data_deps=(idx_wq_id, idx_ready), semantics=EMPTY_SLOT, ports=OpPortContract(), quant=OpQuantContract(),
            execution=OpExecutionContract(kernels=Slot.of(KernelExecutionDeclarations(score_dtype=Slot.of(DTypeCode.FP32)))),
        ),
        views=views, rows_by_view=rows_by_view, shared_rows_by_view=shared_idx_by_view,
        row_bytes=float(row_bytes), layer_index=plan.index, runtime=runtime, compression_ratio=idx_ratio,
        kernel_reuse=("native_per_sequence" if user_pinned_idx or plan.candidate_filter else "tile"),
        mte2_component=float(scored_rows) * row_bytes,
    )
    row_width = math.ceil(scored_rows / valid) if (valid > 0 and scored_rows > 0) else 0
    _, sort_provenance = sort32_mrgsort4_topk_work(row_count=valid, row_width=row_width, elem_bytes=FP32_SCORE_BYTES)
    topk_ssa = LogicalGraphBuilder(layer_idx=plan.index, role=_logical_role(mode), stage=stage, requests=requests)
    topk_ssa.native_vector(
        ((PortName("scores"), topk_ssa.input("scores", (scored_rows,), DTypeCode.FP32, producer=NodeId(idx_scores.op_id))),),
        family=OpFamilyId("topk"), output_dtype=Slot.of(DTypeCode.FP32),
        native_call=Slot.of(NativeCallDeclaration(outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.FP32), Slot.of((valid, sel_topk))),))),
        name=prefix + ".index_topk",
    )
    (emitted_topk,) = topk_ssa.emit_logical_nodes()
    idx_topk = replace(
        emitted_topk, data_deps=(idx_scores.op_id,), ports=EMPTY_OP_PORT_CONTRACT,
        quant=OpQuantContract(
            input_format=Slot.of(DTypeCode.FP32),
            output_format=Slot.of(DTypeCode.FP32),
            selection_output_dtype=Slot.of(DTypeCode.INT32),
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("topk"))),
            pointwise=OpPointwiseContract(reduction_width=Slot.of(row_width)),
        ),
        provenance=sort_provenance,
    )
    return (idx_scores, idx_topk), idx_scores.op_id, idx_topk.op_id, False, {idx_scores.op_id: prefix_plan}


REGION_WS_MIN_STRIDE: int = 8
INT32_INDEX_BYTES: int = 4
MSA_SCORE_ALIGN_COLS: int = 16
MSA_SUPPORTED_ABIS: frozenset[str] = frozenset({
    "legacy_triton_prefill", "legacy_triton_decode", "fp8_triton", "ascendc",
})
