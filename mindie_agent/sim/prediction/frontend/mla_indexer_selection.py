# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit MLA index score and top-k selection calls."""
from __future__ import annotations

import math
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, TypedDict

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.vllm_ascend_csrc import SHARDED_QUANT_INDEXER_ABI
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import SparseIndexerKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import (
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
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.indexer_call_contracts import sparse_values_dtype
from mindie_agent.sim.prediction.frontend.mla_head_builders import (
    build_resource_work,
    parse_compute_precision,
    resource_work_write_bytes,
)
from mindie_agent.sim.prediction.frontend.mla_indexer_geometry import (
    INDEX_IDENTITY_COMPRESSION,
    INDEX_QUERY_TILE,
    UNQUANTIZED_INDEX_DTYPES,
    _index_format_arithmetic_dtype,
    _index_format_quantized,
    _resolve_index_format,
    _resolve_index_phase,
    selected_pairs,
    unique_index_key_rows,
    visible_parts,
)
from mindie_agent.sim.prediction.frontend.mla_view_geometry import (
    BF16_BYTES,
    BF16_INDEXER_NATIVE_KIND,
    DEFAULT_BLOCK_SIZE,
    EMPTY_INDEX_ROWS,
    FOLDED_INDEX_GROUP_ROWS,
    FOLDED_INDEX_RECORD_BYTES,
    FP32_BYTES,
    INT32_BYTES,
    MIN_INDEX_FACTOR,
    MIN_LOG_TOPK,
    sparse_over_parts,
)
from mindie_agent.sim.prediction.fusion_regions import (
    lookup_or,
    node_primary_dtype,
)
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    SsaBridgePhase,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _IndexReadOptions(TypedDict):
        noncausal: bool
        cp: int
        interleave: int
        compression: int
        prefix_block_size: int
        rank_candidates: Sequence[int] | None


def _logical_role(phase: SsaBridgePhase) -> LogicalRole:
    return "draft" if phase == "draft_prefill" else "denoise" if phase == "denoise_step" else phase


def _without_floating_index_scale(quant: QuantSpec) -> QuantSpec:
    """Keep checkpoint descales out of a floating index operand declaration."""
    if (quant.index_scale_dtype not in {"", "none"}
            and canonical_format(quant.index_dtype) in UNQUANTIZED_INDEX_DTYPES):
        return replace(quant, index_scale_dtype="none")
    return quant


def _lowering_pairs(
    entries: Sequence[JsonValue | tuple[JsonValue, ...]],
) -> Iterator[tuple[JsonValue, JsonValue]]:
    for index, entry in enumerate(entries):
        if not isinstance(entry, (dict, list, str, tuple)):
            raise TypeError(f"cannot convert dictionary update sequence element #{index} to a sequence")
        if len(entry) != 2:
            raise ValueError(
                f"dictionary update sequence element #{index} has length {len(entry)}; 2 is required"
            )
        key, value = (entry[0], entry[1]) if isinstance(entry, str) else entry
        yield key, value


def _has_kernel_selector(value: JsonValue, selector: str) -> bool:
    if isinstance(value, Collection):
        return selector in value
    raise TypeError(f"argument of type '{type(value).__name__}' is not iterable")


def _native_indexer_eligible(runtime: Software | None, machine: Hardware | None) -> bool:
    if runtime is None:
        return False
    from mindie_agent.sim.prediction.frontend.mla_epilog_builders import native_fusion_active
    from mindie_agent.sim.prediction.frontend.software_bindings import select
    raw_lowerings: JsonValue | tuple[JsonValue | tuple[JsonValue, ...], ...]
    raw_lowerings = (runtime.kernels["lowerings"] or {}) if "lowerings" in runtime.kernels else {}
    if isinstance(raw_lowerings, Mapping):
        lowerings: Mapping[str, JsonValue] = dict(raw_lowerings)
    elif isinstance(raw_lowerings, (list, str, tuple)):
        lowerings = {key: value for key, value in _lowering_pairs(raw_lowerings) if isinstance(key, str)}
    else:
        raise TypeError(f"'{type(raw_lowerings).__name__}' object is not iterable")
    native_sel = select(lowerings, "native_fusion")
    roles = native_sel.options.get("roles") if native_sel is not None else None
    claimed_role = isinstance(roles, (list, tuple)) and "lightning_indexer" in roles
    return (native_fusion_active(runtime, machine)
            and not claimed_role
            and lowerings.get("lightning_indexer") != "analytical"
            and select(lowerings, "lightning_indexer") is None
            and select(lowerings, "quant_lightning_indexer") is None)


def _compute_selection_plan(
    *, views: Sequence[RequestView], plan: LayerPlan, model: ModelSpec, quant: QuantSpec,
    parallel: ParallelSpec, shard: int, phase_str: str | None, runtime: Software | None,
    score_rows: float | None, l2_bytes: float | None, cp_interleave_size: int | None,
    rank_candidates: Sequence[int] | None, sharded_dcp: int | None,
) -> tuple[
    int, int, int, int, float, int, int, bool, float, float, float, int, int,
    QuantSpec, str, bool, bool, str, list[int],
]:
    valid = sum(view.q_len for view in views)
    cand_window = plan.candidate_topk_blocks * plan.candidate_block_size if plan.candidate_filter else 0
    ratio = max(1, plan.compress_ratio)
    block_size = max(
        1, int((runtime.kv_block_size if runtime is not None else DEFAULT_BLOCK_SIZE) or DEFAULT_BLOCK_SIZE),
    )
    eff_interleave = max(
        1, int(cp_interleave_size) if cp_interleave_size is not None else DEFAULT_BLOCK_SIZE,
    )
    pairs_by_view = [
        int(selected_pairs(
            visible_parts(view), ratio, cand_window,
            noncausal=bool(plan.noncausal_attention), kv_len=view.kv_len,
        ))
        for view in views
    ]
    selected_by_view = [
        sparse_over_parts(
            visible_parts(view), plan, INDEX_QUERY_TILE,
            dense=plan.cache_kind == "dense", kv_len=view.kv_len,
            topk=plan.index_topk,
        ).gather_rows
        for view in views
    ]
    local = score_rows is not None
    rows = max(float(EMPTY_INDEX_ROWS), float(score_rows)) if score_rows is not None else float(sum(pairs_by_view))
    divisor = 1 if local else max(1, int(shard))
    sel_phase = _resolve_index_phase(phase_str, views)
    index_format = _resolve_index_format(model, quant, plan=plan, phase=sel_phase)
    selection_quant = replace(quant, index_dtype=index_format.dtype, index_scale_dtype=index_format.scale_dtype)
    row_b = float(index_format.row_bytes(plan.index_dim))
    cp = (
        int(sharded_dcp) if (local and sharded_dcp is not None)
        else (int(parallel.cp) if local else INDEX_IDENTITY_COMPRESSION)
    )
    cfg_fam = lookup_or(runtime.kernels, "families", {}) if runtime else {}
    cfg_rec = lookup_or(runtime.kernels, "recipes", {}) if runtime else {}
    pinned = _has_kernel_selector(cfg_fam, "indexer") or _has_kernel_selector(cfg_rec, "index_scores")
    shared_reads = (
        runtime is not None and runtime.prefix_cache_mode == "shared"
        and runtime.prefix_read_mode != "per_sequence" and not pinned
    )
    read_args: _IndexReadOptions = dict(
        noncausal=bool(plan.noncausal_attention), cp=cp, interleave=eff_interleave,
        compression=ratio, prefix_block_size=block_size,
        rank_candidates=(rank_candidates if local else None),
    )
    private_rows, refill_rows = unique_index_key_rows(views, share_prefix=False, **read_args)
    union_rows, _ = unique_index_key_rows(views, share_prefix=shared_reads, **read_args)
    hbm_rows = float(union_rows)
    if l2_bytes is not None and float(l2_bytes) > 0.0:
        working = hbm_rows * row_b
        if working > float(l2_bytes):
            spill = max(0.0, 1 - float(l2_bytes) / working)
            hbm_rows += max(0.0, float(refill_rows) - hbm_rows) * spill
    arith_dtype = _index_format_arithmetic_dtype(index_format)
    quantized_index = _index_format_quantized(index_format)
    packed_index = index_format.packed_elements > 1
    return (
        valid, ratio, block_size, cp, rows, divisor, union_rows, shared_reads,
        row_b, hbm_rows, float(refill_rows), private_rows, int(local),
        selection_quant, arith_dtype, quantized_index, packed_index, index_format.scale_dtype,
        selected_by_view,
    )


def build_semantic_index_selection_logical(
    nodes: Sequence[LogicalOpNode], *, prefix: str, stage: int, layer: int,
    requests: tuple[str, ...], phase: SsaBridgePhase, deps: tuple[str, ...],
    views: Sequence[RequestView], plan: LayerPlan, model: ModelSpec, quant: QuantSpec,
    parallel: ParallelSpec, shard: int, runtime: Software | None = None,
    score_rows: float | None = None, l2_bytes: float | None = None,
    machine: Hardware | None = None, cp_interleave_size: int | None = None,
    rank_candidates: Sequence[int] | None = None, sharded_dcp: int | None = None,
    folded_candidates: bool = False,
) -> tuple[tuple[LogicalOpNode, ...], str, str, QuantSpec]:
    """Emit pure SSA indexer score/TopK ``LogicalOpNode`` records with typed sharded contracts."""
    (
        valid, ratio, block_size, cp, rows, divisor, union_rows, shared_reads,
        row_b, hbm_rows, refill_rows, private_rows, local_flag,
        selection_quant, arith_dtype, quantized_index, packed_index, scale_dtype,
        selected_by_view,
    ) = _compute_selection_plan(
        views=views, plan=plan, model=model, quant=quant, parallel=parallel,
        shard=shard, phase_str=phase, runtime=runtime, score_rows=score_rows,
        l2_bytes=l2_bytes, cp_interleave_size=cp_interleave_size,
        rank_candidates=rank_candidates, sharded_dcp=sharded_dcp,
    )
    local = bool(local_flag)
    native_fused = _native_indexer_eligible(runtime, machine)
    by_id = {node.op_id: node for node in nodes}
    query_node = by_id.get(deps[0]) if deps else None
    weight_node = by_id.get(deps[1]) if len(deps) > 1 else None
    weight_dtype = (
        weight_node.quant.output_format.text_or(node_primary_dtype(weight_node).value).strip().lower()
        if weight_node is not None else ""
    )
    if not weight_dtype:
        raise ModelingError(f"indexer_head_weight_dtype_required:{prefix}")
    query_dtype = arith_dtype
    if native_fused and valid and not packed_index and query_node is not None:
        payload_dtype = next(
            (port.dtype.value.value for port in query_node.ports.tensor_outputs
             if port.port.value == "payload" and port.dtype.present), "",
        )
        query_dtype = canonical_format(payload_dtype or query_node.quant.output_format.text_or(node_primary_dtype(query_node).value))
        if query_dtype != arith_dtype:
            raise ModelingError(f"indexer_query_key_dtype_mismatch:{prefix}:{query_dtype}:{arith_dtype}")
        query_scale = (
            "" if query_node.execution.matrix.present
            else query_node.quant.scale_format.text_or("")
        )
        if query_scale and query_scale != "none" and query_scale != scale_dtype:
            raise ModelingError(f"indexer_query_key_scale_mismatch:{prefix}:{query_scale}:{scale_dtype}")
    if native_fused and quantized_index and arith_dtype == "int8" and not packed_index:
        weight_dtype = "fp16"
    from mindie_agent.sim.prediction.frontend.mla_candidate_merge import (
        bind_sharded_indexer_ports_logical,
        sharded_indexer_key_scale_logical,
    )
    from mindie_agent.sim.prediction.frontend.mla_epilog_builders import _resolve_arch
    arch = _resolve_arch(runtime, machine)
    quantized_native = native_fused and quantized_index
    native_kind = cann_symbols.QuantLightningIndexerV2 if quantized_native else BF16_INDEXER_NATIVE_KIND
    replicated_a2_int8 = arch == "A2" and quantized_native and not local and parallel.cp > 1 and arith_dtype == "int8"
    score_dtype: Literal["", "bf16", "fp32"] = ""
    score_bytes = 0
    if local or replicated_a2_int8:
        if folded_candidates:
            score_dtype = sparse_values_dtype(cann_symbols.QuantSparseLightningIndexer)
        elif quantized_native:
            score_abi = (
                SHARDED_QUANT_INDEXER_ABI
                if arch == "A3" and arith_dtype == "int8" and sharded_indexer_key_scale_logical(nodes, deps) is not None
                else native_kind
            )
            score_dtype = sparse_values_dtype(score_abi)
        elif native_fused:
            score_dtype = sparse_values_dtype(cann_symbols.LightningIndexer)
        else:
            score_dtype = "fp32"
        score_bytes = BF16_BYTES if score_dtype == "bf16" else FP32_BYTES

    score_shape = (valid, plan.index_topk)
    selected_tokens = tuple(
        RequestTokenCount(view.request_id, int(amount))
        for view, amount in zip(views, selected_by_view, strict=True)
    )
    token_work = OpTokenWorkContract(
        selected_token_rows=Slot.of(float(sum(selected_by_view))),
        selected_request_ids=tuple(view.request_id for view in views),
        selected_tokens_by_request=selected_tokens,
    )
    attention = OpAttentionContract(
        index_score_shards=Slot.of(max(MIN_INDEX_FACTOR, int(shard))),
        index_context_partitions=Slot.of(cp),
        index_candidate_filter=Slot.of(bool(plan.candidate_filter)),
        index_head_reduction=Slot.of("complete_local"),
        sel_topk=Slot.of(plan.index_topk),
    )

    def declare_selection(
        node: LogicalOpNode, *, symbol: str = "", packed_candidates: bool = False, has_score_flops: bool = True,
    ) -> LogicalOpNode:
        layout_key: Literal["PA_BSND", "PA_BBND"] = "PA_BBND" if packed_candidates else "PA_BSND"
        spans = tuple((view.q_len, view.kv_len) for view in views)
        scanned = max((kv // ratio for _, kv in spans), default=0)
        if cp > 1:
            if valid == 1 and has_score_flops and rows > 0 and plan.index_heads and plan.index_dim:
                scanned = round(rows / divisor)
            elif phase == "decode" and ratio == 1:
                chunks, tail = divmod(scanned, cp * block_size)
                scanned = chunks * block_size + min(block_size, tail)
        spec = SparseIndexerKernelSpec(
            variant="lightning_indexer_fused_topk", batch_size=len(views), query_tokens=valid,
            scanned_rows=scanned, index_heads=plan.index_heads, index_dim=plan.index_dim,
            page_size=block_size, manager_block_size=block_size,
            topk_items=plan.index_topk, fused_topk=True, compress_ratio=ratio, request_spans=spans,
            query_dtype=parse_dtype_code(query_dtype), cache_dtype=parse_dtype_code(arith_dtype),
            head_weight_dtype=parse_dtype_code(weight_dtype), layout_key=layout_key,
            return_values=bool(score_dtype),
        )
        if packed_candidates:
            spec = replace(spec, block_size=plan.candidate_block_size)
        outputs: tuple[TensorGeometry, ...] = (
            (
                TensorGeometry(PortName("sparse_indices"), Slot.of(DTypeCode.INT32), Slot.of(score_shape)),
                TensorGeometry(
                    PortName("candidate_scores"), Slot.of(DTypeCode(score_dtype)), Slot.of(score_shape),
                    storage_bytes=Slot.of(valid * plan.index_topk * score_bytes),
                ),
            ) if score_dtype else ()
        )
        ports = (
            OpPortContract(
                primary_output=Slot.of(PortName("sparse_indices")),
                tensor_outputs=outputs,
            ) if outputs else OpPortContract()
        )
        quant_contract = OpQuantContract(
            output_dtype=Slot.of(DTypeCode.INT32) if outputs else EMPTY_SLOT,
            output_format=Slot.of(DTypeCode.INT32) if outputs else EMPTY_SLOT,
            selection_output_dtype=Slot.of(DTypeCode.INT32),
            weight_dtype=Slot.of(DTypeCode(canonical_format(weight_dtype))),
        )
        return replace(
            node,
            ports=ports,
            quant=quant_contract,
            execution=OpExecutionContract(
                attention=attention,
                kernels=Slot.of(KernelExecutionDeclarations(
                    sparse_indexer=Slot.of(spec),
                    score_dtype=Slot.of(parse_dtype_code(score_dtype)) if score_dtype else EMPTY_SLOT,
                )) if symbol else EMPTY_SLOT,
                lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(symbol)) if symbol else EMPTY_SLOT),
                token_work=token_work,
            ),
        )

    def declare_prefix_refills(node: LogicalOpNode) -> LogicalOpNode:
        hbm = hbm_rows * row_b / divisor
        return replace(node, execution=replace(
            node.execution, memory=OpMemoryContract(memory_accesses=(
                MemoryAccessDeclaration("index_k", "read", hbm, residency=Slot.of("hbm")),
                MemoryAccessDeclaration("index_k", "read", refill_rows * row_b / divisor, pipe=Slot.of("mte2")),
            )),
        ))

    arith_code = parse_dtype_code(arith_dtype)
    idx_shape = (valid, plan.index_heads, plan.index_dim)
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    x_val = ssa.input("x", idx_shape, arith_code, producer=NodeId(deps[0]) if deps else None)
    arith_prec = parse_compute_precision(arith_dtype)
    operand_bytes = sum(
        float(
            resource_work_write_bytes(by_id[dep].execution.lowering.resource_work.value)
            if by_id[dep].execution.lowering.resource_work.present
            else sum(spec.logical_bytes for spec in by_id[dep].logical_outputs)
        )
        for dep in deps[:2] if dep in by_id
    )
    selection_write_bytes = float(valid * plan.index_topk * (INT32_BYTES + score_bytes))
    log_k = math.log2(max(MIN_LOG_TOPK, plan.index_topk))
    flops_val = float(2 * rows * plan.index_heads * plan.index_dim / divisor)
    score_vec = float(rows * plan.index_heads * 2 / divisor)
    topk_vec = float(rows * log_k / divisor)
    aic_terms = ((arith_prec, flops_val),) if flops_val > 0.0 else ()

    def _with_work(target: LogicalOpNode, terms: ResourceWorkTerms) -> LogicalOpNode:
        return replace(
            target,
            execution=replace(
                target.execution,
                lowering=replace(target.execution.lowering, resource_work=Slot.of(terms)),
            ),
        )

    if folded_candidates:
        ssa.native_vector(
            ((PortName("x"), x_val),), family=OpFamilyId("indexer"), output_dtype=Slot.of(arith_code),
            extra_deps=tuple(NodeId(dep) for dep in deps), name="index_quant_sparse_lightning",
        )
        (fused_node,) = ssa.emit_logical_nodes()
        fused_node = declare_selection(
            replace(fused_node, data_deps=deps),
            symbol=cann_symbols.QuantSparseLightningIndexer, packed_candidates=True,
        )
        cand_b = float(valid * (plan.candidate_topk_blocks + 1) * INT32_BYTES)
        scanned_rows = math.ceil(rows / FOLDED_INDEX_GROUP_ROWS)
        mte2 = operand_bytes + cand_b + float(scanned_rows * FOLDED_INDEX_RECORD_BYTES) / divisor
        fused_node = _with_work(fused_node, build_resource_work(
            aic_flops=aic_terms, aiv_ops=score_vec + topk_vec, mte2_aic_bytes=mte2,
            write_bytes=selection_write_bytes, hbm_read_bytes=mte2, hbm_write_bytes=selection_write_bytes,
        ))
        return (fused_node,), fused_node.op_id, fused_node.op_id, selection_quant
    if native_fused:
        op_name = "index_quant_lightning" if quantized_index else "index_lightning"
        ssa.native_vector(
            ((PortName("x"), x_val),), family=OpFamilyId("indexer"), output_dtype=Slot.of(arith_code),
            extra_deps=tuple(NodeId(dep) for dep in deps), name=op_name,
        )
        (fused_node,) = ssa.emit_logical_nodes()
        fused_node = declare_selection(replace(fused_node, data_deps=deps), symbol=native_kind)
        if replicated_a2_int8:
            score_spec = TensorSpec("candidate_scores", score_shape, DTypeCode(score_dtype), valid * plan.index_topk * score_bytes)
            fused_node = bind_sharded_indexer_ports_logical(
                nodes, replace(fused_node, logical_outputs=(*fused_node.logical_outputs, score_spec)),
            )
        if shared_reads and union_rows < private_rows:
            fused_node = declare_prefix_refills(fused_node)
        mte2 = operand_bytes + refill_rows * row_b / divisor
        hbm_r = operand_bytes + hbm_rows * row_b / divisor
        fused_node = _with_work(fused_node, build_resource_work(
            aic_flops=aic_terms, aiv_ops=score_vec + topk_vec, mte2_aic_bytes=mte2,
            write_bytes=selection_write_bytes, hbm_read_bytes=hbm_r, hbm_write_bytes=selection_write_bytes,
        ))
        return (fused_node,), fused_node.op_id, fused_node.op_id, selection_quant
    (scores_val,) = ssa.native_vector(
        ((PortName("x"), x_val),), family=OpFamilyId("indexer"), output_dtype=Slot.of(arith_code),
        extra_deps=tuple(NodeId(dep) for dep in deps), name="index_scores",
    )
    ssa.native_vector(
        ((PortName("scores"), scores_val),), family=OpFamilyId("topk"), output_dtype=Slot.of(DTypeCode.FP32),
        output_layout=Slot.of(TensorLayout.contiguous(score_shape)),
        extra_deps=(NodeId(scores_val.producer),), name="index_topk",
    )
    scores_node, topk_node = ssa.emit_logical_nodes()
    scores_node = replace(
        scores_node, data_deps=deps, ports=OpPortContract(),
        execution=OpExecutionContract(attention=attention),
    )
    if shared_reads and union_rows < private_rows:
        scores_node = declare_prefix_refills(scores_node)
    s_mte2 = operand_bytes + refill_rows * row_b / divisor
    s_hbm_r = operand_bytes + hbm_rows * row_b / divisor
    s_mte3 = float(rows * FP32_BYTES / divisor)
    scores_node = _with_work(scores_node, build_resource_work(
        aic_flops=aic_terms, aiv_ops=score_vec, mte2_aic_bytes=s_mte2,
        write_bytes=s_mte3, hbm_read_bytes=s_hbm_r, hbm_write_bytes=s_mte3,
    ))
    topk_node = declare_selection(replace(topk_node, data_deps=(scores_node.op_id,)), has_score_flops=False)
    t_mte2 = float(rows * FP32_BYTES / divisor)
    topk_node = _with_work(topk_node, build_resource_work(
        aiv_ops=topk_vec, mte2_aiv_bytes=t_mte2, write_bytes=selection_write_bytes,
        hbm_read_bytes=t_mte2, hbm_write_bytes=selection_write_bytes,
    ))
    return (scores_node, topk_node), scores_node.op_id, topk_node.op_id, selection_quant
