# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit MLA per-request attention calls and traffic declarations."""
from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.cache import packed_region_row_bytes
from mindie_agent.sim.catalog.context_parallel import owned_positions
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.domain_types import PortName, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, SourceBoundaryKind
from mindie_agent.sim.ir.op_contracts import (
    AttentionTensorView,
    AttentionTrafficPlan,
    OpPortContract,
    RequestShapeRecord,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    AttentionIndexGeometry,
    MatrixProjectionGeometry,
    MemfabricCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import SparseOffloadDeclaration
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction import fusion_regions as fr
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import (
    SOFTMAX_VECTOR_OPS_PER_PAIR,
    active_layer_dcp,
    should_split_mtp_dcp,
)
from mindie_agent.sim.prediction.frontend.mla_attention_contracts import (
    DEFAULT_INTERLEAVE,
    FP32_BYTES,
)
from mindie_agent.sim.prediction.frontend.mla_cp_geometry import (
    attention_tensor_view,
    window_cache_read_by_rank,
)
from mindie_agent.sim.prediction.frontend.mla_head_builders import (
    build_resource_work,
    parse_compute_precision,
)
from mindie_agent.sim.prediction.frontend.mla_tensor_declarations import _logical_role
from mindie_agent.sim.prediction.frontend.mla_view_preparation import (
    _is_unabsorbed_dense_prefill_view,
)
from mindie_agent.sim.prediction.frontend.software_bindings import select
from mindie_agent.sim.prediction.memory_traffic import (
    AttentionAccessSpec,
    AttentionSchedule,
    TrafficPlan,
    plan_attention_traffic,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Protocol

    from mindie_agent.sim.ir.total_values import JsonObject
    from mindie_agent.sim.prediction.frontend.mla_head_builders import (
        HeadPadding,
        LogicalMlaBuilder,
    )
    from mindie_agent.sim.prediction.frontend.mla_view_geometry import _AttentionViewRecord
    from mindie_agent.sim.prediction.frontend.software_bindings import Selection
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.json_codec import FrozenJsonValue
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
    from mindie_agent.sim.schema.workload import RequestView

    class _MlaRequestRecord(_AttentionViewRecord):
        orig_idx: int

    class _SharedKvLogicalLowerer(Protocol):
        def __call__(
            self, node: LogicalOpNode, /, *, selection: Selection, view: RequestView, plan: LayerPlan,
            views: Sequence[RequestView], heads: int, parallel: ParallelSpec, model: ModelSpec,
            quant: QuantSpec,
        ) -> LogicalOpNode: ...

    class _IndexedLogicalLowerer(Protocol):
        def __call__(
            self, node: LogicalOpNode, /, *, selection: Selection, view: RequestView,
            views: Sequence[RequestView], plan: LayerPlan, parallel: ParallelSpec,
        ) -> LogicalOpNode: ...


def _plan_rank_attention_traffic(
    *, plan: LayerPlan, model: ModelSpec, view: RequestView,
    parts: tuple[tuple[int, int], ...], rec: _MlaRequestRecord, eff_cp: int,
    worst_pairs_r: int, worst_sweeps_r: int, kv_row_b: float, query_tile: int,
    hierarchy: MemoryHierarchySpec, mode: str, topk: str | None,
    latent: bool, interleave: int,
) -> tuple[TrafficPlan, float]:
    """Evaluate exact selected-rank L2-aware HBM traffic with separate region byte widths (M1b)."""
    q_eff = rec["eff_q"]
    local_sweeps = rec["v_sweeps"][worst_sweeps_r]
    local_rows = rec["v_rows"][worst_pairs_r]
    by_rank = window_cache_read_by_rank(
        plan, view, parts, rec["v_sweeps"], rec["v_rows"], eff_cp,
        query_tile, plan.cache_row_elements, model, interleave,
    )
    if by_rank is not None:
        rank_idx = max(0, min(int(worst_sweeps_r), len(by_rank) - 1))
        w_sw, c_sw, w_u, c_u, w_rb, c_rb = by_rank[rank_idx]
        working_bytes = float(w_u) * float(w_rb) + float(c_u) * float(c_rb)
        logical_bytes = float(w_sw) * float(w_rb) + float(c_sw) * float(c_rb)
        effective_l2 = float((hierarchy.effective_l2_bytes if hierarchy is not None else 0.0) or 0.0)
        if working_bytes <= 0.0 and logical_bytes <= 0.0:
            hbm_kv = 0.0
            basis = "empty_rank_partition"
        elif topk:
            hbm_kv = logical_bytes
            basis = "unknown_dynamic_topk_per_query_gather"
        elif working_bytes <= effective_l2:
            hbm_kv = min(logical_bytes, working_bytes)
            basis = "dense_unique_working_set_resident"
        else:
            spill = max(0.0, 1.0 - min(working_bytes, effective_l2) / working_bytes)
            hbm_kv = min(logical_bytes, working_bytes + max(0.0, logical_bytes - working_bytes) * spill)
            basis = "capacity_spill_window"
        traffic = TrafficPlan(
            logical_read_bytes=logical_bytes,
            hbm_read_bytes=hbm_kv,
            hbm_write_bytes=0.0,
            l2_hit_bytes=max(0.0, logical_bytes - hbm_kv),
            private_refill_bytes=logical_bytes,
            index_bytes=0.0,
            scale_bytes=0.0,
            working_set_bytes=working_bytes,
            residency_basis=basis,
        )
        return traffic, traffic.hbm_read_bytes
    traffic = plan_attention_traffic(
        AttentionAccessSpec(
            q_lengths=(int(q_eff),),
            context_lengths=(int(max(0, view.kv_len - q_eff)),),
            unique_rows=int(max(0, local_rows)),
            refill_rows=int(max(0, local_sweeps)),
            selected_rows=int(max(0, local_sweeps)) if topk else 0,
            unique_rows_known=True,
            refill_rows_known=True,
            row_bytes=float(kv_row_b),
            phase=mode,
            topk=int(plan.index_topk) if topk else 0,
            representation=("absorbed_mla" if latent else "gqa"),
            cache_identity="",
        ),
        hierarchy,
        AttentionSchedule(query_tile=query_tile),
    )
    return traffic, traffic.hbm_read_bytes


def _shape(value: tuple[FrozenJsonValue, ...] | list[JsonValue] | None) -> tuple[int, ...]:
    if isinstance(value, (tuple, list)) and all(type(item) is int for item in value):
        return tuple(item for item in value if type(item) is int)
    return ()


_TURBOQUANT_KV_DTYPE = "turboquant_4bit_nc"


def _resolve_kv_tensor_dtype(dtype: str) -> DTypeCode:
    if dtype.strip().lower() == _TURBOQUANT_KV_DTYPE:
        return DTypeCode.INT4
    return parse_dtype_code(dtype)


def _tensor_view(port: str, extent: tuple[int, ...], dtype: str | DTypeCode) -> Slot[TensorGeometry]:
    if not extent:
        return EMPTY_SLOT
    code = dtype if isinstance(dtype, DTypeCode) else DTypeCode(dtype)
    return Slot.of(TensorGeometry(PortName(port), dtype=Slot.of(code), shape=Slot.of(extent)))


def build_mla_request_logical(
    rec: _MlaRequestRecord, grp_views: Sequence[RequestView], grp_dsa: bool, eff_cp: int,
    worst_pairs_r: int, worst_sweeps_r: int, kv_row_b: float, *, prefix: str,
    plan: LayerPlan, model: ModelSpec, stage: int, layer: int,
    requests: tuple[str, ...], phase: str, mode: str,
    parallel: ParallelSpec, quant: QuantSpec,
    local_heads: int, dcp_heads: int, qk_dim: int, latent_dim: int, latent: bool,
    query_tile: int, hierarchy: MemoryHierarchySpec, topk: str | None,
    q_local: str, rotary_local: str, q_dcp: str, rotary_dcp: str,
    store: str | None, long_store: str | None, metadata_ready: str | None,
    machine: Hardware | None, head_contract: HeadPadding | None,
    offload_info: JsonObject | None,
    unabsorbed_qk_dim: int | None = None, unabsorbed_v_dim: int | None = None,
    interleave: int = DEFAULT_INTERLEAVE,
    q_unabsorbed: str | None = None, kv_b_dep: str | None = None,
    view_unabsorbed: bool = False, emit_dcp_lse: bool = False,
) -> tuple[tuple[LogicalOpNode, ...], float, float]:
    """[Cohesive-Pipeline] Build one pure SSA MLA request ``LogicalOpNode``."""
    orig_idx = rec["orig_idx"]
    view = rec["view"]
    eff_q = rec["eff_q"]
    parts = rec["parts"]
    pairs, sweeps = rec["pairs"], rec["sweeps"]
    local_pairs = round(rec["v_pairs"][worst_pairs_r])
    local_sweeps = rec["v_sweeps"][worst_sweeps_r]
    local_rows = rec["v_rows"][worst_pairs_r]
    attn_heads = (plan.num_heads if grp_dsa and view.phase == "prefill"
                  else (dcp_heads if eff_cp > 1 else local_heads))
    eff_qk_dim = (unabsorbed_qk_dim if (view_unabsorbed and unabsorbed_qk_dim is not None) else qk_dim)
    eff_v_dim = (unabsorbed_v_dim if (view_unabsorbed and unabsorbed_v_dim is not None) else latent_dim)
    q_ready = (
        q_unabsorbed if (view_unabsorbed and q_unabsorbed is not None)
        else (q_dcp if eff_cp > 1 else q_local)
    )
    rotary = rotary_local if view_unabsorbed else (rotary_dcp if eff_cp > 1 else rotary_local)
    eff_kv_b = kv_b_dep if view_unabsorbed else None
    q_eff = eff_q
    q_read = q_eff * attn_heads * eff_qk_dim * dtype_bytes(model.activation_dtype)
    return_lse = view_unabsorbed or emit_dcp_lse
    lse_write = (q_eff * attn_heads * FP32_BYTES) if return_lse else 0
    out_write = q_eff * attn_heads * eff_v_dim * dtype_bytes(model.activation_dtype) + lse_write
    traffic, local_cache_read = _plan_rank_attention_traffic(
        plan=plan, model=model, view=view, parts=parts, rec=rec, eff_cp=eff_cp,
        worst_pairs_r=worst_pairs_r, worst_sweeps_r=worst_sweeps_r,
        kv_row_b=kv_row_b, query_tile=query_tile, hierarchy=hierarchy,
        mode=mode, topk=topk, latent=(latent and not view_unabsorbed),
        interleave=interleave,
    )
    vis_keys = (
        local_rows if plan.window > 0
        else local_sweeps if (plan.cache_kind == "dense" and not topk
                              and eff_q == 1)
        else local_rows
    )
    kv_hbm_component = float(local_cache_read)
    kv_mte2_component = float(traffic.private_refill_bytes)
    is_generic_decode = (
        latent and view.phase == "decode" and eff_q == 1
        and plan.cache_kind == "dense" and not topk and not plan.indexer
        and model.activation_dtype == "bf16" and quant.kv_dtype == "bf16"
    )
    is_c8_draft_mla = (
        latent
        and mode == "draft"
        and plan.cache_kind == "dense"
        and not topk
        and not plan.indexer
        and str((quant.kv_dtype if quant is not None else "") or "").strip().lower() in {"fp8", "fp8_e4m3", "int8"}
    )
    native_kind: Slot[SymbolName] = EMPTY_SLOT
    if is_c8_draft_mla:
        native_kind = Slot.of(SymbolName(
            cann_symbols.QuantFlashMla if quant.kv_dtype.strip().lower().startswith("fp8")
            else cann_symbols.FusedInferAttentionScoreV3,
        ))
    tensor_view: Slot[AttentionTensorView] = EMPTY_SLOT
    if not view_unabsorbed:
        for _, spec in attention_tensor_view(
            plan, view, attn_heads, model, quant, parallel, eff_cp=eff_cp, machine=machine,
        ):
            view_kind = spec["kind"]
            raw_query_shape = spec.get("query_shape")
            query_shape = _shape(raw_query_shape) if isinstance(raw_query_shape, (tuple, list)) else ()
            raw_output_shape = spec.get("output_shape")
            output_shape = _shape(raw_output_shape) if isinstance(raw_output_shape, (tuple, list)) else ()
            raw_rope_shape = spec.get("query_rope_shape")
            rope_shape = _shape(raw_rope_shape) if isinstance(raw_rope_shape, (tuple, list)) else ()
            raw_key_shape = spec.get("cache_head_shape")
            key_shape = _shape(raw_key_shape) if isinstance(raw_key_shape, (tuple, list)) else ()
            cache_dtype = spec.get("cache_dtype")
            key_dtype = _resolve_kv_tensor_dtype(
                cache_dtype if isinstance(cache_dtype, str) else quant.kv_dtype,
            )
            tensor_view = Slot.of(AttentionTensorView(
                kind=Slot.of(op_enums.parse_attention_view_kind(view_kind)),
                query=_tensor_view("query", query_shape, model.activation_dtype),
                key=_tensor_view("key", key_shape, key_dtype),
                output=_tensor_view("output", output_shape, model.activation_dtype),
                operands=(_tensor_view("query_rope", rope_shape, model.activation_dtype).value,)
                if rope_shape else (),
            ))
    input_ids = (q_ready, rotary if latent else None, eff_kv_b, store, long_store, topk, metadata_ready)
    deps = tuple({item: None for item in input_ids if item})
    sequences = tuple(SequenceLengthPair(query, query + history) for query, history in parts)
    history_only = view.q_len > 1 and view.context > 0 and should_split_mtp_dcp(
        plan, grp_views, layer_dcp=eff_cp, sparse=bool(topk),
    )
    if eff_cp > 1 and plan.cache_kind == "dense" and not topk and (plan.window or history_only):
        if history_only:
            owned_history = owned_positions(0, view.context - 1, eff_cp, interleave, worst_pairs_r)
            sequences = (SequenceLengthPair(q_eff, owned_history),)
        else:
            sequences = tuple(
                SequenceLengthPair(1, owned_positions(
                    max(0, end - plan.window), end - 1, eff_cp, interleave, worst_pairs_r,
                ))
                for query, history in parts
                for offset in range(query)
                for end in (view.kv_len if plan.noncausal_attention else min(view.kv_len, history + offset + 1),)
            )
        local_pairs = sum(pair.query * pair.context for pair in sequences)
    score_flops = 2 * local_pairs * attn_heads * (eff_qk_dim + eff_v_dim)
    traffic_plan = AttentionTrafficPlan(
        sequences=sequences, logical_pairs=Slot.of(round(pairs)), local_pairs=Slot.of(local_pairs),
        physical_query_rows=Slot.of(q_eff), physical_heads=Slot.of(attn_heads),
        query_bytes=Slot.of(q_read), cache_read_bytes=Slot.of(kv_hbm_component), output_bytes=Slot.of(out_write),
        score_flops=Slot.of(score_flops),
    )
    generic_schedule = replace(
        traffic_plan, sequences=(SequenceLengthPair(q_eff, max(0, vis_keys)),),
    ) if is_generic_decode else None
    out_dt = parse_dtype_code(model.compute_dtype)
    q_dt = parse_dtype_code(model.activation_dtype)
    kv_dt = parse_dtype_code(_resolve_kv_tensor_dtype(quant.kv_dtype))
    req_tuple = (view.request_id,) if mode == "mixed" else requests
    ssa = LogicalGraphBuilder(
        layer_idx=layer, role=_logical_role(phase), stage=stage, requests=req_tuple,
    )
    kv_heads = attn_heads if view_unabsorbed else 1
    q_val = ssa.input("q", (q_eff, attn_heads, eff_qk_dim), q_dt)
    k_val = ssa.input("k", (local_rows, kv_heads, eff_qk_dim), kv_dt)
    v_val = ssa.input("v", (local_rows, kv_heads, eff_v_dim), kv_dt)
    ssa.attention(
        q_val, k_val, v_val, kind="attention", v_head_dim=eff_v_dim,
        output_dtype=Slot.of(out_dt), global_kv_rows=Slot.of(view.kv_len),
        name=f"{prefix}.latent_attention{orig_idx}",
    )
    (emitted,) = ssa.emit_logical_nodes()
    execution = emitted.execution
    req_shapes = (
        (RequestShapeRecord(view.request_id, (q_eff, view.context)),)
        if (mode == "mixed" and eff_cp == 1 and parallel.pcp == 1 and plan.cache_kind == "dense" and not topk)
        else ()
    )
    ports = (
        OpPortContract(
            tensor_inputs=emitted.ports.tensor_inputs,
            tensor_outputs=emitted.ports.tensor_outputs,
            output_layout=emitted.ports.output_layout,
            request_shapes=req_shapes,
        )
        if view_unabsorbed
        else OpPortContract(
            output_layout=emitted.ports.output_layout,
            request_shapes=req_shapes,
        )
    )
    geometry = Slot.of(AttentionIndexGeometry(
        query_rows=Slot.of(q_eff), context_rows=Slot.of(view.context), logical_heads=Slot.of(attn_heads),
        head_dim=Slot.of(eff_qk_dim), index_width=Slot.of(plan.index_dim), top_k=Slot.of(plan.index_topk),
        context_partitions=Slot.of(eff_cp), kv_lengths=tuple(query + context for query, context in parts),
    )) if topk else EMPTY_SLOT
    physical_heads = head_contract.physical_heads if head_contract is not None else None
    attention = replace(
        execution.attention,
        kv_layout=EMPTY_SLOT,
        query_rows=Slot.of(q_eff), context_rows=Slot.of(local_rows), heads=Slot.of(attn_heads),
        head_dim=Slot.of(eff_qk_dim), v_head_dim=Slot.of(eff_v_dim), kv_lora_rank=Slot.of(latent_dim),
        noncausal=Slot.of(plan.noncausal_attention or history_only), compress_ratio=Slot.of(
            1 if plan.cache_kind == "dense" else max(1, plan.compress_ratio),
        ),
        attention_tensor_view=tensor_view, indexed_attention_geometry=geometry, sequences=sequences,
        logical_pairs=Slot.of(pairs), kv_sweeps=Slot.of(sweeps), attention_traffic_plan=Slot.of(traffic_plan),
        selection_index_read_bytes=Slot.of(float(rec["selection_reads"])) if topk else EMPTY_SLOT,
        latent_attention_schedule=Slot.of(generic_schedule) if generic_schedule is not None else EMPTY_SLOT,
        unabsorbed_mla_prefill=Slot.of(view_unabsorbed),
        sequences_include_query=Slot.of(True),
        mla_head_padding=Slot.of(MatrixProjectionGeometry(
            logical_heads=Slot.of(local_heads), physical_heads=Slot.of(physical_heads),
        )) if type(physical_heads) is int else EMPTY_SLOT,
        cert_kv_hbm_read_bytes=Slot.of(traffic.cert_hbm_read_bytes) if traffic.cert_hbm_read_bytes is not None else EMPTY_SLOT,
    )
    memory = replace(execution.memory, kv_row_bytes=Slot.of(kv_row_b))
    if offload_info:
        misses = fr.lookup_or(offload_info, "miss_tokens", 0)
        transfer_bytes = fr.lookup_or(offload_info, "miss_h2d_bytes", 0.0)
        if type(misses) is not int or not isinstance(transfer_bytes, (int, float)):
            raise ModelingError("sparse_offload_transfer_geometry_invalid")
        memory = replace(memory, sparse_kv_offload=Slot.of(SparseOffloadDeclaration(
            enabled=Slot.of(True), entries=Slot.of(misses),
            overlap=Slot.of(bool(offload_info.get("use_fused_overlap"))),
        )))
        if offload_info.get("fused_sfa_recipe"):
            memory = replace(memory, memfabric_call=Slot.of(MemfabricCallDeclaration(
                direction=Slot.of("h2d"), rows=Slot.of(misses), payload_bytes=Slot.of(float(transfer_bytes)),
            )))
    fused_sfa = (
        offload_info.get("fused_sfa_recipe")
        if (offload_info and view.phase == "decode") else None
    )
    source_boundary: SourceBoundaryKind = emitted.source_boundary
    node_requests = emitted.requests
    if fused_sfa and offload_info is not None:
        if not isinstance(fused_sfa, str):
            raise ModelingError("sparse_offload_fused_sfa_identifier_invalid")
        native_kind = Slot.of(SymbolName(fused_sfa))
        source_boundary = "kernel"
        node_requests = (view.request_id,) if view.request_id else emitted.requests
    comp_prec = parse_compute_precision(model.compute_dtype)
    score_f = float(traffic_plan.score_flops.value)
    vec_ops = float(SOFTMAX_VECTOR_OPS_PER_PAIR * traffic_plan.local_pairs.value * traffic_plan.physical_heads.value)
    q_read_b = float(traffic_plan.query_bytes.value)
    out_write_b = float(traffic_plan.output_bytes.value) + float(lse_write)
    sel_read_b = float(rec["selection_reads"])
    req_work = build_resource_work(
        aic_flops=((comp_prec, score_f),) if score_f > 0.0 else (),
        aiv_ops=vec_ops,
        mte2_aic_bytes=float(kv_mte2_component) + sel_read_b + q_read_b,
        write_bytes=out_write_b,
        hbm_read_bytes=float(kv_hbm_component) + sel_read_b + q_read_b,
        hbm_write_bytes=out_write_b,
    )
    lowering = replace(
        execution.lowering, native_kind=native_kind, program_kind=Slot.of(
            "indexed_attention" if topk else "dense_latent_attention_generic",
        ) if topk or is_generic_decode else execution.lowering.program_kind,
        resource_work=Slot.of(req_work),
    )
    kernels = replace(
        execution.kernels.value_or(KernelExecutionDeclarations()),
        lse_write_bytes=Slot.of(float(lse_write)) if lse_write else EMPTY_SLOT,
        mla_attention_mode=Slot.of("unabsorbed_prefill") if view_unabsorbed else EMPTY_SLOT,
        pcp_sparse_prefill=Slot.of(True)
        if topk and plan.cache_kind == "dense" and view.phase == "prefill" and parallel.pcp > 1 else EMPTY_SLOT,
    )
    node = replace(
        emitted,
        data_deps=deps,
        requests=node_requests,
        source_boundary=source_boundary,
        ports=ports,
        execution=replace(
            execution, attention=attention, lowering=lowering, kernels=Slot.of(kernels), memory=memory,
        ),
        sharding=replace(emitted.sharding, cp=Slot.of(eff_cp)),
    )
    return (node,), kv_hbm_component, kv_mte2_component


def _append_mla_request(
    rec: _MlaRequestRecord, grp_views: Sequence[RequestView], grp_dsa: bool, eff_cp: int,
    worst_pairs_r: int, worst_sweeps_r: int, kv_row_b: float, *, b: LogicalMlaBuilder,
    runtime: Software | None, parallel: ParallelSpec, quant: QuantSpec,
    local_heads: int, dcp_heads: int, dp_width: int, qk_dim: int, latent_dim: int, latent: bool,
    query_tile: int, hierarchy: MemoryHierarchySpec, topk: str | None,
    q_local: str, rotary_local: str, q_dcp: str, rotary_dcp: str,
    store: str | None, long_store: str | None, metadata_ready: str | None,
    machine: Hardware | None, head_contract: HeadPadding | None,
    offload_info: JsonObject | None,
    unabsorbed_qk_dim: int | None = None, unabsorbed_v_dim: int | None = None,
    interleave: int = DEFAULT_INTERLEAVE,
    q_unabsorbed: str | None = None, kv_b_dep: str | None = None,
    view_unabsorbed: bool = False, emit_dcp_lse: bool = False,
) -> tuple[str, float, float]:
    """Append one pure SSA MLA request ``LogicalOpNode`` and apply optional sharedkv/indexed lowering."""
    del dp_width
    plan, model = b.plan, b.model
    req_phase = b.common["phase"]
    (node,), kv_hbm_component, kv_mte2_component = build_mla_request_logical(
        rec, grp_views, grp_dsa, eff_cp, worst_pairs_r, worst_sweeps_r, kv_row_b,
        prefix=b.prefix, plan=plan, model=model, stage=b.common["stage"], layer=b.common["layer"],
        requests=b.common["requests"], phase=req_phase, mode=b.placement["phase"],
        parallel=parallel, quant=quant, local_heads=local_heads, dcp_heads=dcp_heads,
        qk_dim=qk_dim, latent_dim=latent_dim, latent=latent, query_tile=query_tile,
        hierarchy=hierarchy, topk=topk, q_local=q_local, rotary_local=rotary_local,
        q_dcp=q_dcp, rotary_dcp=rotary_dcp, store=store, long_store=long_store,
        metadata_ready=metadata_ready, machine=machine, head_contract=head_contract,
        offload_info=offload_info, unabsorbed_qk_dim=unabsorbed_qk_dim,
        unabsorbed_v_dim=unabsorbed_v_dim, interleave=interleave, q_unabsorbed=q_unabsorbed,
        kv_b_dep=kv_b_dep, view_unabsorbed=view_unabsorbed, emit_dcp_lse=emit_dcp_lse,
    )
    view = rec["view"]
    fused_sfa = offload_info.get("fused_sfa_recipe") if (offload_info and view.phase == "decode") else None
    tp = node.execution.attention.attention_traffic_plan.value
    if (runtime and view.phase == "prefill" and topk
            and plan.cache_kind == "window_compressed"
            and plan.mla_variant == "latent_mqa"):
        sharedkv = select(runtime.kernels.get("lowerings", {}), "sharedkv_attention")
        if sharedkv:
            lower_sharedkv: _SharedKvLogicalLowerer = sharedkv.module.lower_op_logical
            node = lower_sharedkv(
                node, selection=sharedkv, view=view, plan=plan,
                views=grp_views, heads=tp.physical_heads.value, parallel=parallel,
                model=model, quant=quant,
            )
    if runtime and topk and plan.cache_kind == "dense" and not fused_sfa:
        indexed = select(runtime.kernels.get("lowerings", {}), "indexed_attention")
        if indexed:
            lower_indexed: _IndexedLogicalLowerer = indexed.module.lower_op_logical
            node = lower_indexed(
                node, selection=indexed, view=view, views=grp_views,
                plan=plan, parallel=parallel,
            )
    last = b.add(node)
    return last, kv_hbm_component, kv_mte2_component


def _history_only_metrics(
    view: RequestView, parts: tuple[tuple[int, int], ...], eff_cp: int, interleave: int,
    window: int, query_tile: int, block_size: int,
) -> tuple[list[float], list[int], list[int], list[int]] | None:
    """Exact history-only pairs, sweeps, shared sweeps, and unique rows per DCP rank for MTP split."""
    if view.q_len <= 1 or view.context <= 0:
        return None
    hi = view.context - 1
    lo = max(0, view.context - window + 1) if window > 0 else 0
    if hi < lo:
        return [0.0] * eff_cp, [0] * eff_cp, [0] * eff_cp, [0] * eff_cp
    tiles = sum(
        max(1, math.ceil(int(q_part) / max(1, int(query_tile))))
        for q_part, _ in parts if int(q_part) > 0
    ) or max(1, math.ceil(int(view.q_len) / max(1, int(query_tile))))
    owned_rows = [owned_positions(lo, hi, eff_cp, interleave, rank) for rank in range(eff_cp)]
    if window > 0:
        hist_pairs = [0.0] * eff_cp
        for token_idx in range(int(view.q_len)):
            t_lo = max(0, view.context + token_idx + 1 - window)
            if hi >= t_lo:
                for rank in range(eff_cp):
                    hist_pairs[rank] += float(owned_positions(t_lo, hi, eff_cp, interleave, rank))
    else:
        hist_pairs = [float(view.q_len * owned_rows[rank]) for rank in range(eff_cp)]
    hist_sweeps = [tiles * owned_rows[rank] for rank in range(eff_cp)]
    raw_pref = max(0, min(int(view.prefix_tokens or 0), int(view.context)))
    aligned_pref = (raw_pref // max(1, int(block_size))) * max(1, int(block_size))
    sh_hi = min(hi + 1, aligned_pref)
    hist_shared = [
        tiles * owned_positions(lo, sh_hi - 1, eff_cp, interleave, rank) if sh_hi > lo else 0
        for rank in range(eff_cp)
    ]
    return hist_pairs, hist_sweeps, hist_shared, owned_rows


def attach_mla_dcp_metadata_logical(
    nodes: Sequence[LogicalOpNode], *, prefix: str, grp_outputs: Sequence[str],
    paired_sfa_mode: bool, rank_pairs: Sequence[float], rank_sweeps: Sequence[int],
    worst_pairs_r: int, worst_sweeps_r: int, mtp_split: bool, sparse_phase: bool,
) -> tuple[LogicalOpNode, ...]:
    """Attach per-rank DCP balance and sparse straggler skew metadata on pure SSA ``LogicalOpNode``s."""
    out_set = ({prefix + ".latent_attention_batch"} if paired_sfa_mode else set(grp_outputs))
    eff_cp = len(rank_pairs)
    balanced = sum(rank_pairs) / float(eff_cp) if eff_cp > 0 else 0.0
    cp_sparse_imb = (
        float(rank_pairs[worst_pairs_r]) / balanced
        if (sparse_phase and balanced > 0.0)
        else 1.0
    )
    updated: list[LogicalOpNode] = []
    for node in nodes:
        if node.op_id not in out_set:
            updated.append(node)
            continue
        evidence = node.provenance.with_entry("cp_per_rank_pairs", str(tuple(rank_pairs))).with_entry(
            "cp_per_rank_sweeps", str(tuple(rank_sweeps)),
        ).with_entry("cp_bottleneck_pairs_rank", str(worst_pairs_r)).with_entry(
            "cp_bottleneck_sweeps_rank", str(worst_sweeps_r),
        )
        if sparse_phase:
            evidence = evidence.with_entry("cp_sparse_imbalance", str(cp_sparse_imb))
        updated.append(replace(
            node,
            provenance=evidence,
            sharding=replace(
                node.sharding, dcp_degree=Slot.of(eff_cp),
                gather_position=Slot.of("after_attention" if mtp_split else "unified"),
            ),
        ))
    return tuple(updated)


def _mla_view_kv_row_bytes(model: ModelSpec, plan: LayerPlan, view_phase: str) -> int:
    return packed_region_row_bytes(
        model, "mla_kv", plan.cache_row_elements, plan=Slot.of(plan), phase=view_phase)


def _group_mla_attention_views(
    *, views: Sequence[RequestView], selected: Selection | None, model: ModelSpec,
    plan: LayerPlan, parallel: ParallelSpec, local_heads: int, dcp_heads: int,
    unabsorbed_qk_dim: int, unabsorbed_v_dim: int, layer_dcp: int, has_dp_decode: bool,
    cohort_decode_views: Sequence[RequestView] | None, sfa_replicated_prefill_path: bool,
    sharded_indexer: bool, has_unabsorbed_prefill: bool,
) -> list[tuple[int, int, bool, bool, list[tuple[int, RequestView]]]]:
    phase_groups: list[tuple[int, int, bool, bool, list[tuple[int, RequestView]]]] = []
    grp_map: dict[tuple[int, int, bool], list[tuple[int, RequestView]]] = {}
    for index, view in enumerate(() if selected else views):
        if has_dp_decode and view.phase != "prefill":
            continue
        eff_cp = (1 if sfa_replicated_prefill_path else
                  active_layer_dcp(plan, parallel, view.phase, sharded_indexer=sharded_indexer))
        view_unabsorbed = bool(has_unabsorbed_prefill and _is_unabsorbed_dense_prefill_view(view))
        view_kv_row_b = (
            (dcp_heads if eff_cp > 1 else local_heads) * (unabsorbed_qk_dim + unabsorbed_v_dim)
            * int(dtype_bytes(model.activation_dtype))
            if view_unabsorbed
            else _mla_view_kv_row_bytes(model, plan, view.phase)
        )
        grp_key = (eff_cp, view_kv_row_b, view_unabsorbed)
        if grp_key not in grp_map:
            bucket: list[tuple[int, RequestView]] = []
            grp_map[grp_key] = bucket
            phase_groups.append((eff_cp, grp_key[1], view_unabsorbed, False, bucket))
        grp_map[grp_key].append((index, view))
    if not selected and has_dp_decode:
        if cohort_decode_views is None:
            raise TypeError("'NoneType' object is not iterable")
        next_view_idx = max(
            (idx for _, _, _, _, bucket in phase_groups for idx, _ in bucket),
            default=-1,
        ) + 1
        decode_row_b = _mla_view_kv_row_bytes(model, plan, "decode")
        phase_groups.append(
            (layer_dcp, decode_row_b, False, True, list(enumerate(cohort_decode_views, start=next_view_idx)))
        )
    return phase_groups
