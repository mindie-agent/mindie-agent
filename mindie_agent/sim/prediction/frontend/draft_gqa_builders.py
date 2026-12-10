# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit GQA draft context projections and cache publication."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, TypedDict

from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.attention_common import store_dcp_degree
from mindie_agent.sim.catalog.cache import local_kv_heads
from mindie_agent.sim.catalog.ops import barrier_op, cache_store_op, gemm_op, vector_op
from mindie_agent.sim.catalog.quant import projection_quant
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord, OpPortContract, OpShardingContract
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpRuntimeContract,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.mla_prolog.prolog_physics import SCATTER_CACHE_ABI
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_codec import declared_field

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import DraftSpec, QuantSpec
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    _ScatterRows = Callable[
        [int, Sequence[int] | None, Sequence[RequestView] | None,
         Sequence[int] | None, ParallelSpec | None, int], int
    ]
    _LayerValidity = Sequence[int | Sequence[int] | None]

NORM_OPS_PER_ELEMENT: int = 5


ROPE_OPS_PER_ELEMENT: int = 6


SLOT_INDEX_BYTES: int = 4


SCATTER_RECIPE: str = "draft_context_kv_scatter"


SCATTER_NATIVE_KIND: str = SCATTER_CACHE_ABI


TRANSPOSE_RECIPE: str = "draft_context_kv_transpose"
_SWA_INDICES_KERNEL = "_build_dspark_swa_indices_kernel"
_TRITON_ROPE_KERNEL = "_triton_rope"
_TRITON_ROPE_ARCHS = ("A3", "A5")
_DRAFT_PHASES = frozenset({"draft", "draft_prefill"})
_MATERIALIZED_AUX_SPEC_METHODS = frozenset({"dspark", "dflash", "dflash2"})
_AUX_TAP_SUFFIX = "_aux_tap"


def _triton_rope_abi_sealed() -> bool:
    registry = default_abi_registry()
    return all(bool(registry.lookup(_TRITON_ROPE_KERNEL, arch)) for arch in _TRITON_ROPE_ARCHS)


def strip_gqa_draft_sequence_parallel(model: ModelSpec, runtime: Software, mode: str) -> Software:
    """Dense GQA/SWA DSpark draft bodies execute standard TP AllReduce without FlashComm1 SP."""
    if mode not in _DRAFT_PHASES or not model.layer_plans:
        return runtime
    if not all(layer.attention == "gqa" and layer.ffn == "dense" for layer in model.layer_plans):
        return runtime
    has_kernel_sp = "sequence_parallel" in runtime.kernels
    has_essence_sp = (
        runtime.engine_feature_essence.present
        and runtime.engine_feature_essence.value.sequence_parallel.enabled
    )
    if not has_kernel_sp and not has_essence_sp:
        return runtime
    updated_kernels = (
        {key: value for key, value in runtime.kernels.items() if key != "sequence_parallel"}
        if has_kernel_sp else runtime.kernels
    )
    updated_essence = (
        Slot.of(replace(
            runtime.engine_feature_essence.value,
            sequence_parallel=replace(runtime.engine_feature_essence.value.sequence_parallel, enabled=False),
        ))
        if has_essence_sp else runtime.engine_feature_essence
    )
    return replace(runtime, kernels=updated_kernels, engine_feature_essence=updated_essence)


def _is_dspark_spec_active(runtime: Software) -> bool:
    if runtime.engine_feature_essence.present:
        spec_policy = runtime.engine_feature_essence.value.speculative
        if spec_policy.method in _MATERIALIZED_AUX_SPEC_METHODS:
            return spec_policy.num_speculative_tokens > 0 or spec_policy.draft_mode != "none"
        if spec_policy.method != "none":
            return False
    raw_method = str(declared_field(runtime.metadata, "spec_method").value_or("")).strip().lower()
    if raw_method in _MATERIALIZED_AUX_SPEC_METHODS:
        return True
    raw_mode = str(declared_field(runtime.metadata, "draft_mode").value_or("")).strip().lower()
    if raw_mode in _MATERIALIZED_AUX_SPEC_METHODS:
        return True
    return runtime.dspark.present


def _is_attnres_fwd(op: OpSpec) -> bool:
    kernels = op.execution.kernels
    if not kernels.present:
        return False
    hyper = kernels.value.hyper_connection
    return hyper.present and hyper.value.attn_res.present


def _rekey_aux_tap_subgraphs(op: OpSpec, aux_id: str) -> OpSpec:
    lowering = op.execution.lowering
    aux_node = NodeId(aux_id)
    memberships = tuple(
        replace(group, key=f"{aux_id}.group", member_ids=(aux_node,))
        for group in lowering.structure_subgraph_memberships
    )
    entries = tuple(
        replace(group, key=f"{aux_id}.group", member_ids=(aux_node,))
        for group in lowering.structure_subgraph_entries
    )
    subgraphs = tuple(
        replace(group, key=f"{aux_id}.group", member_ids=(aux_node,))
        for group in lowering.structure_subgraphs
    )
    return op.with_execution(replace(
        op.execution,
        lowering=replace(
            lowering,
            structure_subgraph_memberships=memberships,
            structure_subgraph_entries=entries,
            structure_subgraphs=subgraphs,
        ),
    ))


def emit_dspark_aux_attnres_taps(
    ops: Sequence[OpSpec], *, model: ModelSpec, runtime: Software, mode: str,
) -> list[OpSpec]:
    """Emit materialized AttnResFwd aux-layer taps for GQA/SWA DSpark drafts on AttnRes targets."""
    if mode in _DRAFT_PHASES or not model.auxiliary.present or not model.auxiliary.value.dspark.present:
        return list(ops)
    draft = model.auxiliary.value.dspark.value
    if draft.attention_kind != "gqa" or not draft.target_layer_ids or not _is_dspark_spec_active(runtime):
        return list(ops)
    tapped_layers = frozenset(draft.target_layer_ids)
    if not any(_is_attnres_fwd(op) for op in ops):
        return list(ops)
    emitted_layers: set[int] = set()
    result: list[OpSpec] = []
    for op in ops:
        if op.layer in tapped_layers and op.layer not in emitted_layers and _is_attnres_fwd(op):
            emitted_layers.add(op.layer)
            aux_id = f"{op.op_id}{_AUX_TAP_SUFFIX}"
            aux_op = _rekey_aux_tap_subgraphs(replace(op, op_id=aux_id), aux_id)
            existing_controls = op.ports.control_edges.value if op.ports.control_edges.present else ()
            next_controls = (*existing_controls, ControlEdgeRecord(NodeId(aux_id)))
            ordered_op = op.with_ports(replace(op.ports, control_edges=Slot.of(next_controls)))
            result.extend((aux_op, ordered_op))
        else:
            result.append(op)
    return result


class _DraftCallScope(TypedDict):
    stage: int
    layer: int
    requests: tuple[str, ...]
    phase: str


def _resolve_gqa_projection_mode(draft: DraftSpec) -> Literal["fused_kv_bank", "per_layer_qkv"]:
    declared = str(draft.context_projection_mode or "none").strip()
    if declared == "fused_kv_bank":
        return "fused_kv_bank"
    if declared == "per_layer_qkv":
        return "per_layer_qkv"
    if declared not in {"none", ""}:
        raise ModelingError(f"draft_context_gqa_mode_invalid:{declared}")
    return "per_layer_qkv" if draft.weight_category else "fused_kv_bank"


def _layer_rotary_dim(draft: DraftSpec, layer: int, head_dim: int) -> int:
    """Resolve per-layer GQA rotary head width, honoring ``layer_plans[layer].qk_rope_head_dim``."""
    layer_plans = draft.layer_plans or ()
    if layer < len(layer_plans):
        plan = layer_plans[layer]
        plan_rope = int((plan.qk_rope_head_dim if plan is not None else 0) or 0)
        if plan_rope > 0:
            return min(plan_rope, head_dim)
        if int((plan.qk_nope_head_dim if plan is not None else 0) or 0) >= head_dim:
            return 0
    draft_rope = int(draft.qk_rope_head_dim or 0)
    return min(draft_rope, head_dim) if draft_rope > 0 else head_dim


def _owned_masked_rows(
    valid_flags: Sequence[bool], rows_by_view: Sequence[int], views: Sequence[RequestView],
    contexts: Sequence[int], parallel: ParallelSpec | None, block: int,
) -> int:
    """Intersect per-row validity flags with DCP cache-store block ownership across views."""
    degrees: list[int] = []
    for view in views:
        if parallel is None:
            raise AttributeError("'NoneType' object has no attribute 'cp'")
        degrees.append(store_dcp_degree(parallel, view.phase))
    max_degree = max(degrees, default=1)
    interleave = max(1, int(block))
    per_rank = [0] * max_degree
    offset = 0
    for start, count, degree in zip(contexts, rows_by_view, degrees, strict=True):
        span = max(0, int(count))
        view_flags = valid_flags[offset:offset + span]
        offset += span
        if degree <= 1:
            valid_in_view = sum(1 for ok in view_flags if ok)
            for rank in range(max_degree):
                per_rank[rank] += valid_in_view
            continue
        base_pos = int(start)
        for idx, ok in enumerate(view_flags):
            if ok:
                per_rank[((base_pos + idx) // interleave) % degree] += 1
    return max(per_rank, default=0)


def _layer_scatter_rows(
    layer_slot_valid_rows: _LayerValidity | None,
    layer: int,
    *,
    rows: int,
    store_rows: int,
    dcp_sharded: bool,
    cp: int,
    owned_scatter_rows_fn: _ScatterRows | None,
    rows_by_view: Sequence[int] | None,
    views: Sequence[RequestView] | None,
    contexts: Sequence[int] | None,
    parallel: ParallelSpec | None,
    block: int,
) -> int | None:
    """Return per-layer scatter row count (``0`` for non-empty all-PAD mask), or ``None`` to skip."""
    del cp, owned_scatter_rows_fn
    if layer_slot_valid_rows is None:
        return store_rows
    layer_valid = layer_slot_valid_rows[layer] if layer < len(layer_slot_valid_rows) else None
    if layer_valid is None:
        return None
    if isinstance(layer_valid, Sequence) and not isinstance(layer_valid, (str, bytes)):
        clipped = layer_valid[:int(rows)]
        if not clipped:
            return None
        flags = tuple(bool(x) if isinstance(x, bool) else int(x) >= 0 for x in clipped)
        v_rows = sum(1 for ok in flags if ok)
        if v_rows <= 0:
            return 0
        if not dcp_sharded:
            return min(store_rows, v_rows)
        if rows_by_view and views and contexts:
            return min(store_rows, _owned_masked_rows(flags, rows_by_view, views, contexts, parallel, block))
        return min(store_rows, v_rows)
    v_rows = max(0, min(int(rows), int(layer_valid)))
    if v_rows <= 0:
        return None
    if dcp_sharded and rows_by_view and views and contexts:
        prefix_flags = (True,) * v_rows + (False,) * max(0, int(rows) - v_rows)
        return min(store_rows, _owned_masked_rows(prefix_flags, rows_by_view, views, contexts, parallel, block))
    return min(store_rows, v_rows)


def prepare_gqa_context(
    ops: list[OpSpec],
    *,
    projection: OpSpec,
    model: ModelSpec,
    draft: DraftSpec,
    rows: int,
    query_rows: int,
    prefix: str,
    stage: int,
    requests: tuple[str, ...],
    parallel: ParallelSpec | None = None,
    owned_scatter_rows_fn: _ScatterRows | None = None,
    rows_by_view: Sequence[int] | None = None,
    views: Sequence[RequestView] | None = None,
    contexts: Sequence[int] | None = None,
    block: int = 1,
    layer_slot_valid_rows: _LayerValidity | None = None,
) -> str:
    """Append external GQA context-KV preparation ops and return the ready op_id."""
    tp = max(1, int((parallel.tp if parallel is not None else 1) or 1))
    cp = max(1, int((parallel.cp if parallel is not None else 1) or 1))
    kv_heads_local = local_kv_heads(int(draft.num_kv_heads), tp)
    head_dim = int(draft.head_dim)
    num_layers = int(draft.layers)
    local_kv_width = kv_heads_local * head_dim
    local_q_width = (int(draft.q_width) + tp - 1) // tp
    if local_kv_width <= 0 or num_layers <= 0:
        raise ModelingError(
            f"draft_context_gqa_geometry_invalid:{draft.layers},{local_kv_width}"
        )
    kv_dtype = model.quant.value.kv_dtype
    row_bytes = 2 * local_kv_width * int(dtype_bytes(kv_dtype))
    dcp_sharded = bool(draft.dcp_sharded)
    if dcp_sharded and rows_by_view and views and contexts:
        store_rows = _owned_masked_rows((True,) * int(rows), rows_by_view, views, contexts, parallel, block)
        effective_cp = cp
    elif dcp_sharded and owned_scatter_rows_fn is not None:
        store_rows = int(
            owned_scatter_rows_fn(rows, rows_by_view, views, contexts, parallel, block)
        )
        effective_cp = cp
    else:
        store_rows = int(rows)
        effective_cp = 1

    common: _DraftCallScope = {"stage": stage, "layer": -1, "requests": requests, "phase": "draft"}
    # Speculation context projection already emits the single post-projection RmsNorm (`main_norm`).
    mode = _resolve_gqa_projection_mode(draft)
    proj_category = str(draft.weight_category or "attn.qkv")
    layer_rotary_dims = tuple(_layer_rotary_dim(draft, layer, head_dim) for layer in range(num_layers))
    if mode == "fused_kv_bank":
        layer_kv_ready = _emit_fused_bank_kv(
            ops, draft, model, projection, prefix, rows, num_layers, kv_heads_local,
            head_dim, local_kv_width, proj_category, common, tp, layer_rotary_dims,
        )
    else:
        layer_kv_ready = _emit_per_layer_qkv(
            ops, draft, model, projection, prefix, rows, num_layers, kv_heads_local,
            local_q_width, local_kv_width, proj_category, common, tp, layer_rotary_dims,
        )

    ready_deps: list[str] = []
    for layer in range(num_layers):
        layer_store_rows = _layer_scatter_rows(
            layer_slot_valid_rows, layer, rows=rows, store_rows=store_rows,
            dcp_sharded=dcp_sharded, cp=cp, owned_scatter_rows_fn=owned_scatter_rows_fn,
            rows_by_view=rows_by_view, views=views, contexts=contexts,
            parallel=parallel, block=block,
        )
        kv_ready = layer_kv_ready[layer]
        if layer_store_rows is None:
            if kv_ready not in ready_deps:
                ready_deps.append(kv_ready)
            continue
        slot_count = 0
        if layer_slot_valid_rows is not None and layer < len(layer_slot_valid_rows):
            raw_slots = layer_slot_valid_rows[layer]
            if isinstance(raw_slots, Sequence) and not isinstance(raw_slots, (str, bytes)):
                slot_count = len(raw_slots[:int(rows)])
        name = prefix + f"context_kv{layer}"
        layer_common: _DraftCallScope = {**common, "layer": layer}
        ready_deps.append(_scatter_context_kv(
            ops, name, kv_ready, layer_store_rows, row_bytes, kv_dtype, layer_common,
            rows, local_kv_width, mode, dcp_sharded, effective_cp, tp,
            slot_index_count=slot_count,
        ))

    if int(query_rows) > 0:
        embedding = vector_op(
            op_id=prefix + "query_embedding",
            deps=tuple(ready_deps),
            elements=query_rows * int(draft.hidden_size),
            ops_per_element=0,
            dtype=draft.activation_dtype,
            family="embedding",
            recipe="draft_query_embedding",
            shape=Slot.of((query_rows, draft.hidden_size)),
            ports=OpPortContract(
                control_edges=Slot.of(tuple(ControlEdgeRecord(NodeId(dep)) for dep in ready_deps)),
            ),
            **common,
        )
        ops.append(embedding)
        return embedding.op_id
    ready = barrier_op(
        op_id=prefix + "context_query_ready",
        deps=tuple(ready_deps),
        recipe="draft_context_query_ready",
        shape=(rows, 0),
        **common,
    )
    ops.append(ready)
    return ready.op_id


def uses_dspark_swa_indices(draft: DraftSpec, target_dcp: int) -> bool:
    """Separately allocated GQA pages use FIA's sliding mask and block table."""
    separate_gqa = target_dcp > 1 and draft.attention_kind == "gqa" and not draft.dcp_sharded
    return draft.architecture == "swa" and draft.sliding_window > 0 and not separate_gqa


def build_dspark_swa_indices(
    draft: DraftSpec, views: Sequence[RequestView], *, prefix: str, stage: int, rows: int,
) -> OpSpec:
    window = draft.sliding_window
    context = max((min(view.context, window) for view in views if not view.padding), default=0)
    length_bytes = rows * SLOT_INDEX_BYTES
    return vector_op(
        op_id=prefix + "swa_indices", deps=(), stage=stage, layer=-1,
        requests=tuple(view.request_id for view in views), phase="draft",
        elements=rows * window, ops_per_element=1, dtype="int32",
        family="elementwise", recipe="draft_swa_indices", shape=Slot.of((rows, window)),
        write_bytes_override=Slot.of(rows * window * SLOT_INDEX_BYTES + length_bytes),
        ports=OpPortContract(tensor_outputs=(
            TensorGeometry(PortName("swa_indices"), dtype=Slot.of(DTypeCode.INT32), shape=Slot.of((rows, window))),
            TensorGeometry(PortName("swa_lengths"), dtype=Slot.of(DTypeCode.INT32), shape=Slot.of((rows,))),
        )),
        execution=OpExecutionContract(
            attention=OpAttentionContract(context_rows=Slot.of(context), noncausal=Slot.of(not draft.causal)),
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(_SWA_INDICES_KERNEL))),
        ),
    )


def _emit_fused_bank_kv(
    ops: list[OpSpec], draft: DraftSpec, model: ModelSpec, norm: OpSpec, prefix: str,
    rows: int, num_layers: int, kv_heads_local: int, head_dim: int, local_kv_width: int,
    proj_category: str, common: _DraftCallScope, tp: int, layer_rotary_dims: Sequence[int],
) -> tuple[str, ...]:
    """Emit fused KV-bank GEMM, contiguous transpose (when non-contiguous), K norm, and coalesced K-RoPE."""
    bank_width = 2 * num_layers * local_kv_width
    bank = gemm_op(
        op_id=prefix + "context_kv_bank",
        deps=(norm.op_id,),
        m=rows,
        n=bank_width,
        k=int(draft.hidden_size),
        quant=model.quant.value,
        category=proj_category,
        family="gemm",
        recipe="draft_context_kv_bank",
        **common,
    )
    bank = replace(
        bank,
        execution=replace(bank.execution, runtime=replace(bank.execution.runtime, layers=Slot.of(num_layers))),
        sharding=replace(bank.sharding, tp=Slot.of(tp)),
    )
    ops.append(bank)
    k_norm_dep = bank.op_id
    # (rows, layers, 2, nkv, hd).permute(2, 1, 0, 3, 4) is already contiguous when layers==1 and rows==1.
    if num_layers > 1 or rows > 1:
        bank_out_dtype = bank.quant.output_format.text_or(draft.activation_dtype)
        transpose = vector_op(
            op_id=prefix + "context_kv_transpose",
            deps=(bank.op_id,),
            elements=rows * bank_width,
            ops_per_element=0,
            dtype=bank_out_dtype,
            family="copy",
            recipe=TRANSPOSE_RECIPE,
            shape=Slot.of((2, num_layers, rows, kv_heads_local, head_dim)),
            execution=OpExecutionContract(runtime=OpRuntimeContract(layers=Slot.of(num_layers))),
            sharding=OpShardingContract(tp=Slot.of(tp)),
            **common,
        )
        ops.append(transpose)
        k_norm_dep = transpose.op_id

    k_norm_ids: list[str] = []
    for layer in range(num_layers):
        name = prefix + f"context_kv{layer}"
        layer_common: _DraftCallScope = {**common, "layer": layer}
        k_norm = vector_op(
            op_id=name + ".k_norm",
            deps=(k_norm_dep,),
            elements=rows * local_kv_width,
            ops_per_element=NORM_OPS_PER_ELEMENT,
            dtype=draft.activation_dtype,
            family="rmsnorm",
            recipe="draft_context_k_norm",
            **layer_common,
        )
        ops.append(k_norm)
        k_norm_ids.append(k_norm.op_id)

    if len(set(layer_rotary_dims)) == 1:
        rotary_dim = layer_rotary_dims[0]
        if rotary_dim <= 0:
            return tuple(k_norm_ids)
        rope_lowering = (
            OpLoweringContract(native_kind=Slot.of(SymbolName(_TRITON_ROPE_KERNEL)))
            if _triton_rope_abi_sealed() else OpLoweringContract()
        )
        fused_rope = vector_op(
            op_id=prefix + "context_k_rope",
            deps=tuple(k_norm_ids),
            elements=num_layers * rows * kv_heads_local * rotary_dim,
            ops_per_element=ROPE_OPS_PER_ELEMENT,
            dtype=draft.activation_dtype,
            family="rotary",
            recipe="draft_context_k_rope",
            shape=Slot.of((num_layers * rows, kv_heads_local, head_dim)),
            execution=OpExecutionContract(
                runtime=OpRuntimeContract(layers=Slot.of(num_layers)),
                attention=OpAttentionContract(rotary_dim=Slot.of(rotary_dim)),
                lowering=rope_lowering,
            ),
            **common,
        )
        ops.append(fused_rope)
        return (fused_rope.op_id,) * num_layers

    ready_ids: list[str] = []
    for layer, rotary_dim in enumerate(layer_rotary_dims):
        kv_ready = k_norm_ids[layer]
        if rotary_dim > 0:
            layer_scope: _DraftCallScope = {**common, "layer": layer}
            name = prefix + f"context_kv{layer}"
            k_rope = vector_op(
                op_id=name + ".k_rope",
                deps=(kv_ready,),
                elements=rows * kv_heads_local * rotary_dim,
                ops_per_element=ROPE_OPS_PER_ELEMENT,
                dtype=draft.activation_dtype,
                family="rotary",
                recipe="draft_context_k_rope",
                **layer_scope,
            )
            ops.append(k_rope)
            kv_ready = k_rope.op_id
        ready_ids.append(kv_ready)
    return tuple(ready_ids)


def _layer_quant(model: ModelSpec, draft: DraftSpec, layer: int) -> QuantSpec:
    """Resolve per-layer checkpoint precision for one draft GQA context layer."""
    layer_plans = draft.layer_plans or ()
    plan = layer_plans[layer] if layer < len(layer_plans) else None
    if plan is None:
        model_plans = (model.layer_plans if model is not None else ()) or ()
        if layer < len(model_plans) and model_plans[layer].scope == "draft":
            plan = model_plans[layer]
    if plan is not None and model.quant.present:
        return projection_quant(model.quant.value, plan)
    return model.quant.value


_FLOAT_WEIGHT_FORMATS = frozenset({"bf16", "fp16", "fp32"})


def _layer_qkv_category(layer_quant: QuantSpec | None, proj_category: str) -> str:
    """Honor per-layer ``attn.qkv`` exclusions/overrides even when draft declares ``weight_category='mtp'``."""
    if proj_category == "attn.qkv" or layer_quant is None:
        return proj_category
    base_fmt = str(layer_quant.format_for(proj_category)).strip().lower()
    if base_fmt in _FLOAT_WEIGHT_FORMATS:
        return proj_category
    exclusions = set(layer_quant.exclusions or ())
    overrides = dict(layer_quant.category_overrides or ())
    if "attn.qkv" in exclusions or "attn" in exclusions or "attn.qkv" in overrides or "attn" in overrides:
        return "attn.qkv"
    return proj_category


def _emit_per_layer_qkv(
    ops: list[OpSpec], draft: DraftSpec, model: ModelSpec, norm: OpSpec, prefix: str,
    rows: int, num_layers: int, kv_heads_local: int, local_q_width: int, local_kv_width: int,
    proj_category: str, common: _DraftCallScope, tp: int, layer_rotary_dims: Sequence[int],
) -> tuple[str, ...]:
    """Emit per-layer quantized QKV projections, K RMSNorm, and per-layer K-RoPE."""
    ready_ids: list[str] = []
    qkv_width = local_q_width + 2 * local_kv_width
    for layer in range(num_layers):
        name = prefix + f"context_kv{layer}"
        layer_common: _DraftCallScope = {**common, "layer": layer}
        layer_quant = _layer_quant(model, draft, layer)
        layer_category = _layer_qkv_category(layer_quant, proj_category)
        qkv_proj = gemm_op(
            op_id=name + ".qkv_proj",
            deps=(norm.op_id,),
            m=rows,
            n=qkv_width,
            k=int(draft.hidden_size),
            quant=layer_quant,
            category=layer_category,
            family="gemm",
            recipe="draft_context_qkv_proj",
            **layer_common,
        )
        qkv_proj = replace(
            qkv_proj,
            execution=replace(qkv_proj.execution, lowering=replace(
                qkv_proj.execution.lowering, context_projection_mode=Slot.of("per_layer_qkv"),
            )),
            sharding=replace(qkv_proj.sharding, tp=Slot.of(tp)),
        )
        k_norm = vector_op(
            op_id=name + ".k_norm",
            deps=(qkv_proj.op_id,),
            elements=rows * local_kv_width,
            ops_per_element=NORM_OPS_PER_ELEMENT,
            dtype=draft.activation_dtype,
            family="rmsnorm",
            recipe="draft_context_k_norm",
            **layer_common,
        )
        ops.extend((qkv_proj, k_norm))
        kv_ready = k_norm.op_id
        rotary_dim = layer_rotary_dims[layer]
        if rotary_dim > 0:
            k_rope = vector_op(
                op_id=name + ".k_rope",
                deps=(k_norm.op_id,),
                elements=rows * kv_heads_local * rotary_dim,
                ops_per_element=ROPE_OPS_PER_ELEMENT,
                dtype=draft.activation_dtype,
                family="rotary",
                recipe="draft_context_k_rope",
                **layer_common,
            )
            ops.append(k_rope)
            kv_ready = k_rope.op_id
        ready_ids.append(kv_ready)
    return tuple(ready_ids)


def _scatter_context_kv(
    ops: list[OpSpec], name: str, kv_ready: str, store_rows: int, row_bytes: int,
    kv_dtype: str, layer_common: _DraftCallScope, rows: int, local_kv_width: int,
    mode: str, dcp_sharded: bool, effective_cp: int, tp: int, *, slot_index_count: int = 0,
) -> str:
    stored = cache_store_op(
        op_id=name + ".kv_scatter",
        deps=(kv_ready,),
        rows=store_rows,
        row_bytes=row_bytes,
        dtype=kv_dtype,
        kind="gqa",
        recipe=SCATTER_RECIPE,
        **layer_common,
    )
    if slot_index_count > 0:
        slot_bytes = float(slot_index_count * SLOT_INDEX_BYTES)
        stored = replace(
            stored,
            mte2_bytes=float(stored.mte2_bytes) + slot_bytes,
            hbm_bytes=float(stored.hbm_bytes) + slot_bytes,
            vector_ops=float(stored.vector_ops) + float(slot_index_count),
        )
    stored = replace(
        stored,
        execution=replace(
            stored.execution,
            attention=replace(stored.execution.attention, cache_epilog=Slot.of(SymbolName(SCATTER_NATIVE_KIND)),
                              context_rows=Slot.of(rows)),
            lowering=replace(
                stored.execution.lowering, native_kind=Slot.of(SymbolName(SCATTER_NATIVE_KIND)),
                context_projection_mode=Slot.of("shared_qkv" if mode == "fused_kv_bank" else "per_layer_qkv"),
            ),
            memory=replace(stored.execution.memory, kv_row_bytes=Slot.of(row_bytes),
                           slot_table_bytes=Slot.of(float(slot_index_count * dtype_bytes("int64")))),
        ),
        sharding=replace(stored.sharding, dcp_row_shard=Slot.of(store_rows), rank_owned_rows=Slot.of(store_rows),
                         dcp_degree=Slot.of(effective_cp), tp=Slot.of(tp)),
    )
    ops.append(stored)
    return stored.op_id
