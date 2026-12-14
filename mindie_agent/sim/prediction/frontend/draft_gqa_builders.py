# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit GQA draft context projections and cache publication via pure SSA LogicalOpNode cores."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, TypedDict

from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.attention_common import store_dcp_degree
from mindie_agent.sim.catalog.cache import local_kv_heads
from mindie_agent.sim.catalog.quant import projection_quant
from mindie_agent.sim.ir import op_contracts, op_enums, op_execution_contracts
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_domain_contracts import MemoryAccessDeclaration, TensorGeometry
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.mla_compression_builders import (
    resolve_quant_matmul_contracts_logical,
)
from mindie_agent.sim.prediction.operators.mla_prolog.prolog_physics import SCATTER_CACHE_ABI
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import DraftSpec, QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    _ScatterRows = Callable[
        [int, Sequence[int] | None, Sequence[RequestView] | None,
         Sequence[int] | None, ParallelSpec | None, int], int
    ]
    _LayerValidity = Sequence[int | Sequence[int] | None]

SLOT_INDEX_BYTES: int = 4
SCATTER_NATIVE_KIND: str = SCATTER_CACHE_ABI
_SWA_INDICES_KERNEL = "_build_dspark_swa_indices_kernel"
_TRITON_ROPE_KERNEL = "_triton_rope"
_TRITON_ROPE_ARCHS = ("A3", "A5")
_DRAFT_PHASES = frozenset({"draft", "draft_prefill"})
_MATERIALIZED_AUX_SPEC_METHODS = frozenset({"dspark", "dflash", "dflash2"})
_AUX_TAP_SUFFIX = "_aux_tap"
_FLOAT_WEIGHT_FORMATS = frozenset({"bf16", "fp16", "fp32"})


def _logical_role(phase: str) -> LogicalRole:
    if phase == "draft_prefill":
        return "draft"
    match phase:
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            return phase
        case _:
            raise ModelingError(f"unsupported_draft_gqa_phase:{phase}")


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
        runtime.engine_feature_essence.present and runtime.engine_feature_essence.value.sequence_parallel.enabled
    )
    if not has_kernel_sp and not has_essence_sp:
        return runtime
    updated_kernels = {k: v for k, v in runtime.kernels.items() if k != "sequence_parallel"} if has_kernel_sp else runtime.kernels
    updated_essence = (
        Slot.of(replace(
            runtime.engine_feature_essence.value,
            sequence_parallel=replace(runtime.engine_feature_essence.value.sequence_parallel, enabled=False),
        )) if has_essence_sp else runtime.engine_feature_essence
    )
    return replace(runtime, kernels=updated_kernels, engine_feature_essence=updated_essence)


def _is_dspark_spec_active(runtime: Software) -> bool:
    if runtime.engine_feature_essence.present:
        spec_policy = runtime.engine_feature_essence.value.speculative
        if spec_policy.method in _MATERIALIZED_AUX_SPEC_METHODS:
            return spec_policy.num_speculative_tokens > 0 or spec_policy.draft_mode != "none"
        if spec_policy.method != "none":
            return False
    spec_in = runtime.speculative_input
    if (spec_in.spec_method.strip().lower() in _MATERIALIZED_AUX_SPEC_METHODS
            or spec_in.draft_mode.strip().lower() in _MATERIALIZED_AUX_SPEC_METHODS):
        return True
    return runtime.dspark.present


def _is_attnres_fwd_logical(node: LogicalOpNode) -> bool:
    kernels = node.execution.kernels
    if not kernels.present:
        return False
    hyper = kernels.value.hyper_connection
    return hyper.present and hyper.value.attn_res.present


def _rekey_aux_tap_subgraphs_logical(node: LogicalOpNode, aux_id: str) -> LogicalOpNode:
    lowering = node.execution.lowering
    aux_node = NodeId(aux_id)
    memberships = tuple(replace(g, key=f"{aux_id}.group", member_ids=(aux_node,)) for g in lowering.structure_subgraph_memberships)
    entries = tuple(replace(g, key=f"{aux_id}.group", member_ids=(aux_node,)) for g in lowering.structure_subgraph_entries)
    subgraphs = tuple(replace(g, key=f"{aux_id}.group", member_ids=(aux_node,)) for g in lowering.structure_subgraphs)
    return replace(
        node,
        execution=replace(
            node.execution,
            lowering=replace(
                lowering, structure_subgraph_memberships=memberships,
                structure_subgraph_entries=entries, structure_subgraphs=subgraphs,
            ),
        ),
    )


def emit_dspark_aux_attnres_taps_logical(
    nodes: Sequence[LogicalOpNode], *, model: ModelSpec, runtime: Software, mode: str,
) -> tuple[LogicalOpNode, ...]:
    """Emit materialized AttnResFwd aux-layer tap SSA nodes for GQA/SWA DSpark drafts on AttnRes targets."""
    if mode in _DRAFT_PHASES or not model.auxiliary.present or not model.auxiliary.value.dspark.present:
        return tuple(nodes)
    draft = model.auxiliary.value.dspark.value
    if draft.attention_kind != "gqa" or not draft.target_layer_ids or not _is_dspark_spec_active(runtime):
        return tuple(nodes)
    tapped_layers = frozenset(draft.target_layer_ids)
    if not any(_is_attnres_fwd_logical(node) for node in nodes):
        return tuple(nodes)
    emitted_layers: set[int] = set()
    result: list[LogicalOpNode] = []
    for node in nodes:
        if node.layer_idx in tapped_layers and node.layer_idx not in emitted_layers and _is_attnres_fwd_logical(node):
            emitted_layers.add(node.layer_idx)
            aux_id = f"{node.op_id}{_AUX_TAP_SUFFIX}"
            aux_node = _rekey_aux_tap_subgraphs_logical(replace(node, op_id=aux_id), aux_id)
            existing_controls = node.ports.control_edges.value if node.ports.control_edges.present else ()
            next_controls = (*existing_controls, op_contracts.ControlEdgeRecord(NodeId(aux_id)))
            next_ctrl_deps = tuple(dict.fromkeys((*node.control_deps, aux_id), True))
            ordered_node = replace(
                node, control_deps=next_ctrl_deps,
                ports=replace(node.ports, control_edges=Slot.of(next_controls)),
            )
            result.extend((aux_node, ordered_node))
        else:
            result.append(node)
    return tuple(result)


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
    max_degree, interleave = max(degrees, default=1), max(1, int(block))
    per_rank, offset = [0] * max_degree, 0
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
    layer_slot_valid_rows: _LayerValidity | None, layer: int, *, rows: int, store_rows: int,
    dcp_sharded: bool, cp: int, owned_scatter_rows_fn: _ScatterRows | None,
    rows_by_view: Sequence[int] | None, views: Sequence[RequestView] | None,
    contexts: Sequence[int] | None, parallel: ParallelSpec | None, block: int,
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


def _emit_gqa_vector_node(
    *, op_id: str, deps: tuple[str, ...], scope: _DraftCallScope, shape: tuple[int, ...],
    dtype: str, family: str, ports: op_contracts.OpPortContract = op_contracts.EMPTY_OP_PORT_CONTRACT,
    sharding: op_contracts.OpShardingContract = op_contracts.EMPTY_OP_SHARDING_CONTRACT,
    execution: op_execution_contracts.OpExecutionContract = op_execution_contracts.EMPTY_OP_EXECUTION_CONTRACT,
    control_deps: tuple[str, ...] = (), logical_outputs: tuple[TensorSpec, ...] | None = None,
) -> LogicalOpNode:
    dt_code = parse_dtype_code(dtype)
    builder = LogicalGraphBuilder(
        layer_idx=scope["layer"], role=_logical_role(scope["phase"]),
        stage=scope["stage"], requests=scope["requests"],
    )
    builder.native_vector(
        ((PortName("x"), builder.input("x", shape, dt_code)),), family=OpFamilyId(family),
        output_dtype=Slot.of(dt_code), extra_deps=tuple(NodeId(d) for d in deps), name=op_id,
    )
    (node,) = builder.emit_logical_nodes()
    fmt = Slot.of(op_enums.parse_numeric_format(dtype))
    return replace(
        node, data_deps=deps, control_deps=control_deps,
        logical_outputs=logical_outputs if logical_outputs is not None else node.logical_outputs,
        ports=ports, sharding=sharding,
        quant=op_contracts.OpQuantContract(input_format=fmt, output_format=fmt),
        execution=replace(execution, lowering=replace(execution.lowering, semantic_family=Slot.of(OpFamilyId(family)))),
    )


def _emit_gqa_gemm_node(
    *, op_id: str, deps: tuple[str, ...], scope: _DraftCallScope, m: int, n: int, k: int,
    quant: QuantSpec, category: str, sharding: op_contracts.OpShardingContract,
    execution_extra: op_execution_contracts.OpExecutionContract = op_execution_contracts.EMPTY_OP_EXECUTION_CONTRACT,
) -> LogicalOpNode:
    act_dt, w_dt, out_dt, comp_dt, q_contract, base_exec = resolve_quant_matmul_contracts_logical(quant, category, m, n, k)
    builder = LogicalGraphBuilder(
        layer_idx=scope["layer"], role=_logical_role(scope["phase"]),
        stage=scope["stage"], requests=scope["requests"],
    )
    x_in = builder.input("x", (m, k), act_dt, producer=NodeId(deps[0]) if deps else None)
    builder.matmul(
        x_in, weight_shape=(n, k), output_dtype=Slot.of(out_dt), weight_dtype=Slot.of(w_dt),
        compute_dtype=Slot.of(comp_dt), accum_dtype=q_contract.accum_dtype.value_or(DTypeCode.FP32), name=op_id,
    )
    (node,) = builder.emit_logical_nodes()
    merged_exec = replace(
        base_exec,
        runtime=execution_extra.runtime if execution_extra.runtime != op_execution_contracts.OpRuntimeContract() else base_exec.runtime,
        lowering=replace(
            base_exec.lowering,
            context_projection_mode=(
                execution_extra.lowering.context_projection_mode
                if execution_extra.lowering.context_projection_mode.present
                else base_exec.lowering.context_projection_mode
            ),
        ),
    )
    return replace(
        node, data_deps=deps, ports=op_contracts.EMPTY_OP_PORT_CONTRACT,
        quant=q_contract, sharding=sharding, execution=merged_exec,
    )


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


def _emit_fused_bank_kv_logical(
    emitted: list[LogicalOpNode], draft: DraftSpec, model: ModelSpec, norm_id: str, prefix: str,
    rows: int, num_layers: int, kv_heads_local: int, head_dim: int, local_kv_width: int,
    proj_category: str, common: _DraftCallScope, tp: int, layer_rotary_dims: Sequence[int],
) -> tuple[str, ...]:
    bank_width = 2 * num_layers * local_kv_width
    bank = _emit_gqa_gemm_node(
        op_id=prefix + "context_kv_bank", deps=(norm_id,), scope=common, m=rows, n=bank_width,
        k=int(draft.hidden_size), quant=model.quant.value, category=proj_category,
        sharding=op_contracts.OpShardingContract(tp=Slot.of(tp)),
        execution_extra=op_execution_contracts.OpExecutionContract(
            runtime=op_execution_contracts.OpRuntimeContract(layers=Slot.of(num_layers)),
        ),
    )
    emitted.append(bank)
    k_norm_dep = bank.op_id
    if num_layers > 1 or rows > 1:
        bank_out_dtype = bank.quant.output_format.text_or(draft.activation_dtype)
        transpose = _emit_gqa_vector_node(
            op_id=prefix + "context_kv_transpose", deps=(bank.op_id,), scope=common,
            shape=(2, num_layers, rows, kv_heads_local, head_dim), dtype=bank_out_dtype, family="copy",
            sharding=op_contracts.OpShardingContract(tp=Slot.of(tp)),
            execution=op_execution_contracts.OpExecutionContract(
                runtime=op_execution_contracts.OpRuntimeContract(layers=Slot.of(num_layers)),
            ),
        )
        emitted.append(transpose)
        k_norm_dep = transpose.op_id
    k_norm_ids: list[str] = []
    for layer in range(num_layers):
        layer_common: _DraftCallScope = {**common, "layer": layer}
        k_norm = _emit_gqa_vector_node(
            op_id=prefix + f"context_kv{layer}.k_norm", deps=(k_norm_dep,), scope=layer_common,
            shape=(rows * local_kv_width,), dtype=draft.activation_dtype, family="rmsnorm",
        )
        emitted.append(k_norm)
        k_norm_ids.append(k_norm.op_id)
    if len(set(layer_rotary_dims)) == 1:
        rotary_dim = layer_rotary_dims[0]
        if rotary_dim <= 0:
            return tuple(k_norm_ids)
        rope_lowering = (
            op_execution_contracts.OpLoweringContract(native_kind=Slot.of(SymbolName(_TRITON_ROPE_KERNEL)))
            if _triton_rope_abi_sealed() else op_execution_contracts.OpLoweringContract()
        )
        fused_rope = _emit_gqa_vector_node(
            op_id=prefix + "context_k_rope", deps=tuple(k_norm_ids), scope=common,
            shape=(num_layers * rows, kv_heads_local, head_dim), dtype=draft.activation_dtype, family="rotary",
            execution=op_execution_contracts.OpExecutionContract(
                runtime=op_execution_contracts.OpRuntimeContract(layers=Slot.of(num_layers)),
                attention=op_execution_contracts.OpAttentionContract(rotary_dim=Slot.of(rotary_dim)),
                lowering=rope_lowering,
            ),
        )
        emitted.append(fused_rope)
        return (fused_rope.op_id,) * num_layers
    ready_ids: list[str] = []
    for layer, rotary_dim in enumerate(layer_rotary_dims):
        kv_ready = k_norm_ids[layer]
        if rotary_dim > 0:
            layer_scope: _DraftCallScope = {**common, "layer": layer}
            k_rope = _emit_gqa_vector_node(
                op_id=prefix + f"context_kv{layer}.k_rope", deps=(kv_ready,), scope=layer_scope,
                shape=(rows * kv_heads_local * rotary_dim,), dtype=draft.activation_dtype, family="rotary",
            )
            emitted.append(k_rope)
            kv_ready = k_rope.op_id
        ready_ids.append(kv_ready)
    return tuple(ready_ids)


def _emit_per_layer_qkv_logical(
    emitted: list[LogicalOpNode], draft: DraftSpec, model: ModelSpec, norm_id: str, prefix: str,
    rows: int, num_layers: int, kv_heads_local: int, local_q_width: int, local_kv_width: int,
    proj_category: str, common: _DraftCallScope, tp: int, layer_rotary_dims: Sequence[int],
) -> tuple[str, ...]:
    ready_ids: list[str] = []
    qkv_width = local_q_width + 2 * local_kv_width
    for layer in range(num_layers):
        name = prefix + f"context_kv{layer}"
        layer_common: _DraftCallScope = {**common, "layer": layer}
        layer_quant = _layer_quant(model, draft, layer)
        layer_category = _layer_qkv_category(layer_quant, proj_category)
        qkv_proj = _emit_gqa_gemm_node(
            op_id=name + ".qkv_proj", deps=(norm_id,), scope=layer_common, m=rows, n=qkv_width,
            k=int(draft.hidden_size), quant=layer_quant, category=layer_category,
            sharding=op_contracts.OpShardingContract(tp=Slot.of(tp)),
            execution_extra=op_execution_contracts.OpExecutionContract(
                lowering=op_execution_contracts.OpLoweringContract(context_projection_mode=Slot.of("per_layer_qkv")),
            ),
        )
        k_norm = _emit_gqa_vector_node(
            op_id=name + ".k_norm", deps=(qkv_proj.op_id,), scope=layer_common,
            shape=(rows * local_kv_width,), dtype=draft.activation_dtype, family="rmsnorm",
        )
        emitted.extend((qkv_proj, k_norm))
        kv_ready = k_norm.op_id
        rotary_dim = layer_rotary_dims[layer]
        if rotary_dim > 0:
            k_rope = _emit_gqa_vector_node(
                op_id=name + ".k_rope", deps=(k_norm.op_id,), scope=layer_common,
                shape=(rows * kv_heads_local * rotary_dim,), dtype=draft.activation_dtype, family="rotary",
            )
            emitted.append(k_rope)
            kv_ready = k_rope.op_id
        ready_ids.append(kv_ready)
    return tuple(ready_ids)


def _scatter_context_kv_logical(
    name: str, kv_ready: str, store_rows: int, row_bytes: int, kv_dtype: str,
    layer_common: _DraftCallScope, rows: int, mode: str, effective_cp: int, tp: int,
    *, slot_index_count: int = 0,
) -> LogicalOpNode:
    clamped_rows = max(0, int(store_rows))
    shape = (max(1, clamped_rows), max(1, int(row_bytes)))
    kv_code = parse_dtype_code(kv_dtype)
    builder = LogicalGraphBuilder(
        layer_idx=layer_common["layer"], role=_logical_role(layer_common["phase"]),
        stage=layer_common["stage"], requests=layer_common["requests"],
    )
    builder.cache_store(
        builder.input("x", shape, kv_code, producer=NodeId(kv_ready)),
        kind="cache_store", cache_kind=Slot.of("gqa"), row_bytes=Slot.of(row_bytes),
        output_dtype=Slot.of(kv_code), name=name + ".kv_scatter",
    )
    (node,) = builder.emit_logical_nodes()
    return replace(
        node, data_deps=(kv_ready,), ports=op_contracts.EMPTY_OP_PORT_CONTRACT,
        execution=op_execution_contracts.OpExecutionContract(
            attention=op_execution_contracts.OpAttentionContract(
                cache_kind=Slot.of("gqa"), cache_visible=Slot.of(True),
                cache_epilog=Slot.of(SymbolName(SCATTER_NATIVE_KIND)), context_rows=Slot.of(rows),
            ),
            lowering=op_execution_contracts.OpLoweringContract(
                native_kind=Slot.of(SymbolName(SCATTER_NATIVE_KIND)),
                context_projection_mode=Slot.of("shared_qkv" if mode == "fused_kv_bank" else "per_layer_qkv"),
            ),
            memory=op_execution_contracts.OpMemoryContract(
                cache_row_bytes=Slot.of(float(row_bytes)), kv_row_bytes=Slot.of(float(row_bytes)),
                slot_table_bytes=Slot.of(float(slot_index_count * dtype_bytes("int64"))),
                memory_accesses=(MemoryAccessDeclaration("gqa", "write", clamped_rows * row_bytes, residency=Slot.of("cache")),),
            ),
        ),
        sharding=op_contracts.OpShardingContract(
            dcp_row_shard=Slot.of(clamped_rows), rank_owned_rows=Slot.of(clamped_rows),
            dcp_degree=Slot.of(effective_cp), tp=Slot.of(tp),
        ),
    )


def prepare_gqa_context_logical(
    *, projection: LogicalOpNode, model: ModelSpec, draft: DraftSpec, rows: int, query_rows: int,
    prefix: str, stage: int, requests: tuple[str, ...], parallel: ParallelSpec | None = None,
    owned_scatter_rows_fn: _ScatterRows | None = None, rows_by_view: Sequence[int] | None = None,
    views: Sequence[RequestView] | None = None, contexts: Sequence[int] | None = None,
    block: int = 1, layer_slot_valid_rows: _LayerValidity | None = None,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Emit pure SSA external GQA context-KV preparation nodes and return ``(nodes, ready_op_id)``."""
    tp = max(1, int((parallel.tp if parallel is not None else 1) or 1))
    cp = max(1, int((parallel.cp if parallel is not None else 1) or 1))
    kv_heads_local, head_dim, num_layers = local_kv_heads(int(draft.num_kv_heads), tp), int(draft.head_dim), int(draft.layers)
    local_kv_width, local_q_width = kv_heads_local * head_dim, (int(draft.q_width) + tp - 1) // tp
    if local_kv_width <= 0 or num_layers <= 0:
        raise ModelingError(f"draft_context_gqa_geometry_invalid:{draft.layers},{local_kv_width}")
    kv_dtype = model.quant.value.kv_dtype
    row_bytes = 2 * local_kv_width * int(dtype_bytes(kv_dtype))
    dcp_sharded = bool(draft.dcp_sharded)
    if dcp_sharded and rows_by_view and views and contexts:
        store_rows, effective_cp = _owned_masked_rows((True,) * int(rows), rows_by_view, views, contexts, parallel, block), cp
    elif dcp_sharded and owned_scatter_rows_fn is not None:
        store_rows, effective_cp = int(owned_scatter_rows_fn(rows, rows_by_view, views, contexts, parallel, block)), cp
    else:
        store_rows, effective_cp = int(rows), 1
    common: _DraftCallScope = {"stage": stage, "layer": -1, "requests": requests, "phase": "draft"}
    mode = _resolve_gqa_projection_mode(draft)
    proj_category = str(draft.weight_category or "attn.qkv")
    layer_rotary_dims = tuple(_layer_rotary_dim(draft, layer, head_dim) for layer in range(num_layers))
    emitted: list[LogicalOpNode] = []
    if mode == "fused_kv_bank":
        layer_kv_ready = _emit_fused_bank_kv_logical(
            emitted, draft, model, projection.op_id, prefix, rows, num_layers, kv_heads_local,
            head_dim, local_kv_width, proj_category, common, tp, layer_rotary_dims,
        )
    else:
        layer_kv_ready = _emit_per_layer_qkv_logical(
            emitted, draft, model, projection.op_id, prefix, rows, num_layers, kv_heads_local,
            local_q_width, local_kv_width, proj_category, common, tp, layer_rotary_dims,
        )
    ready_deps: list[str] = []
    for layer in range(num_layers):
        layer_store_rows = _layer_scatter_rows(
            layer_slot_valid_rows, layer, rows=rows, store_rows=store_rows, dcp_sharded=dcp_sharded,
            cp=cp, owned_scatter_rows_fn=owned_scatter_rows_fn, rows_by_view=rows_by_view,
            views=views, contexts=contexts, parallel=parallel, block=block,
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
        scatter_node = _scatter_context_kv_logical(
            prefix + f"context_kv{layer}", kv_ready, layer_store_rows, row_bytes, kv_dtype,
            {**common, "layer": layer}, rows, mode, effective_cp, tp, slot_index_count=slot_count,
        )
        emitted.append(scatter_node)
        ready_deps.append(scatter_node.op_id)
    if int(query_rows) > 0:
        emb = _emit_gqa_vector_node(
            op_id=prefix + "query_embedding", deps=tuple(ready_deps), scope=common,
            shape=(query_rows, int(draft.hidden_size)), dtype=draft.activation_dtype, family="embedding",
            control_deps=tuple(ready_deps),
            ports=op_contracts.OpPortContract(control_edges=Slot.of(tuple(op_contracts.ControlEdgeRecord(NodeId(d)) for d in ready_deps))),
            execution=op_execution_contracts.OpExecutionContract(token_work=op_execution_contracts.OpTokenWorkContract(embedding_role=Slot.of("draft_query"))),
        )
        emitted.append(emb)
        return tuple(emitted), emb.op_id
    ready = LogicalOpNode(
        op_id=prefix + "context_query_ready", semantic_kind="barrier", layer_idx=-1, role="draft",
        logical_inputs=(), logical_outputs=(), data_deps=tuple(ready_deps), control_deps=tuple(ready_deps),
        quant_role="barrier", stage=stage, requests=requests,
    )
    emitted.append(ready)
    return tuple(emitted), ready.op_id


def uses_dspark_swa_indices(draft: DraftSpec, target_dcp: int) -> bool:
    """Separately allocated GQA pages use FIA's sliding mask and block table."""
    separate_gqa = target_dcp > 1 and draft.attention_kind == "gqa" and not draft.dcp_sharded
    return draft.architecture == "swa" and draft.sliding_window > 0 and not separate_gqa


def build_dspark_swa_indices_logical(
    draft: DraftSpec, views: Sequence[RequestView], *, prefix: str, stage: int, rows: int,
) -> LogicalOpNode:
    """Emit pure SSA DSpark SWA indices ``LogicalOpNode``."""
    window = draft.sliding_window
    context = max((min(view.context, window) for view in views if not view.padding), default=0)
    scope: _DraftCallScope = {"stage": stage, "layer": -1, "requests": tuple(v.request_id for v in views), "phase": "draft"}
    return _emit_gqa_vector_node(
        op_id=prefix + "swa_indices", deps=(), scope=scope, shape=(rows, window), dtype="int32", family="elementwise",
        logical_outputs=(
            TensorSpec("swa_indices", (rows, window), DTypeCode.INT32, rows * window * SLOT_INDEX_BYTES),
            TensorSpec("swa_lengths", (rows,), DTypeCode.INT32, rows * SLOT_INDEX_BYTES),
        ),
        ports=op_contracts.OpPortContract(tensor_outputs=(
            TensorGeometry(PortName("swa_indices"), dtype=Slot.of(DTypeCode.INT32), shape=Slot.of((rows, window))),
            TensorGeometry(PortName("swa_lengths"), dtype=Slot.of(DTypeCode.INT32), shape=Slot.of((rows,))),
        )),
        execution=op_execution_contracts.OpExecutionContract(
            attention=op_execution_contracts.OpAttentionContract(context_rows=Slot.of(context), noncausal=Slot.of(not draft.causal)),
            lowering=op_execution_contracts.OpLoweringContract(native_kind=Slot.of(SymbolName(_SWA_INDICES_KERNEL))),
        ),
    )
