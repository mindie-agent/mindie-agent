# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit indexed MLA calls and batch compatible requests."""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, NotRequired, TypedDict

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_program import ComputePrecision
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_contracts import (
    AttentionTrafficPlan,
    RequestShapeRecord,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    AttentionExecutionOptions,
    NativeSelection,
    TensorGeometry,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.mla_head_builders import (
    build_resource_work,
    resource_work_write_bytes,
)
from mindie_agent.sim.prediction.fusion_regions import (
    lookup_or,
    node_primary_dtype,
    strip_legacy_port_shapes,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence
    from typing import Protocol

    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import LayerPlan
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _Selection(Protocol):
        @property
        def options(self) -> Mapping[str, JsonValue]: ...

IMPLEMENTATION = "ascend_sparse_flash_attention_arch22"


def _logical_role(phase: str) -> LogicalRole:
    match phase:
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            return phase
        case "draft_prefill":
            return "draft"
        case "denoise_step":
            return "denoise"
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


def lower_op_logical(
    node: LogicalOpNode, *, selection: _Selection, view: RequestView, views: Sequence[RequestView],
    plan: LayerPlan, parallel: ParallelSpec,
) -> LogicalOpNode:
    """Bind the declared TND branch on a pure SSA ``LogicalOpNode``."""
    policy = lookup_or(selection.options, "scratch_policy", "offchip")
    if policy not in {"resident", "offchip"}:
        raise ModelingError("indexed_attention_scratch_policy_required")
    if (len(views) != 1 or parallel.cp != 1
            or view.draft_proposal_tokens
            or (view.query_ranges and view.query_ranges != ((0, view.q_len),))):
        raise ModelingError("indexed_attention_requires_single_contiguous_sequence")
    if (plan.cache_kind != "dense" or plan.mla_variant != "latent_mla"
            or not plan.index_topk or plan.noncausal_attention):
        raise ModelingError("indexed_attention_requires_causal_dense_latent_selection")
    attention = node.execution.attention
    attention_options = attention.attention_execution.value_or(AttentionExecutionOptions())
    return replace(
        node, source_boundary="kernel",
        execution=replace(
            node.execution,
            attention=replace(attention, attention_execution=Slot.of(replace(
                attention_options, cache_policy=Slot.of(op_enums.parse_cache_policy(policy)),
            ))),
            lowering=replace(
                node.execution.lowering, native_kind=Slot.of(SymbolName(IMPLEMENTATION)),
                capture_dispatch=Slot.of("not_established"),
                selection=Slot.of(NativeSelection(
                    selector_label="indexed_attention", implementation=IMPLEMENTATION,
                    selection_evidence="TND_BF16_block1_MLA_V_TEMPLATE",
                )),
            ),
        ),
    )


_lower_op_logical = lower_op_logical


def _has_kernel(section: JsonValue | tuple[JsonValue, ...], key: str) -> bool:
    if isinstance(section, (dict, list, str, tuple)):
        return key in section
    raise TypeError(f"argument of type '{type(section).__name__}' is not iterable")


def batch_analytic_ops_logical(
    nodes: Sequence[LogicalOpNode], outputs: Sequence[str], *, runtime: Software | None,
    views: Sequence[RequestView], prefix: str, pinned_op_ids: Collection[str] = (),
) -> tuple[tuple[LogicalOpNode, ...], tuple[str, ...]]:
    """Batch eligible per-request analytic indexed attention nodes into one pure SSA ``LogicalOpNode``."""
    if runtime is None or len(outputs) < 2 or len(outputs) != len(views):
        return tuple(nodes), tuple(outputs)
    kernels = runtime.kernels
    programs = lookup_or(kernels, "programs", {})
    if not isinstance(programs, dict):
        raise AttributeError(f"'{type(programs).__name__}' object has no attribute 'get'")
    program = lookup_or(programs, "indexed_attention", {})
    if (not isinstance(program, dict) or program.get("kind") not in {
            "indexed_attention_pipeline", "indexed_attention_packed_int8"}
            or _has_kernel(lookup_or(kernels, "families", {}), "attention")
            or _has_kernel(lookup_or(kernels, "lowerings", {}), "indexed_attention")
            or any(view.query_ranges and view.query_ranges != ((0, view.q_len),)
                   for view in views)):
        return tuple(nodes), tuple(outputs)
    ids = set(outputs)
    members = [node for node in nodes if node.op_id in ids]
    if len(members) != len(outputs) or any(node.op_id in pinned_op_ids for node in members):
        return tuple(nodes), tuple(outputs)
    attentions = tuple(node.execution.attention for node in members)
    if any(
        not attn.indexed_attention_geometry.present or attn.compress_ratio.value_or(1) != 1
        or (attn.attention_contract.present and attn.attention_contract.value.geometry.window_size)
        or (attn.attention_contract.present and attn.attention_contract.value.geometry.cp.present)
        for attn in attentions
    ):
        return tuple(nodes), tuple(outputs)
    if any(node.sharding.cp.value_or(1) != 1 for node in members):
        return tuple(nodes), tuple(outputs)
    geometries = tuple(attn.indexed_attention_geometry.value for attn in attentions)
    common = tuple(replace(geometry, query_rows=Slot(), context_rows=Slot(), kv_lengths=()) for geometry in geometries)
    if any(geometry != common[0] for geometry in common[1:]):
        return tuple(nodes), tuple(outputs)
    by_id = {node.op_id: node for node in members}
    sequences = tuple(SequenceLengthPair(view.q_len, view.context) for view in views)
    total_queries = sum(sequence.query for sequence in sequences)
    first_node = by_id[outputs[0]]
    attention = first_node.execution.attention
    heads = common[0].logical_heads.value_or(0)
    qk_width = common[0].head_dim.value_or(0)
    value_width = attention.kv_lora_rank.value_or(0)
    if not heads or not qk_width or not value_width:
        return tuple(nodes), tuple(outputs)
    geometry = replace(
        common[0], query_rows=Slot.of(total_queries), context_rows=Slot.of(max(seq.context for seq in sequences)),
        kv_lengths=tuple(seq.query + seq.context for seq in sequences),
    )
    attention = replace(
        attention, indexed_attention_geometry=Slot.of(geometry), sequences=sequences,
        attention_batch=Slot.of(len(sequences)),
        logical_pairs=Slot.of(sum(attn.logical_pairs.value_or(0.0) for attn in attentions)),
        kv_sweeps=Slot.of(sum(attn.kv_sweeps.value_or(0) for attn in attentions)),
        sequences_include_query=Slot.of(False),
    )
    if attention.attention_tensor_view.present:
        tensor = attention.attention_tensor_view.value
        attention = replace(attention, attention_tensor_view=Slot.of(replace(
            tensor,
            query=_batch_tensor(tensor.query, total_queries), output=_batch_tensor(tensor.output, total_queries),
            operands=tuple(
                _batch_tensor(Slot.of(item), total_queries).value
                if item.port.value in {"query", "query_rope"} else item
                for item in tensor.operands
            ),
        )))
    if attention.attention_traffic_plan.present:
        plans = tuple(attn.attention_traffic_plan.value_or(AttentionTrafficPlan()) for attn in attentions)
        attention = replace(attention, attention_traffic_plan=Slot.of(AttentionTrafficPlan(
            sequences=sequences, logical_pairs=Slot.of(sum(plan.logical_pairs.value_or(0) for plan in plans)),
            local_pairs=Slot.of(sum(plan.local_pairs.value_or(0) for plan in plans)),
            issued_pairs=Slot.of(sum(plan.issued_pairs.value_or(0) for plan in plans)),
            physical_query_rows=Slot.of(total_queries),
            query_bytes=Slot.of(sum(plan.query_bytes.value_or(0.0) for plan in plans)),
            cache_read_bytes=Slot.of(sum(plan.cache_read_bytes.value_or(0.0) for plan in plans)),
            output_bytes=Slot.of(sum(plan.output_bytes.value_or(0.0) for plan in plans)),
            score_flops=Slot.of(sum(plan.score_flops.value_or(0.0) for plan in plans)),
        )))
    max_kv = max(seq.query + seq.context for seq in sequences)
    has_view_output = (
        attention.attention_tensor_view.present
        and attention.attention_tensor_view.value.output.present
        and attention.attention_tensor_view.value.output.value.shape.present
    )
    out_dtype = node_primary_dtype(first_node)
    q_dtype = first_node.quant.query_dtype.value_or(out_dtype)
    kv_dtype = first_node.quant.kv_cache_dtype.value_or(out_dtype)
    return_lse = any(spec.name == "lse" for spec in first_node.logical_outputs[1:])
    reqs = tuple(view.request_id for view in views)
    deps = tuple({dep: None for node in members for dep in node.data_deps})
    ssa = LogicalGraphBuilder(
        layer_idx=first_node.layer_idx, role=first_node.role,
        stage=first_node.stage, requests=reqs,
    )
    q_val = ssa.input("q", (total_queries, heads, qk_width), q_dtype)
    k_val = ssa.input("k", (max_kv, 1, qk_width), kv_dtype)
    v_val = ssa.input("v", (max_kv, 1, value_width), kv_dtype)
    ssa.attention(
        q_val, k_val, v_val, kind="attention", v_head_dim=value_width,
        output_dtype=Slot.of(out_dtype), return_lse=return_lse,
        global_kv_rows=Slot.of(max_kv),
        name=prefix + ".latent_attention_batch",
    )
    (emitted,) = ssa.emit_logical_nodes()
    batched_outputs = (
        tuple(_batch_tensor(Slot.of(item), total_queries).value for item in first_node.ports.tensor_outputs)
        if first_node.ports.tensor_outputs
        else (
            (attention.attention_tensor_view.value.output.value,)
            if has_view_output
            else emitted.ports.tensor_outputs
        )
    )
    totals: dict[ComputePrecision, float] = {}
    aiv_ops = mte2_aic = mte2_aiv = mte3 = hbm_r = hbm_w = 0.0
    has_rw = False
    for member in members:
        rw_slot = member.execution.lowering.resource_work
        if not rw_slot.present:
            continue
        has_rw = True
        rw = rw_slot.value
        for prec, amount in rw.aic_flops:
            totals[prec] = (totals.get(prec) or 0.0) + amount
        aiv_ops += rw.aiv_ops
        mte2_aic += rw.mte2_aic_bytes
        mte2_aiv += rw.mte2_aiv_bytes
        mte3 += resource_work_write_bytes(rw)
        hbm_r += rw.hbm_read_bytes
        hbm_w += rw.hbm_write_bytes
    batched_lowering = (
        replace(
            first_node.execution.lowering,
            resource_work=Slot.of(build_resource_work(
                aic_flops=tuple(sorted(totals.items())), aiv_ops=aiv_ops,
                mte2_aic_bytes=mte2_aic, mte2_aiv_bytes=mte2_aiv, write_bytes=mte3,
                hbm_read_bytes=hbm_r, hbm_write_bytes=hbm_w,
            )),
        )
        if has_rw else first_node.execution.lowering
    )
    batched_node = replace(
        emitted,
        data_deps=deps,
        stream=first_node.stream,
        source_boundary=first_node.source_boundary,
        semantics=first_node.semantics,
        capture=first_node.capture,
        provenance=first_node.provenance,
        quant=first_node.quant,
        sharding=first_node.sharding,
        execution=replace(
            first_node.execution, attention=attention, lowering=batched_lowering,
            fusion=replace(
                first_node.execution.fusion,
                member_recipes=tuple(node.op_id.rsplit(".", 1)[-1] for node in members),
            ),
        ),
        ports=replace(
            strip_legacy_port_shapes(first_node.ports),
            tensor_outputs=batched_outputs,
            output_layout=emitted.ports.output_layout,
            request_shapes=tuple(
                RequestShapeRecord(view.request_id, (view.q_len, view.context)) for view in views
            ),
        ),
    )
    first = next(i for i, node in enumerate(nodes) if node.op_id in ids)
    updated = [node for node in nodes if node.op_id not in ids]
    updated.insert(first, batched_node)
    return tuple(updated), (batched_node.op_id,)


def _batch_tensor(tensor: Slot[TensorGeometry], query_rows: int) -> Slot[TensorGeometry]:
    if not tensor.present or not tensor.value.shape.value_or(()):
        return tensor
    return Slot.of(replace(tensor.value, shape=Slot.of((query_rows, *tensor.value.shape.value[1:]))))


class _PrefixDeclaration(TypedDict):
    prefix_cache_mode: str
    prefix_tokens: NotRequired[tuple[int, ...]]
    prefix_cache_keys: NotRequired[tuple[str, ...]]


def _prefix_declaration(
    views: Sequence[RequestView], runtime: Software | None,
) -> _PrefixDeclaration:
    """Declared shared-prefix extent and identity per request for deduplication."""
    shared = str((runtime.prefix_cache_mode if runtime is not None else "private") or "private")
    extents = tuple(
        max(0, min(int(view.prefix_tokens or 0),
                   int(view.context or 0)))
        for view in views)
    if shared != "shared" or not any(extents):
        return {"prefix_cache_mode": shared}
    keys = tuple(
        str(view.prefix_cache_key or "") for view in views)
    return {"prefix_cache_mode": shared, "prefix_tokens": extents,
            "prefix_cache_keys": keys}
