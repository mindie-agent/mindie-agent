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
from mindie_agent.sim.ir.bindings import PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import SymbolName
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
from mindie_agent.sim.schema.common import ModelingError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Protocol

    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import LayerPlan
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _Selection(Protocol):
        @property
        def options(self) -> Mapping[str, JsonValue]: ...

IMPLEMENTATION = "ascend_sparse_flash_attention_arch22"


def lower_op(
    op: OpSpec, *, selection: _Selection, view: RequestView, views: Sequence[RequestView],
    plan: LayerPlan, parallel: ParallelSpec,
) -> OpSpec:
    """Bind the declared TND branch without inferring a captured binary."""
    policy = selection.options.get("scratch_policy", "offchip")
    if policy not in {"resident", "offchip"}:
        raise ModelingError("indexed_attention_scratch_policy_required")
    if (len(views) != 1 or parallel.cp != 1
            or view.draft_proposal_tokens
            or (view.query_ranges and view.query_ranges != ((0, view.q_len),))):
        raise ModelingError("indexed_attention_requires_single_contiguous_sequence")
    if (plan.cache_kind != "dense" or plan.mla_variant != "latent_mla"
            or not plan.index_topk or plan.noncausal_attention):
        raise ModelingError("indexed_attention_requires_causal_dense_latent_selection")
    attention = op.execution.attention
    attention_options = attention.attention_execution.value_or(AttentionExecutionOptions())
    return replace(
        op, recipe=IMPLEMENTATION, source_boundary="kernel",
        execution=replace(
            op.execution,
            attention=replace(attention, attention_execution=Slot.of(replace(
                attention_options, cache_policy=Slot.of(op_enums.parse_cache_policy(policy)),
            ))),
            lowering=replace(
                op.execution.lowering, native_kind=Slot.of(SymbolName(IMPLEMENTATION)),
                capture_dispatch=Slot.of("not_established"),
                selection=Slot.of(NativeSelection(
                    selector_label="indexed_attention", implementation=IMPLEMENTATION, selection_evidence="TND_BF16_block1_MLA_V_TEMPLATE",
                )),
            ),
        ),
        notes=(*op.notes, "Unmodeled source mechanisms include scalar index and page lookup dependencies, "
               "cross-core flags, atomic response, and external cache eviction."),
    )


def _has_kernel(section: JsonValue | tuple[JsonValue, ...], key: str) -> bool:
    if isinstance(section, (dict, list, str, tuple)):
        return key in section
    raise TypeError(f"argument of type '{type(section).__name__}' is not iterable")


def batch_analytic_ops(
    ops: list[OpSpec], outputs: list[str], *, runtime: Software | None,
    views: Sequence[RequestView], prefix: str,
) -> list[str]:
    """Use one query-owner grid for the explicitly selected analytic pipeline.

    Native source bindings retain their narrower admission contract. Explicit
    per-request/family recipes also keep their chosen call boundaries.
    """
    if runtime is None or len(outputs) < 2 or len(outputs) != len(views):
        return outputs
    kernels = runtime.kernels
    programs = kernels.get("programs", {})
    if not isinstance(programs, dict):
        raise AttributeError(f"'{type(programs).__name__}' object has no attribute 'get'")
    program = programs.get("indexed_attention", {})
    if (not isinstance(program, dict) or program.get("kind") not in {
            "indexed_attention_pipeline", "indexed_attention_packed_int8"}
            or _has_kernel(kernels.get("families", {}), "attention")
            or _has_kernel(kernels.get("lowerings", {}), "indexed_attention")
            or any(view.query_ranges and view.query_ranges != ((0, view.q_len),)
                   for view in views)):
        return outputs
    ids = set(outputs)
    members = [op for op in ops if op.op_id in ids]
    if (len(members) != len(outputs) or any(op.plan_required for op in members)
            or any(_has_kernel(kernels.get("recipes", {}), op.recipe) for op in members)):
        return outputs
    attentions = tuple(op.execution.attention for op in members)
    if any(
        not attn.indexed_attention_geometry.present or attn.compress_ratio.value_or(1) != 1
        or (attn.attention_contract.present and attn.attention_contract.value.geometry.window_size)
        or (attn.attention_contract.present and attn.attention_contract.value.geometry.cp.present)
        for attn in attentions
    ):
        return outputs
    if any(op.sharding.cp.value_or(1) != 1 for op in members):
        return outputs
    geometries = tuple(attn.indexed_attention_geometry.value for attn in attentions)
    common = tuple(replace(geometry, query_rows=Slot(), context_rows=Slot(), kv_lengths=()) for geometry in geometries)
    if any(geometry != common[0] for geometry in common[1:]):
        return outputs
    by_id = {op.op_id: op for op in members}
    sequences = tuple(SequenceLengthPair(view.q_len, view.context) for view in views)
    total_queries = sum(sequence.query for sequence in sequences)
    first_op = by_id[outputs[0]]
    attention = first_op.execution.attention
    heads = common[0].logical_heads.value_or(0)
    qk_width = common[0].head_dim.value_or(0)
    value_width = attention.kv_lora_rank.value_or(0)
    if not heads or not qk_width or not value_width:
        return outputs
    geometry = replace(
        common[0], query_rows=Slot.of(total_queries), context_rows=Slot.of(max(seq.context for seq in sequences)),
        kv_lengths=tuple(seq.query + seq.context for seq in sequences),
    )
    attention = replace(
        attention, indexed_attention_geometry=Slot.of(geometry), sequences=sequences,
        attention_batch=Slot.of(len(sequences)),
        logical_pairs=Slot.of(sum(attn.logical_pairs.value_or(0.0) for attn in attentions)),
        kv_sweeps=Slot.of(sum(attn.kv_sweeps.value_or(0) for attn in attentions)),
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
    shape = (
        len(sequences), total_queries, max(seq.query + seq.context for seq in sequences), heads, qk_width, value_width,
    )
    has_view_output = (
        attention.attention_tensor_view.present
        and attention.attention_tensor_view.value.output.present
        and attention.attention_tensor_view.value.output.value.shape.present
    )
    batched_outputs = (
        tuple(_batch_tensor(Slot.of(item), total_queries).value for item in first_op.ports.tensor_outputs)
        if first_op.ports.tensor_outputs
        else (() if has_view_output else (TensorGeometry(
            PortName("output"),
            Slot.of(parse_dtype_code(first_op.dtype)),
            Slot.of((total_queries, heads, value_width)),
        ),))
    )
    batched = replace(
        first_op, op_id=prefix + ".latent_attention_batch", recipe="latent_attention_batch",
        requests=tuple(view.request_id for view in views),
        deps=tuple({dep: None for op in members for dep in op.deps}),
        semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
        flops=sum(op.flops for op in members), vector_ops=sum(op.vector_ops for op in members),
        hbm_bytes=sum(op.hbm_bytes for op in members),
        mte2_bytes=sum(op.mte2_bytes for op in members), mte3_bytes=sum(op.mte3_bytes for op in members),
        execution=replace(
            first_op.execution, attention=attention,
            fusion=replace(first_op.execution.fusion, member_recipes=tuple(op.recipe for op in members)),
        ),
        ports=replace(
            first_op.ports,
            tensor_outputs=batched_outputs,
            request_shapes=tuple(
                RequestShapeRecord(view.request_id, (view.q_len, view.context)) for view in views
            ),
        ),
        notes=(*first_op.notes, "Analytic batch uses a single kernel with a shared query-owner grid."),
    )
    first = next(i for i, op in enumerate(ops) if op.op_id in ids)
    ops[:] = [op for op in ops if op.op_id not in ids]
    ops.insert(first, batched)
    return [batched.op_id]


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
