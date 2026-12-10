# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Batch compatible latent attention calls."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.sim.ir.domain_types import DTypeFlops, dtype_flop_entries
from mindie_agent.sim.ir.leaf_specs import PagedAttentionParams, visible_sequence_pairs
from mindie_agent.sim.ir.op_contracts import (
    AttentionTrafficPlan,
    RequestShapeRecord,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import AttentionIndexGeometry, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import NativeAttentionContract
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import raw_eager_requested
from mindie_agent.sim.prediction.frontend.mla_kv_reuse import (
    _build_sequence_plans,
    _reconcile_latent_kv,
)
from mindie_agent.sim.prediction.frontend.mla_view_geometry import FP32_BYTES
from mindie_agent.sim.prediction.runtime.memory_physics import DEFAULT_SECTOR_BYTES, AddressRunPlan
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

if TYPE_CHECKING:
    from mindie_agent.sim.ir.op_execution_contracts import OpAttentionContract
    from mindie_agent.sim.prediction.operators.attention.leaf import AttentionPolicy
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.workload import RequestView



def _has_kernel_binding(name: str, bindings: JsonValue) -> bool:
    if isinstance(bindings, (str, list, dict)):
        return name in bindings
    raise TypeError(f"argument of type '{type(bindings).__name__}' is not iterable")

MIN_BATCH_MEMBERS = 2


_DEFAULT_QUERY_KEY_DIM = 576


_DEFAULT_LATENT_DIM = 512


def _extend_tensor(tensor: Slot[TensorGeometry], rows: int, *, axis: int = 0) -> Slot[TensorGeometry]:
    if not tensor.present or not tensor.value.shape.present:
        return tensor
    shape = tensor.value.shape.value
    if axis >= len(shape):
        raise ModelingError("batched_mla_tensor_view_rank_invalid")
    return Slot.of(replace(tensor.value, shape=Slot.of((*shape[:axis], rows, *shape[axis + 1:]))))


def _extend_attention_view(first: OpSpec, rows: int) -> OpAttentionContract:
    attention = first.execution.attention
    if not attention.attention_tensor_view.present:
        return attention
    view = attention.attention_tensor_view.value
    return replace(attention, attention_tensor_view=Slot.of(replace(
        view, query=_extend_tensor(view.query, rows),
        output=_extend_tensor(view.output, rows, axis=int(view.kind.text_or("") == "dense_paged_latent")),
        operands=tuple(
            _extend_tensor(Slot.of(operand), rows).value if operand.port.value == "query_rope" else operand
            for operand in view.operands
        ),
    )))


def _member_local_pairs(attention: OpAttentionContract) -> Slot[int]:
    if attention.local_pairs.present:
        return attention.local_pairs
    if attention.attention_traffic_plan.present and attention.attention_traffic_plan.value.local_pairs.present:
        return attention.attention_traffic_plan.value.local_pairs
    if attention.attention_contract.present:
        pairs = attention.attention_contract.value.geometry.visible_pairs()
        if pairs is not None:
            return Slot.of(pairs)
    if attention.attention_score_pairs.present:
        return attention.attention_score_pairs
    if attention.sequences:
        top_k = attention.sel_topk.value_or(0)
        if attention.indexed_attention_geometry.present:
            top_k = attention.indexed_attention_geometry.value.top_k.value_or(top_k)
        return Slot.of(sum(visible_sequence_pairs(
            seq.query, seq.context, min(seq.context, top_k or seq.context),
            causal=not attention.noncausal.value_or(False),
        ) for seq in attention.sequences))
    return EMPTY_SLOT


def _batch_local_pairs(attentions: tuple[OpAttentionContract, ...]) -> Slot[int]:
    members = tuple(_member_local_pairs(attention) for attention in attentions)
    return Slot.of(sum(member.value for member in members)) if all(member.present for member in members) else EMPTY_SLOT


def _batch_matrix_terms(members: Sequence[OpSpec]) -> tuple[DTypeFlops, ...]:
    totals: dict[str, float] = {}
    for member in members:
        for term in member.matrix_flops_typed:
            dtype = term.dtype.value
            totals[dtype] = (totals.get(dtype) or 0.0) + term.flops
    return dtype_flop_entries(tuple(sorted(totals.items())))


def _batch_kernel_spans(members: Sequence[OpSpec]) -> Slot[KernelExecutionDeclarations]:
    all_kernels = tuple(member.execution.kernels.value_or(KernelExecutionDeclarations()) for member in members)
    paired = all(
        kernels.q_lens.present and len(kernels.q_lens.value) == len(member.execution.attention.kv_lens)
        for kernels, member in zip(all_kernels, members, strict=True)
    )
    q_lens = Slot.of(tuple(query for kernels in all_kernels for query in kernels.q_lens.value)) if paired else EMPTY_SLOT
    return Slot.of(replace(all_kernels[0], q_lens=q_lens))


def _batch_native_call(attentions: tuple[OpAttentionContract, ...]) -> Slot[NativeAttentionContract]:
    if not all(attention.attention_contract.present for attention in attentions):
        return EMPTY_SLOT
    calls = tuple(attention.attention_contract.value for attention in attentions)
    first = calls[0]
    geometry = first.geometry
    members = tuple(call.geometry for call in calls)
    if any(
        call.abi != first.abi or member.variant != geometry.variant
        or member.arithmetic_widths() != geometry.arithmetic_widths()
        or member.num_q_heads != geometry.num_q_heads or member.num_kv_heads != geometry.num_kv_heads
        or member.query_dtype != geometry.query_dtype or member.kv_dtype != geometry.kv_dtype
        or member.window_size != geometry.window_size or member.causal != geometry.causal
        or member.paged.present != geometry.paged.present
        for call, member in zip(calls, members, strict=True)
    ):
        return EMPTY_SLOT
    rows = sum(member.query_tokens for member in members)
    sequences = tuple(span for member in members for span in member.sequences) if all(
        member.sequences or not member.query_tokens for member in members
    ) else ()
    paged = geometry.paged
    if paged.present and all(member.paged.present for member in members):
        pages = tuple(member.paged.value for member in members)
        if any(page.ori_bank_tokens != paged.value.ori_bank_tokens or page.cmp_bank_tokens != paged.value.cmp_bank_tokens
               or page.selected_tokens != paged.value.selected_tokens for page in pages):
            return EMPTY_SLOT
        paged = Slot.of(replace(
            paged.value, selection_lists=tuple(selection for page in pages for selection in page.selection_lists),
            block_table=tuple(blocks for page in pages for blocks in page.block_table),
            page_touches=tuple(touches for page in pages for touches in page.page_touches),
            page_counts=tuple(count for page in pages for count in page.page_counts),
            bank_page_map=tuple(bank for page in pages for bank in page.bank_page_map),
            block_table_cols=max(page.block_table_cols for page in pages),
        ))
    cp = geometry.cp
    if cp.present:
        cp = Slot.of(replace(cp.value, pcp_rank_q_lens=tuple(query for query, _ in sequences),
                             pcp_rank_kv_lens=tuple(keys for _, keys in sequences)))
    return Slot.of(replace(
        first, geometry=replace(geometry, query_tokens=rows, sequences=sequences, paged=paged, cp=cp,
                                batch_size=sum(member.batch_size for member in members)),
        sequence_query_spans=tuple(span for call in calls for span in call.sequence_query_spans),
        kv_tensor_id=first.kv_tensor_id if all(call.kv_tensor_id == first.kv_tensor_id for call in calls) else EMPTY_SLOT,
        kv_version=first.kv_version if all(call.kv_version == first.kv_version for call in calls) else EMPTY_SLOT,
        panel_plan=EMPTY_SLOT,
    ))


def batch_ops(
    ops: list[OpSpec], outputs: list[str], *, runtime: Software | None,
    views: Sequence[RequestView], prefix: str,
) -> list[str]:
    """[Cohesive-Pipeline] Aggregate same-DP dense decode requests into one structural invocation."""
    if runtime is None or len(outputs) < MIN_BATCH_MEMBERS or len(outputs) != len(views):
        return outputs
    if runtime.parallel.pcp != 1 and any(v.phase == "prefill" for v in views):
        return outputs
    if runtime.attention_policy.get("fused_batch") is False:
        return outputs
    if _has_kernel_binding("attention", runtime.kernels.get("families", {})):
        return outputs
    by_id = {op.op_id: op for op in ops}
    decode_pairs = [
        (v, by_id[out_id])
        for v, out_id in zip(views, outputs, strict=True)
        if v.q_len == 1 and v.phase == "decode" and out_id in by_id
        and by_id[out_id].execution.lowering.program_kind.text_or("") == "dense_latent_attention_generic"
        and not by_id[out_id].plan_required
        and not _has_kernel_binding(by_id[out_id].recipe, runtime.kernels.get("recipes", {}))
    ]
    if len(decode_pairs) < MIN_BATCH_MEMBERS:
        return outputs
    decode_views = [v for v, _ in decode_pairs]
    members = [op for _, op in decode_pairs]
    ids = {op.op_id for op in members}
    attentions = tuple(op.execution.attention for op in members)
    if any(not attn.latent_attention_schedule.present for attn in attentions):
        return outputs
    native_call = _batch_native_call(attentions)
    if any(attention.attention_contract.present for attention in attentions) and not native_call.present:
        return outputs
    schedules = tuple(attn.latent_attention_schedule.value for attn in attentions)
    first_op = members[0]
    first_attention = attentions[0]
    kv_row = int(first_op.execution.memory.kv_row_bytes.value_or(0.0))
    heads = first_attention.heads.value_or(0)
    qk_width = first_attention.head_dim.value_or(_DEFAULT_QUERY_KEY_DIM)
    latent_width = first_attention.kv_lora_rank.value_or(_DEFAULT_LATENT_DIM)
    if kv_row <= 0 or not heads or any(
        op.dtype != first_op.dtype or op.execution.memory.kv_row_bytes.value_or(0.0) != kv_row
        or attn.heads != first_attention.heads or attn.head_dim != first_attention.head_dim or attn.kv_lora_rank != first_attention.kv_lora_rank
        or ("lse" in op.returns) != ("lse" in first_op.returns)
        for op, attn in zip(members, attentions, strict=True)
    ):
        return outputs
    identities: list[tuple[str, int, int, str]] = []
    residencies: list[str | None] = []
    sequences: list[tuple[int, int]] = []
    plans: list[AddressRunPlan] = []
    logical_rows: list[int] = []
    for view, op, attention, schedule in zip(decode_views, members, attentions, schedules, strict=True):
        member_seqs = tuple((seq.query, seq.context) for seq in schedule.sequences) or ((view.q_len, 0),)
        paged = PagedAttentionParams()
        identity = ("", 0, 0, "")
        if attention.attention_contract.present:
            native = attention.attention_contract.value
            paged = native.geometry.paged.value_or(paged)
            rank = native.geometry.cp.value.cp_rank if native.geometry.cp.present else 0
            if native.kv_tensor_id.present:
                identity = (native.kv_tensor_id.value.value, native.kv_version.value_or(0), rank, op.phase)
        residency = op.execution.memory.initial_residency
        member_plans, member_rows = _build_sequence_plans(paged, member_seqs, kv_row, DEFAULT_SECTOR_BYTES)
        sequences.extend(member_seqs)
        plans.extend(member_plans)
        logical_rows.extend(member_rows)
        identities.extend((identity,) * len(member_seqs))
        residencies.extend((residency.value if residency.present else None,) * len(member_seqs))
    kv_plan = _reconcile_latent_kv(
        head_owners_per_seq=(1,) * len(sequences),
        identities=tuple(identities), explicit_residencies=tuple(residencies), plans=tuple(plans),
        logical_rows_per_seq=tuple(logical_rows), kv_row=kv_row, sector_bytes=DEFAULT_SECTOR_BYTES,
        effective_l2=0, has_shared_l2=False, shared_l2_proven=False,
    )
    kv_hbm_read_bytes = kv_plan["kv_hbm_read_bytes"]
    cert = kv_plan["cert_kv_hbm_read_bytes"]
    query_rows = sum(q for q, _ in sequences)
    activation_bytes = dtype_bytes(first_op.dtype)
    lse_row_bytes = FP32_BYTES if "lse" in first_op.returns else 0
    schedule = AttentionTrafficPlan(
        sequences=tuple(SequenceLengthPair(q, keys) for q, keys in sequences),
        physical_query_rows=Slot.of(query_rows), physical_heads=Slot.of(heads),
        query_bytes=Slot.of(query_rows * heads * qk_width * activation_bytes),
        output_bytes=Slot.of(query_rows * heads * (latent_width * activation_bytes + lse_row_bytes)),
        cache_read_bytes=Slot.of(kv_hbm_read_bytes),
    )
    attention = replace(
        _extend_attention_view(first_op, query_rows),
        attention_batch=Slot.of(len(sequences)), cert_kv_hbm_read_bytes=Slot.of(cert),
        query_rows=Slot.of(query_rows), physical_query_rows=Slot.of(query_rows), sequences=schedule.sequences,
        attention_contract=native_call, local_pairs=_batch_local_pairs(attentions),
        logical_pairs=EMPTY_SLOT, attention_score_pairs=EMPTY_SLOT, kv_lens=tuple(keys for _, keys in sequences),
        latent_attention_schedule=Slot.of(schedule), attention_traffic_plan=Slot.of(schedule),
    )
    non_kv_hbm = sum(
        max(0.0, op.hbm_bytes - attn.attention_traffic_plan.value_or(schedule).cache_read_bytes.value_or(0.0))
        for op, attn, schedule in zip(members, attentions, schedules, strict=True)
    )
    batched_hbm = non_kv_hbm + kv_hbm_read_bytes
    shape = (len(sequences), heads, qk_width)
    batched = replace(
        members[0], op_id=prefix + ".latent_attention_batch",
        recipe="latent_attention0",
        requests=tuple({req: None for op in members for req in op.requests}),
        deps=tuple({dep: None for op in members for dep in op.deps}),
        semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
        flops=sum(op.flops for op in members), vector_ops=sum(op.vector_ops for op in members),
        matrix_flops_typed=_batch_matrix_terms(members),
        hbm_bytes=batched_hbm,
        mte2_bytes=sum(op.mte2_bytes for op in members),
        mte3_bytes=sum(op.mte3_bytes for op in members),
        execution=replace(first_op.execution, attention=attention, kernels=_batch_kernel_spans(members)),
        provenance=first_op.provenance.with_entry("latent_batch_boundary", "generic_single_invocation_private_query_owners"),
    )
    first = next(i for i, op in enumerate(ops) if op.op_id in ids)
    ops[:] = [op for op in ops if op.op_id not in ids]
    ops.insert(first, batched)
    new_outputs = []
    inserted = False
    for out_id in outputs:
        if out_id in ids:
            if not inserted:
                new_outputs.append(batched.op_id)
                inserted = True
        else:
            new_outputs.append(out_id)
    return new_outputs


def batch_general_mla_ops(
    ops: list[OpSpec], outputs: list[str], *, views: Sequence[RequestView],
    prefix: str, runtime: Software | None, policy: AttentionPolicy | None,
) -> list[str]:
    """Combine compatible analytic MLA work in a non-eager invocation."""
    if len(outputs) < MIN_BATCH_MEMBERS or raw_eager_requested(runtime):
        return outputs
    cfg_fam = runtime.kernels.get("families", {}) if runtime else {}
    cfg_rec = runtime.kernels.get("recipes", {}) if runtime else {}
    if _has_kernel_binding("attention", cfg_fam):
        return outputs
    by_id = {op.op_id: op for op in ops}
    members = [by_id[out_id] for out_id in outputs if out_id in by_id]
    if (len(members) != len(outputs)
            or any(op.plan_required or op.source_boundary or _has_kernel_binding(op.recipe, cfg_rec)
                   for op in members)):
        return outputs
    # Dense schedules use batch_ops; sparse analytic work preserves every
    # query and its geometry below, including explicit indexed programs.
    first_phase = members[0].phase
    if any(op.phase != first_phase for op in members) or any(
            op.execution.lowering.program_kind.text_or("") == "dense_latent_attention_generic"
            for op in members):
        return outputs
    ids = {op.op_id for op in members}
    reqs = tuple({req: None for op in members for req in op.requests})
    deps = tuple({dep: None for op in members for dep in op.deps})
    first_op = members[0]
    attentions = tuple(op.execution.attention for op in members)
    native_call = _batch_native_call(attentions)
    if any(attention.attention_contract.present for attention in attentions) and not native_call.present:
        return outputs
    sequences = tuple(seq for attention in attentions for seq in attention.sequences)
    first_shape = members[0].semantic_shape
    total_q = sum(int(op.semantic_shape[0]) for op in members)
    geometries = tuple(attn.indexed_attention_geometry for attn in attentions)
    geometry: Slot[AttentionIndexGeometry] = EMPTY_SLOT
    if geometries[0].present and all(item.present for item in geometries):
        geometry = Slot.of(replace(
            geometries[0].value,
            query_rows=Slot.of(total_q),
            context_rows=Slot.of(max(item.value.context_rows.value_or(0) for item in geometries)),
            kv_lengths=tuple(length for item in geometries for length in item.value.kv_lengths),
        ))
    plans = tuple(attention.attention_traffic_plan for attention in attentions)
    local_pairs = _batch_local_pairs(attentions)
    plan: Slot[AttentionTrafficPlan] = EMPTY_SLOT
    if all(item.present for item in plans):
        plan = Slot.of(AttentionTrafficPlan(
            sequences=sequences,
            logical_pairs=Slot.of(sum(item.value.logical_pairs.value for item in plans))
            if all(item.value.logical_pairs.present for item in plans) else EMPTY_SLOT,
            local_pairs=local_pairs,
            query_bytes=Slot.of(sum(item.value.query_bytes.value_or(0.0) for item in plans)),
            output_bytes=Slot.of(sum(item.value.output_bytes.value_or(0.0) for item in plans)),
            cache_read_bytes=Slot.of(sum(item.value.cache_read_bytes.value_or(0.0) for item in plans)),
            score_flops=Slot.of(sum(item.value.score_flops.value_or(0.0) for item in plans)),
        ))
    max_kv = max(int(op.semantic_shape[1]) for op in members)
    sem_shape = (total_q, max_kv, *first_shape[2:])
    loc_kv = sum(int(op.local_shape[1]) for op in members)
    loc_shape = (total_q, loc_kv, *members[0].local_shape[2:])
    attention = replace(
        _extend_attention_view(first_op, total_q),
        query_rows=Slot.of(total_q), physical_query_rows=Slot.of(total_q),
        attention_batch=Slot.of(len(members)), sequences=sequences, indexed_attention_geometry=geometry,
        logical_pairs=Slot.of(sum(item.logical_pairs.value for item in attentions))
        if all(item.logical_pairs.present for item in attentions) else EMPTY_SLOT,
        local_pairs=local_pairs, attention_score_pairs=EMPTY_SLOT,
        attention_contract=native_call, latent_attention_schedule=EMPTY_SLOT,
        kv_lens=tuple(length for item in attentions for length in item.kv_lens),
        selection_index_read_bytes=Slot.of(sum(item.selection_index_read_bytes.value_or(0.0) for item in attentions))
        if geometry.present else EMPTY_SLOT,
        kv_sweeps=Slot.of(sum(item.kv_sweeps.value_or(0) for item in attentions)),
        attention_traffic_plan=plan,
        cert_kv_hbm_read_bytes=Slot.of(sum(item.cert_kv_hbm_read_bytes.value_or(0.0) for item in attentions)),
    )
    batched = replace(
        first_op, op_id=prefix + ".latent_attention_batch",
        recipe="latent_attention0", requests=reqs, deps=deps,
        semantic_shape=sem_shape, local_shape=loc_shape,
        padded_shape=sem_shape, launch_shape=sem_shape,
        flops=sum(op.flops for op in members), matrix_flops_typed=_batch_matrix_terms(members),
        vector_ops=sum(op.vector_ops for op in members),
        hbm_bytes=sum(op.hbm_bytes for op in members),
        mte2_bytes=sum(op.mte2_bytes for op in members),
        mte3_bytes=sum(op.mte3_bytes for op in members),
        execution=replace(first_op.execution, attention=attention, kernels=_batch_kernel_spans(members)),
        ports=replace(first_op.ports, request_shapes=tuple(
            RequestShapeRecord(view.request_id, (view.q_len, view.context)) for view in views if view.request_id in reqs
        )),
    )
    first_idx = next(i for i, op in enumerate(ops) if op.op_id in ids)
    ops[:] = [op for op in ops if op.op_id not in ids]
    ops.insert(first_idx, batched)
    return [batched.op_id]
