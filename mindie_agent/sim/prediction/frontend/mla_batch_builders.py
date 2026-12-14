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

from mindie_agent.sim.ir.bindings import domain_id_text
from mindie_agent.sim.ir.leaf_program import ComputePrecision, ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import PagedAttentionParams, visible_sequence_pairs
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import (
    AttentionTrafficPlan,
    RequestShapeRecord,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import AttentionIndexGeometry, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import NativeAttentionContract
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction import fusion_regions as fr
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import raw_eager_requested
from mindie_agent.sim.prediction.frontend.mla_head_builders import (
    build_resource_work,
    resource_work_write_bytes,
)
from mindie_agent.sim.prediction.frontend.mla_kv_reuse import (
    _build_sequence_plans,
    _reconcile_latent_kv,
)
from mindie_agent.sim.prediction.frontend.mla_view_geometry import FP32_BYTES
from mindie_agent.sim.prediction.runtime.memory_physics import DEFAULT_SECTOR_BYTES, AddressRunPlan
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

if TYPE_CHECKING:
    from mindie_agent.sim.ir.op_execution_contracts import OpAttentionContract
    from mindie_agent.sim.prediction.operators.attention.leaf import AttentionPolicy
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.workload import RequestView



def _has_kernel_binding(name: str, bindings: JsonValue) -> bool:
    if isinstance(bindings, (str, list, dict)):
        return name in bindings
    raise TypeError(f"argument of type '{type(bindings).__name__}' is not iterable")


def _is_node_recipe_pinned_logical(
    node: LogicalOpNode, runtime: Software | None, bindings: JsonValue,
) -> bool:
    if not isinstance(bindings, (str, list, dict)):
        raise TypeError(f"argument of type '{type(bindings).__name__}' is not iterable")
    if not bindings:
        return False
    native = domain_id_text(node.execution.lowering.native_kind)
    if native and native in bindings:
        return True
    attn = node.execution.attention
    traffic = attn.attention_traffic_plan
    if (
        runtime is not None
        and runtime.prefix_cache_mode == "shared"
        and (runtime.prefix_read_mode or "auto") != "per_sequence"
        and traffic.present and attn.cert_kv_hbm_read_bytes.present
        and traffic.value.cache_read_bytes.present
        and attn.cert_kv_hbm_read_bytes.value < traffic.value.cache_read_bytes.value
        and "batch_prefix_attention" in bindings
    ):
        return True
    return node.op_id.rsplit(".", 1)[-1] in bindings


def _node_has_lse(node: LogicalOpNode) -> bool:
    return any(spec.name == "lse" for spec in node.logical_outputs)


MIN_BATCH_MEMBERS = 2


_DEFAULT_QUERY_KEY_DIM = 576


_DEFAULT_LATENT_DIM = 512
_SSA_ATTENTION_3D_RANK = 3


def _mla_member_dims_logical(node: LogicalOpNode) -> tuple[int, int, int, int, int, int]:
    """Extract (q_rows, semantic_kv, local_kv, heads, qk_dim, v_dim) strictly from typed SSA contracts."""
    attn = node.execution.attention
    out_shape = fr.node_primary_shape(node)
    q_rows = attn.query_rows.value_or(int(out_shape[0]) if out_shape else 0)
    k_port = next(
        (p for p in node.ports.tensor_inputs if p.port.value in {"k", "key"} and p.shape.present and p.shape.value),
        None,
    )
    k_spec = next((s for s in node.logical_inputs if s.name in {"k", "key"} and s.shape), None)
    loc_kv = (
        k_port.shape.value[0] if k_port is not None
        else k_spec.shape[0] if k_spec is not None
        else attn.context_rows.value_or(sum(seq.context for seq in attn.sequences))
    )
    sem_kv = max((seq.context for seq in attn.sequences), default=0) or attn.context_rows.value_or(loc_kv)
    heads = attn.heads.value_or(int(out_shape[-2]) if len(out_shape) >= _SSA_ATTENTION_3D_RANK else 0)
    qk_dim = attn.head_dim.value_or(
        k_port.shape.value[-1] if k_port is not None
        else k_spec.shape[-1] if k_spec is not None
        else _DEFAULT_QUERY_KEY_DIM,
    )
    v_dim = attn.v_head_dim.value_or(int(out_shape[-1]) if out_shape else _DEFAULT_LATENT_DIM)
    return q_rows, sem_kv, loc_kv, heads, qk_dim, v_dim


def _extend_tensor(tensor: Slot[TensorGeometry], rows: int, *, axis: int = 0) -> Slot[TensorGeometry]:
    if not tensor.present or not tensor.value.shape.present:
        return tensor
    shape = tensor.value.shape.value
    if axis >= len(shape):
        raise ModelingError("batched_mla_tensor_view_rank_invalid")
    return Slot.of(replace(tensor.value, shape=Slot.of((*shape[:axis], rows, *shape[axis + 1:]))))


def _extend_attention_view_logical(first: LogicalOpNode, rows: int) -> OpAttentionContract:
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


def _batch_resource_work_logical(
    members: Sequence[LogicalOpNode], *, generic_kv_hbm: float | None = None,
) -> Slot[ResourceWorkTerms]:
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
        if generic_kv_hbm is not None:
            m_kv = member.execution.attention.attention_traffic_plan.value_or(
                member.execution.attention.latent_attention_schedule.value,
            ).cache_read_bytes.value_or(0.0)
            hbm_r += max(0.0, rw.hbm_read_bytes - m_kv)
        else:
            hbm_r += rw.hbm_read_bytes
        hbm_w += rw.hbm_write_bytes
    if not has_rw:
        return EMPTY_SLOT
    if generic_kv_hbm is not None:
        hbm_r += generic_kv_hbm
    return Slot.of(build_resource_work(
        aic_flops=tuple(sorted(totals.items())), aiv_ops=aiv_ops,
        mte2_aic_bytes=mte2_aic, mte2_aiv_bytes=mte2_aiv, write_bytes=mte3,
        hbm_read_bytes=hbm_r, hbm_write_bytes=hbm_w,
    ))


def _batch_kernel_spans_logical(members: Sequence[LogicalOpNode]) -> Slot[KernelExecutionDeclarations]:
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


def batch_ops_logical(
    nodes: Sequence[LogicalOpNode], outputs: Sequence[str], *, runtime: Software | None,
    views: Sequence[RequestView], prefix: str,
) -> tuple[tuple[LogicalOpNode, ...], list[str]]:
    """[Cohesive-Pipeline] Aggregate same-DP dense decode requests into one pure SSA ``LogicalOpNode``."""
    out_list = list(outputs)
    if runtime is None or len(out_list) < MIN_BATCH_MEMBERS or len(out_list) != len(views):
        return tuple(nodes), out_list
    if runtime.parallel.pcp != 1 and any(v.phase == "prefill" for v in views):
        return tuple(nodes), out_list
    if runtime.attention_policy.get("fused_batch") is False:
        return tuple(nodes), out_list
    families_cfg: JsonValue = fr.lookup_or(runtime.kernels, "families", {})
    if _has_kernel_binding("attention", families_cfg):
        return tuple(nodes), out_list
    recipe_bindings: JsonValue = fr.lookup_or(runtime.kernels, "recipes", {})
    by_id = {node.op_id: node for node in nodes}
    decode_pairs = [
        (v, by_id[out_id])
        for v, out_id in zip(views, out_list, strict=True)
        if v.q_len == 1 and v.phase == "decode" and out_id in by_id
        and by_id[out_id].execution.lowering.program_kind.text_or("") == "dense_latent_attention_generic"
        and not by_id[out_id].source_boundary
        and not _is_node_recipe_pinned_logical(by_id[out_id], runtime, recipe_bindings)
    ]
    if len(decode_pairs) < MIN_BATCH_MEMBERS:
        return tuple(nodes), out_list
    decode_views = [v for v, _ in decode_pairs]
    members = [node for _, node in decode_pairs]
    ids = {node.op_id for node in members}
    attentions = tuple(node.execution.attention for node in members)
    if any(not attn.latent_attention_schedule.present for attn in attentions):
        return tuple(nodes), out_list
    native_call = _batch_native_call(attentions)
    if any(attention.attention_contract.present for attention in attentions) and not native_call.present:
        return tuple(nodes), out_list
    schedules = tuple(attn.latent_attention_schedule.value for attn in attentions)
    first_node = members[0]
    first_attention = attentions[0]
    first_dt = fr.node_primary_dtype(first_node)
    first_lse = _node_has_lse(first_node)
    kv_row = int(first_node.execution.memory.kv_row_bytes.value_or(0.0))
    heads = first_attention.heads.value_or(0)
    qk_width = first_attention.head_dim.value_or(_DEFAULT_QUERY_KEY_DIM)
    latent_width = first_attention.kv_lora_rank.value_or(_DEFAULT_LATENT_DIM)
    if kv_row <= 0 or not heads or any(
        fr.node_primary_dtype(node) != first_dt
        or node.execution.memory.kv_row_bytes.value_or(0.0) != kv_row
        or attn.heads != first_attention.heads or attn.head_dim != first_attention.head_dim
        or attn.kv_lora_rank != first_attention.kv_lora_rank
        or _node_has_lse(node) != first_lse
        for node, attn in zip(members, attentions, strict=True)
    ):
        return tuple(nodes), out_list
    identities: list[tuple[str, int, int, str]] = []
    residencies: list[str | None] = []
    sequences: list[tuple[int, int]] = []
    plans: list[AddressRunPlan] = []
    logical_rows: list[int] = []
    for view, node, attention, schedule in zip(decode_views, members, attentions, schedules, strict=True):
        member_seqs = tuple((seq.query, seq.context) for seq in schedule.sequences) or ((view.q_len, 0),)
        paged = PagedAttentionParams()
        identity = ("", 0, 0, "")
        if attention.attention_contract.present:
            native = attention.attention_contract.value
            paged = native.geometry.paged.value_or(paged)
            rank = native.geometry.cp.value.cp_rank if native.geometry.cp.present else 0
            if native.kv_tensor_id.present:
                identity = (native.kv_tensor_id.value.value, native.kv_version.value_or(0), rank, node.role)
        residency = node.execution.memory.initial_residency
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
    activation_bytes = dtype_bytes(first_dt.value)
    lse_row_bytes = FP32_BYTES if first_lse else 0
    schedule = AttentionTrafficPlan(
        sequences=tuple(SequenceLengthPair(q, keys) for q, keys in sequences),
        physical_query_rows=Slot.of(query_rows), physical_heads=Slot.of(heads),
        query_bytes=Slot.of(query_rows * heads * qk_width * activation_bytes),
        output_bytes=Slot.of(query_rows * heads * (latent_width * activation_bytes + lse_row_bytes)),
        cache_read_bytes=Slot.of(kv_hbm_read_bytes),
    )
    attention = replace(
        _extend_attention_view_logical(first_node, query_rows),
        attention_batch=Slot.of(len(sequences)), cert_kv_hbm_read_bytes=Slot.of(cert),
        query_rows=Slot.of(query_rows), physical_query_rows=Slot.of(query_rows), sequences=schedule.sequences,
        attention_contract=native_call, local_pairs=_batch_local_pairs(attentions),
        logical_pairs=EMPTY_SLOT, attention_score_pairs=EMPTY_SLOT, kv_lens=tuple(keys for _, keys in sequences),
        latent_attention_schedule=Slot.of(schedule), attention_traffic_plan=Slot.of(schedule),
        sequences_include_query=Slot.of(True),
    )
    batched_reqs = tuple({req: None for node in members for req in node.requests})
    batched_deps = tuple({dep: None for node in members for dep in node.data_deps})
    q_dt = first_node.quant.query_dtype.value_or(first_dt)
    view_kv_dt = (
        attention.attention_tensor_view.value.key.value.dtype
        if (attention.attention_tensor_view.present
            and attention.attention_tensor_view.value.key.present
            and attention.attention_tensor_view.value.key.value.dtype.present)
        else EMPTY_SLOT
    )
    kv_dt = first_node.quant.kv_cache_dtype.value_or(view_kv_dt.value_or(first_dt))
    total_kv = sum(keys for _, keys in sequences)
    unabsorbed = attention.unabsorbed_mla_prefill.value_or(False)
    kv_heads = heads if unabsorbed else 1
    ssa = LogicalGraphBuilder(
        layer_idx=first_node.layer_idx, role=first_node.role,
        stage=first_node.stage, requests=batched_reqs,
    )
    q_val = ssa.input("q", (query_rows, heads, qk_width), q_dt)
    k_val = ssa.input("k", (total_kv, kv_heads, qk_width), kv_dt)
    v_val = ssa.input("v", (total_kv, kv_heads, latent_width), kv_dt)
    ssa.attention(
        q_val, k_val, v_val, kind="attention", v_head_dim=latent_width,
        output_dtype=Slot.of(first_dt), return_lse=first_lse,
        global_kv_rows=Slot.of(total_kv),
        name=prefix + ".latent_attention_batch",
    )
    (emitted,) = ssa.emit_logical_nodes()
    view_out = (
        (attention.attention_tensor_view.value.output.value,)
        if (attention.attention_tensor_view.present
            and attention.attention_tensor_view.value.output.present
            and attention.attention_tensor_view.value.output.value.shape.present)
        else emitted.ports.tensor_outputs
    )
    batched_ports = (
        replace(
            first_node.ports,
            tensor_inputs=emitted.ports.tensor_inputs,
            tensor_outputs=view_out,
            output_layout=emitted.ports.output_layout,
        )
        if unabsorbed
        else replace(
            first_node.ports,
            tensor_outputs=view_out,
            output_layout=emitted.ports.output_layout,
        )
    )
    batched = replace(
        emitted,
        data_deps=batched_deps,
        stream=first_node.stream,
        source_boundary=first_node.source_boundary,
        semantics=first_node.semantics,
        capture=first_node.capture,
        quant=first_node.quant,
        sharding=first_node.sharding,
        ports=batched_ports,
        execution=replace(
            first_node.execution, attention=attention, kernels=_batch_kernel_spans_logical(members),
            lowering=replace(
                first_node.execution.lowering,
                resource_work=_batch_resource_work_logical(members, generic_kv_hbm=float(kv_hbm_read_bytes)),
            ),
        ),
        provenance=first_node.provenance.with_entry("latent_batch_boundary", "generic_single_invocation_private_query_owners"),
    )
    first = next(i for i, node in enumerate(nodes) if node.op_id in ids)
    updated = [node for node in nodes if node.op_id not in ids]
    updated.insert(first, batched)
    new_outputs: list[str] = []
    inserted = False
    for out_id in out_list:
        if out_id in ids:
            if not inserted:
                new_outputs.append(batched.op_id)
                inserted = True
        else:
            new_outputs.append(out_id)
    return tuple(updated), new_outputs


def batch_general_mla_ops_logical(
    nodes: Sequence[LogicalOpNode], outputs: Sequence[str], *, views: Sequence[RequestView],
    prefix: str, runtime: Software | None, policy: AttentionPolicy | None,
) -> tuple[tuple[LogicalOpNode, ...], list[str]]:
    """Combine compatible analytic MLA work into one pure SSA ``LogicalOpNode``."""
    del policy
    out_list = list(outputs)
    if len(out_list) < MIN_BATCH_MEMBERS or raw_eager_requested(runtime):
        return tuple(nodes), out_list
    cfg_fam: JsonValue = fr.lookup_or(runtime.kernels, "families", {}) if runtime else {}
    cfg_rec: JsonValue = fr.lookup_or(runtime.kernels, "recipes", {}) if runtime else {}
    if _has_kernel_binding("attention", cfg_fam):
        return tuple(nodes), out_list
    by_id = {node.op_id: node for node in nodes}
    members = [by_id[out_id] for out_id in out_list if out_id in by_id]
    if (len(members) != len(out_list)
            or any(node.source_boundary or _is_node_recipe_pinned_logical(node, runtime, cfg_rec)
                   for node in members)):
        return tuple(nodes), out_list
    # Dense schedules use batch_ops_logical; sparse analytic work preserves every
    # query and its geometry below, including explicit indexed programs.
    first_role = members[0].role
    if any(node.role != first_role for node in members) or any(
            node.execution.lowering.program_kind.text_or("") == "dense_latent_attention_generic"
            for node in members):
        return tuple(nodes), out_list
    ids = {node.op_id for node in members}
    reqs = tuple({req: None for node in members for req in node.requests})
    deps = tuple({dep: None for node in members for dep in node.data_deps})
    first_node = members[0]
    attentions = tuple(node.execution.attention for node in members)
    native_call = _batch_native_call(attentions)
    if any(attention.attention_contract.present for attention in attentions) and not native_call.present:
        return tuple(nodes), out_list
    sequences = tuple(seq for attention in attentions for seq in attention.sequences)
    member_dims = tuple(_mla_member_dims_logical(node) for node in members)
    total_q = sum(item[0] for item in member_dims)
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
    max_kv = max(item[1] for item in member_dims)
    loc_kv = sum(item[2] for item in member_dims)
    kv_lens = tuple(length for item in attentions for length in item.kv_lens)
    # The global lengths still describe original tokens. A selected,
    # compressed decode reads a per-request union of two local KV banks.
    if (not kv_lens and first_role == "decode"
            and all(item.compress_ratio.value_or(1) > 1 for item in attentions)
            and all(dims[0] == 1 for dims in member_dims)):
        kv_lens = tuple(item[2] for item in member_dims)
    _, _, _, heads, qk_dim, v_dim = member_dims[0]
    attention = replace(
        _extend_attention_view_logical(first_node, total_q),
        query_rows=Slot.of(total_q), physical_query_rows=Slot.of(total_q),
        context_rows=Slot.of(loc_kv),
        attention_batch=Slot.of(len(members)), sequences=sequences, indexed_attention_geometry=geometry,
        logical_pairs=Slot.of(sum(item.logical_pairs.value for item in attentions))
        if all(item.logical_pairs.present for item in attentions) else EMPTY_SLOT,
        local_pairs=local_pairs, attention_score_pairs=EMPTY_SLOT,
        attention_contract=native_call, latent_attention_schedule=EMPTY_SLOT,
        kv_lens=kv_lens,
        selection_index_read_bytes=Slot.of(sum(item.selection_index_read_bytes.value_or(0.0) for item in attentions))
        if geometry.present else EMPTY_SLOT,
        kv_sweeps=Slot.of(sum(item.kv_sweeps.value_or(0) for item in attentions)),
        attention_traffic_plan=plan,
        cert_kv_hbm_read_bytes=Slot.of(sum(item.cert_kv_hbm_read_bytes.value_or(0.0) for item in attentions)),
        sequences_include_query=Slot.of(True),
    )
    out_dt = fr.node_primary_dtype(first_node)
    q_dt = first_node.quant.query_dtype.value_or(out_dt)
    view_kv_dt = (
        attention.attention_tensor_view.value.key.value.dtype
        if (attention.attention_tensor_view.present
            and attention.attention_tensor_view.value.key.present
            and attention.attention_tensor_view.value.key.value.dtype.present)
        else EMPTY_SLOT
    )
    kv_dt = first_node.quant.kv_cache_dtype.value_or(view_kv_dt.value_or(out_dt))
    unabsorbed = attention.unabsorbed_mla_prefill.value_or(False)
    kv_heads = heads if unabsorbed else 1
    ssa = LogicalGraphBuilder(
        layer_idx=first_node.layer_idx, role=first_node.role,
        stage=first_node.stage, requests=reqs,
    )
    q_val = ssa.input("q", (total_q, heads, qk_dim), q_dt)
    k_val = ssa.input("k", (loc_kv, kv_heads, qk_dim), kv_dt)
    v_val = ssa.input("v", (loc_kv, kv_heads, v_dim), kv_dt)
    ssa.attention(
        q_val, k_val, v_val, kind="attention", v_head_dim=v_dim,
        output_dtype=Slot.of(out_dt), return_lse=_node_has_lse(first_node),
        global_kv_rows=Slot.of(max_kv),
        name=prefix + ".latent_attention_batch",
    )
    (emitted,) = ssa.emit_logical_nodes()
    view_out = (
        (attention.attention_tensor_view.value.output.value,)
        if (attention.attention_tensor_view.present
            and attention.attention_tensor_view.value.output.present
            and attention.attention_tensor_view.value.output.value.shape.present)
        else emitted.ports.tensor_outputs
    )
    req_shapes = tuple(
        RequestShapeRecord(view.request_id, (view.q_len, view.context)) for view in views if view.request_id in reqs
    )
    batched_ports = (
        replace(
            first_node.ports,
            tensor_inputs=emitted.ports.tensor_inputs,
            tensor_outputs=view_out,
            output_layout=emitted.ports.output_layout,
            request_shapes=req_shapes,
        )
        if unabsorbed
        else replace(
            first_node.ports,
            tensor_outputs=view_out,
            output_layout=emitted.ports.output_layout,
            request_shapes=req_shapes,
        )
    )
    batched = replace(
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
            first_node.execution, attention=attention, kernels=_batch_kernel_spans_logical(members),
            lowering=replace(
                first_node.execution.lowering,
                resource_work=_batch_resource_work_logical(members),
            ),
        ),
        ports=batched_ports,
    )
    first_idx = next(i for i, node in enumerate(nodes) if node.op_id in ids)
    updated = [node for node in nodes if node.op_id not in ids]
    updated.insert(first_idx, batched)
    return tuple(updated), [batched.op_id]
