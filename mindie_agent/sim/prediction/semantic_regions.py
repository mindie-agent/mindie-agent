# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Semantic region construction, acyclic reattachment, and boundary port projection.

[Role] Build and reattach single-source ``SemanticRegion`` partitions and typed
  ``PortSet`` boundary metadata on pure SSA ``LogicalOpNode`` graphs.
[Invariants] Operates exclusively on pure SSA ``LogicalOpNode`` graphs without
  recomputing FLOPs or bytes.
[Timeouts & Locks] Finite graph traversals; no locks or I/O.
[Side-Effect Policy] Returns immutable region and port records.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import Literal, TypedDict, TypeGuard

from mindie_agent.sim.catalog.projection_roles import linear_parameter_metadata
from mindie_agent.sim.ir.bindings import OpFamilyId, domain_id_text
from mindie_agent.sim.ir.domain_types import ParameterSelectorId
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.fusion_regions import lookup_or
from mindie_agent.sim.prediction.sharding.ports_geometry import (
    LOGITS_LINEAR_ROLES as _LOGITS_LINEAR_ROLES,
)
from mindie_agent.sim.prediction.sharding.ports_geometry import (
    LOGITS_PORT as _LOGITS_PORT,
)
from mindie_agent.sim.prediction.sharding.ports_geometry import (
    PACKED_SIBLING_FAMILIES as _PACKED_SIBLING_FAMILIES,
)
from mindie_agent.sim.prediction.sharding.ports_geometry import (
    PAIR_LEN as _PAIR_LEN,
)
from mindie_agent.sim.prediction.sharding.ports_geometry import (
    SIBLING_PROJECTION_FAMILIES as _SIBLING_PROJECTION_FAMILIES,
)
from mindie_agent.sim.prediction.sharding.ports_geometry import (
    ScopeKind as _Scope,
)
from mindie_agent.sim.prediction.sharding.ports_geometry import (
    is_collective_node as _is_collective_node,
)
from mindie_agent.sim.prediction.sharding.ports_geometry import (
    node_declared_wire_bytes as _node_declared_wire_bytes,
)
from mindie_agent.sim.prediction.sharding.ports_geometry import (
    node_family as _node_family,
)
from mindie_agent.sim.prediction.sharding.ports_geometry import (
    node_scope as _node_scope,
)
from mindie_agent.sim.prediction.sharding.ports_projection import (
    reshard_for_collective_node_logical as _reshard_for_collective_node_logical,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec, ReshardAction
from mindie_agent.sim.schema.stack_contracts import CacheStateABI, RuntimeQuantPlan
from mindie_agent.sim.schema.subgraphs import (
    EventPortSpec,
    PortSet,
    SemanticRegion,
    SemanticRegionKind,
    StatePortSpec,
    StateSlotKind,
    StateSlotRef,
    TensorPortSpec,
)

SERVICE_FAMILIES = frozenset({"sampling", "acceptance", "token_commit"})
_TRIGGERS: Mapping[str, str] = MappingProxyType({
    "sampling": "per_invocation",
    "acceptance": "per_invocation_when_proposals",
    "token_commit": "per_request_per_invocation",
})
_NO_TENSOR_OUT_FAMILIES = frozenset({"barrier", "sampling", "acceptance", "token_commit"})
_PARAM_TAG_EXEMPT_FAMILIES = frozenset({"embedding", "logits", "lm_head", "engram_gather"})
_SPEC_CONTROL_FAMILIES = frozenset({"acceptance", "token_commit", "recover_ssm"})
_SPEC_COMMIT_STAGES = frozenset({"commit_intent", "commit", "state_publish", "plan", "conv_compact"})
_MOE_SIGNAL_FAMILIES = frozenset({"router", "topk", "routing", "grouped_gemm", "moe", "moe_init_routing", "mc2_protocol"})
_FUSED_MOE_MATRIX_VARIANTS = frozenset({"grouped_swiglu_quant", "dequant_swiglu_quant", "dual_batch_moe"})
_LINEAR_ATTN_FAMILIES = frozenset({
    "gdn", "gdn_gating", "gdn_output", "gdn_prepare", "gdn_state", "kda", "causal_conv",
    "causal_conv1d", "causal_conv1d_fn", "short_convolution", "conv_state_copy",
    "recurrent_local", "recurrent_output", "recurrent_scan", "recurrent_vector",
    "triangular_solve", "norm_gate", "state_gather", "state_scatter", "state_transfer",
})
_LATENT_ATTN_FAMILIES = frozenset({
    "mla", "dsa", "indexer", "lightning_indexer", "pooled_indexer",
    "index_pool", "index_projection", "indexer_slot_manage", "key_pool",
})
_SOFTMAX_ATTN_FAMILIES = frozenset({
    "attention", "compressed_attention", "attention_qk", "attention_pv", "attention_softmax",
    "attention_merge", "attention_metadata", "rotary", "cache_store", "cache_load",
    "cache_transfer", "kv_cache_write", "kv_offload_d2h", "kv_offload_h2d",
    "dcp_logsumexp_attention_update", "qkv_preprocess",
})
_LINEAR_PROJ_FAMILIES = frozenset({
    "qkv_projection", "gate_up_projection", "gate_projection", "o_projection",
    "output_projection", "down_projection", "projection", "gemm", "mxfp4_weight_supply",
})
_NORM_RESIDUAL_FAMILIES = frozenset({"rmsnorm", "layernorm", "rmsnorm_quant", "add_rmsnorm_quant", "mhc", "attn_res_prefix"})
_ENGRAM_STATE_ROLES = frozenset({"engram_table", "ple_conv_state"})
_INDEX_STATE_ROLES = frozenset({"index_k", "index_scale", "index_tail"})
_MLA_STATE_ROLES = frozenset({"mla_latent", "mla_rotary"})
_SWA_STATE_ROLES = frozenset({"window_kv", "compressed_kv"})
_KV_STATE_ROLES = frozenset({"kv_k", "kv_v", "kv_combined"})
_RECOVER_STATE_ROLES = frozenset({"recurrent_checkpoint", "replay_record"})
_SLOT_PREFERRED_REGIONS: Mapping[StateSlotKind, tuple[SemanticRegionKind, ...]] = MappingProxyType({
    "engram_ple_table": ("embedding_table", "norm_residual", "softmax_attention", "latent_attention", "linear_attention"),
    "standard_kv": ("softmax_attention", "latent_attention", "linear_projection"),
    "swa_window": ("softmax_attention", "latent_attention", "linear_projection"),
    "mla_latent_rope": ("latent_attention", "softmax_attention", "linear_projection"),
    "dsa_sparse_index": ("latent_attention", "softmax_attention", "linear_projection"),
    "linear_conv_recurrent": ("linear_attention", "softmax_attention", "linear_projection"),
    "recover_ssm_ring": ("speculative_control", "linear_attention", "softmax_attention"),
    "stateless_dit": ("dit_denoise", "softmax_attention", "linear_projection"),
})


def _slots_from_cache_abi(abi: CacheStateABI) -> tuple[StateSlotRef, ...]:
    role = abi.component_role
    if role in _ENGRAM_STATE_ROLES:
        return (StateSlotRef(abi.producer_key, "engram_ple_table", abi.scope, abi.native_layer, abi.producer_key, "read"),)
    if role in _INDEX_STATE_ROLES:
        return (StateSlotRef(abi.producer_key, "dsa_sparse_index", abi.scope, abi.native_layer, abi.producer_key, "read_write"),)
    if role in _MLA_STATE_ROLES:
        return (StateSlotRef(abi.producer_key, "mla_latent_rope", abi.scope, abi.native_layer, abi.producer_key, "read_write"),)
    if role in _SWA_STATE_ROLES or (role in _KV_STATE_ROLES and (abi.window.present or abi.compression_ratio > 1)):
        return (StateSlotRef(abi.producer_key, "swa_window", abi.scope, abi.native_layer, abi.producer_key, "read_write"),)
    if role in _KV_STATE_ROLES:
        return (StateSlotRef(abi.producer_key, "standard_kv", abi.scope, abi.native_layer, abi.producer_key, "read_write"),)
    depth = max(1, int(abi.rollback_slots if abi.rollback_slots else (abi.checkpoint_slots if abi.checkpoint_slots else 1)))
    if role in _RECOVER_STATE_ROLES:
        return (StateSlotRef(abi.producer_key, "recover_ssm_ring", abi.scope, abi.native_layer, abi.producer_key, "commit", depth),)
    slots = [StateSlotRef(abi.producer_key, "linear_conv_recurrent", abi.scope, abi.native_layer, abi.producer_key, "read_write")]
    if abi.rollback_slots > 0 or abi.checkpoint_slots > 0 or any(p.plane_id == "replay_records" for p in abi.planes):
        slots.append(StateSlotRef(f"{abi.producer_key}.recover_ssm", "recover_ssm_ring", abi.scope, abi.native_layer, abi.producer_key, "commit", depth))
    return tuple(slots)


def _has_logits_semantics(node: LogicalOpNode) -> bool:
    return bool(
        node.execution.lowering.structure_block.text_or("") == "head"
        or node.execution.token_work.vocab_size.present
        or node.logical_attrs.vocab_size.present
        or domain_id_text(node.execution.lowering.linear_role) in _LOGITS_LINEAR_ROLES
        or domain_id_text(node.logical_attrs.linear_role) in _LOGITS_LINEAR_ROLES
        or domain_id_text(node.logical_attrs.projection_role) in _LOGITS_LINEAR_ROLES
        or domain_id_text(node.execution.lowering.semantic_family) in _LOGITS_LINEAR_ROLES
        or node.ports.primary_output == Slot.of(_LOGITS_PORT)
        or _node_family(node) in {"logits", "lm_head"}
    )


def _derive_logits_collective_ids(nodes: Sequence[LogicalOpNode]) -> frozenset[str]:
    by_id = {node.op_id: node for node in nodes if node.layer_idx < 0}
    if not by_id:
        return frozenset()
    users: dict[str, list[str]] = {}
    for node in by_id.values():
        for dep in node.data_deps:
            if dep in by_id:
                users.setdefault(dep, []).append(node.op_id)
    logits_roots = [node.op_id for node in by_id.values() if _has_logits_semantics(node)]
    linked: set[str] = set()
    for root in logits_roots:
        rnode = by_id[root]
        for dep in rnode.data_deps:
            if (dnode := by_id.get(dep)) is not None and _is_collective_node(dnode):
                linked.add(dep)
        if root in users:
            for uid in users[root]:
                unode = by_id[uid]
                if _is_collective_node(unode):
                    linked.add(uid)
                    if uid in users:
                        for uid2 in users[uid]:
                            if _is_collective_node(by_id[uid2]):
                                linked.add(uid2)
    return frozenset(linked)


def _tag_parameter_node_logical(node: LogicalOpNode, *, scope: str = "body", category: str = "") -> LogicalOpNode:
    lowering, token_work = node.execution.lowering, node.execution.token_work
    if lowering.linear_role.present and token_work.parameter_id.present:
        return node
    fam = _node_family(node)
    if not category and not node.quant.packed_weight_bytes.value_or(0) and fam not in _PARAM_TAG_EXEMPT_FAMILIES:
        return node
    if not category and node.execution.matrix.present:
        category = domain_id_text(node.execution.matrix.value.quant_category)
    if not category:
        category = domain_id_text(lowering.linear_role) or domain_id_text(node.logical_attrs.linear_role)
    default_scope: _Scope = (
        "draft" if scope == "draft"
        else ("vision" if scope == "vision" else ("diffusion" if scope == "diffusion" else "target"))
    )
    inferred_scope = _node_scope(node, default_scope=default_scope)
    if inferred_scope in {"draft", "vision", "diffusion"}:
        scope = inferred_scope
    elif category in {"vision", "projector"} or category.startswith("vision."):
        scope = "vision"
    elif category == "dit" or node.role == "denoise" or category.startswith("dit."):
        scope = "diffusion"
    (_, role), (_, parameter) = linear_parameter_metadata(node.op_id, category, layer=node.layer_idx, scope=scope, family=fam)
    return replace(node, execution=replace(
        node.execution,
        lowering=replace(lowering, linear_role=lowering.linear_role if lowering.linear_role.present else Slot.of(OpFamilyId(role))),
        token_work=replace(token_work, parameter_id=token_work.parameter_id if token_work.parameter_id.present else Slot.of(ParameterSelectorId(parameter))),
    ))


def _logical_projection_input_node(node: LogicalOpNode, by_id: Mapping[str, LogicalOpNode]) -> str:
    for dep_id in node.data_deps:
        producer = by_id.get(dep_id)
        if producer is None:
            return dep_id
        pfam = _node_family(producer)
        if pfam == "quantize" and producer.data_deps:
            return producer.data_deps[0]
        if pfam not in _SIBLING_PROJECTION_FAMILIES:
            return dep_id
    return node.data_deps[0] if node.data_deps else ""


def _derive_sibling_group_keys_logical(nodes: Sequence[LogicalOpNode]) -> dict[str, str]:
    by_id = {node.op_id: node for node in nodes}
    buckets: dict[tuple[str, int, int, str, str, str], list[LogicalOpNode]] = {}
    for node in nodes:
        fam = _node_family(node)
        if node.layer_idx < 0 or fam not in _SIBLING_PROJECTION_FAMILIES:
            continue
        lowering = node.execution.lowering
        block = lowering.structure_block.text_or("")
        if lowering.structure_role.text_or("") == "residual" or not block:
            continue
        if not (input_id := _logical_projection_input_node(node, by_id)):
            continue
        op_scope = "draft" if _node_scope(node, default_scope="target") == "draft" else "target"
        ffn_cat = node.execution.moe.ffn_category.text_or("")
        shard_tag = ffn_cat if ffn_cat else ("attn_out" if fam in {"o_projection", "down_projection"} else "col_tp")
        buckets.setdefault((op_scope, int(node.stage), int(node.layer_idx), block, input_id, shard_tag), []).append(node)
    result: dict[str, str] = {}
    for (op_scope, stage, layer, block, input_id, shard_tag), members in buckets.items():
        if len(members) < _PAIR_LEN and not any(_node_family(m) in _PACKED_SIBLING_FAMILIES or bool(m.ports.packed_projection_slices) for m in members):
            continue
        group_key = f"{op_scope}:s{stage}.l{layer}.{block}.{shard_tag}:{input_id}"
        for member in members:
            result[member.op_id] = group_key
    return result


def _layer_context_maps(
    nodes: Sequence[LogicalOpNode], scopes: dict[str, _Scope], quant_plan: RuntimeQuantPlan,
) -> tuple[set[tuple[str, int]], dict[tuple[str, int], str], set[tuple[str, int]], set[tuple[str, int]]]:
    """Collect structural per-layer MoE, attention-kind, Engram/PLE, and RecoverSSM flags."""
    moe_layers: set[tuple[str, int]] = set()
    attn_style: dict[tuple[str, int], str] = {}
    engram_layers: set[tuple[str, int]] = set()
    recover_layers: set[tuple[str, int]] = set()
    for abi in quant_plan.all_cache_abis():
        lkey: tuple[str, int] = (abi.scope, int(abi.native_layer))
        if abi.component_role in _ENGRAM_STATE_ROLES:
            engram_layers.add(lkey)
        elif abi.component_role in _MLA_STATE_ROLES:
            attn_style.setdefault(lkey, "mla")
        elif abi.component_role in _INDEX_STATE_ROLES:
            prev = lookup_or(attn_style, lkey, "gqa")
            attn_style[lkey] = "dsa" if prev in {"mla", "dsa"} else prev
        elif abi.component_role in _SWA_STATE_ROLES or (abi.window.present or abi.compression_ratio > 1):
            attn_style.setdefault(lkey, "swa")
        elif abi.component_role == "recurrent_state":
            attn_style.setdefault(lkey, "kda" if "kda" in abi.recipe_abi_id else "gdn")
    for node in nodes:
        if node.layer_idx < 0:
            continue
        fam, lkey = _node_family(node), (scopes[node.op_id], int(node.layer_idx))
        if node.execution.lowering.structure_block.text_or("") == "ffn" and (
            fam in _MOE_SIGNAL_FAMILIES or node.execution.moe.expert_slot_weight_kind.present or node.execution.moe.routing_basis.present
        ):
            moe_layers.add(lkey)
        if fam.startswith("engram_") or node.execution.token_work.table_id.present:
            engram_layers.add(lkey)
        if fam == "recover_ssm" or node.execution.recurrent.recover_ssm.value_or(False):
            recover_layers.add(lkey)
        if fam in _LINEAR_ATTN_FAMILIES:
            is_kda = fam == "kda" or node.execution.recurrent.recurrent_attention_kind.text_or("") == "kda"
            attn_style[lkey] = "kda" if is_kda else lookup_or(attn_style, lkey, "gdn")
        elif fam in _LATENT_ATTN_FAMILIES:
            attn_style[lkey] = "dsa" if fam in {"dsa", "indexer", "lightning_indexer", "pooled_indexer"} else lookup_or(attn_style, lkey, "mla")
        elif fam == "compressed_attention":
            attn_style.setdefault(lkey, "swa")
    return moe_layers, attn_style, engram_layers, recover_layers


def _classify_node_region(
    node: LogicalOpNode, *, op_scope: _Scope, sibling_key: str,
    moe_layers: set[tuple[str, int]], attn_style: dict[tuple[str, int], str], engram_layers: set[tuple[str, int]],
    logits_collective_ids: frozenset[str] = frozenset(),
) -> tuple[SemanticRegionKind, str, str]:
    fam = _node_family(node)
    block, role = node.execution.lowering.structure_block.text_or(""), node.execution.lowering.structure_role.text_or("")
    lkey = (op_scope, int(node.layer_idx))
    style, is_collective = lookup_or(attn_style, lkey, "gqa"), _is_collective_node(node)
    norm_sub = "hyper_connection" if fam == "mhc" else ("attn_residual" if fam == "attn_res_prefix" else "layernorm")
    if op_scope == "vision":
        return ("reshard_collective" if is_collective else "vision_projector", "mm_encoder_projector", "vision")
    if fam in _SPEC_CONTROL_FAMILIES or node.execution.recurrent.operation.text_or("") in _SPEC_COMMIT_STAGES or node.execution.speculation.ngram_speculator.present:
        return "speculative_control", "spec_decode", "spec"
    if op_scope == "diffusion" and node.layer_idx >= 0:
        if is_collective:
            return "reshard_collective", "dit_denoise_block", f"coll:{fam}"
        if sibling_key and fam in _LINEAR_PROJ_FAMILIES and role != "residual":
            return "linear_projection", "dit_denoise_block", sibling_key
        return "dit_denoise", "dit_denoise_block", block if block else "dit"
    if node.layer_idx < 0:
        if is_collective:
            is_logits = _has_logits_semantics(node) or node.op_id in logits_collective_ids
            return "reshard_collective", ("lm_head_sampler" if is_logits else "vocab_parallel_embedding"), f"coll:{fam}"
        if fam == "embedding":
            return "embedding_table", "vocab_parallel_embedding", "embed"
        if fam in {"logits", "sampling", "tensor_select"}:
            return "embedding_table", "lm_head_sampler", "lm_head"
        return "norm_residual", "layernorm", "boundary"
    if fam.startswith("engram_") or node.execution.token_work.table_id.present or (not block and lkey in engram_layers):
        return "embedding_table", "per_layer_embedding", "engram_ple"
    if block == "ffn" and lkey in moe_layers:
        if role == "residual" or fam in _NORM_RESIDUAL_FAMILIES:
            return "norm_residual", norm_sub, "ffn_norm"
        return "moe_block", "routed_experts", "moe"
    if is_collective:
        sub = "mlp" if block == "ffn" else ("kda_linear_attn" if style == "kda" else ("gdn_linear_attn" if style == "gdn" else "gqa_attention"))
        return "reshard_collective", sub, f"coll:{fam}"
    if role == "residual" or fam in _NORM_RESIDUAL_FAMILIES:
        return "norm_residual", norm_sub, block if block else "norm"
    if fam in _LINEAR_ATTN_FAMILIES or (block == "attention" and style in {"gdn", "kda"} and fam not in _LINEAR_PROJ_FAMILIES and fam != "quantize"):
        return "linear_attention", ("kda_linear_attn" if style == "kda" else "gdn_linear_attn"), "linear_attn"
    if fam in _LATENT_ATTN_FAMILIES or (fam in _SOFTMAX_ATTN_FAMILIES and style in {"mla", "dsa"}):
        return "latent_attention", ("dsa_attention" if style == "dsa" else "mla_attention"), "latent_attn"
    if fam in _SOFTMAX_ATTN_FAMILIES:
        return "softmax_attention", ("swa_attention" if style == "swa" else "gqa_attention"), "softmax_attn"
    if fam in _LINEAR_PROJ_FAMILIES:
        sub = "mlp" if block == "ffn" else ("mla_attention" if style in {"mla", "dsa"} else ("kda_linear_attn" if style == "kda" else ("gdn_linear_attn" if style == "gdn" else "gqa_attention")))
        return "linear_projection", sub, sibling_key if sibling_key else f"{block}:{fam}"
    return "norm_residual", ("mlp" if block == "ffn" else "layernorm"), block if block else "elem"


def _topological_nodes(nodes: Sequence[LogicalOpNode]) -> tuple[LogicalOpNode, ...]:
    by_id, seen, already_topo = {node.op_id: node for node in nodes}, set[str](), True
    for node in nodes:
        if any(dep in by_id and dep not in seen for dep in node.data_deps):
            already_topo = False
            break
        seen.add(node.op_id)
    if already_topo:
        return tuple(nodes)
    indeg = {node.op_id: sum(1 for dep in node.data_deps if dep in by_id) for node in nodes}
    succs: dict[str, list[str]] = {node.op_id: [] for node in nodes}
    for node in nodes:
        for dep in node.data_deps:
            if dep in succs:
                succs[dep].append(node.op_id)
    ready, ordered, idx = [node.op_id for node in nodes if indeg[node.op_id] == 0], list[LogicalOpNode](), 0
    while idx < len(ready):
        cur = ready[idx]
        idx += 1
        ordered.append(by_id[cur])
        for nxt in succs[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
    if len(ordered) == len(nodes):
        return tuple(ordered)
    present = {node.op_id for node in ordered}
    return tuple(ordered) + tuple(node for node in nodes if node.op_id not in present)


def _unique_op_ids(op_ids: Iterable[str]) -> tuple[str, ...]:
    return tuple({op_id: None for op_id in op_ids})


def _is_recover_scope(scope: str) -> TypeGuard[Literal["target", "draft"]]:
    return scope in {"target", "draft"}


class _DraftRegion(TypedDict):
    scope: _Scope
    stage: int
    layer: int
    kind: SemanticRegionKind
    subgraph_kind: str
    sibling_group_key: str
    nodes: list[LogicalOpNode]
    state_slots: list[StateSlotRef]


def _attach_state_slots(
    draft_regions: list[_DraftRegion], *, quant_plan: RuntimeQuantPlan,
    stack_id: str, default_scope: _Scope, recover_layers: set[tuple[str, int]],
) -> None:
    """Bind ``StateSlotRef``s 1:1 from ``RuntimeQuantPlan`` or stateless DiT layer states."""
    by_scope_layer: dict[tuple[str, int], list[_DraftRegion]] = {}
    for entry in draft_regions:
        if entry["layer"] >= 0:
            by_scope_layer.setdefault((entry["scope"], entry["layer"]), []).append(entry)
    seen_slot_ids: set[str] = set()

    def _place_slot(slot: StateSlotRef) -> None:
        if slot.slot_id in seen_slot_ids or not (candidates := lookup_or(by_scope_layer, (slot.scope, slot.native_layer), ())):
            return
        preferred = lookup_or(_SLOT_PREFERRED_REGIONS, slot.kind, ())
        target_reg = next((reg for pref in preferred for reg in candidates if reg["kind"] == pref), candidates[0])
        target_reg["state_slots"].append(slot)
        seen_slot_ids.add(slot.slot_id)

    if stack_id == "diffusion-native" or default_scope == "diffusion":
        for reg_scope, layer_idx in sorted(by_scope_layer):
            if reg_scope == "diffusion":
                _place_slot(StateSlotRef(f"diffusion.l{layer_idx}.stateless_dit", "stateless_dit", "diffusion", layer_idx, "", "none", 0))
        return
    for abi in quant_plan.all_cache_abis():
        for slot in _slots_from_cache_abi(abi):
            _place_slot(slot)
    for lkey in sorted(recover_layers):
        slot_scope, layer_idx = lkey
        if not _is_recover_scope(slot_scope):
            continue
        if not any(s.kind == "recover_ssm_ring" for reg in lookup_or(by_scope_layer, lkey, ()) for s in reg["state_slots"]):
            prod_key = f"{slot_scope}.l{layer_idx}.recurrent_state"
            _place_slot(StateSlotRef(f"{prod_key}.recover_ssm", "recover_ssm_ring", slot_scope, layer_idx, prod_key, "commit", 1))


def _region_reshards(
    nodes: Iterable[LogicalOpNode], parallel: ParallelSpec, source_rank: int | None, *, unbound: Iterable[ReshardAction] = (),
) -> tuple[ReshardAction, ...]:
    reshards = list(unbound)
    for node in nodes:
        if _is_collective_node(node) and (action := _reshard_for_collective_node_logical(node, parallel, source_rank=source_rank)) is not None and action.irreducible:
            reshards.append(action)
    return tuple(reshards)


def _node_has_fused_moe_work(node: LogicalOpNode) -> bool:
    work = node.execution.lowering.resource_work
    return (
        node.quant.matrix_epilogue.present
        or (work.present and work.value.total_aiv_ops > 0.0)
        or (node.execution.matrix.present and node.execution.matrix.value.variant.text_or("") in _FUSED_MOE_MATRIX_VARIANTS)
    )


def build_semantic_regions_logical(
    nodes: Sequence[LogicalOpNode], *, parallel: ParallelSpec, quant_plan: RuntimeQuantPlan,
    stack_id: str = "", scope: _Scope = "target", source_rank: int | None = None,
) -> tuple[SemanticRegion, ...]:
    """Project pure SSA ``LogicalOpNode``s into acyclic single-source ``SemanticRegion``s."""
    if not isinstance(quant_plan, RuntimeQuantPlan):
        raise ModelingError(f"semantic_regions_quant_plan_required:{type(quant_plan).__name__}")
    if not nodes:
        return ()
    from mindie_agent.sim.prediction.collectives.moe_transport import (
        derive_moe_phase_op_ids_logical,
    )

    eff_scope: _Scope = "diffusion" if stack_id == "diffusion-native" else scope
    ordered = _topological_nodes(tuple(_tag_parameter_node_logical(node, scope=eff_scope) for node in nodes))
    scopes = {node.op_id: _node_scope(node, default_scope=eff_scope) for node in ordered}
    sibling_keys = _derive_sibling_group_keys_logical(ordered)
    moe_layers, attn_style, engram_layers, recover_layers = _layer_context_maps(ordered, scopes, quant_plan)
    logits_collective_ids = _derive_logits_collective_ids(ordered)
    draft_regions: list[_DraftRegion] = []
    op_to_reg: dict[str, int] = {}
    ancestors: list[set[int]] = []
    latest_by_key: dict[tuple[str, int, int, SemanticRegionKind, str, str], int] = {}
    for node in ordered:
        op_sc, sib_key = scopes[node.op_id], lookup_or(sibling_keys, node.op_id, "")
        kind, sub_kind, gtag = _classify_node_region(
            node, op_scope=op_sc, sibling_key=sib_key, moe_layers=moe_layers, attn_style=attn_style,
            engram_layers=engram_layers, logits_collective_ids=logits_collective_ids,
        )
        pkey = (op_sc, int(node.stage), int(node.layer_idx), kind, sub_kind, gtag)
        dep_regs = {op_to_reg[d] for d in node.data_deps if d in op_to_reg}
        cand = latest_by_key.get(pkey)
        if cand is not None and not any(cand in ancestors[dr] for dr in dep_regs if dr != cand):
            draft_regions[cand]["nodes"].append(node)
            if sib_key and not draft_regions[cand]["sibling_group_key"]:
                draft_regions[cand]["sibling_group_key"] = sib_key
            op_to_reg[node.op_id] = cand
            if added := ({a for dr in dep_regs if dr != cand for a in ancestors[dr]} - ancestors[cand]):
                for anc_set in ancestors:
                    if cand in anc_set:
                        anc_set.update(added)
        else:
            r_idx = len(draft_regions)
            draft_regions.append({
                "scope": op_sc, "stage": max(0, int(node.stage)), "layer": int(node.layer_idx),
                "kind": kind, "subgraph_kind": sub_kind,
                "sibling_group_key": sib_key if kind == "linear_projection" else "",
                "nodes": [node], "state_slots": [],
            })
            op_to_reg[node.op_id] = r_idx
            new_anc = {r_idx}
            for dr in dep_regs:
                new_anc.update(ancestors[dr])
            ancestors.append(new_anc)
            latest_by_key[pkey] = r_idx

    _attach_state_slots(draft_regions, quant_plan=quant_plan, stack_id=stack_id, default_scope=eff_scope, recover_layers=recover_layers)
    all_consumed = {dep for node in ordered for dep in node.data_deps}
    external_consumers = {dep for node in ordered for dep in node.data_deps if dep in op_to_reg and op_to_reg[dep] != op_to_reg[node.op_id]}
    regions: list[SemanticRegion] = []
    for idx, entry in enumerate(draft_regions):
        r_nodes = entry["nodes"]
        op_ids = tuple(node.op_id for node in r_nodes)
        op_id_set = set(op_ids)
        entry_ids = _unique_op_ids(dep for node in r_nodes for dep in node.data_deps if dep not in op_id_set)
        exit_ids = _unique_op_ids(n.op_id for n in r_nodes if n.op_id in external_consumers or n.op_id not in all_consumed) or (op_ids[-1],)
        reshards = _region_reshards(r_nodes, parallel, source_rank)
        if entry["kind"] == "moe_block":
            ep_ids = tuple(n.op_id for n in r_nodes if (w := _node_declared_wire_bytes(n)) is not None and w > 0.0)
            work_ids = tuple(n.op_id for n in r_nodes if _node_has_fused_moe_work(n))
            moe_phases = derive_moe_phase_op_ids_logical(r_nodes, ep_transport_ids=ep_ids, fused_work_ids=work_ids)
        else:
            moe_phases = ()
        layer_tag = f"l{entry['layer']}" if entry["layer"] >= 0 else "boundary"
        regions.append(SemanticRegion(
            region_id=f"{entry['scope']}:s{entry['stage']}.{layer_tag}.{entry['kind']}#{idx}",
            kind=entry["kind"], subgraph_kind=entry["subgraph_kind"], scope=entry["scope"],
            stage=entry["stage"], layer=entry["layer"], op_ids=op_ids, entry_op_ids=entry_ids,
            exit_op_ids=exit_ids, sibling_group_key=entry["sibling_group_key"],
            state_slots=tuple(entry["state_slots"]), irreducible_reshards=reshards, moe_phase_op_ids=moe_phases,
        ))
    return tuple(regions)


def _iter_mask_bits(mask: int) -> list[int]:
    indices: list[int] = []
    while mask:
        lsb = mask & -mask
        indices.append(lsb.bit_length() - 1)
        mask ^= lsb
    return indices


def _reattach_region_reachability(
    ordered: Sequence[LogicalOpNode], succs: Mapping[str, list[str]], op_to_reg: Mapping[str, int], n_regs: int,
) -> tuple[dict[str, int], dict[str, int], list[int]]:
    def _propagate(node_seq: Iterable[LogicalOpNode], neighbors: Mapping[str, Sequence[str]]) -> dict[str, int]:
        masks: dict[str, int] = {}
        for node in node_seq:
            mask = 0
            for nbr in neighbors[node.op_id]:
                if (reg := op_to_reg.get(nbr)) is not None:
                    mask |= 1 << reg
                if nbr_mask := masks.get(nbr):
                    mask |= nbr_mask
            masks[node.op_id] = mask
        return masks

    op_anc = _propagate(ordered, {n.op_id: n.data_deps for n in ordered})
    op_desc = _propagate(reversed(ordered), {n.op_id: succs[n.op_id] for n in ordered})
    reg_preds = [0] * n_regs
    for node in ordered:
        if (r_idx := op_to_reg.get(node.op_id)) is not None:
            reg_preds[r_idx] |= op_anc[node.op_id] & ~(1 << r_idx)
    reg_anc = [0] * n_regs
    for idx in range(n_regs):
        anc_mask = 1 << idx
        frontier = reg_preds[idx] & ~anc_mask
        while frontier:
            anc_mask |= frontier
            next_frontier = 0
            for cur in _iter_mask_bits(frontier):
                if cur < idx:
                    anc_mask |= reg_anc[cur]
                else:
                    next_frontier |= reg_preds[cur]
            frontier = next_frontier & ~anc_mask
        reg_anc[idx] = anc_mask
    return op_anc, op_desc, reg_anc


def _reattach_candidate_regions(
    node: LogicalOpNode, kept_pairs: Sequence[tuple[SemanticRegion, list[str]]], removed_to_kept: Mapping[str, int],
    dep_regs: set[int], succ_regs: set[int], in_regs: int, out_regs: int,
) -> list[int]:
    stage, layer = max(0, int(node.stage)), int(node.layer_idx)
    want_kind: SemanticRegionKind = "reshard_collective" if _is_collective_node(node) else "norm_residual"
    ordered_cands, seen = list[int](), set[int]()

    def _add(idx: int) -> None:
        if 0 <= idx < len(kept_pairs) and idx not in seen:
            seen.add(idx)
            ordered_cands.append(idx)

    for idx in _iter_mask_bits(in_regs & out_regs):
        _add(idx)
    fusion = node.execution.fusion
    boundary = fusion.fusion_boundary if fusion.fusion_boundary.present else fusion.transform_boundary
    for src_id in (boundary.value.replaced_occurrences if boundary.present else fusion.fusion_semantic_ids):
        if src_id in removed_to_kept:
            r_idx = removed_to_kept[src_id]
            if kept_pairs[r_idx][0].stage == stage and kept_pairs[r_idx][0].layer == layer:
                _add(r_idx)
    same_layer = [idx for idx in (*sorted(dep_regs), *sorted(succ_regs)) if kept_pairs[idx][0].stage == stage and kept_pairs[idx][0].layer == layer]
    for idx in same_layer:
        if kept_pairs[idx][0].kind == want_kind:
            _add(idx)
    for idx in same_layer:
        _add(idx)
    for idx in range(len(kept_pairs) - 1, -1, -1):
        if kept_pairs[idx][0].stage == stage and kept_pairs[idx][0].layer == layer:
            _add(idx)
    return ordered_cands


def _can_attach_acyclic(cand: int, in_regs: int, out_regs: int, reg_anc: Sequence[int]) -> bool:
    cand_bit = 1 << cand
    other_in, other_out = in_regs & ~cand_bit, out_regs & ~cand_bit
    if (other_in & other_out) or (reg_anc[cand] & other_out):
        return False
    forbidden = cand_bit | other_out
    return not any(reg_anc[r_in] & forbidden for r_in in _iter_mask_bits(other_in))


def _attach_new_nodes_acyclic(
    kept_pairs: list[tuple[SemanticRegion, list[str]]], op_to_reg: dict[str, int],
    removed_to_kept: Mapping[str, int], ordered: Sequence[LogicalOpNode], new_nodes: Sequence[LogicalOpNode], default_scope: _Scope,
) -> None:
    succs: dict[str, list[str]] = {node.op_id: [] for node in ordered}
    for node in ordered:
        for dep in node.data_deps:
            if dep in succs:
                succs[dep].append(node.op_id)
    op_anc, op_desc, reg_anc = _reattach_region_reachability(ordered, succs, op_to_reg, len(kept_pairs))
    unattached, used_ids = {n.op_id for n in new_nodes}, {reg.region_id for reg, _ in kept_pairs}
    for node in new_nodes:
        in_regs, out_regs = op_anc[node.op_id], op_desc[node.op_id]
        dep_regs = {op_to_reg[d] for d in node.data_deps if d in op_to_reg}
        succ_regs = {op_to_reg[s] for s in succs[node.op_id] if s in op_to_reg}
        chosen = next((c for c in _reattach_candidate_regions(node, kept_pairs, removed_to_kept, dep_regs, succ_regs, in_regs, out_regs) if _can_attach_acyclic(c, in_regs, out_regs, reg_anc)), None)
        if chosen is None:
            chosen = len(kept_pairs)
            r_kind: SemanticRegionKind = "reshard_collective" if _is_collective_node(node) else "norm_residual"
            stage, layer_tag = max(0, int(node.stage)), (f"l{int(node.layer_idx)}" if int(node.layer_idx) >= 0 else "boundary")
            rid = f"{default_scope}:s{stage}.{layer_tag}.{r_kind}#reattach_{chosen}"
            while rid in used_ids:
                rid += "_x"
            used_ids.add(rid)
            kept_pairs.append((SemanticRegion(rid, r_kind, "layernorm", default_scope, stage, int(node.layer_idx), (node.op_id,), (), (node.op_id,)), []))
            reg_anc.append(1 << chosen)
        kept_pairs[chosen][1].append(node.op_id)
        op_to_reg[node.op_id] = chosen
        unattached.discard(node.op_id)
        chosen_bit, chosen_anc = 1 << chosen, reg_anc[chosen]
        for r_in in _iter_mask_bits(in_regs & ~chosen_bit):
            chosen_anc |= reg_anc[r_in]
        reg_anc[chosen] = chosen_anc
        trigger = out_regs | chosen_bit
        for r_idx in range(len(reg_anc)):
            if reg_anc[r_idx] & trigger:
                reg_anc[r_idx] |= chosen_anc
        stack, visited = [nxt for nxt in succs[node.op_id] if nxt in unattached], set[str]()
        while stack:
            cur = stack.pop()
            if cur not in visited:
                visited.add(cur)
                op_anc[cur] |= chosen_bit
                stack.extend(nxt for nxt in succs[cur] if nxt in unattached and nxt not in visited)


def reattach_semantic_regions_logical(
    regions: tuple[SemanticRegion, ...], nodes: Sequence[LogicalOpNode], *,
    parallel: ParallelSpec | None = None, source_rank: int | None = None,
) -> tuple[SemanticRegion, ...]:
    """Keep region ``op_ids``, boundaries, and bound reshards 1:1 grounded on SSA nodes."""
    if not regions:
        return ()
    present, region_ids = {node.op_id for node in nodes}, {oid for r in regions for oid in r.op_ids}
    if region_ids == present:
        if parallel is None:
            return regions
        node_by_id, updated, changed = {node.op_id: node for node in nodes}, list[SemanticRegion](), False
        for reg in regions:
            next_reshards = _region_reshards((node_by_id[oid] for oid in reg.op_ids), parallel, source_rank, unbound=(a for a in reg.irreducible_reshards if not a.op_id))
            changed = changed or next_reshards != reg.irreducible_reshards
            updated.append(replace(reg, irreducible_reshards=next_reshards) if next_reshards != reg.irreducible_reshards else reg)
        return tuple(updated) if changed else regions
    ordered = _topological_nodes(nodes)
    node_by_id = {node.op_id: node for node in ordered}
    order_index = {node.op_id: idx for idx, node in enumerate(ordered)}
    kept_pairs: list[tuple[SemanticRegion, list[str]]] = []
    op_to_reg, removed_to_kept = dict[str, int](), dict[str, int]()
    for reg in regions:
        if not (surviving := [oid for oid in reg.op_ids if oid in present]):
            continue
        r_idx = len(kept_pairs)
        kept_pairs.append((reg, surviving))
        for oid in surviving:
            op_to_reg[oid] = r_idx
        for oid in reg.op_ids:
            if oid not in present:
                removed_to_kept[oid] = r_idx
    if new_nodes := [node for node in ordered if node.op_id not in op_to_reg]:
        _attach_new_nodes_acyclic(kept_pairs, op_to_reg, removed_to_kept, ordered, new_nodes, regions[0].scope)
    all_consumed = {dep for node in ordered for dep in node.data_deps}
    ext_used = {dep for node in ordered for dep in node.data_deps if dep in op_to_reg and op_to_reg[dep] != op_to_reg.get(node.op_id)}
    rebuilt: list[SemanticRegion] = []
    for reg, member_list in kept_pairs:
        surviving_ids = tuple(sorted(_unique_op_ids(member_list), key=order_index.__getitem__))
        s_set = set(surviving_ids)
        entry_ids = _unique_op_ids(dep for oid in surviving_ids for dep in node_by_id[oid].data_deps if dep not in s_set)
        exit_ids = _unique_op_ids(oid for oid in surviving_ids if oid in ext_used or oid not in all_consumed) or (surviving_ids[-1],)
        moe_phases = tuple((phase, matched) for phase, oids in reg.moe_phase_op_ids if (matched := tuple(oid for oid in oids if oid in s_set)))
        reshards = (
            _region_reshards((node_by_id[oid] for oid in surviving_ids), parallel, source_rank, unbound=(a for a in reg.irreducible_reshards if not a.op_id))
            if parallel is not None else tuple(a for a in reg.irreducible_reshards if (not a.op_id) or (a.op_id in s_set))
        )
        rebuilt.append(replace(reg, op_ids=surviving_ids, entry_op_ids=entry_ids, exit_op_ids=exit_ids, irreducible_reshards=reshards, moe_phase_op_ids=moe_phases))
    return tuple(rebuilt)


def ports_for_nodes_logical(nodes: Sequence[LogicalOpNode]) -> PortSet:
    """Derive typed boundary ports natively from a pure SSA ``LogicalOpNode`` sequence."""
    consumed = {dep for node in nodes for dep in node.data_deps}
    tensor_in, tensor_out, state_out, event_in, event_out = (
        list[TensorPortSpec](), list[TensorPortSpec](), list[StatePortSpec](), list[EventPortSpec](), list[EventPortSpec](),
    )
    for node in nodes:
        fam = _node_family(node)
        native_rep = domain_id_text(node.execution.lowering.native_kind)
        representation = native_rep if native_rep else fam
        in_fmt = node.quant.input_format.text_or("")
        act_fmt = node.quant.activation_format.value.value if node.quant.activation_format.present else ""
        in_dt = node.quant.input_dtype.value.value if node.quant.input_dtype.present else ""
        input_dtype = in_fmt if in_fmt else (act_fmt if act_fmt else in_dt)
        out_fmt = node.quant.output_format.text_or("")
        output_dtype = out_fmt if out_fmt else (node.quant.output_dtype.value.value if node.quant.output_dtype.present else "")
        if not node.data_deps:
            if fam != "barrier":
                tensor_in.append(TensorPortSpec(f"input.{node.op_id}", "in", representation, dtype=input_dtype, scope="cohort", readiness="external"))
            event_in.append(EventPortSpec(f"ready.{node.op_id}", "in", "ready", scope="cohort", readiness="external"))
        if node.op_id not in consumed and fam not in _NO_TENSOR_OUT_FAMILIES:
            tensor_out.append(TensorPortSpec(f"output.{node.op_id}", "out", representation, dtype=output_dtype, scope="request", readiness="producer_complete"))
            event_out.append(EventPortSpec(f"complete.{node.op_id}", "out", "complete", scope="request", readiness="producer_complete"))
        if fam == "token_commit":
            event_out.append(EventPortSpec(f"commit.{node.op_id}", "out", "commit", scope="request", readiness="producer_complete"))
        elif fam in {"sampling", "acceptance"}:
            event_out.append(EventPortSpec(("sample." if fam == "sampling" else "accept.") + node.op_id, "out", "complete", scope="request", readiness="producer_complete"))
    if any(_node_family(node) == "token_commit" for node in nodes):
        state_out.append(StatePortSpec("state.token_committed", "out", "token_position", scope="request", readiness="producer_complete"))
    return PortSet(tensor_in=tuple(tensor_in), tensor_out=tuple(tensor_out), state_out=tuple(state_out), event_in=tuple(event_in), event_out=tuple(event_out))


def _program_triggers_logical(nodes: Sequence[LogicalOpNode]) -> tuple[tuple[str, int, str], ...]:
    counts = Counter(_node_family(node) for node in nodes)
    return tuple((family, counts[family], _TRIGGERS[family]) for family in sorted(SERVICE_FAMILIES) if counts[family])

tag_parameter_node_logical = _tag_parameter_node_logical
program_triggers_logical = _program_triggers_logical
