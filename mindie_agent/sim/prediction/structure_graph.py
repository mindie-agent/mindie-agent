# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Export shared model and operator structure without executing a cost model.

[Role] Reuse the semantic frontend and implementation expansion for profiling.
[Invariants] Node identities preserve layer/replica instances. Declared tensor
  contracts and software boundaries are not evidence that kernels were observed.
  Every node keeps per-value dtype/layout/quant/attrs, nullable semantic refs and
  separate native candidates/selection; candidates never become executed work.
  Source calls retain their children; unknown logical origins are not invented.
[Timeouts & Locks] One finite target cohort, metadata only; no device or locks.
[Side-Effect Policy] The CLI reads one bounded case and writes requested JSON.
"""
from __future__ import annotations

import contextlib
import json
import math
import sys
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, replace
from hashlib import sha256

from mindie_agent.sim.catalog.implementation_evidence import (
    native_implementation,
    operator_birth_certificate,
    operator_structure,
    region_structure,
)
from mindie_agent.sim.compose.structure_subgraphs import (
    export_subgraphs,
    layer_structure,
    metadata,
    resolve_subgraph_fusion_status,
    subgraph_comparison_scope,
)
from mindie_agent.sim.prediction.native_binding import (
    _POSITIVE_EVIDENCE,
    _bound_state,
    _positive_callable,
    bind_native_call,
    member_physical_view,
)
from mindie_agent.sim.prediction.operators.recipe_book import recipe_book_from_mapping
from mindie_agent.sim.prediction.values.typed import produced_values
from mindie_agent.sim.prediction.values.uses import producer_input_values
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.subgraph_math import attach_subgraph_math

from .structure_physical import node_physical, subgraph_physical

SCHEMA_VERSION = "mindie-model-structure/1"
MAX_CASE_BYTES = 50 * 1024 * 1024
_SOFTWARE_FIELDS = (
    "parallel", "pp_layer_partition", "pipeline_microbatches", "graph_mode",
    "graph_capture_mode", "graph_buckets", "graph_capture_keys",
    "piecewise_capture_keys", "mixed_mode", "splitting_ops", "kv_block_size",
    "moe_recipe", "mc2_chunks", "multistream_overlap_shared_expert",
    "vllm_impl", "vllm_version", "kernel_format", "attention_policy", "routing",
    "tensor_layouts", "final_norm_scope", "lowering_passes",
)
_FAMILY_BLOCKS = {
    "qkv_projection": "attention", "attention": "attention",
    "rotary": "attention", "cache_store": "attention",
    "kv_compress_epilog": "attention", "indexer_quant_cache": "attention",
    "kv_cache_write": "attention",
    "gate_up_projection": "ffn", "down_projection": "ffn", "swiglu": "ffn",
    "grouped_gemm": "ffn", "embedding": "embedding", "logits": "logits",
}


def _is_fully_paired(is_bound, evidence, kernels, unresolved):
    """Complete pairing needs a callable and every declared kernel positive."""
    complete_kernels = (evidence.get("kernels") in _POSITIVE_EVIDENCE and bool(kernels)
                        and all(isinstance(kernel, dict)
                                and kernel.get("evidence") in _POSITIVE_EVIDENCE
                                for kernel in kernels))
    return bool(is_bound and _positive_callable(evidence) and complete_kernels
                and "installed_selected_binary_not_established" not in (unresolved or ()))


def _native_call_coverage(records: list[dict], *, emitted: int) -> dict:
    """Coverage of actual exported nodes; unrecorded emissions stay in the denominator.

    ``records`` are the BIND1 records present on the emitted structure.
    ``emitted`` is the actual emitted node/rank/operator count; when it exceeds
    ``len(records)`` the difference is explicitly unresolved rather than
    silently shrinking the denominator.
    """
    grouped = {}
    for record in records:
        key = (record.get("family"), record.get("source_boundary") or "analytical",
               record.get("recipe") or "-")
        row = grouped.setdefault(key, {
            "family": key[0], "source_boundary": key[1], "recipe": key[2],
            "emitted": 0, "bound": 0, "unresolved": 0,
            "with_entry": 0, "with_source_sha256": 0, "with_kernels": 0,
            "with_core": 0, "fully_paired": 0, "unbound_reasons": {}})
        row["emitted"] += 1
        evidence = record.get("evidence") or {}
        kernels = record.get("kernels")
        is_bound, reasons = _bound_state(
            evidence, (record.get("source") or {}).get("sha256"), record.get("typed"),
            kernels=kernels)
        row["bound" if is_bound else "unresolved"] += 1
        row["fully_paired"] += int(_is_fully_paired(
            is_bound, evidence, kernels, record.get("unresolved")))
        for reason in reasons:
            row["unbound_reasons"][reason] = row["unbound_reasons"].get(reason, 0) + 1
        api = record.get("api") or {}
        row["with_entry"] += int(bool(api.get("entry")))
        row["with_source_sha256"] += int(bool((record.get("source") or {}).get("sha256")))
        row["with_kernels"] += int(bool(record.get("kernels")))
        row["with_core"] += int(record.get("execution_core") is not None)
    if emitted < len(records):
        raise ModelingError("coverage_emitted_below_recorded")
    unrecorded = emitted - len(records)
    bound = sum(row["bound"] for row in grouped.values())
    unresolved_families = [key for key, row in grouped.items() if row["unresolved"]]
    if unrecorded:
        unresolved_families.append(("__unrecorded__", "none", "no_binding_record"))
    return {
        "schema": "mindie-sim/native-call-coverage/1",
        "denominator": {"emitted_operators": emitted,
                        "recorded_bindings": len(records),
                        "unrecorded_emitted": unrecorded,
                        "distinct_source_families": len(grouped)},
        "totals": {
            "bound": bound,
            "unresolved": emitted - bound,
            "with_entry": sum(row["with_entry"] for row in grouped.values()),
            "with_source_sha256": sum(row["with_source_sha256"] for row in grouped.values()),
            "with_kernels": sum(row["with_kernels"] for row in grouped.values()),
            "with_core": sum(row["with_core"] for row in grouped.values()),
            "fully_paired": sum(row["fully_paired"] for row in grouped.values()),
        },
        "by_source_family": [grouped[key] for key in sorted(grouped)],
        "unresolved_source_families": sorted(
            unresolved_families, key=lambda key: tuple(str(value) for value in key)),
        "non_claims": ["actual_exported_nodes_only", "no_catalogue_counted_as_coverage"],
    }


def _intern_tree(value):
    """Intern decoded strings without changing mapping order or values.

    ``json.loads(json.dumps(...))`` creates a distinct ``str`` for every key
    and value occurrence.  A decode report repeats the same small vocabulary
    across tens of thousands of nodes, so retaining those duplicates dominates
    the report footprint.  Interning is identity-only: equality, hashing, JSON
    encoding and insertion order are unchanged.
    """
    match value:
        case str():
            return sys.intern(value)
        case dict():
            items = [
                (sys.intern(key) if isinstance(key, str) else key, _intern_tree(item))
                for key, item in value.items()
            ]
            value.clear()
            value.update(items)
            return value
        case list():
            for index, item in enumerate(value):
                value[index] = _intern_tree(item)
            return value
        case tuple():
            return tuple(_intern_tree(item) for item in value)
        case _:
            return value


def _json_value(value):
    t = type(value)
    if t is str:
        return sys.intern(value)
    if value is None or t is int or t is bool:
        return value
    if t is float:
        if not math.isfinite(value):
            raise ValueError("Out of range float values are not JSON compliant")
        return value
    if t is list or t is tuple:
        return [_json_value(item) for item in value]
    if t is dict:
        out = {}
        for key, item in value.items():
            if type(key) is not str:
                return _intern_tree(json.loads(json.dumps(value, allow_nan=False)))
            out[sys.intern(key)] = _json_value(item)
        return out
    return _intern_tree(json.loads(json.dumps(value, allow_nan=False)))


_NATIVE_EVIDENCE_KEYS = frozenset(("native_call", "native_call_binding", "observed_aliases"))


def _without_native_call_evidence(op):
    """Structural view: derived native-call provenance is not identity."""
    meta = dict(op.metadata)
    semantic = meta.get("semantic_metadata")
    nested = (isinstance(semantic, Mapping)
              and bool(_NATIVE_EVIDENCE_KEYS.intersection(semantic)))
    if not _NATIVE_EVIDENCE_KEYS.intersection(meta) and not nested:
        return op
    for key in _NATIVE_EVIDENCE_KEYS:
        meta.pop(key, None)
    if nested:
        meta["semantic_metadata"] = {
            key: value for key, value in semantic.items()
            if key not in _NATIVE_EVIDENCE_KEYS}
    return replace(op, metadata=tuple(meta.items()))


def _node_id(replica, op_id):
    return f"rank:{replica}/{op_id}"


def _block(op, cert=None):
    meta = metadata(op)
    if meta.get("structure_block"):
        return meta["structure_block"]
    if op.op_id.endswith(".final_norm") or op.recipe == "final_norm":
        return "logits"
    if cert is not None:
        return cert.block
    return _FAMILY_BLOCKS.get(op.family) or operator_birth_certificate(
        op.to_dict(include_work=False)).block


def _semantic_refs(op, replica, *, parent=None, block=None):
    """Nullable semantic relations; none decides whether this node executes."""
    meta = metadata(op)
    refs = []
    if op.layer is not None and op.layer >= 0:
        refs.append({"kind": "layer", "name": str(op.layer),
                     "role": block or "layer"})
    for group in meta.get("structure_subgraph_memberships", ()):
        refs.append({"kind": "subgraph",
                     "name": f"rank:{replica}/subgraph:{group}", "role": "member"})
    for origin in meta.get("fused_origin_scopes", ()):
        if isinstance(origin, dict) and origin.get("layer") is not None:
            refs.append({"kind": "layer", "name": str(origin["layer"]),
                         "role": origin.get("block") or "layer"})
    if parent is not None:
        refs.append({"kind": "operator", "name": parent, "role": "source_call"})
    unique = []
    for ref in refs:
        if ref not in unique:
            unique.append(ref)
    return unique


def _native_tensor_contract(operator):
    family = operator["family"]
    if family == "moe_init_routing":
        from mindie_agent.sim.prediction.operators.moe_routing.family_moe_init import (
            tensor_contract,
        )

        return tensor_contract(operator)
    if family == "dequant_swiglu_quant":
        from mindie_agent.sim.prediction.operators.grouped_moe.family_grouped_quant import (
            tensor_contract as grouped_contract,
        )
        from mindie_agent.sim.prediction.operators.mx_quant_matrix.family_shared_quant import (
            tensor_contract as shared_contract,
        )

        return grouped_contract(operator) or shared_contract(operator)
    return None


def _node(op, replica, *, source_call=None, block=None, role=None, structure=None,
          kernels=None, book=None, geometry=None, shared_call=None, native_sink=None,
          semantic_refs=None, outputs_by_id=None, metadata_by_id=None):
    plan = None
    if geometry is not None and op.source_boundary != "call":
        # Source planners own physical declarations. Preparing a plan does not
        # start its program, consult timings, or resolve captured ABI identity.
        op, plan = book.prepare(op, geometry)
    node_id = _node_id(replica, op.op_id)
    full_operator = op.to_dict(include_work=False)
    structural_op = _without_native_call_evidence(op)
    operator = full_operator if structural_op is op else structural_op.to_dict(include_work=False)
    from mindie_agent.sim.schema.structure_contracts import comparison_scope, predicted_contract
    contract = predicted_contract(operator, native_tensor_contract=_native_tensor_contract(operator))
    outputs_by_id = {} if outputs_by_id is None else outputs_by_id
    metadata_by_id = {} if metadata_by_id is None else metadata_by_id
    try:
        produced = tuple(produced_values(op))
    except (KeyError, ValueError, TypeError):
        # A producer helper may refuse an unsupported declaration.  The
        # declared contract/audit remains authoritative; this is not a value
        # extraction path and must not hide a malformed T11 layout.
        produced = ()
    producer_inputs = ()
    if outputs_by_id and op.family in {"swiglu", "dequant_swiglu_quant"}:
        with contextlib.suppress(KeyError, ValueError, TypeError):
            producer_inputs = producer_input_values(op, outputs_by_id=outputs_by_id)
    structure_record = operator_structure(
        full_operator, contract, semantic_refs=semantic_refs, owner_id=node_id,
        context={"op": op, "outputs_by_id": outputs_by_id,
                 "metadata_by_id": metadata_by_id, "produced": produced, "producer_inputs": producer_inputs})
    outputs_by_id[op.op_id] = tuple(structure_record["values"]["outputs"])
    metadata_by_id[op.op_id] = dict(op.metadata)
    meta = dict(op.metadata)
    semantic = meta.get("semantic_metadata", {})
    binding = None
    if native_sink is not None or any(
        k in meta for k in (
            "native_call", "native_call_binding", "native_api",
            "aclnn_symbol", "execution_core", "invocation_class",
        )
    ):
        if shared_call is not None:
            # A fused member keeps the parent call identity and forwards only its
            # own existing plan work as a view; it never becomes a second charge.
            binding = member_physical_view(shared_call, plan, op if plan is not None else None)
        else:
            binding = bind_native_call(op, contract=contract, plan=plan,
                                       prepared=op if plan is not None else None)

    cert = structure_record["birth_certificate"]
    resolved_block = block if block is not None else _block(op, cert)
    payload = {
        "node_id": node_id,
        "op_id": op.op_id,
        "replica": replica,
        "layer": op.layer,
        "stage": op.stage,
        "block": resolved_block,
        "submodule": cert.submodule,
        "backend_stack": cert.backend_stack,
        "readiness": cert.readiness,
        "source_ref": cert.source_ref,
        "role": role if role is not None else metadata(op).get("structure_role"),
        "structure": structure or {},
        "family": op.family,
        "phase": op.phase,
        "recipe": op.recipe,
        "deps": [_node_id(replica, dep) for dep in op.deps],
        "operator": operator,
        "contract": contract,
        "values": structure_record["values"],
        "semantic_refs": structure_record["semantic_refs"],
        "native_candidates": structure_record["native_candidates"],
        "native_execution": structure_record["native_execution"],
        "representation_gaps": structure_record["gaps"],
        "implementation": native_implementation(operator, contract) or {},
        **node_physical(structural_op, recipe_bindings=kernels, book=book),
        "physical_work_basis": ("prepared_source_plan" if geometry is not None else
                                "source_declaration_without_resource_geometry")
                               if op.source_boundary == "kernel" else "operator_declaration",
        "contract_scope": comparison_scope(operator),
        "boundary": op.source_boundary or "semantic",
        "lineage": {
            "source_call_id": source_call,
            "fused_from": meta.get("fused_from", semantic.get("fused_from")),
            "semantic_recipe": meta.get("semantic_recipe"),
            **(
                {"absorbed_source_ops": list(meta.get("absorbed_source_ops") or semantic.get("absorbed_source_ops"))}
                if (meta.get("absorbed_source_ops") or semantic.get("absorbed_source_ops"))
                else {}
            ),
        },
    }
    if binding is not None and native_sink is not None:
        # BIND1 evidence travels beside the node identity, not inside the
        # structural content hash: it is derived provenance, not structure.
        native_sink.append({"node_id": node_id, **binding.to_dict()})
    return _json_value(payload)


def _export_resource_operators(resource_graphs, resource_geometries, subgraphs, by_id, kernels, book):
    """Project selected resource boundaries and their covered semantic nodes."""
    if resource_graphs is None:
        return []
    resource_operators = []
    groups = {group["subgraph_id"]: group for group in subgraphs}
    subgraph_member_sets = {id(other): set(other["node_ids"]) for other in subgraphs}
    subgraphs_by_first_member = defaultdict(list)
    for other in subgraphs:
        if other["node_ids"]:
            subgraphs_by_first_member[other["node_ids"][0]].append(other)
    for replica, operators in sorted(resource_graphs.items()):
        outputs_by_id, metadata_by_id = {}, {}
        for op in operators:
            meta = dict(op.metadata)
            if "fusion_group_key" not in meta or not isinstance(meta.get("fusion_boundary"), Mapping):
                continue
            key = f"rank:{replica}/subgraph:{meta['fusion_group_key']}"
            group = groups[key]
            resource = _node(op, replica, block=group["block"], role=group["role"],
                             structure=group["structure"], kernels=kernels, book=book,
                             geometry=resource_geometries.get((replica, op.stage)),
                             semantic_refs=group["semantic_refs"],
                             outputs_by_id=outputs_by_id,
                             metadata_by_id=metadata_by_id)
            resource_operators.append(resource)
            boundary = {**meta["fusion_boundary"],
                        "operator_ids": [resource["node_id"]],
                        "kind": "selected_native_fusion"}
            group["resource_boundary"] = boundary
            f_status, f_reason = resolve_subgraph_fusion_status(
                group, [by_id[member_id] for member_id in group["node_ids"]],
                resource_bound=True,
            )
            group["fusion_status"] = f_status
            group["fusion_reason"] = f_reason
            group.update({field: resource[field]
                          for field in ("physical_work", "physical_signature")})
            group["contract_scope"] = subgraph_comparison_scope(
                group["role"], [by_id[key] for key in group["node_ids"]], resource=resource)
            # The region owns one physical boundary.  A native name is a
            # correspondence; only a selection fact may mark it chosen.
            candidates = [dict(candidate)
                          for candidate in resource["native_candidates"]]
            selected = (resource["native_execution"] or {}).get("selected")
            selected_candidate = None
            if selected and selected.get("native"):
                selected_candidate = next(
                    (candidate for candidate in candidates
                     if candidate["native"] == selected["native"]), None)
                if selected_candidate is not None:
                    selected_candidate.update(selected=True,
                                              status="selected_declared")
                fusion_execution = {
                    "kind": "selected_native_fusion",
                    "selection_state": "selected_declared",
                    "selected": {
                        **selected,
                        "candidate_id": (selected_candidate or {}).get(
                            "candidate_id")},
                    "observed": False,
                    "reason": "one selected region boundary covers every semantic member",
                }
            elif selected:
                fusion_execution = {
                    "kind": "selected_native_fusion_boundary",
                    "selection_state": "selected_declared",
                    "selected": {**selected, "candidate_id": None},
                    "observed": False,
                    "reason": "a plan is selected but its native API is not unique",
                }
            else:
                fusion_execution = {
                    "kind": "selected_native_fusion_boundary",
                    "selection_state": ("multiple_compatible_unselected"
                                        if candidates else "unresolved"),
                    "selected": None,
                    "observed": False,
                    "reason": "fusion boundary is replaced but no native API is selected",
                }
            group["native_candidates"] = candidates
            group["native_execution"] = fusion_execution
            region_gaps = list(group.get("representation_gaps") or ())
            if selected and selected.get("native") and selected_candidate is None:
                region_gaps.append({
                    "code": "selected_native_not_in_candidates",
                    "detail": {"selected": selected["native"]}})
            group["representation_gaps"] = region_gaps
            members = set(group["node_ids"])
            internal = {"kind": "internal_to_selected_native_fusion",
                        "subgraph_id": key, "operator_ids": [resource["node_id"]]}
            covered = {
                "kind": "covered_by_fused_region",
                "selection_state": "covered",
                "selected": None,
                "observed": False,
                "region": key,
                "reason": "member work belongs to the region's selected native boundary",
            }
            for member in members:
                by_id[member].update(event_matchable=False, resource_boundary=internal,
                                     native_execution=covered)
                nested = (
                    other for other in subgraphs_by_first_member.get(member, ())
                    if other is not group and subgraph_member_sets[id(other)] <= members
                )
                for other in nested:
                    other.update(event_matchable=False, resource_boundary=internal,
                                 native_execution=covered)
    return resource_operators


def _annotate_subgraphs(subgraphs, by_id):
    for group in subgraphs:
        group.update(subgraph_physical(by_id, group))
        member_refs = [
            {"kind": "operator", "name": key, "role": by_id[key]["family"]}
            for key in group["node_ids"]
        ]
        group["semantic_refs"] = member_refs or None
        group.update(region_structure(
            group.get("implementation") or {}, region_id=group["subgraph_id"],
            semantic_refs=member_refs,
        ))
        group.setdefault("representation_gaps", [])


def build_structure_graph(ops, *, model, execution, kernels=None, source=None,
                        expand_calls=True, resource_graphs=None, resource_geometries=None,
                        native_evidence=False):
    """Export a declared OpSpec DAG without a hardware Case or timing execution.

    A sequence selects replica 0; a mapping supplies explicit replica -> DAG.
    ``model`` and ``execution`` contain structural declarations, never observed
    timings. Execution must declare the common ``phase``; placement scopes are
    caller declarations rather than assumptions about physical capture ranks.
    ``kernels`` uses the existing RecipeBook mapping for source-call expansion.
    ``resource_graphs`` is the same declaration after resource fusion, retaining
    semantic nodes while exposing their selected executable boundaries.
    ``resource_geometries`` optionally maps (replica, stage) to declared Geometry
    for source-kernel planning. It contains ownership/capacity, not resource rates.
    Caller ``source`` is provenance excluded from the content hash.
    ``native_evidence=True`` attaches derived ``native_calls`` and
    ``native_call_coverage`` beside the identity. It is opt-in because released
    consumers (profiler <= 0.5.11) verify ``graph_id`` over every top-level key
    except ``graph_id``/``source``; the default report stays verifiable by them.
    """
    graphs = ops if isinstance(ops, Mapping) else {0: ops}
    graphs = {replica: tuple(operators) for replica, operators in graphs.items()}
    phase = execution["phase"]
    allowed_phases = {phase}
    if phase == "mixed":
        allowed_phases.update({"prefill", "decode"})
    if phase in {"prefill", "decode", "mixed"}:
        allowed_phases.add("idle")
    if "decode" in allowed_phases:
        allowed_phases.add("draft")
    if "prefill" in allowed_phases and execution.get("draft_prepare", False):
        allowed_phases.update({"draft", "draft_prefill"})
    book = recipe_book_from_mapping(kernels or {})
    resource_geometries = resource_geometries or {}
    nodes, source_calls = [], []
    native_calls = [] if native_evidence else None
    declarations, entry_dependencies, memberships = {}, defaultdict(set), defaultdict(set)
    for replica, operators in sorted(graphs.items()):
        outputs_by_id, metadata_by_id = {}, {}
        for op in operators:
            if op.phase not in allowed_phases:
                raise ValueError(f"structure_phase_mismatch:{op.op_id}:{op.phase}:{phase}")
            expanded = book.expand((op,)) if expand_calls else (op,)
            meta = metadata(op)
            for group in meta.get("structure_subgraph_entries", ()):
                entry_dependencies[replica, group].update(
                    _node_id(replica, dep) for dep in op.deps)
            for declaration in meta.get("structure_subgraphs", ()):
                key = replica, declaration["key"]
                if key in declarations and declarations[key] != declaration:
                    raise ValueError(f"structure_subgraph_conflicting_declaration:{key}")
                declarations[key] = declaration
            for group in meta.get("structure_subgraph_memberships", ()):
                memberships[replica, group].update(_node_id(replica, child.op_id) for child in expanded)
            is_expanded = op.source_boundary == "call" and expand_calls
            parent = _node_id(replica, op.op_id) if is_expanded else None
            # Fused-call children share one call_id and timing owner.
            call_binding = None
            if is_expanded and (native_evidence or any(k in meta for k in (
                "native_call", "native_call_binding", "native_api",
                "aclnn_symbol", "execution_core", "invocation_class",
            ))):
                call_binding = bind_native_call(op, children=expanded)
            if is_expanded:
                source_calls.append(_json_value({
                    "node_id": parent,
                    "operator": _without_native_call_evidence(op).to_dict(include_work=False),
                    "children": [_node_id(replica, child.op_id)
                                 for child in expanded if child.op_id != op.op_id],
                }))
            nodes.extend(_node(child, replica, source_call=parent, block=_block(op),
                               role=meta.get("structure_role"),
                               structure=layer_structure(model, op.layer, op=op, execution=execution),
                               kernels=kernels, book=book,
                               geometry=resource_geometries.get((replica, child.stage)),
                               shared_call=(None if child.family == "barrier" else call_binding),
                               native_sink=native_calls, outputs_by_id=outputs_by_id,
                               metadata_by_id=metadata_by_id,
                               semantic_refs=_semantic_refs(child, replica, parent=parent, block=_block(op)))
                         for child in expanded)
    ids = {node["node_id"] for node in nodes}
    if len(ids) != len(nodes):
        raise ValueError("structure_duplicate_node_id")
    external = {dep for node in nodes for dep in node["deps"] if dep not in ids}
    subgraphs = export_subgraphs(nodes, declarations, memberships, entry_dependencies)
    by_id = {node["node_id"]: node for node in nodes}
    _annotate_subgraphs(subgraphs, by_id)
    resource_operators = _export_resource_operators(
        resource_graphs, resource_geometries, subgraphs, by_id, kernels, book)
    # Normalize each owned record to avoid holding a second DAG during serialization.
    payload = {
        "schema_version": SCHEMA_VERSION,
        "model": _json_value(model),
        "execution": _json_value({
            **execution, "expand_calls": expand_calls,
            "replicas": sorted(graphs),
            "kernel_bindings": kernels or {},
        }),
        "nodes": nodes,
        "source_calls": source_calls,
        "subgraphs": [_json_value(group) for group in subgraphs],
        "resource_operators": resource_operators,
        "external_inputs": sorted(external),
    }
    # Include structural math and hints in the verifiable graph identity.
    attach_subgraph_math(payload)
    from mindie_agent.sim.prediction.network.unmodeled_gate import HINT_KEYS, structure_hints
    all_ops = tuple(op for operators in graphs.values() for op in operators)
    hints = structure_hints(all_ops, {"model": model})
    if hints:
        payload[HINT_KEYS] = [dict(hint) for hint in hints]
    digest_hex = sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()
    report = {
        **payload,
        "graph_id": "sha256:" + digest_hex,
        "source": _json_value(source),
    }
    if native_evidence:
        # Derived invocation evidence stays outside the hash with caller provenance.
        report["native_calls"] = _json_value(native_calls)
        report["native_call_coverage"] = _json_value(
            _native_call_coverage(native_calls, emitted=len(nodes)))
    return report


def structure_inputs_from_graphs(
    case, graphs, *, physical_graphs, phase, tokens, context=0, sequences=1,
    scope="model", source=None, expand_calls=True, apply_body_defaults=True,
    replicas=None, draft_prepare=False,
    media_tokens_per_sequence=None,
):
    """Build ``build_structure_graph`` inputs from already-lowered cohort graphs."""
    from mindie_agent.sim.prediction.body_defaults import TargetGraphSet, consume_target_declaration
    case = consume_target_declaration(case, graphs)
    cohort_replicas = sorted(graphs)
    selection = graphs.default_selection if isinstance(graphs, TargetGraphSet) else None
    projection = {}
    if replicas is not None:
        chosen = sorted(set(replicas))
        if not chosen or any(type(r) is not int or r not in graphs for r in chosen):
            raise ValueError("structure_replica_projection_requires_cohort_members")
        projection = {
            "cohort_replicas": cohort_replicas,
            "replica_projection": {
                "selected": chosen,
                "basis": "serialization_only_after_full_cohort_traffic_binding",
            },
        }
        graphs = {replica: graphs[replica] for replica in chosen}
    from mindie_agent.sim.prediction.mechanism import Geometry

    physical_graphs = {replica: physical_graphs[replica] for replica in graphs}
    geometries = {}
    parallel = case.runtime.parallel
    width = parallel.tp * parallel.pcp
    for replica, operators in graphs.items():
        for op in (*operators, *physical_graphs[replica]):
            if op.plan_required or "fusion_group_key" in dict(op.metadata):
                key = replica, op.stage
                if key not in geometries:
                    start = (replica * parallel.pp + op.stage) * width
                    geometries[key] = Geometry.from_devices(
                        case.machine.dies[start:start + width],
                        links=case.machine.links,
                        transfer_channels=case.machine.transfer_channels,
                    )
    software = case.runtime.to_dict()
    selected = {key: software[key] for key in _SOFTWARE_FIELDS if key in software}
    selected["kernels"] = case.runtime.kernels
    return graphs, dict(
        model=case.model.to_dict(), source=source,
        kernels=case.runtime.kernels, expand_calls=expand_calls,
        resource_graphs=physical_graphs, resource_geometries=geometries,
        execution={
            "phase": phase, "tokens": tokens, "context": context,
            "sequences": sequences, "scope": scope, "software": selected,
            **({"media_tokens_per_sequence": int(media_tokens_per_sequence)} if media_tokens_per_sequence is not None else {}),
            **({"draft_prepare": True} if draft_prepare else {}),
            **({"apply_body_defaults": apply_body_defaults,
                "default_mechanisms": selection} if scope == "body" else {}),
            **projection,
            "replica_scope": "first_independent_dp_cohort",
            "replica_axis": "data_parallel",
            "shard_scope": "representative_tp_pcp_shard",
            "stage_scope": "all_pipeline_stages",
            **({"resource_geometry": {
                f"replica:{replica}/stage:{stage}": {
                    key: field for key, field in asdict(value).items()
                    if key not in {"rates", "compute_peaks", "compute_arch", "datapath"}
                }
                for (replica, stage), value in geometries.items()}}
               if geometries else {}),
        },
    )
