# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Structure physical projections, target selection and indexing.

[Role] Compute node physical metrics, selective target graph exports, and
  indexed structure queries over lowered execution graphs.
[Invariants] Selective target hashes match full-model graph identity.
[Timeouts & Locks] Bounded in-memory graph traversal; no locks.
[Side-Effect Policy] Pure read-only analysis."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from hashlib import sha256

_WORK = ("flops", "hbm_bytes", "mte2_bytes", "mte3_bytes", "vector_ops", "link_bytes")
_ANNOTATIONS = {
    "structure_subgraphs", "structure_subgraph_entries", "structure_subgraph_memberships",
    "input_conversion_subgraphs", "fused_origin_scopes", "source",
    "structure_block", "structure_role", "module_id",
    "fusion_group_key", "fusion_semantic_ids", "fusion_external_outputs",
    "graph_segment",
    "gathered_slice",  # Equal-sized rank slices differ in address, not copy work.
    "ep_rank",  # Rank placement label; uneven slot/work counts stay hashed.
    "norm_gamma_role",  # Role label (attn_norm/ffn_norm); format and bytes stay hashed.
}
_IDENTITY = {"op_id", "deps", "layer", "stage", "requests", "notes"}
_PRODUCER_REFERENCES = {
    "topk_ids_producer", "topk_weights_producer", "payload_producer", "inverse_index_producer",
    "activation_payload_producer", "activation_scale_producer",
}
_OCCURRENCE_PREFIX = re.compile(
    r"(?<![\w.])(?:draft(?:\d+|_prefill)\.)?s\d+\.l\d+(?=\.|$)")


def _signature(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return "sha256:" + sha256(encoded.encode()).hexdigest()


def _scrub_occurrence(value, occurrences):
    match value:
        case str():
            return _OCCURRENCE_PREFIX.sub(
                lambda match: occurrences.setdefault(match[0], f"occ{len(occurrences)}"), value,
            )
        case list() | tuple():
            return [_scrub_occurrence(item, occurrences) for item in value]
        case dict():
            items = sorted(
                value.items(),
                key=lambda pair: (_OCCURRENCE_PREFIX.sub("", pair[0]), pair[0])
                if isinstance(pair[0], str) else ("", str(pair[0])),
            )
            return {
                (_scrub_occurrence(key, occurrences) if isinstance(key, str) else key):
                _scrub_occurrence(item, occurrences) for key, item in items
            }
        case _:
            return value


def _metadata(value, references=None, occurrences=None):
    if not isinstance(value, dict):
        return value
    references = {} if references is None else references
    occurrences = {} if occurrences is None else occurrences
    result = {}
    for key, item in sorted(value.items()):
        if key in _ANNOTATIONS:
            continue
        match item:
            case str() if key in _PRODUCER_REFERENCES:
                # Preserve aliases between repeated-layer inputs without their occurrence IDs.
                item = references.setdefault(item, f"producer:{len(references)}")
            case dict():
                item = _metadata(item, references, occurrences)
            case list() | tuple():
                # Fusion members retain recipe, shape and order under local IDs.
                if key == "fusion_semantic_recipes" and isinstance(item, list):
                    item = [
                        {**entry, "op_id": f"member:{index}"}
                        if isinstance(entry, dict) and "op_id" in entry else entry
                        for index, entry in enumerate(item)
                    ]
                item = [_metadata(elem, references, occurrences) for elem in item]
        result[key] = _scrub_occurrence(item, occurrences)
    return result


@lru_cache(maxsize=16)
def _recipe_book(encoded):
    from mindie_agent.sim.prediction.operators.recipe_book import recipe_book_from_mapping

    return recipe_book_from_mapping(json.loads(encoded))


def _recipe_selection(op, bindings, *, book=None):
    """Unbound semantic labels do not distinguish the fallback resource program."""

    if book is None:
        encoded = json.dumps(bindings, sort_keys=True, separators=(",", ":"), allow_nan=False)
        book = _recipe_book(encoded)
    if op.plan_required or op.recipe in book.recipes:
        return op.recipe, False
    if any({"recipe", "kernel"} & rule.get("match", {}).keys()
           for rule in bindings.get("invocations", ())):
        # Invocation rules can use the semantic recipe as
        # an explicit kernel identity even when resource selection falls back.
        return op.recipe, False
    selected = book.select(op)
    generic_matrix = (
        dict(op.metadata).get("program_kind") == "matmul"
        and op.family not in book.families
        and not any("family" in rule.get("match", {})
                    for rule in bindings.get("invocations", ())))
    return ({"fallback_program": f"{type(selected).__module__}.{type(selected).__qualname__}"},
            generic_matrix)


def node_physical(op, *, recipe_bindings=None, book=None):
    """Keep every physical axis in OpSpec except its occurrence identity."""
    declaration = op.to_dict()
    for key in _IDENTITY:
        declaration.pop(key, None)
    declaration["metadata"] = _metadata(declaration["metadata"])
    declaration["recipe"], generic_matrix = _recipe_selection(op, recipe_bindings or {}, book=book)
    if generic_matrix:
        # catalog.ops has already resolved these selection labels into operand
        # precisions, layouts, scale traffic and work. The fallback matmul
        # program reads those physical fields, not the originating model role.
        declaration["family"] = "program:matmul"
        for key in ("semantic_family", "quant_category", "catalog_category",
                    "ffn_category", "ffn_role"):
            declaration["metadata"].pop(key, None)
    if recipe_bindings:
        declaration["recipe_bindings"] = recipe_bindings
    work = {key: declaration[key] for key in _WORK}
    work["matrix_flops"] = dict(op.matrix_flops)
    # Directional copy, operand and output pipes remain independent physical
    # services; folding them into HBM or generic MTE2 would double-count bytes.
    work["resource_work"] = dict(dict(op.metadata).get("resource_work", {}))
    from mindie_agent.sim.prediction.execution.submission import is_zero_kernel_view

    unmaterialized_view = (
        op.family == "tensor_view"
        and not any(work[key] for key in _WORK)
    )
    work["launches"] = int(
        op.family != "barrier"
        and not is_zero_kernel_view(op)
        and not unmaterialized_view
    )
    return {"physical_signature": _signature(declaration), "physical_work": work}


def subgraph_physical(by_id, group):
    """A repeated subgraph requires equal work and equal internal connectivity."""
    members = group["node_ids"]
    positions = {key: index for index, key in enumerate(members)}
    work = {key: 0 for key in (*_WORK, "launches")}
    matrix = {}
    resources = {}
    topology = []
    for key in members:
        node = by_id[key]
        for field in work:
            work[field] += node["physical_work"][field]
        for dtype, amount in node["physical_work"]["matrix_flops"].items():
            matrix[dtype] = matrix.get(dtype, 0) + amount
        for role, amount in node["physical_work"].get("resource_work", {}).items():
            resources[role] = resources.get(role, 0) + amount
        topology.append({
            "physical_signature": node["physical_signature"],
            "internal_dependencies": sorted(positions[dep] for dep in node["deps"] if dep in positions),
            "external_dependency_count": sum(dep not in positions for dep in node["deps"]),
            "external_output": key in group["external_outputs"],
        })
    work["matrix_flops"] = matrix
    work["resource_work"] = resources
    return {
        "physical_signature": _signature({
            "members": topology, "implementation": group["implementation"],
            "coverage": group["coverage"],
        }),
        "physical_work": work,
    }
