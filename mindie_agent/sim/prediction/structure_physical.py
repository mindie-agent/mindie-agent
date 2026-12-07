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
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, TypeGuard, TypeVar

from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
)
from mindie_agent.sim.ir.op_execution_contracts import EMPTY_OP_EXECUTION_CONTRACT
from mindie_agent.sim.prediction.program.recipes import uses_leaf_program
from mindie_agent.sim.schema.json_wire import plain_json_value, project_json

from .evaluation import select_execution_programs
from .program.implementation_audit import CAPTURE_SEGMENT_FIELD

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from mindie_agent.sim.schema.json_wire import JsonObject, JsonValue, PlainJsonValue
    from mindie_agent.sim.schema.operators import OpSpec

    from .evaluation import ExecutionProgramSelection
_WORK = ("flops", "hbm_bytes", "mte2_bytes", "mte3_bytes", "vector_ops", "link_bytes")
_ANNOTATIONS = frozenset({
    "structure_subgraphs", "structure_subgraph_entries", "structure_subgraph_memberships",
    "input_conversion_subgraphs", "fused_origin_scopes", "source",
    "structure_block", "structure_role", "module_id",
    "fusion_group_key", "fusion_semantic_ids", "fusion_external_outputs",
    "graph_segment",
    CAPTURE_SEGMENT_FIELD,
    "gathered_slice",  # Equal-sized rank slices differ in address, not copy work.
    "ep_rank",  # Rank placement label; uneven slot/work counts stay hashed.
    "norm_gamma_role",  # Role label (attn_norm/ffn_norm); format and bytes stay hashed.
})
_IDENTITY = frozenset({"op_id", "deps", "layer", "stage", "requests", "notes"})
_PRODUCER_REFERENCES = frozenset({
    "topk_ids_producer", "topk_weights_producer", "payload_producer", "inverse_index_producer",
    "activation_payload_producer", "activation_scale_producer",
})
_OCCURRENCE_PREFIX = re.compile(
    r"(?<![\w.])(?:draft(?:\d+|_prefill)\.)?s\d+\.l\d+(?=\.|$)")


_Value = TypeVar("_Value")


def _dataclass_instance(value: _Value) -> TypeGuard[DataclassInstance]:
    return not isinstance(value, type(value.__class__)) and is_dataclass(value)


def _json_default(item: _Value) -> dict[str, PlainJsonValue]:
    if _dataclass_instance(item):
        fields: dict[str, PlainJsonValue] = asdict(item)
        return fields
    raise TypeError(f"Object of type {type(item).__name__} is not JSON serializable")


def _signature(value: _Value) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_json_default)
    return "sha256:" + sha256(encoded.encode()).hexdigest()


def _local_occurrence(value: str, occurrences: dict[str, str]) -> str:
    def replace_occurrence(match: re.Match[str]) -> str:
        return occurrences.setdefault(match[0], f"occ{len(occurrences)}")

    return _OCCURRENCE_PREFIX.sub(replace_occurrence, value)


def _occurrence_order(pair: tuple[str, PlainJsonValue]) -> tuple[str, str]:
    return _OCCURRENCE_PREFIX.sub("", pair[0]), pair[0]


def _scrub_occurrence(value: PlainJsonValue, occurrences: dict[str, str]) -> PlainJsonValue:
    match value:
        case str():
            return _local_occurrence(value, occurrences)
        case list():
            return [_scrub_occurrence(item, occurrences) for item in value]
        case dict():
            items = sorted(value.items(), key=_occurrence_order)
            return {_local_occurrence(key, occurrences): _scrub_occurrence(item, occurrences)
                    for key, item in items}
        case _:
            return value


def _metadata(
    value: PlainJsonValue, references: dict[str, str] | None = None,
    occurrences: dict[str, str] | None = None,
) -> PlainJsonValue:
    if not isinstance(value, dict):
        return value
    references = {} if references is None else references
    occurrences = {} if occurrences is None else occurrences
    result: dict[str, PlainJsonValue] = {}
    for key, item in sorted(value.items()):
        if key in _ANNOTATIONS or item is None:
            continue
        match item:
            case str() if key in _PRODUCER_REFERENCES:
                # Preserve aliases between repeated-layer inputs without their occurrence IDs.
                item = references.setdefault(item, f"producer:{len(references)}")
            case dict():
                if not item:
                    continue
                item = _metadata(item, references, occurrences)
                if not item:
                    continue
            case list():
                if not item:
                    continue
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


def _invocation_matches(bindings: Mapping[str, JsonValue]) -> list[JsonObject]:
    rows = bindings.get("invocations", [])
    if not isinstance(rows, list):
        raise TypeError("structure_invocations_must_be_an_array")
    matches: list[JsonObject] = []
    for row in rows:
        if not isinstance(row, dict):
            raise AttributeError(f"'{type(row).__name__}' object has no attribute 'get'")
        match = row.get("match", {})
        if not isinstance(match, dict):
            raise TypeError("structure_invocation_match_must_be_an_object")
        matches.append(match)
    return matches


def _recipe_selection(
    op: OpSpec, bindings: Mapping[str, JsonValue], *, book: ExecutionProgramSelection | None = None,
) -> tuple[PlainJsonValue, bool]:
    """Unbound semantic labels do not distinguish the fallback resource program."""

    if book is None:
        book = select_execution_programs(bindings)
    if op.plan_required or op.recipe in book.recipes or uses_leaf_program(op):
        return op.recipe, False
    matches = _invocation_matches(bindings)
    if any({"recipe", "kernel"} & rule.keys() for rule in matches):
        # Invocation rules can use the semantic recipe as
        # an explicit kernel identity even when resource selection falls back.
        return op.recipe, False
    selected = book.select(op)
    kind = op.execution.lowering.program_kind
    program_kind = kind.text_or("")
    generic_matrix = (
        program_kind == "matmul"
        and op.family not in book.families
        and not any("family" in rule for rule in matches))
    return ({"fallback_program": f"{type(selected).__module__}.{type(selected).__qualname__}"},
            generic_matrix)


def _compact_contract(value: _Value) -> PlainJsonValue:
    return _metadata(plain_json_value(project_json(value)))


def node_physical(
    op: OpSpec, *, recipe_bindings: Mapping[str, JsonValue] | None = None, book: ExecutionProgramSelection | None = None,
) -> dict[str, PlainJsonValue]:
    """Keep every physical axis in OpSpec except its occurrence identity."""
    declaration: dict[str, PlainJsonValue] = {
        "family": op.family, "phase": op.phase,
        "semantic_shape": list(op.semantic_shape), "local_shape": list(op.local_shape),
        "padded_shape": list(op.padded_shape), "launch_shape": list(op.launch_shape),
        "flops": op.flops, "hbm_bytes": op.hbm_bytes, "mte2_bytes": op.mte2_bytes,
        "mte3_bytes": op.mte3_bytes, "vector_ops": op.vector_ops,
        "link_bytes": op.link_bytes, "link_scope": op.link_scope,
        "dtype": op.dtype, "layout": op.layout, "returns": list(op.returns),
        "stream": op.stream, "source_boundary": op.source_boundary,
    }
    if op.kv_pointwise_kind.present:
        declaration["kv_pointwise_kind"] = op.kv_pointwise_kind.value
    if op.speculative_role.present:
        declaration["speculative_role"] = op.speculative_role.value
    if op.precision_abi.present:
        declaration["precision_abi"] = _compact_contract(op.precision_abi.value)
    if op.kernel_binding.present:
        declaration["kernel_binding"] = _compact_contract(op.kernel_binding.value)
    if op.owner_schedule.present:
        declaration["owner_schedule"] = _compact_contract(op.owner_schedule.value)
    if op.semantics.present:
        declaration["semantics_kind"] = type(op.semantics.value).__name__
        declaration["semantics"] = _compact_contract(op.semantics.value)
    if op.capture.present:
        declaration["capture"] = _compact_contract(op.capture.value)
    if op.ports is not EMPTY_OP_PORT_CONTRACT:
        declaration["ports"] = _compact_contract(op.ports)
    if op.quant is not EMPTY_OP_QUANT_CONTRACT:
        declaration["quant"] = _compact_contract(op.quant)
    if op.sharding is not EMPTY_OP_SHARDING_CONTRACT:
        declaration["sharding"] = _compact_contract(op.sharding)
    if op.execution is not EMPTY_OP_EXECUTION_CONTRACT:
        declaration["execution"] = _compact_contract(op.execution)
    if op.matrix_flops:
        declaration["matrix_flops"] = [[dtype, amount] for dtype, amount in op.matrix_flops]
    if op.port_precision_reqs:
        declaration["port_precision_reqs"] = _compact_contract(op.port_precision_reqs)
    declaration["recipe"], generic_matrix = _recipe_selection(op, recipe_bindings or {}, book=book)
    if generic_matrix:
        declaration["family"] = "program:matmul"
    if recipe_bindings:
        # Preserve stdlib encoding of the raw invocation declarations.
        return _node_work(op, {**declaration, "recipe_bindings": recipe_bindings}, declaration)
    return _node_work(op, declaration, declaration)


def _node_work(
    op: OpSpec, signature: Mapping[str, PlainJsonValue | Mapping[str, JsonValue]], declaration: Mapping[str, PlainJsonValue],
) -> dict[str, PlainJsonValue]:
    work = {key: declaration[key] for key in _WORK}
    work["matrix_flops"] = (
        {term.dtype.value: term.flops for term in op.matrix_flops_typed}
        if op.matrix_flops_typed else {dtype: amount for dtype, amount in op.matrix_flops}
    )
    # Directional copy, operand and output pipes remain independent physical
    # services; folding them into HBM or generic MTE2 would double-count bytes.
    resources = op.execution.lowering.resource_work
    extra = resources.value_or(ResourceWorkTerms())
    work["resource_work"] = {
        "mte1": extra.mte1_bytes, "mte2_aic": extra.mte2_aic_bytes,
        "mte2_aiv": extra.mte2_aiv_bytes, "fixpipe": extra.fixpipe_bytes,
        **{term.pipe: term.amount for term in extra.extended},
    }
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
    return {"physical_signature": _signature(signature), "physical_work": work}


def _physical_record(value: PlainJsonValue) -> dict[str, PlainJsonValue]:
    if isinstance(value, dict):
        return value
    raise TypeError("physical_record_must_be_an_object")


def _physical_number(value: PlainJsonValue) -> float:
    if isinstance(value, (int, float)):
        return value
    raise TypeError("physical_work_must_be_numeric")


def _physical_ids(value: _Value) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, str):
        raise TypeError("physical_ids_must_be_an_array")
    ids: list[str] = []
    items: Sequence[_Value] = value
    for item in items:
        if not isinstance(item, str):
            raise TypeError("physical_id_must_be_a_string")
        ids.append(item)
    return ids


def subgraph_physical(
    by_id: Mapping[str, dict[str, PlainJsonValue]], group: Mapping[str, _Value],
) -> dict[str, PlainJsonValue]:
    """A repeated subgraph requires equal work and equal internal connectivity."""
    members = _physical_ids(group["node_ids"])
    positions = {key: index for index, key in enumerate(members)}
    work: dict[str, float] = dict.fromkeys((*_WORK, "launches"), 0)
    matrix: dict[str, PlainJsonValue] = {}
    resources: dict[str, PlainJsonValue] = {}
    outputs = set(_physical_ids(group["external_outputs"]))
    topology = []
    for key in members:
        node = by_id[key]
        physical_work = _physical_record(node["physical_work"])
        dependencies = _physical_ids(node["deps"])
        for field in work:
            work[field] += _physical_number(physical_work[field])
        for dtype, amount in _physical_record(physical_work["matrix_flops"]).items():
            matrix[dtype] = _physical_number(matrix.get(dtype, 0)) + _physical_number(amount)
        for role, amount in _physical_record(physical_work.get("resource_work", {})).items():
            resources[role] = _physical_number(resources.get(role, 0)) + _physical_number(amount)
        topology.append({
            "physical_signature": node["physical_signature"],
            "internal_dependencies": sorted(positions[dep] for dep in dependencies if dep in positions),
            "external_dependency_count": sum(dep not in positions for dep in dependencies),
            "external_output": key in outputs,
        })
    total: dict[str, PlainJsonValue] = {**work, "matrix_flops": matrix, "resource_work": resources}
    return {
        "physical_signature": _signature({
            "members": topology, "implementation": group["implementation"],
            "coverage": group["coverage"],
        }),
        "physical_work": total,
    }
