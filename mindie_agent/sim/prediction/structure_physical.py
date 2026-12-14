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
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, is_zero_kernel_view_node
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
)
from mindie_agent.sim.ir.op_execution_contracts import EMPTY_OP_EXECUTION_CONTRACT
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, kernel_work_totals
from mindie_agent.sim.ir.total_values import JsonNull
from mindie_agent.sim.prediction.fusion_regions import (
    lookup_or,
    node_payload_shape,
    node_primary_dtype,
)
from mindie_agent.sim.prediction.program.recipes import uses_leaf_program
from mindie_agent.sim.schema.json_wire import plain_json_value, project_json

from .evaluation import select_execution_programs, select_program_logical
from .program.implementation_audit import CAPTURE_SEGMENT_FIELD

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from mindie_agent.sim.schema.json_wire import JsonObject, JsonValue, PlainJsonValue

    from .evaluation import ExecutionProgramSelection
    from .program.recipes import RecipeBinding

_WORK = ("flops", "hbm_bytes", "mte2_bytes", "mte3_bytes", "vector_ops", "link_bytes")
_ANNOTATIONS = frozenset({
    "structure_subgraphs", "structure_subgraph_entries", "structure_subgraph_memberships",
    "input_conversion_subgraphs", "fused_origin_scopes", "source", "structure_block", "structure_role",
    "module_id", "fusion_group_key", "fusion_semantic_ids", "fusion_external_outputs", "graph_segment",
    CAPTURE_SEGMENT_FIELD, "gathered_slice", "ep_rank", "norm_gamma_role",
})
_PRODUCER_REFERENCES = frozenset({
    "topk_ids_producer", "topk_weights_producer", "payload_producer", "inverse_index_producer",
    "activation_payload_producer", "activation_scale_producer",
})
_OCCURRENCE_PREFIX = re.compile(r"(?<![\w.])(?:draft(?:\d+|_prefill)\.)?s\d+\.l\d+(?=\.|$)")
_Value = TypeVar("_Value")


def _dataclass_instance(value: _Value) -> TypeGuard[DataclassInstance]:
    return not isinstance(value, type(value.__class__)) and is_dataclass(value)


def _json_default(item: _Value) -> dict[str, PlainJsonValue] | None:
    if item is JsonNull.NULL:
        return None
    if _dataclass_instance(item):
        fields: dict[str, PlainJsonValue] = asdict(item)
        return fields
    raise TypeError(f"Object of type {type(item).__name__} is not JSON serializable")


def _signature(value: _Value) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_json_default)
    return "sha256:" + sha256(encoded.encode()).hexdigest()


def _local_occurrence(value: str, occurrences: dict[str, str]) -> str:
    def _replace(match: re.Match[str]) -> str:
        return occurrences.setdefault(match[0], f"occ{len(occurrences)}")

    return _OCCURRENCE_PREFIX.sub(_replace, value)


def _occurrence_order(pair: tuple[str, PlainJsonValue]) -> tuple[str, str]:
    return _OCCURRENCE_PREFIX.sub("", pair[0]), pair[0]


def _scrub_occurrence(value: PlainJsonValue, occurrences: dict[str, str]) -> PlainJsonValue:
    match value:
        case str():
            return _local_occurrence(value, occurrences)
        case list():
            return [_scrub_occurrence(item, occurrences) for item in value]
        case dict():
            return {_local_occurrence(k, occurrences): _scrub_occurrence(v, occurrences)
                    for k, v in sorted(value.items(), key=_occurrence_order)}
        case _:
            return value


def _metadata(
    value: PlainJsonValue, references: dict[str, str] | None = None, occurrences: dict[str, str] | None = None,
) -> PlainJsonValue:
    if not isinstance(value, dict):
        return value
    refs = {} if references is None else references
    occs = {} if occurrences is None else occurrences
    result: dict[str, PlainJsonValue] = {}
    for key, item in sorted(value.items()):
        if key in _ANNOTATIONS or item is None:
            continue
        match item:
            case str() if key in _PRODUCER_REFERENCES:
                item = refs.setdefault(item, f"producer:{len(refs)}")
            case dict():
                if not item or not (item := _metadata(item, refs, occs)):
                    continue
            case list():
                if not item:
                    continue
                if key == "fusion_semantic_recipes":
                    item = [{**e, "op_id": f"member:{i}"} if isinstance(e, dict) and "op_id" in e else e
                            for i, e in enumerate(item)]
                item = [_metadata(elem, refs, occs) for elem in item]
        result[key] = _scrub_occurrence(item, occs)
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


def _node_program_label(node: LogicalOpNode) -> str:
    """Derive canonical program/implementation identity strictly from typed IR slots."""
    low = node.execution.lowering
    if low.implementation.present:
        return low.implementation.value
    if low.kernel.present:
        return low.kernel.value.value
    if low.aclnn_symbol.present:
        return low.aclnn_symbol.value.value
    if low.native_kind.present:
        return low.native_kind.value.value
    tb = node.execution.fusion.transform_boundary
    if tb.present and tb.value.implementation.present:
        return tb.value.implementation.value
    return node.semantic_kind


_is_zero_kernel_view_logical = is_zero_kernel_view_node


def _select_program(
    family: str, label: str, plan_required: bool, program_kind: str, is_leaf: bool,
    bindings: Mapping[str, JsonValue], book: ExecutionProgramSelection | None, *,
    node: LogicalOpNode | None = None,
) -> tuple[PlainJsonValue, bool]:
    active = select_execution_programs(bindings) if book is None else book
    if plan_required or (label and label in active.recipes) or is_leaf:
        return label, False
    matches = _invocation_matches(bindings)
    if any({"recipe", "kernel"} & rule.keys() for rule in matches):
        return label, False
    selected: RecipeBinding | None
    if node is not None:
        selected = select_program_logical(active, node)
    elif label and label in active.recipes:
        selected = active.recipes[label]
    else:
        fam_recipe = active.families.get(family)
        selected = fam_recipe if fam_recipe is not None else active.default
    generic = program_kind == "matmul" and family not in active.families and not any("family" in r for r in matches)
    name = f"{type(selected).__module__}.{type(selected).__qualname__}" if selected is not None else "none"
    return ({"fallback_program": name}, generic)


def _compact(value: _Value) -> PlainJsonValue:
    return _metadata(plain_json_value(project_json(value)))


def _attach_shared_contracts(op: LogicalOpNode, decl: dict[str, PlainJsonValue]) -> None:
    if op.kv_pointwise_kind.present:
        decl["kv_pointwise_kind"] = op.kv_pointwise_kind.value
    if op.speculative_role.present:
        decl["speculative_role"] = op.speculative_role.value
    if op.semantics.present:
        decl["semantics_kind"], decl["semantics"] = type(op.semantics.value).__name__, _compact(op.semantics.value)
    if op.capture.present:
        decl["capture"] = _compact(op.capture.value)
    for name, val, empty in (
        ("ports", op.ports, EMPTY_OP_PORT_CONTRACT), ("quant", op.quant, EMPTY_OP_QUANT_CONTRACT),
        ("sharding", op.sharding, EMPTY_OP_SHARDING_CONTRACT), ("execution", op.execution, EMPTY_OP_EXECUTION_CONTRACT),
    ):
        if val is not empty:
            decl[name] = _compact(val)


def _resource_work_record(extra: ResourceWorkTerms) -> dict[str, PlainJsonValue]:
    return {"mte1": extra.mte1_bytes, "mte2_aic": extra.mte2_aic_bytes, "mte2_aiv": extra.mte2_aiv_bytes,
            "fixpipe": extra.fixpipe_bytes, **{t.pipe: t.amount for t in extra.extended}}


def _finalize_physical(
    declaration: dict[str, PlainJsonValue], work: dict[str, PlainJsonValue],
    recipe_bindings: Mapping[str, JsonValue] | None,
) -> dict[str, PlainJsonValue]:
    sig: dict[str, PlainJsonValue | Mapping[str, JsonValue]] = dict(declaration)
    if recipe_bindings:
        sig["recipe_bindings"] = recipe_bindings
    return {"physical_signature": _signature(sig), "physical_work": work}


def _node_physical_logical(
    node: LogicalOpNode, bindings: Mapping[str, JsonValue] | None, book: ExecutionProgramSelection | None,
) -> dict[str, PlainJsonValue]:
    extra = node.execution.lowering.resource_work.value_or(ResourceWorkTerms())
    shape: list[PlainJsonValue] = list(node_payload_shape(node))
    mflops: dict[str, PlainJsonValue] = {dt: float(amt) for dt, amt in extra.aic_flops if amt}
    flops, hbm = float(sum(a for _, a in extra.aic_flops)), float(extra.hbm_read_bytes + extra.hbm_write_bytes)
    mte2, mte3 = float(extra.mte2_aic_bytes + extra.mte2_aiv_bytes), float(extra.mte3_bytes)
    vec = float(extra.aiv_ops + sum(a for _, a in extra.aiv_ops_by_dtype))
    link = float(node.sharding.wire_bytes.value_or(extra.hccl_bytes))
    sh = node.sharding
    axis = sh.comm_axis.value.value if sh.comm_axis.present else (sh.group_axis.value.value if sh.group_axis.present else "")
    low = node.execution.lowering
    decl: dict[str, PlainJsonValue] = {
        "family": node.semantic_kind, "phase": node.role, "shape": shape, "flops": flops, "hbm_bytes": hbm,
        "mte2_bytes": mte2, "mte3_bytes": mte3, "vector_ops": vec, "link_bytes": link, "comm_axis": axis,
        "dtype": node_primary_dtype(node).value,
        "layout": "strided" if node.logical_attrs.view.value_or(False) else node.quant.weight_layout.text_or("contiguous"),
        "returns": [s.name for s in node.logical_outputs[1:]], "stream": node.stream, "source_boundary": node.source_boundary,
    }
    _attach_shared_contracts(node, decl)
    if mflops:
        decl["matrix_flops"] = [[dt, amt] for dt, amt in mflops.items()]
    decl["recipe"], generic = _select_program(
        node.semantic_kind, _node_program_label(node), node.source_boundary == "kernel" or low.program_execution.present,
        low.program_kind.text_or(""), uses_leaf_program(node), {} if bindings is None else bindings, book, node=node,
    )
    if generic:
        decl["family"] = "program:matmul"
    work: dict[str, PlainJsonValue] = {
        "flops": flops, "hbm_bytes": hbm, "mte2_bytes": mte2, "mte3_bytes": mte3, "vector_ops": vec, "link_bytes": link,
        "matrix_flops": mflops, "resource_work": _resource_work_record(extra),
    }
    work["launches"] = int(node.semantic_kind != "barrier" and not _is_zero_kernel_view_logical(node)
                           and not (node.semantic_kind == "tensor_view" and not any(work[k] for k in _WORK)))
    return _finalize_physical(decl, work, bindings)


def _node_physical_kernel(
    kernel: PhysicalKernelOp, bindings: Mapping[str, JsonValue] | None,
) -> dict[str, PlainJsonValue]:
    aic, aiv = kernel_work_totals(kernel)
    rd, wr = float(sum(t.physical_bytes for t in kernel.inputs)), float(sum(t.physical_bytes for t in kernel.outputs))
    decl: dict[str, PlainJsonValue] = {
        "family": kernel.family, "capture_mode": kernel.capture_mode, "abi": _compact(kernel.abi_binding),
        "spec": _compact(kernel.spec), "inputs": _compact(kernel.inputs), "outputs": _compact(kernel.outputs),
        "workspace_bytes": kernel.workspace_bytes,
    }
    if kernel.semantics.present:
        decl["semantics_kind"], decl["semantics"] = type(kernel.semantics.value).__name__, _compact(kernel.semantics.value)
    work: dict[str, PlainJsonValue] = {
        "flops": float(aic), "hbm_bytes": rd + wr, "mte2_bytes": rd, "mte3_bytes": wr, "vector_ops": float(aiv),
        "link_bytes": 0.0, "matrix_flops": {}, "resource_work": {"mte1": 0.0, "mte2_aic": 0.0, "mte2_aiv": 0.0, "fixpipe": 0.0},
        "launches": int(kernel.family != "barrier"),
    }
    return _finalize_physical(decl, work, bindings)


def node_physical(
    op: LogicalOpNode | PhysicalKernelOp, *,
    recipe_bindings: Mapping[str, JsonValue] | None = None, book: ExecutionProgramSelection | None = None,
) -> dict[str, PlainJsonValue]:
    """Compute physical signature and work over ``LogicalOpNode`` or ``PhysicalKernelOp``."""
    match op:
        case LogicalOpNode():
            return _node_physical_logical(op, recipe_bindings, book)
        case PhysicalKernelOp():
            return _node_physical_kernel(op, recipe_bindings)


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
    items: Sequence[_Value] = value
    if any(not isinstance(item, str) for item in items):
        raise TypeError("physical_id_must_be_a_string")
    return [item for item in items if isinstance(item, str)]


def subgraph_physical(
    by_id: Mapping[str, dict[str, PlainJsonValue]], group: Mapping[str, _Value],
) -> dict[str, PlainJsonValue]:
    """A repeated subgraph requires equal work and equal internal connectivity."""
    members = _physical_ids(group["node_ids"])
    positions = {key: index for index, key in enumerate(members)}
    work: dict[str, float] = dict.fromkeys((*_WORK, "launches"), 0)
    matrix: dict[str, PlainJsonValue] = {}
    resources: dict[str, PlainJsonValue] = {}
    outputs, topology = set(_physical_ids(group["external_outputs"])), []
    for key in members:
        node = by_id[key]
        pw, deps = _physical_record(node["physical_work"]), _physical_ids(node["deps"])
        for field in work:
            work[field] += _physical_number(pw[field])
        for dt, amt in _physical_record(pw["matrix_flops"]).items():
            matrix[dt] = _physical_number(lookup_or(matrix, dt, 0)) + _physical_number(amt)
        raw_rw = pw.get("resource_work")
        for role, amt in _physical_record(raw_rw if raw_rw is not None else {}).items():
            resources[role] = _physical_number(lookup_or(resources, role, 0)) + _physical_number(amt)
        topology.append({
            "physical_signature": node["physical_signature"],
            "internal_dependencies": sorted(positions[d] for d in deps if d in positions),
            "external_dependency_count": sum(d not in positions for d in deps),
            "external_output": key in outputs,
        })
    return {
        "physical_signature": _signature({"members": topology, "implementation": group["implementation"], "coverage": group["coverage"]}),
        "physical_work": {**work, "matrix_flops": matrix, "resource_work": resources},
    }
