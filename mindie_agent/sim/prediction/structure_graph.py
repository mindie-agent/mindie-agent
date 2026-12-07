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
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict
from hashlib import sha256
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Protocol,
    TypeAlias,
    TypedDict,
    TypeVar,
    runtime_checkable,
)

from mindie_agent.sim.catalog.implementation_evidence import (
    OperatorRecipeSpec,
    native_implementation,
    operator_birth_certificate,
    operator_structure,
    region_structure,
)
from mindie_agent.sim.compose.structure_subgraphs import (
    export_subgraphs,
    layer_structure,
    resolve_subgraph_fusion_status,
    subgraph_comparison_scope,
)
from mindie_agent.sim.ir.op_domain_contracts import StructureMembership
from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.prediction.evaluation import select_execution_programs
from mindie_agent.sim.prediction.mechanism import OperatorPlan
from mindie_agent.sim.prediction.native_binding import (
    _POSITIVE_EVIDENCE,
    _bound_state,
    _positive_callable,
    member_physical_view,
    project_native_call,
    structural_native_call,
)
from mindie_agent.sim.prediction.program.recipes import uses_leaf_program
from mindie_agent.sim.prediction.values import uses
from mindie_agent.sim.prediction.values.typed import produced_values
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import JsonObject, project_json, wire_mapping
from mindie_agent.sim.schema.json_wire import plain_structure_wire as legacy_structure_wire
from mindie_agent.sim.schema.structure_native import StructureOperator, wire_array, wire_map
from mindie_agent.sim.schema.structure_values.layouts import ValueContext
from mindie_agent.sim.schema.subgraph_math import attach_subgraph_math

from .structure_physical import node_physical, subgraph_physical

if TYPE_CHECKING:

    from mindie_agent.sim.schema.case import Case
    from mindie_agent.sim.schema.device_input import TransferChannels
    from mindie_agent.sim.schema.hardware import Device
    from mindie_agent.sim.schema.hardware_links import Link
    from mindie_agent.sim.schema.json_wire import JsonValue, PlainJsonValue
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.step import Phase, Scope
    from mindie_agent.sim.schema.structure_native import (
        Contract,
        LayoutDeclaration,
        WireFields,
        WireMap,
        WireValue,
    )

    from .evaluation import ExecutionProgramSelection
    from .mechanism import Geometry
    from .native_binding import NativeCallBinding, _NativeValue

class _ComparisonScope(Protocol):
    def __call__(
        self, role: _LegacyValue, members: Sequence[_JsonRecord], /, *, resource: _JsonRecord,
    ) -> _LegacyValue: ...


class _LayerStructure(Protocol):
    def __call__(
        self, model: Mapping[str, _LegacyValue], layer: int, /, *, op: OpSpec,
        execution: Mapping[str, _LegacyValue],
    ) -> _LegacyRecord: ...


class _GeometryFactory(Protocol):
    def from_devices(
        self, devices: Sequence[Device], /, *, links: Sequence[Link], transfer_channels: TransferChannels,
    ) -> Geometry: ...


_subgraph_comparison_scope: _ComparisonScope = subgraph_comparison_scope
_layer_structure: _LayerStructure = layer_structure



SCHEMA_VERSION = "mindie-model-structure/1"
MAX_CASE_BYTES = 50 * 1024 * 1024
_SOFTWARE_FIELDS = (
    "parallel", "pp_layer_partition", "graph_mode",
    "graph_capture_mode", "graph_buckets", "graph_capture_keys",
    "piecewise_capture_keys", "mixed_mode", "splitting_ops", "kv_block_size",
    "moe_recipe", "mc2_chunks", "multistream_overlap_shared_expert",
    "stack_impl", "stack_version", "kernel_format", "attention_policy", "routing",
    "tensor_layouts", "final_norm_scope", "lowering_passes",
)
_FAMILY_BLOCKS = MappingProxyType({
    "qkv_projection": "attention", "attention": "attention",
    "rotary": "attention", "cache_store": "attention",
    "kv_compress_epilog": "attention", "indexer_quant_cache": "attention",
    "kv_cache_write": "attention",
    "gate_up_projection": "ffn", "down_projection": "ffn", "swiglu": "ffn",
    "grouped_gemm": "ffn", "embedding": "embedding", "logits": "logits",
})


_Value = TypeVar("_Value")
_JsonRecord: TypeAlias = dict[str, "PlainJsonValue"]
_LegacyValue: TypeAlias = "None | JsonNull | bool | int | float | str | Sequence[_LegacyValue] | Mapping[str, _LegacyValue]"
_LegacyRecord: TypeAlias = dict[str, _LegacyValue]

class _StructureOptions(TypedDict):
    model: JsonObject
    source: Mapping[str, JsonValue | PlainJsonValue] | None
    kernels: JsonObject
    expand_calls: bool
    resource_graphs: Mapping[int, Sequence[OpSpec]]
    resource_geometries: Mapping[tuple[int, int], Geometry]
    execution: Mapping[str, _LegacyValue]


class _CoverageRow(TypedDict):
    family: str
    source_boundary: str
    recipe: str
    emitted: int
    bound: int
    unresolved: int
    with_entry: int
    with_source_sha256: int
    with_kernels: int
    with_core: int
    fully_paired: int
    unbound_reasons: dict[str, int]


def _is_fully_paired(
    is_bound: bool, evidence: Mapping[str, _NativeValue],
    kernels: Sequence[Mapping[str, _NativeValue]], unresolved: Sequence[str],
) -> bool:
    """Complete pairing needs a callable and every declared kernel positive."""
    complete_kernels = (evidence.get("kernels") in _POSITIVE_EVIDENCE and bool(kernels)
                        and all(isinstance(kernel, dict)
                                and kernel.get("evidence") in _POSITIVE_EVIDENCE
                                for kernel in kernels))
    return bool(is_bound and _positive_callable(evidence) and complete_kernels
                and "installed_selected_binary_not_established" not in (unresolved or ()))


def _native_call_coverage(records: Sequence[NativeCallBinding], *, emitted: int) -> _JsonRecord:
    """Coverage of actual exported nodes; unrecorded emissions stay in the denominator.

    ``records`` are the BIND1 records present on the emitted structure.
    ``emitted`` is the actual emitted node/rank/operator count; when it exceeds
    ``len(records)`` the difference is explicitly unresolved rather than
    silently shrinking the denominator.
    """
    grouped: dict[tuple[str, str, str], _CoverageRow] = {}
    for record in records:
        key = (record.family, record.source_boundary or "declared", record.recipe or "-")
        row = grouped.setdefault(key, {
            "family": key[0], "source_boundary": key[1], "recipe": key[2],
            "emitted": 0, "bound": 0, "unresolved": 0,
            "with_entry": 0, "with_source_sha256": 0, "with_kernels": 0,
            "with_core": 0, "fully_paired": 0, "unbound_reasons": {}})
        row["emitted"] += 1
        evidence = record.evidence
        kernels = record.kernels
        sha = record.source.get("sha256") if record.source else None
        is_bound, reasons = _bound_state(evidence, sha, record.typed, kernels=kernels)
        if is_bound:
            row["bound"] += 1
        else:
            row["unresolved"] += 1
        row["fully_paired"] += int(_is_fully_paired(
            is_bound, evidence, kernels, record.unresolved))
        for reason in reasons:
            row["unbound_reasons"][reason] = row["unbound_reasons"].get(reason, 0) + 1
        row["with_entry"] += int(bool(record.api.get("entry")))
        row["with_source_sha256"] += int(bool(sha))
        row["with_kernels"] += int(bool(kernels))
        row["with_core"] += int(record.execution_core is not None)
    if emitted < len(records):
        raise ModelingError("coverage_emitted_below_recorded")
    unrecorded = emitted - len(records)
    bound = sum(row["bound"] for row in grouped.values())
    unresolved_families = [key for key, row in grouped.items() if row["unresolved"]]
    if unrecorded:
        unresolved_families.append(("__unrecorded__", "none", "no_binding_record"))
    return _json_record({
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
            unresolved_families, key=_coverage_family_order),
        "non_claims": ["actual_exported_nodes_only", "no_catalogue_counted_as_coverage"],
    })


def _coverage_family_order(key: Iterable[str]) -> tuple[str, ...]:
    return tuple(map(str, key))


def _json_value(value: _Value) -> PlainJsonValue:
    match value:
        case str():
            return sys.intern(str.__str__(value))
        case _ if value is JsonNull.NULL:
            return None
        case None:
            return None
        case bool():
            return value
        case int():
            return int.__int__(value)
        case float():
            if not math.isfinite(value):
                raise ValueError("Out of range float values are not JSON compliant")
            return float.__float__(value)
        case list() | tuple():
            items: Sequence[_LegacyValue] = value
            return [_json_value(item) for item in items]
        case dict():
            fields: Mapping[str | int | float | None, _LegacyValue] = value
            return {_json_key(key): _json_value(item) for key, item in fields.items()}
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _json_key(key: str | int | float | None) -> str:
    match key:
        case str():
            return sys.intern(str.__str__(key))
        case None:
            return "null"
        case bool():
            return "true" if key else "false"
        case int() | float():
            return sys.intern(json.dumps(key, allow_nan=False))
    raise TypeError(f"Unsupported JSON key type: {type(key).__name__}")


def _json_record(value: _Value) -> _JsonRecord:
    result = _json_value(value)
    if not isinstance(result, dict):
        raise TypeError("structure_record_must_be_an_object")
    return result


def _record(value: _LegacyValue) -> Mapping[str, _LegacyValue]:
    if isinstance(value, Mapping):
        return value
    raise TypeError("structure_record_must_be_an_object")


def _text(value: _LegacyValue) -> str:
    if isinstance(value, str):
        return value
    raise TypeError("structure_field_must_be_a_string")


def _array(value: _LegacyValue) -> Sequence[_LegacyValue]:
    if isinstance(value, Sequence) and not isinstance(value, str):
        return value
    raise TypeError("structure_field_must_be_an_array")


def _wire_value(value: _Value) -> WireValue:
    match value:
        case None:
            return JsonNull.NULL
        case JsonNull() | str() | int() | float():
            return value
        case tuple():
            tuple_items: Sequence[_LegacyValue] = value
            return tuple(map(_wire_value, tuple_items))
        case list():
            list_items: Sequence[_LegacyValue] = value
            return list(map(_wire_value, list_items))
        case Mapping():
            fields: Mapping[str, _LegacyValue] = value
            return {key: _wire_value(item) for key, item in fields.items()}
        case _:
            raise TypeError(f"structure_unsupported_wire_value:{type(value).__name__}")


def _wire_record(value: _Value) -> WireMap:
    wire = _wire_value(value)
    if isinstance(wire, Mapping):
        return wire
    raise TypeError("structure_record_must_be_an_object")


def _legacy_wire(value: WireValue) -> _LegacyValue:
    match value:
        case JsonNull.NULL:
            return None
        case Mapping():
            return {key: _legacy_wire(item) for key, item in value.items()}
        case tuple():
            items: tuple[WireValue, ...] = value
            return tuple(map(_legacy_wire, items))
        case str():
            return value
        case Sequence():
            return list(map(_legacy_wire, value))
        case _:
            return value


def _required_book(book: ExecutionProgramSelection | None) -> ExecutionProgramSelection:
    if book is None:
        raise AttributeError("'NoneType' object has no attribute 'prepare'")
    return book


class _MathRecord(Mapping[str, "WireValue"]):
    """Read a legacy node through the math ledger's typed-null wire contract."""

    def __init__(self, fields: Mapping[str, PlainJsonValue]) -> None:
        self.fields = fields

    def __getitem__(self, key: str) -> WireValue:
        value = self.fields[key]
        if isinstance(value, Mapping):
            return _MathRecord(value)
        return _wire_value(value)

    def __iter__(self) -> Iterator[str]:
        return iter(self.fields)

    def __len__(self) -> int:
        return len(self.fields)


_NATIVE_EVIDENCE_KEYS = frozenset(("native_call", "native_call_binding", "observed_aliases"))


def _structure_fields(operator: JsonObject) -> JsonObject:
    fields = operator.get("metadata")
    if not isinstance(fields, dict):
        return {}
    semantic = fields.get("semantic_metadata", JsonNull.NULL)
    return {**wire_mapping(semantic, "structure_semantic_fields"), **fields} if isinstance(semantic, dict) else fields


def _subgraph_keys(raw: JsonValue, memberships: Sequence[StructureMembership]) -> tuple[str, ...]:
    legacy_keys = tuple(_text(key) for key in raw) if isinstance(raw, list) else ()
    return tuple({key: None for key in (*legacy_keys, *(member.key for member in memberships))})


def _without_native_call_evidence(operator: JsonObject) -> JsonObject:
    """Exclude invocation evidence from the structural wire identity."""
    fields = operator.get("metadata")
    if not isinstance(fields, dict):
        return operator
    semantic = fields.get("semantic_metadata")
    nested = isinstance(semantic, dict) and bool(_NATIVE_EVIDENCE_KEYS.intersection(semantic))
    if not nested and not _NATIVE_EVIDENCE_KEYS.intersection(fields):
        return operator
    retained = {key: value for key, value in fields.items() if key not in _NATIVE_EVIDENCE_KEYS}
    if isinstance(semantic, dict) and nested:
        retained["semantic_metadata"] = {
            key: value for key, value in semantic.items() if key not in _NATIVE_EVIDENCE_KEYS
        }
    return {**operator, "metadata": retained}


def _node_id(replica: int, op_id: str) -> str:
    return f"rank:{replica}/{op_id}"


def _block(op: OpSpec, cert: OperatorRecipeSpec | None = None) -> str:
    block = op.execution.lowering.structure_block
    if block.present:
        return block.value
    if op.op_id.endswith(".final_norm") or op.recipe == "final_norm":
        return "logits"
    if cert is not None:
        return cert.block
    return _FAMILY_BLOCKS.get(op.family) or operator_birth_certificate(
        op.to_dict(include_work=False)).block


def _semantic_refs(
    op: OpSpec, replica: int, *, parent: str | None = None, block: str | None = None,
) -> list[WireMap]:
    """Nullable semantic relations; none decides whether this node executes."""
    fields = _structure_fields(op.to_dict(include_work=False))
    refs: list[WireMap] = []
    if op.layer is not None and op.layer >= 0:
        refs.append({"kind": "layer", "name": str(op.layer),
                     "role": block or "layer"})
    memberships = op.execution.lowering.structure_subgraph_memberships
    groups = _subgraph_keys(fields.get("structure_subgraph_memberships", JsonNull.NULL), memberships)
    for group in groups:
        refs.append({"kind": "subgraph",
                     "name": f"rank:{replica}/subgraph:{group}", "role": "member"})
    origins = fields.get("fused_origin_scopes")
    for origin in origins if isinstance(origins, list) else ():
        if isinstance(origin, dict) and origin.get("layer") is not None:
            refs.append({"kind": "layer", "name": str(origin["layer"]),
                         "role": _wire_value(origin.get("block") or "layer")})
    if parent is not None:
        refs.append({"kind": "operator", "name": parent, "role": "source_call"})
    unique = []
    for ref in refs:
        if ref not in unique:
            unique.append(ref)
    return unique


_MOE_INIT_MX_GROUP_SIZE = 32
_GROUPED_DEQUANT_RECIPE = "grouped_int32_dequant_swiglu"
_SHARED_DEQUANT_RECIPE = "ascend_shared_dequant_swiglu_quant"
_SHARED_DEQUANT_METADATA = "dequant_swiglu_quant"

def _mxfp8_scale_cols(width: int) -> int:
    """CANN ``MoeInitRoutingV3`` quant mode 3 scale width: ``CeilAlign(CeilDiv(width, 32), 2)``."""
    valid_groups = math.ceil(width / _MOE_INIT_MX_GROUP_SIZE)
    return math.ceil(valid_groups / 2) * 2


def _moe_init_tensor_contract(op: OpSpec) -> Contract | None:
    moe = op.execution.moe
    if not moe.moe_init_routing.present:
        return None
    geometry = moe.moe_init_routing.value
    tokens, topk, width, experts = (
        geometry.logical_rows.value_or(0), geometry.top_k.value_or(moe.top_k.value_or(0)),
        geometry.width.value_or(0), moe.num_experts.value_or(0),
    )
    if min(tokens, topk, width, experts) <= 0:
        return None
    rows = tokens * topk
    return ("moe_init_routing_mxfp8_active", "MoeInitRoutingV3",
            (((tokens, width), "bf16", "ND"), ((tokens, topk), "int32", "ND")),
            (((rows, width), "fp8_e4m3", "ND"), ((rows,), "int32", "ND"),
             ((experts,), "int64", "ND"), ((rows, _mxfp8_scale_cols(width)), "fp8_e8m0", "ND")))


def _grouped_tensor_contract(op: OpSpec) -> Contract | None:
    if op.recipe != _GROUPED_DEQUANT_RECIPE or len(op.local_shape) != 2:
        return None
    rows, width = op.local_shape
    matrix = op.execution.matrix.value_or(MatrixExecutionDeclaration())
    groups = matrix.expert_rows.value_or(matrix.rows_by_expert.value_or(()))
    if not groups or sum(groups) != rows:
        return None
    # Group indices delimit valid rows within the allocated source tensor.
    capacity = matrix.matrix_input_capacity_shape.value_or(op.local_shape)
    allocated = capacity[0]
    empty = ((), JsonNull.NULL, JsonNull.NULL)
    return ("native_tensor_abi", "DequantSwigluQuant", (
        ((allocated, width * 2), "int32", "ND"),
        ((len(groups), width * 2), "fp32", "ND"), ((allocated,), "fp32", "ND"),
        empty, empty, empty, ((len(groups),), "int64", "ND")), (
        ((allocated, width), "int8", "ND"), ((allocated,), "fp32", "ND")))


def _shared_tensor_contract(op: OpSpec, operator: JsonObject) -> Contract | None:
    """Active seven-input/two-output ABI."""
    if op.recipe != _SHARED_DEQUANT_RECIPE or len(op.local_shape) != 2 or min(op.local_shape) < 1:
        return None
    rows, width = op.local_shape
    fields = _structure_fields(operator)
    config = fields.get(_SHARED_DEQUANT_METADATA)
    if not isinstance(config, dict):
        return None
    quant = op.quant
    if (config.get("rows") != rows or config.get("width") != width or config.get("gate_width") != 2 * width
            or (quant.input_format.text_or("") or fields.get("input_format")) != "int32"
            or (quant.output_format.text_or("") or fields.get("output_format")) != "int8"
            or (quant.weight_scale_format.text_or("") or fields.get("weight_scale_format")) != "fp32"
            or config.get("weight_scale_format") != "fp32"
            or (quant.activation_scale_format.text_or("") or fields.get("activation_scale_format")) != "fp32"
            or config.get("activation_scale_format") != "fp32"
            or (quant.activation_scale_shape.value_or(()) or fields.get("activation_scale_shape")) not in ((rows,), [rows])
            or config.get("activation_scale_shape") != [rows]
            or any(config.get(key) is not False or fields.get(key) is not False
                   for key in ("bias", "group_index", "quant_scale", "quant_offset"))):
        return None
    return (
        "dequant_swiglu_quant_active", "DequantSwigluQuant",
        ((rows, 2 * width), "int32", "ND"),
        ((2 * width,), "fp32", "ND"), ((rows,), "fp32", "ND"),
        ((rows, width), "int8", "ND"), ((rows,), "fp32", "ND"),
    )


def _native_tensor_contract(op: OpSpec, operator: JsonObject) -> Contract | None:
    if op.family == "moe_init_routing":
        return _moe_init_tensor_contract(op)
    if op.family == "dequant_swiglu_quant":
        return _grouped_tensor_contract(op) or _shared_tensor_contract(op, operator)
    return None


def _is_mc2_leaf_call(op: OpSpec) -> bool:
    return op.family == "mc2_protocol" and op.source_boundary == "kernel"


@runtime_checkable
class _StructureProducerInputs(Protocol):
    # This resolver also accepts the older structure-export value records.
    def producer_input_values(
        self, op: OpSpec, *, outputs_by_id: Mapping[str, tuple[WireMap, ...]],
    ) -> tuple[WireMap, ...]: ...


def _producer_inputs(
    resolver: _Value, op: OpSpec, outputs: Mapping[str, tuple[WireMap, ...]],
) -> tuple[WireMap, ...]:
    if not isinstance(resolver, _StructureProducerInputs):
        raise ModelingError("structure_producer_inputs_missing")
    return resolver.producer_input_values(op, outputs_by_id=outputs)


def _node(
    op: OpSpec, replica: int, *, source_call: str | None = None, block: str | None = None,
    role: _LegacyValue = None, structure: Mapping[str, _LegacyValue] | None = None,
    kernels: Mapping[str, JsonValue] | None = None, book: ExecutionProgramSelection | None = None,
    geometry: Geometry | None = None, shared_call: NativeCallBinding | None = None,
    native_sink: list[tuple[str, NativeCallBinding]] | None = None,
    semantic_refs: Sequence[WireMap] | None = None,
    outputs_by_id: dict[str, tuple[WireMap, ...]] | None = None,
    source_layouts_by_id: Slot[dict[str, tuple[LayoutDeclaration, ...]]] = EMPTY_SLOT,
) -> _JsonRecord:
    plan = None
    if (geometry is not None and op.source_boundary != "call"
            and (not uses_leaf_program(op) or op.recipe in _required_book(book).recipes)):
        # Source planners own physical declarations. Preparing a plan does not
        # start its program, consult timings, or resolve captured ABI identity.
        op, plan = _required_book(book).prepare(op, geometry)
    node_id = _node_id(replica, op.op_id)
    full_operator = op.to_dict(include_work=False)
    structural_op = structural_native_call(op)
    operator = _without_native_call_evidence(
        full_operator if structural_op is op else structural_op.to_dict(include_work=False),
    )
    from mindie_agent.sim.schema.structure_contracts import comparison_scope, predicted_contract
    structure_operator = StructureOperator.from_wire(operator)
    native_contract = _native_tensor_contract(op, operator)
    matched = predicted_contract(
        structure_operator,
        native_tensor_contract=Slot.of(native_contract) if native_contract is not None else EMPTY_SLOT,
    )
    contract = legacy_structure_wire(matched.value) if matched.present else None
    outputs_by_id = {} if outputs_by_id is None else outputs_by_id
    source_layout_index = source_layouts_by_id.value_or({})
    produced: tuple[WireMap, ...]
    try:
        produced = tuple(_wire_record(value) for value in produced_values(op))
    except (KeyError, ValueError, TypeError):
        # A producer helper may refuse an unsupported declaration.  The
        # declared contract/audit remains authoritative; this is not a value
        # extraction path and must not hide a malformed T11 layout.
        produced = ()
    producer_inputs: tuple[WireMap, ...] = ()
    if outputs_by_id and op.family in {"swiglu", "dequant_swiglu_quant"}:
        with contextlib.suppress(KeyError, ValueError, TypeError):
            producer_inputs = _producer_inputs(uses, op, outputs_by_id)
    structure_record = operator_structure(
        full_operator, matched, semantic_refs=semantic_refs or (), owner_id=node_id,
        context=ValueContext(outputs_by_id, source_layout_index, produced, producer_inputs),
    )
    outputs_by_id[op.op_id] = tuple(map(wire_map, wire_array(structure_record["values"]["outputs"])))
    source_layout_index[op.op_id] = structure_operator.values.source_layouts
    lowering = op.execution.lowering
    bound_plan = plan if isinstance(plan, OperatorPlan) else None
    binding = None
    if (native_sink is not None or lowering.native_call.present or lowering.aclnn_symbol.present
            or lowering.execution_core.present or lowering.invocation_class.present):
        if shared_call is not None:
            # A fused member keeps the parent call identity and forwards only its
            # own existing plan work as a view; it never becomes a second charge.
            binding = member_physical_view(shared_call, bound_plan, op if plan is not None else None)
        else:
            binding = project_native_call(op, plan=bound_plan,
                                       prepared=op if plan is not None else None)

    cert = structure_record["birth_certificate"]
    resolved_block = block if block is not None else _block(op, cert)
    absorbed = op.contraction_source_ids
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
        "role": role if role is not None else lowering.structure_role.text_or(""),
        "structure": structure or {},
        "family": op.family,
        "phase": op.phase,
        "recipe": op.recipe,
        "deps": [_node_id(replica, dep) for dep in op.deps],
        "operator": operator,
        "contract": contract,
        "values": legacy_structure_wire(structure_record["values"]),
        "semantic_refs": legacy_structure_wire(structure_record["semantic_refs"]),
        "native_candidates": legacy_structure_wire(structure_record["native_candidates"]),
        "native_execution": legacy_structure_wire(structure_record["native_execution"]),
        "representation_gaps": legacy_structure_wire(structure_record["gaps"]),
        "implementation": legacy_structure_wire(native_implementation(operator, matched).value_or({})),
        **node_physical(structural_op, recipe_bindings=kernels, book=book),
        "physical_work_basis": ("prepared_source_plan" if plan is not None else
                                "source_declaration_without_resource_geometry")
                               if op.source_boundary == "kernel" else "operator_declaration",
        "contract_scope": legacy_structure_wire(comparison_scope(structure_operator)),
        "boundary": op.source_boundary or "semantic",
        "lineage": {
            "source_call_id": source_call,
            "fused_from": op.execution.fusion.member_recipes,
            "semantic_recipe": op.recipe,
            **(
                {"absorbed_source_ops": list(absorbed)}
                if absorbed
                else {}
            ),
        },
    }
    if binding is not None and native_sink is not None:
        # BIND1 evidence travels beside the node identity, not inside the
        # structural content hash: it is derived provenance, not structure.
        native_sink.append((node_id, binding))
    return _json_record(payload)


def _export_resource_operators(
    resource_graphs: Mapping[int, Sequence[OpSpec]] | None,
    resource_geometries: Mapping[tuple[int, int], Geometry], subgraphs: list[_LegacyRecord],
    by_id: Mapping[str, _JsonRecord], kernels: Mapping[str, JsonValue] | None,
    book: ExecutionProgramSelection,
) -> list[_JsonRecord]:
    """Project selected resource boundaries and their covered semantic nodes."""
    if resource_graphs is None:
        return []
    resource_operators = []
    groups = {_text(group["subgraph_id"]): group for group in subgraphs}
    subgraph_member_sets = {id(other): set(map(_text, _array(other["node_ids"]))) for other in subgraphs}
    subgraphs_by_first_member: dict[str, list[_LegacyRecord]] = defaultdict(list)
    for other in subgraphs:
        member_ids = _array(other["node_ids"])
        if member_ids:
            subgraphs_by_first_member[_text(member_ids[0])].append(other)
    for replica, operators in sorted(resource_graphs.items()):
        outputs_by_id: dict[str, tuple[WireMap, ...]] = {}
        source_layouts_by_id: dict[str, tuple[LayoutDeclaration, ...]] = {}
        for op in operators:
            fusion = op.execution.fusion
            if not fusion.fusion_group_key.present or not fusion.fusion_boundary.present:
                continue
            key = f"rank:{replica}/subgraph:{fusion.fusion_group_key.value}"
            group = groups[key]
            block = group["block"]
            resource = _node(op, replica, block=None if block is None else _text(block), role=group["role"],
                             structure=_record(group["structure"]), kernels=kernels, book=book,
                             geometry=resource_geometries.get((replica, op.stage)),
                             semantic_refs=tuple(map(_wire_record, _array(group["semantic_refs"])))
                             if group["semantic_refs"] else None,
                             outputs_by_id=outputs_by_id,
                             source_layouts_by_id=Slot.of(source_layouts_by_id))
            resource_operators.append(resource)
            boundary: _LegacyRecord = {**_wire_record(fusion.fusion_boundary.value),
                        "operator_ids": [resource["node_id"]],
                        "kind": "selected_native_fusion"}
            group["resource_boundary"] = boundary
            member_nodes = [by_id[_text(member_id)] for member_id in _array(group["node_ids"])]
            fusion_status: tuple[_LegacyValue, _LegacyValue] = resolve_subgraph_fusion_status(
                group, member_nodes,
                resource_bound=True,
            )
            group["fusion_status"], group["fusion_reason"] = fusion_status
            group.update({field: resource[field]
                          for field in ("physical_work", "physical_signature")})
            group["contract_scope"] = _subgraph_comparison_scope(group["role"], member_nodes, resource=resource)
            # The region owns one physical boundary.  A native name is a
            # correspondence; only a selection fact may mark it chosen.
            candidates = [dict(_json_record(candidate)) for candidate in _array(resource["native_candidates"])]
            raw_selected = _record(resource["native_execution"] or {}).get("selected")
            selected = _json_record(raw_selected) if raw_selected else None
            selected_candidate = None
            fusion_execution: _LegacyRecord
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
            region_gaps = list(_array(group.get("representation_gaps") or ()))
            if selected and selected.get("native") and selected_candidate is None:
                region_gaps.append({
                    "code": "selected_native_not_in_candidates",
                    "detail": {"selected": selected["native"]}})
            group["representation_gaps"] = region_gaps
            members = subgraph_member_sets[id(group)]
            internal: _JsonRecord = {"kind": "internal_to_selected_native_fusion",
                        "subgraph_id": key, "operator_ids": [resource["node_id"]]}
            covered: _JsonRecord = {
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


def _annotate_subgraphs(subgraphs: list[_LegacyRecord], by_id: Mapping[str, _JsonRecord]) -> None:
    for group in subgraphs:
        group.update(subgraph_physical(by_id, group))
        member_refs: list[WireValue] = [
            {"kind": "operator", "name": key, "role": _wire_value(by_id[key]["family"])}
            for key in map(_text, _array(group["node_ids"]))
        ]
        group["semantic_refs"] = member_refs or None
        region = region_structure(
            _wire_value(group.get("implementation") or {}), region_id=_text(group["subgraph_id"]),
            semantic_refs=member_refs,
        )
        group.update((key, _legacy_wire(value)) for key, value in region.items())
        group.setdefault("representation_gaps", [])


def build_structure_graph(
    ops: Sequence[OpSpec] | Mapping[int, Sequence[OpSpec]], *, model: Mapping[str, _LegacyValue],
    execution: Mapping[str, _LegacyValue], kernels: Mapping[str, JsonValue] | None = None,
    source: Mapping[str, JsonValue | PlainJsonValue] | None = None, expand_calls: bool = True,
    resource_graphs: Mapping[int, Sequence[OpSpec]] | None = None,
    resource_geometries: Mapping[tuple[int, int], Geometry] | None = None, native_evidence: bool = False,
) -> _LegacyRecord:
    """Export a declared OpSpec DAG without a hardware Case or timing execution.

    A sequence selects replica 0; a mapping supplies explicit replica -> DAG.
    ``model`` and ``execution`` contain structural declarations, never observed
    timings. Execution must declare the common ``phase``; placement scopes are
    caller declarations rather than assumptions about physical capture ranks.
    ``kernels`` declares the program bindings used for source-call expansion.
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
    provided = ops if isinstance(ops, Mapping) else {0: ops}
    graphs = {replica: tuple(operators) for replica, operators in provided.items()}
    phase = _text(execution["phase"])
    allowed_phases = {phase}
    if phase == "mixed":
        allowed_phases.update({"prefill", "decode"})
    if phase in {"prefill", "decode", "mixed"}:
        allowed_phases.add("idle")
    if "decode" in allowed_phases:
        allowed_phases.add("draft")
    if "prefill" in allowed_phases and execution.get("draft_prepare", False):
        allowed_phases.update({"draft", "draft_prefill"})
    book = select_execution_programs(kernels or {})
    resource_geometries = resource_geometries or {}
    nodes: list[_JsonRecord] = []
    source_calls: list[_JsonRecord] = []
    native_calls: list[tuple[str, NativeCallBinding]] | None = [] if native_evidence else None
    declarations: dict[tuple[int, str], JsonObject] = {}
    entry_dependencies: dict[tuple[int, str], set[str]] = defaultdict(set)
    memberships: dict[tuple[int, str], set[str]] = defaultdict(set)
    for replica, operators in sorted(graphs.items()):
        outputs_by_id: dict[str, tuple[WireMap, ...]] = {}
        source_layouts_by_id: dict[str, tuple[LayoutDeclaration, ...]] = {}
        for op in operators:
            if op.phase not in allowed_phases:
                raise ValueError(f"structure_phase_mismatch:{op.op_id}:{op.phase}:{phase}")
            expanded = book.expand((op,)) if expand_calls and not _is_mc2_leaf_call(op) else (op,)
            operator = op.to_dict(include_work=False)
            fields = _structure_fields(operator)
            lowering = op.execution.lowering
            entries = _subgraph_keys(fields.get("structure_subgraph_entries", JsonNull.NULL), lowering.structure_subgraph_entries)
            for group in entries:
                entry_dependencies[replica, group].update(_node_id(replica, dep) for dep in op.deps)
            raw_declarations = fields.get("structure_subgraphs")
            for declaration in raw_declarations if isinstance(raw_declarations, list) else ():
                if not isinstance(declaration, dict):
                    raise ModelingError("structure_subgraph_declaration_requires_record")
                key = replica, _text(declaration.get("key"))
                if key in declarations and declarations[key] != declaration:
                    raise ValueError(f"structure_subgraph_conflicting_declaration:{key}")
                declarations[key] = declaration
            member_groups = _subgraph_keys(
                fields.get("structure_subgraph_memberships", JsonNull.NULL), lowering.structure_subgraph_memberships,
            )
            for group in member_groups:
                memberships[replica, group].update(_node_id(replica, child.op_id) for child in expanded)
            is_expanded = op.source_boundary == "call" and expand_calls
            parent = _node_id(replica, op.op_id) if is_expanded else None
            # Fused-call children share one call_id and timing owner.
            call_binding = None
            if is_expanded and (
                native_evidence or lowering.native_call.present or lowering.aclnn_symbol.present
                or lowering.execution_core.present or lowering.invocation_class.present
            ):
                call_binding = project_native_call(op, children=expanded)
            if is_expanded:
                source_calls.append(_json_record({
                    "node_id": parent,
                    "operator": _without_native_call_evidence(structural_native_call(op).to_dict(include_work=False)),
                    "children": [_node_id(replica, child.op_id)
                                 for child in expanded if child.op_id != op.op_id],
                }))
            for child in expanded:
                layer = _layer_structure(model, op.layer, op=op, execution=execution)
                role = lowering.structure_role.text_or("")
                nodes.append(_node(child, replica, source_call=parent, block=_block(op),
                               role=_json_value(role),
                               structure=layer,
                               kernels=kernels, book=book,
                               geometry=resource_geometries.get((replica, child.stage)),
                               shared_call=(None if child.family == "barrier" else call_binding),
                               native_sink=native_calls, outputs_by_id=outputs_by_id,
                               source_layouts_by_id=Slot.of(source_layouts_by_id),
                               semantic_refs=_semantic_refs(child, replica, parent=parent, block=_block(op))))
    ids = {_text(node["node_id"]) for node in nodes}
    if len(ids) != len(nodes):
        raise ValueError("structure_duplicate_node_id")
    external = {dep for node in nodes for dep in map(_text, _array(node["deps"])) if dep not in ids}
    subgraphs = export_subgraphs(
        nodes, declarations,
        memberships, entry_dependencies,
    )
    by_id = {_text(node["node_id"]): node for node in nodes}
    _annotate_subgraphs(subgraphs, by_id)
    resource_operators = _export_resource_operators(
        resource_graphs, resource_geometries, subgraphs, by_id, kernels, book)
    # Normalize each owned record to avoid holding a second DAG during serialization.
    groups: list[_LegacyRecord] = [dict(_json_record(group)) for group in subgraphs]
    payload: _LegacyRecord = {
        "schema_version": SCHEMA_VERSION,
        "model": _json_value(model),
        "execution": _json_value({
            **execution, "expand_calls": expand_calls,
            "replicas": sorted(graphs),
            "kernel_bindings": kernels or {},
        }),
        "nodes": nodes,
        "source_calls": source_calls,
        "subgraphs": list(groups),
        "resource_operators": resource_operators,
        "external_inputs": sorted(external),
    }
    # Include structural math and hints in the verifiable graph identity.
    math_groups: list[WireFields] = [
        {key: _wire_value(value) for key, value in group.items()} for group in groups
    ]
    math_payload: WireFields = {
        **{key: _wire_value(value) for key, value in payload.items()
           if key not in {"nodes", "subgraphs", "resource_operators"}},
        "nodes": [_MathRecord(node) for node in nodes],
        "resource_operators": [_MathRecord(node) for node in resource_operators],
        "subgraphs": math_groups,
    }
    attach_subgraph_math(math_payload)
    for group_record, math_group in zip(groups, math_groups, strict=True):
        group_record["math_summary"] = _legacy_wire(math_group["math_summary"])
    payload["subgraph_math_by_family"] = _legacy_wire(math_payload["subgraph_math_by_family"])
    from mindie_agent.sim.prediction.network.unmodeled_gate import HINT_KEYS, structure_hints
    all_ops = tuple(op for operators in graphs.values() for op in operators)
    hints = structure_hints(all_ops, {"model": project_json(model)})
    if hints:
        payload[HINT_KEYS] = [dict(hint) for hint in hints]
    digest_hex = sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()
    report: _LegacyRecord = {
        **payload,
        "graph_id": "sha256:" + digest_hex,
        "source": _json_value(source),
    }
    if native_calls is not None:
        # Derived invocation evidence stays outside the hash with caller provenance.
        report["native_calls"] = [_json_record({"node_id": node_id, **call.to_dict()})
                                  for node_id, call in native_calls]
        report["native_call_coverage"] = _json_value(
            _native_call_coverage([call for _, call in native_calls], emitted=len(nodes)))
    return report


def structure_inputs_from_graphs(
    case: Case, graphs: Mapping[int, tuple[OpSpec, ...]], *,
    physical_graphs: Mapping[int, Sequence[OpSpec]], phase: Phase, tokens: int,
    context: int = 0, sequences: int | Sequence[int] = 1, scope: Scope = "model",
    source: Mapping[str, JsonValue | PlainJsonValue] | None = None, expand_calls: bool = True,
    apply_body_defaults: bool = True, replicas: Sequence[int] | None = None,
    draft_prepare: bool = False, media_tokens_per_sequence: int | None = None,
) -> tuple[Mapping[int, Sequence[OpSpec]], _StructureOptions]:
    """Build ``build_structure_graph`` inputs from already-lowered cohort graphs."""
    from mindie_agent.sim.prediction.body_defaults import TargetGraphSet, consume_target_declaration
    case = consume_target_declaration(case, graphs)
    cohort_replicas = sorted(graphs)
    selection = graphs.default_selection if isinstance(graphs, TargetGraphSet) else None
    projection: _LegacyRecord = {}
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

    geometry_factory: _GeometryFactory = Geometry

    physical_graphs = {replica: physical_graphs[replica] for replica in graphs}
    geometries: dict[tuple[int, int], Geometry] = {}
    parallel = case.runtime.parallel
    width = parallel.tp * parallel.pcp
    for replica, operators in graphs.items():
        for op in (*operators, *physical_graphs[replica]):
            if op.plan_required or op.execution.fusion.fusion_group_key.present:
                key = replica, op.stage
                if key not in geometries:
                    start = (replica * parallel.pp + op.stage) * width
                    geometry = geometry_factory.from_devices(
                        case.machine.dies[start:start + width],
                        links=case.machine.links,
                        transfer_channels=case.machine.transfer_channels,
                    )
                    geometries[key] = geometry
    software = case.runtime.to_dict()
    selected = {key: software[key] for key in _SOFTWARE_FIELDS if key in software}
    selected["pp_microbatches"] = case.runtime.pp_microbatches
    selected["kernels"] = case.runtime.kernels
    options: _StructureOptions = {
        "model": case.model.to_dict(), "source": source,
        "kernels": case.runtime.kernels, "expand_calls": expand_calls,
        "resource_graphs": physical_graphs, "resource_geometries": geometries,
        "execution": {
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
                f"replica:{replica}/stage:{stage}": _geometry_fields(value)
                for (replica, stage), value in geometries.items()}}
               if geometries else {}),
        },
    }
    return graphs, options


def _geometry_fields(geometry: Geometry) -> _LegacyRecord:
    fields: _LegacyRecord = asdict(geometry)
    return {key: field for key, field in fields.items()
            if key not in {"rates", "compute_peaks", "compute_arch", "datapath"}}
