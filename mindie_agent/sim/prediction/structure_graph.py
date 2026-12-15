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
import struct
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict
from hashlib import sha256
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypedDict, TypeVar

from mindie_agent.sim.catalog import implementation_evidence as _ie
from mindie_agent.sim.ir.bindings import canonical_json_value
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_domain_contracts import StructureMembership
from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.prediction import evaluation as _ev
from mindie_agent.sim.prediction import fusion_regions as _fr
from mindie_agent.sim.prediction import native_binding as _nb
from mindie_agent.sim.prediction.mechanism import OperatorPlan
from mindie_agent.sim.prediction.program.recipes import uses_leaf_program
from mindie_agent.sim.prediction.structure_groups import group_wire_fields
from mindie_agent.sim.prediction.values import uses
from mindie_agent.sim.prediction.values.typed import LoweringValue, produced_values_logical
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import JsonObject, project_json, wire_mapping
from mindie_agent.sim.schema.json_wire import plain_structure_wire as legacy_structure_wire
from mindie_agent.sim.schema.structure_native import StructureOperator, wire_array, wire_map
from mindie_agent.sim.schema.structure_values.layouts import ValueContext
from mindie_agent.sim.schema.subgraph_math import attach_subgraph_math

from . import structure_subgraphs as _ss
from .structure_physical import _node_program_label, node_physical, subgraph_physical

if TYPE_CHECKING:
    from mindie_agent.sim.schema.device_input import TransferChannels
    from mindie_agent.sim.schema.hardware import Device
    from mindie_agent.sim.schema.hardware_links import Link
    from mindie_agent.sim.schema.json_wire import JsonValue, PlainJsonValue
    from mindie_agent.sim.schema.runtime_contracts import Case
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
    from .program.binding import Recipe
    from .structure_types import BodySelection


class _ComparisonScope(Protocol):
    def __call__(self, role: _LegacyValue, members: Sequence[_JsonRecord], /, *, resource: _JsonRecord) -> _LegacyValue: ...


class _LayerStructure(Protocol):
    def __call__(
        self, model: Mapping[str, _LegacyValue], layer: int, /, *, op: LogicalOpNode | None = None,
        execution: Mapping[str, _LegacyValue] | None = None,
    ) -> _LegacyRecord: ...


class _GeometryFactory(Protocol):
    def from_devices(
        self, devices: Sequence[Device], /, *, links: Sequence[Link], transfer_channels: TransferChannels,
    ) -> Geometry: ...


_subgraph_comparison_scope: _ComparisonScope = _ss.subgraph_comparison_scope
_layer_structure: _LayerStructure = _ss.layer_structure

SCHEMA_VERSION = "mindie-model-structure/1"
_SOFTWARE_FIELDS = (
    "parallel", "pp_layer_partition", "graph_mode", "graph_capture_mode", "graph_buckets",
    "graph_capture_keys", "piecewise_capture_keys", "mixed_mode", "splitting_ops", "kv_block_size",
    "moe_recipe", "mc2_chunks", "multistream_overlap_shared_expert", "stack_impl", "stack_version",
    "kernel_format", "attention_policy", "routing", "tensor_layouts", "final_norm_scope", "lowering_passes",
)
_FAMILY_BLOCKS = MappingProxyType({
    "qkv_projection": "attention", "attention": "attention", "rotary": "attention", "cache_store": "attention",
    "kv_compress_epilog": "attention", "indexer_quant_cache": "attention", "kv_cache_write": "attention",
    "gate_up_projection": "ffn", "down_projection": "ffn", "swiglu": "ffn", "grouped_gemm": "ffn",
    "embedding": "embedding", "logits": "logits",
})
_NATIVE_EVIDENCE_KEYS = frozenset(("native_call", "native_call_binding", "observed_aliases"))
_MOE_INIT_MX_GROUP_SIZE = 32
_DEQUANT_KERNEL_SYMBOL = Slot.of(SymbolName("npu_dequant_swiglu_quant"))
_GROUPED_DEQUANT_IMPL = Slot.of("grouped_int32_dequant_swiglu")
_SHARED_DEQUANT_IMPL = Slot.of("ascend_shared_dequant_swiglu_quant")
_SHARED_DEQUANT_METADATA = "dequant_swiglu_quant"

_Value = TypeVar("_Value")
_JsonRecord: TypeAlias = dict[str, "PlainJsonValue"]
_LegacyValue: TypeAlias = "None | JsonNull | bool | int | float | str | Sequence[_LegacyValue] | Mapping[str, _LegacyValue]"
_LegacyRecord: TypeAlias = dict[str, _LegacyValue]


class _StructureOptions(TypedDict):
    model: JsonObject
    source: Mapping[str, JsonValue | PlainJsonValue] | None
    kernels: JsonObject
    expand_calls: bool
    resource_graphs: Mapping[int, Sequence[LogicalOpNode]]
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
    complete = (evidence.get("kernels") in _nb._POSITIVE_EVIDENCE and bool(kernels)
                and all(isinstance(k, dict) and k.get("evidence") in _nb._POSITIVE_EVIDENCE for k in kernels))
    return bool(is_bound and _nb._positive_callable(evidence) and complete
                and "installed_selected_binary_not_established" not in (unresolved or ()))


def _coverage_family_order(key: Iterable[str]) -> tuple[str, ...]:
    return tuple(map(str, key))


def _native_call_coverage(records: Sequence[NativeCallBinding], *, emitted: int) -> _JsonRecord:
    """Coverage of actual exported nodes; unrecorded emissions stay in the denominator."""
    grouped: dict[tuple[str, str, str], _CoverageRow] = {}
    for rec in records:
        key = (rec.family, rec.source_boundary or "declared", rec.recipe or "-")
        row = grouped.setdefault(key, {
            "family": key[0], "source_boundary": key[1], "recipe": key[2], "emitted": 0, "bound": 0,
            "unresolved": 0, "with_entry": 0, "with_source_sha256": 0, "with_kernels": 0,
            "with_core": 0, "fully_paired": 0, "unbound_reasons": {},
        })
        row["emitted"] += 1
        sha = rec.source.get("sha256") if rec.source else None
        is_bound, reasons = _nb._bound_state(rec.evidence, sha, rec.typed, kernels=rec.kernels)
        if is_bound:
            row["bound"] += 1
        else:
            row["unresolved"] += 1
        row["fully_paired"] += int(_is_fully_paired(is_bound, rec.evidence, rec.kernels, rec.unresolved))
        for reason in reasons:
            row["unbound_reasons"][reason] = row["unbound_reasons"].get(reason, 0) + 1
        row["with_entry"] += int(bool(rec.api.get("entry")))
        row["with_source_sha256"] += int(bool(sha))
        row["with_kernels"] += int(bool(rec.kernels))
        row["with_core"] += int(rec.execution_core is not None)
    if emitted < len(records):
        raise ModelingError("coverage_emitted_below_recorded")
    unrecorded, rows = emitted - len(records), tuple(grouped.values())
    bound = sum(r["bound"] for r in rows)
    unresolved = [k for k, r in grouped.items() if r["unresolved"]]
    if unrecorded:
        unresolved.append(("__unrecorded__", "none", "no_binding_record"))
    return _json_record({
        "schema": "mindie-sim/native-call-coverage/1",
        "denominator": {"emitted_operators": emitted, "recorded_bindings": len(records),
                        "unrecorded_emitted": unrecorded, "distinct_source_families": len(grouped)},
        "totals": {
            "bound": bound, "unresolved": emitted - bound,
            "with_entry": sum(r["with_entry"] for r in rows), "with_source_sha256": sum(r["with_source_sha256"] for r in rows),
            "with_kernels": sum(r["with_kernels"] for r in rows), "with_core": sum(r["with_core"] for r in rows),
            "fully_paired": sum(r["fully_paired"] for r in rows),
        },
        "by_source_family": [grouped[k] for k in sorted(grouped)],
        "unresolved_source_families": sorted(unresolved, key=_coverage_family_order),
        "non_claims": ["actual_exported_nodes_only", "no_catalogue_counted_as_coverage"],
    })


def _json_value(value: _Value) -> PlainJsonValue:
    match value:
        case None | JsonNull():
            return None
        case str():
            return sys.intern(str.__str__(value))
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
    if isinstance(result := _json_value(value), dict):
        return result
    raise TypeError("structure_record_must_be_an_object")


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
        case None | JsonNull():
            return JsonNull.NULL
        case str() | int() | float():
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
    if isinstance(wire := _wire_value(value), Mapping):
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
        val = self.fields[key]
        return _MathRecord(val) if isinstance(val, Mapping) else _wire_value(val)

    def __iter__(self) -> Iterator[str]:
        return iter(self.fields)

    def __len__(self) -> int:
        return len(self.fields)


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
    retained = {k: v for k, v in fields.items() if k not in _NATIVE_EVIDENCE_KEYS}
    if isinstance(semantic, dict) and nested:
        retained["semantic_metadata"] = {k: v for k, v in semantic.items() if k not in _NATIVE_EVIDENCE_KEYS}
    return {**operator, "metadata": retained}


def _node_id(replica: int, op_id: str) -> str:
    return f"rank:{replica}/{op_id}"


def _logical_node_structure_wire(node: LogicalOpNode) -> JsonObject:
    """Build non-work structural wire dict directly from ``LogicalOpNode`` (0 ``semantic_projection``)."""
    contract_wire = dict(wire_mapping(project_json(_ie.operator_contract_wire(node)), "structure_node_metadata_invalid"))
    if isinstance(raw_scopes := contract_wire.get("fused_origin_scopes"), list) and any(
        isinstance(item, dict) and "stage" not in item for item in raw_scopes
    ):
        contract_wire.pop("fused_origin_scopes", None)
    for subgraph_key in ("structure_subgraphs", "structure_subgraph_entries", "structure_subgraph_memberships"):
        contract_wire.pop(subgraph_key, None)
    shape: list[JsonValue] = list(_fr.node_payload_shape(node))
    deps: list[JsonValue] = list(dict.fromkeys((*node.data_deps, *node.control_deps), False))
    layout = "strided" if node.logical_attrs.view.value_or(False) else node.quant.weight_layout.text_or("contiguous")
    return {
        "op_id": node.op_id, "family": node.semantic_kind, "phase": node.role, "layer": node.layer_idx,
        "stage": node.stage, "requests": list(node.requests), "semantic_shape": shape, "local_shape": shape,
        "padded_shape": shape, "launch_shape": shape, "dtype": _fr.node_primary_dtype(node).value, "layout": layout,
        "deps": deps, "returns": [s.name for s in node.logical_outputs[1:]], "recipe": _node_program_label(node),
        "stream": node.stream, "source_boundary": node.source_boundary, "metadata": contract_wire,
    }


def _block_logical(node: LogicalOpNode, cert: _ie.OperatorRecipeSpec | None = None, *, wire: JsonObject | None = None) -> str:
    low = node.execution.lowering
    if low.structure_block.present:
        return low.structure_block.value
    if (node.op_id.endswith(".final_norm") or node.op_id == "final_norm"
            or low.structure_role.text_or("") == "final_norm" or low.implementation.text_or("") == "final_norm"):
        return "logits"
    if cert is not None:
        return cert.block
    if node.semantic_kind in _FAMILY_BLOCKS:
        return _FAMILY_BLOCKS[node.semantic_kind]
    return _ie.operator_birth_certificate(wire if wire is not None else _logical_node_structure_wire(node)).block


def _semantic_refs_logical(
    node: LogicalOpNode, replica: int, *, parent: str | None = None, block: str | None = None,
    legacy_fields: JsonObject | None = None,
) -> list[WireMap]:
    refs: list[WireMap] = []
    if node.layer_idx >= 0:
        refs.append({"kind": "layer", "name": str(node.layer_idx), "role": block if block else "layer"})
    raw_groups = _fr.lookup_or(legacy_fields, "structure_subgraph_memberships", JsonNull.NULL) if legacy_fields else JsonNull.NULL
    for group in _subgraph_keys(raw_groups, node.execution.lowering.structure_subgraph_memberships):
        refs.append({"kind": "subgraph", "name": f"rank:{replica}/subgraph:{group}", "role": "member"})
    origins = legacy_fields.get("fused_origin_scopes") if legacy_fields is not None else None
    for origin in origins if isinstance(origins, list) else ():
        if isinstance(origin, dict) and origin.get("layer") is not None:
            rb = origin.get("block")
            refs.append({"kind": "layer", "name": str(origin["layer"]), "role": _wire_value(rb if rb else "layer")})
    if parent is not None:
        refs.append({"kind": "operator", "name": parent, "role": "source_call"})
    unique: list[WireMap] = []
    for ref in refs:
        if ref not in unique:
            unique.append(ref)
    return unique


def _mxfp8_scale_cols(width: int) -> int:
    return math.ceil(math.ceil(width / _MOE_INIT_MX_GROUP_SIZE) / 2) * 2


def _moe_init_tensor_contract(node: LogicalOpNode) -> Contract | None:
    moe = node.execution.moe
    if not moe.moe_init_routing.present:
        return None
    g = moe.moe_init_routing.value
    tokens, topk, width, experts = g.logical_rows.value_or(0), g.top_k.value_or(moe.top_k.value_or(0)), g.width.value_or(0), moe.num_experts.value_or(0)
    if min(tokens, topk, width, experts) <= 0:
        return None
    rows = tokens * topk
    return ("moe_init_routing_mxfp8_active", "MoeInitRoutingV3",
            (((tokens, width), "bf16", "ND"), ((tokens, topk), "int32", "ND")),
            (((rows, width), "fp8_e4m3", "ND"), ((rows,), "int32", "ND"),
             ((experts,), "int64", "ND"), ((rows, _mxfp8_scale_cols(width)), "fp8_e8m0", "ND")))


def _grouped_tensor_contract_logical(node: LogicalOpNode) -> Contract | None:
    shape = _fr.node_primary_shape(node)
    if len(shape) != 2:
        return None
    matrix = node.execution.matrix.value_or(MatrixExecutionDeclaration())
    groups = matrix.expert_rows.value_or(matrix.rows_by_expert.value_or(()))
    low = node.execution.lowering
    is_grouped = (low.implementation == _GROUPED_DEQUANT_IMPL
                  or (bool(groups) and (low.kernel == _DEQUANT_KERNEL_SYMBOL or matrix.variant == Slot.of("dequant_swiglu_quant"))))
    rows, width = shape
    if not is_grouped or not groups or sum(groups) != rows:
        return None
    alloc = matrix.matrix_input_capacity_shape.value_or(shape)[0]
    empty = ((), JsonNull.NULL, JsonNull.NULL)
    return ("native_tensor_abi", "DequantSwigluQuant", (
        ((alloc, width * 2), "int32", "ND"), ((len(groups), width * 2), "fp32", "ND"), ((alloc,), "fp32", "ND"),
        empty, empty, empty, ((len(groups),), "int64", "ND")), (((alloc, width), "int8", "ND"), ((alloc,), "fp32", "ND")))


def _shared_tensor_contract_logical(node: LogicalOpNode, operator: JsonObject) -> Contract | None:
    """Active seven-input/two-output ABI."""
    shape, tb = _fr.node_primary_shape(node), node.execution.fusion.transform_boundary
    is_shared = node.execution.lowering.implementation == _SHARED_DEQUANT_IMPL or (tb.present and tb.value.implementation == _SHARED_DEQUANT_IMPL)
    if not is_shared or len(shape) != 2 or min(shape) < 1:
        return None
    rows, width, fields = shape[0], shape[1], _structure_fields(operator)
    cfg = fields.get(_SHARED_DEQUANT_METADATA)
    if not isinstance(cfg, dict):
        return None
    q = node.quant
    as_shape = q.activation_scale_shape.value_or(())
    if (cfg.get("rows") != rows or cfg.get("width") != width or cfg.get("gate_width") != 2 * width
            or (q.input_format.text_or("") or fields.get("input_format")) != "int32"
            or (q.output_format.text_or("") or fields.get("output_format")) != "int8"
            or (q.weight_scale_format.text_or("") or fields.get("weight_scale_format")) != "fp32"
            or cfg.get("weight_scale_format") != "fp32"
            or (q.activation_scale_format.text_or("") or fields.get("activation_scale_format")) != "fp32"
            or cfg.get("activation_scale_format") != "fp32"
            or (as_shape if as_shape else fields.get("activation_scale_shape")) not in ((rows,), [rows])
            or cfg.get("activation_scale_shape") != [rows]
            or any(cfg.get(k) is not False or fields.get(k) is not False for k in ("bias", "group_index", "quant_scale", "quant_offset"))):
        return None
    return ("dequant_swiglu_quant_active", "DequantSwigluQuant", ((rows, 2 * width), "int32", "ND"),
            ((2 * width,), "fp32", "ND"), ((rows,), "fp32", "ND"), ((rows, width), "int8", "ND"), ((rows,), "fp32", "ND"))


def _native_tensor_contract_logical(node: LogicalOpNode, operator: JsonObject) -> Contract | None:
    if node.semantic_kind == "moe_init_routing":
        return _moe_init_tensor_contract(node)
    if node.semantic_kind == "dequant_swiglu_quant":
        grouped = _grouped_tensor_contract_logical(node)
        return grouped if grouped is not None else _shared_tensor_contract_logical(node, operator)
    return None


def _contraction_source_ids_logical(node: LogicalOpNode) -> tuple[str, ...]:
    fusion = node.execution.fusion
    typed = fusion.fusion_boundary if fusion.fusion_boundary.present else fusion.transform_boundary
    if typed.present and typed.value.replaced_occurrences:
        return tuple(dict.fromkeys(typed.value.replaced_occurrences, False))
    return tuple(dict.fromkeys(fusion.fusion_semantic_ids, False)) if fusion.fusion_semantic_ids else (node.op_id,)


def _layer_structure_logical(
    model: Mapping[str, _LegacyValue], node: LogicalOpNode, execution: Mapping[str, _LegacyValue],
) -> _LegacyRecord:
    rw = node.execution.rewrite
    is_draft = bool(
        (rw.present and rw.value.model_scope.text_or("") == "draft")
        or node.role == "draft" or node.speculative_role.present or node.op_id.startswith(("draft", "draft_prefill."))
    )
    if not is_draft:
        return _layer_structure(model, node.layer_idx, op=None, execution=execution)
    aux = model.get("auxiliary")
    draft_plans: Sequence[_LegacyValue] = ()
    if isinstance(aux, Mapping):
        sw = execution.get("software")
        raw_mode: _LegacyValue = None
        if isinstance(sw, Mapping):
            spec_in = sw.get("speculative_input")
            if isinstance(spec_in, Mapping) and "draft_mode" in spec_in:
                raw_mode = spec_in["draft_mode"]
            if not raw_mode:
                sw_fields = sw.get("metadata")
                if isinstance(sw_fields, Mapping) and "draft_mode" in sw_fields:
                    raw_mode = sw_fields["draft_mode"]
        mode = str(raw_mode) if raw_mode else ""
        for name in (("dspark", "mtp") if mode in {"dspark", "verify", "draft_verify"} else ("mtp", "dspark")):
            spec = aux.get(name)
            if isinstance(spec, Mapping) and isinstance(spec.get("layer_plans"), Sequence) and spec["layer_plans"]:
                draft_plans = _array(spec["layer_plans"])
                break
    return _layer_structure({"layer_plans": draft_plans}, node.layer_idx, op=None, execution=execution)


def _blocker_records_for_nodes(nodes: Iterable[LogicalOpNode]) -> tuple[dict[str, WireValue], ...]:
    """Project only unmodeled ``LogicalOpNode``s for ``unmodeled_gate``."""
    return tuple(
        {
            "op_id": n.op_id, "layer": n.layer_idx, "recipe": _node_program_label(n),
            "metadata": {"blocks_timing": True, "unmodeled_component": n.execution.runtime.unmodeled_component.value,
                         "attention_kind": n.execution.attention.attention.text_or("unmodeled")},
        }
        for n in nodes if n.execution.runtime.unmodeled_component.present
    )


def _node(
    op: LogicalOpNode, replica: int, *, source_call: str | None = None, block: str | None = None,
    role: _LegacyValue = None, structure: Mapping[str, _LegacyValue] | None = None,
    kernels: Mapping[str, JsonValue] | None = None, book: ExecutionProgramSelection | None = None,
    geometry: Geometry | None = None, shared_call: NativeCallBinding | None = None,
    native_sink: list[tuple[str, NativeCallBinding]] | None = None,
    semantic_refs: Sequence[WireMap] | None = None,
    outputs_by_id: dict[str, tuple[WireMap, ...]] | None = None,
    lowering_outputs_by_id: dict[str, tuple[LoweringValue, ...]] | None = None,
    source_layouts_by_id: Slot[dict[str, tuple[LayoutDeclaration, ...]]] = EMPTY_SLOT,
) -> _JsonRecord:
    plan: OperatorPlan | Recipe | None = None
    node = op
    is_leaf = uses_leaf_program(node) or node.semantic_kind == "native_fusion"
    if (geometry is not None and node.source_boundary != "call"
            and (not is_leaf or _node_program_label(node) in _required_book(book).recipes)):
        node, plan = _ev.prepare_program_logical(_required_book(book), node, geometry)
    node_id = _node_id(replica, node.op_id)
    full_operator = _logical_node_structure_wire(node)
    structural_node = _nb.structural_native_call(node)
    operator = _without_native_call_evidence(
        full_operator if structural_node is node else _logical_node_structure_wire(structural_node)
    )
    from mindie_agent.sim.schema.structure_contracts import comparison_scope, predicted_contract

    structure_operator = StructureOperator.from_wire(operator)
    native_contract = _native_tensor_contract_logical(node, operator)
    matched = predicted_contract(
        structure_operator, native_tensor_contract=Slot.of(native_contract) if native_contract is not None else EMPTY_SLOT,
    )
    contract = legacy_structure_wire(matched.value) if matched.present else None
    active_outputs = {} if outputs_by_id is None else outputs_by_id
    active_lowering = {} if lowering_outputs_by_id is None else lowering_outputs_by_id
    source_layout_index = source_layouts_by_id.value_or({})
    produced_lowering: tuple[LoweringValue, ...] = ()
    with contextlib.suppress(KeyError, ValueError, TypeError):
        produced_lowering = produced_values_logical(node)
    produced = tuple(_wire_record(value) for value in produced_lowering)
    producer_inputs: tuple[WireMap, ...] = ()
    if active_lowering and node.semantic_kind in {"swiglu", "dequant_swiglu_quant"}:
        with contextlib.suppress(KeyError, ValueError, TypeError):
            producer_inputs = tuple(_wire_record(v) for v in uses.producer_input_values_logical(node, outputs_by_id=active_lowering))
    structure_record = _ie.operator_structure(
        full_operator, matched, semantic_refs=() if semantic_refs is None else semantic_refs, owner_id=node_id,
        context=ValueContext(active_outputs, source_layout_index, produced, producer_inputs),
    )
    active_outputs[node.op_id] = tuple(map(wire_map, wire_array(structure_record["values"]["outputs"])))
    if produced_lowering:
        active_lowering[node.op_id] = produced_lowering
    source_layout_index[node.op_id] = structure_operator.values.source_layouts
    low = node.execution.lowering
    bound_plan = plan if isinstance(plan, OperatorPlan) else None
    binding: NativeCallBinding | None = None
    if (native_sink is not None or low.native_call.present or low.aclnn_symbol.present
            or low.execution_core.present or low.invocation_class.present):
        binding = (
            _nb.member_physical_view(shared_call, bound_plan, node if plan is not None else None)
            if shared_call is not None
            else _nb.project_native_call(node, plan=bound_plan, prepared=node if plan is not None else None)
        )
    cert = structure_record["birth_certificate"]
    absorbed = _contraction_source_ids_logical(node)
    deps_src = tuple(dict.fromkeys((*node.data_deps, *node.control_deps), False))
    recipe_val = _node_program_label(node)
    payload = {
        "node_id": node_id, "op_id": node.op_id, "replica": replica, "layer": node.layer_idx, "stage": node.stage,
        "block": block if block is not None else _block_logical(node, cert, wire=full_operator),
        "submodule": cert.submodule, "backend_stack": cert.backend_stack, "readiness": cert.readiness, "source_ref": cert.source_ref,
        "role": role if role is not None else low.structure_role.text_or(""),
        "structure": {} if structure is None else structure,
        "family": node.semantic_kind,
        "phase": node.role, "recipe": recipe_val,
        "deps": [_node_id(replica, dep) for dep in deps_src], "operator": operator, "contract": contract,
        "values": legacy_structure_wire(structure_record["values"]),
        "semantic_refs": legacy_structure_wire(structure_record["semantic_refs"]),
        "native_candidates": legacy_structure_wire(structure_record["native_candidates"]),
        "native_execution": legacy_structure_wire(structure_record["native_execution"]),
        "representation_gaps": legacy_structure_wire(structure_record["gaps"]),
        "implementation": legacy_structure_wire(_ie.native_implementation(operator, matched).value_or({})),
        **node_physical(structural_node, recipe_bindings=kernels, book=book),
        "physical_work_basis": (
            ("prepared_source_plan" if plan is not None else "source_declaration_without_resource_geometry")
            if node.source_boundary == "kernel" else "operator_declaration"
        ),
        "contract_scope": legacy_structure_wire(comparison_scope(structure_operator)),
        "boundary": node.source_boundary if node.source_boundary else "semantic",
        "lineage": {
            "source_call_id": source_call, "fused_from": node.execution.fusion.member_recipes,
            "semantic_recipe": recipe_val, **({"absorbed_source_ops": list(absorbed)} if absorbed else {}),
        },
    }
    if binding is not None and native_sink is not None:
        native_sink.append((node_id, binding))
    return _json_record(payload)


def _fusion_execution_state(
    candidates: list[_JsonRecord], selected: _JsonRecord | None,
) -> tuple[_LegacyRecord, _JsonRecord | None]:
    if selected and selected.get("native"):
        cand = next((c for c in candidates if c["native"] == selected["native"]), None)
        if cand is not None:
            cand.update(selected=True, status="selected_declared")
        return ({
            "kind": "selected_native_fusion", "selection_state": "selected_declared",
            "selected": {**selected, "candidate_id": (cand or {}).get("candidate_id")},
            "observed": False, "reason": "one selected region boundary covers every semantic member",
        }, cand)
    if selected:
        return ({
            "kind": "selected_native_fusion_boundary", "selection_state": "selected_declared",
            "selected": {**selected, "candidate_id": None}, "observed": False,
            "reason": "a plan is selected but its native API is not unique",
        }, None)
    return ({
        "kind": "selected_native_fusion_boundary",
        "selection_state": "multiple_compatible_unselected" if candidates else "unresolved",
        "selected": None, "observed": False, "reason": "fusion boundary is replaced but no native API is selected",
    }, None)


def _export_resource_operators(
    resource_graphs: Mapping[int, Sequence[LogicalOpNode]] | None,
    resource_geometries: Mapping[tuple[int, int], Geometry], subgraphs: list[_LegacyRecord],
    by_id: Mapping[str, _JsonRecord], kernels: Mapping[str, JsonValue] | None, book: ExecutionProgramSelection,
) -> list[_JsonRecord]:
    """Project selected resource boundaries and their covered semantic nodes."""
    if resource_graphs is None:
        return []
    resource_operators: list[_JsonRecord] = []
    groups = {_text(g["subgraph_id"]): g for g in subgraphs}
    member_sets = {id(g): set(map(_text, _array(g["node_ids"]))) for g in subgraphs}
    by_first: dict[str, list[_LegacyRecord]] = defaultdict(list)
    for g in subgraphs:
        if mids := _array(g["node_ids"]):
            by_first[_text(mids[0])].append(g)
    for replica, operators in sorted(resource_graphs.items()):
        outputs_by_id: dict[str, tuple[WireMap, ...]] = {}
        lowering_by_id: dict[str, tuple[LoweringValue, ...]] = {}
        source_layouts_by_id: dict[str, tuple[LayoutDeclaration, ...]] = {}
        for op in operators:
            fusion = op.execution.fusion
            if not fusion.fusion_group_key.present or not fusion.fusion_boundary.present:
                continue
            key = f"rank:{replica}/subgraph:{fusion.fusion_group_key.value}"
            group = groups[key]
            block = group["block"]
            res = _node(
                op, replica, block=None if block is None else _text(block), role=group["role"],
                structure=_record(group["structure"]), kernels=kernels, book=book,
                geometry=resource_geometries.get((replica, op.stage)),
                semantic_refs=tuple(map(_wire_record, _array(group["semantic_refs"]))) if group["semantic_refs"] else None,
                outputs_by_id=outputs_by_id, lowering_outputs_by_id=lowering_by_id,
                source_layouts_by_id=Slot.of(source_layouts_by_id),
            )
            resource_operators.append(res)
            group["resource_boundary"] = {
                **_wire_record(project_json(fusion.fusion_boundary.value)),
                "operator_ids": [res["node_id"]], "kind": "selected_native_fusion",
            }
            member_nodes = [by_id[_text(mid)] for mid in _array(group["node_ids"])]
            f_status: tuple[_LegacyValue, _LegacyValue] = _ss.resolve_subgraph_fusion_status(group, member_nodes, resource_bound=True)
            group["fusion_status"], group["fusion_reason"] = f_status
            group["physical_work"], group["physical_signature"] = res["physical_work"], res["physical_signature"]
            group["contract_scope"] = _subgraph_comparison_scope(group["role"], member_nodes, resource=res)
            candidates = [dict(_json_record(c)) for c in _array(res["native_candidates"])]
            raw_sel = _record(res["native_execution"] or {}).get("selected")
            selected = _json_record(raw_sel) if raw_sel else None
            fusion_exec, sel_cand = _fusion_execution_state(candidates, selected)
            group["native_candidates"], group["native_execution"] = candidates, fusion_exec
            gaps = list(_array(group.get("representation_gaps") or ()))
            if selected and selected.get("native") and sel_cand is None:
                gaps.append({"code": "selected_native_not_in_candidates", "detail": {"selected": selected["native"]}})
            group["representation_gaps"] = gaps
            members = member_sets[id(group)]
            internal: _JsonRecord = {"kind": "internal_to_selected_native_fusion", "subgraph_id": key, "operator_ids": [res["node_id"]]}
            covered: _JsonRecord = {"kind": "covered_by_fused_region", "selection_state": "covered", "selected": None,
                                    "observed": False, "region": key, "reason": "member work belongs to the region's selected native boundary"}
            for m in members:
                by_id[m].update(event_matchable=False, resource_boundary=internal, native_execution=covered)
                for other in _fr.lookup_or(by_first, m, ()):
                    if other is not group and member_sets[id(other)] <= members:
                        other.update(event_matchable=False, resource_boundary=internal, native_execution=covered)
    return resource_operators


def _annotate_subgraphs(subgraphs: list[_LegacyRecord], by_id: Mapping[str, _JsonRecord]) -> None:
    for group in subgraphs:
        group.update(subgraph_physical(by_id, group))
        refs: list[WireValue] = [{"kind": "operator", "name": k, "role": _wire_value(by_id[k]["family"])}
                                 for k in map(_text, _array(group["node_ids"]))]
        group["semantic_refs"] = refs or None
        region = _ie.region_structure(_wire_value(group.get("implementation") or {}), region_id=_text(group["subgraph_id"]), semantic_refs=refs)
        group.update((k, _legacy_wire(v)) for k, v in region.items())
        group.setdefault("representation_gaps", [])


def _allowed_phases(phase: str, execution: Mapping[str, _LegacyValue]) -> set[str]:
    allowed = {phase, "denoise"} if phase == "denoise_step" else ({phase, "prefill", "decode"} if phase == "mixed" else {phase})
    if phase in {"prefill", "decode", "mixed"}:
        allowed.add("idle")
    if "decode" in allowed:
        allowed.add("draft")
    if "prefill" in allowed and execution.get("draft_prepare"):
        allowed.update({"draft", "draft_prefill"})
    return allowed


def build_structure_graph(
    ops: Sequence[LogicalOpNode] | Mapping[int, Sequence[LogicalOpNode]], *, model: Mapping[str, _LegacyValue],
    execution: Mapping[str, _LegacyValue], kernels: Mapping[str, JsonValue] | None = None,
    source: Mapping[str, JsonValue | PlainJsonValue] | None = None, expand_calls: bool = True,
    resource_graphs: Mapping[int, Sequence[LogicalOpNode]] | None = None,
    resource_geometries: Mapping[tuple[int, int], Geometry] | None = None, native_evidence: bool = False,
) -> _LegacyRecord:
    """Export a declared pure-SSA ``LogicalOpNode`` DAG without timing execution."""
    provided = ops if isinstance(ops, Mapping) else {0: ops}
    graphs = {r: tuple(operators) for r, operators in provided.items()}
    phase = _text(execution["phase"])
    allowed_phases = _allowed_phases(phase, execution)
    book = _ev.select_execution_programs({} if kernels is None else kernels)
    geoms = {} if resource_geometries is None else resource_geometries
    nodes, source_calls = list[_JsonRecord](), list[_JsonRecord]()
    native_calls: list[tuple[str, NativeCallBinding]] | None = [] if native_evidence else None
    declarations: dict[tuple[int, str], JsonObject] = {}
    entry_dependencies: dict[tuple[int, str], set[str]] = defaultdict(set)
    memberships: dict[tuple[int, str], set[str]] = defaultdict(set)
    for replica, operators in sorted(graphs.items()):
        outputs_by_id: dict[str, tuple[WireMap, ...]] = {}
        lowering_by_id: dict[str, tuple[LoweringValue, ...]] = {}
        source_layouts_by_id: dict[str, tuple[LayoutDeclaration, ...]] = {}
        for node in operators:
            if node.role not in allowed_phases:
                raise ValueError(f"structure_phase_mismatch:{node.op_id}:{node.role}:{phase}")
            is_mc2 = node.semantic_kind == "mc2_protocol" and node.source_boundary == "kernel"
            expanded: tuple[LogicalOpNode, ...] = (
                (node,) if (not expand_calls or is_mc2) else _ev.expand_programs_logical(book, (node,))
            )
            op_wire = _logical_node_structure_wire(node)
            fields, low = _structure_fields(op_wire), node.execution.lowering
            op_deps = tuple(dict.fromkeys((*node.data_deps, *node.control_deps), False))
            for g in _subgraph_keys(_fr.lookup_or(fields, "structure_subgraph_entries", JsonNull.NULL), low.structure_subgraph_entries):
                entry_dependencies[replica, g].update(_node_id(replica, dep) for dep in op_deps)
            raw_decls = fields.get("structure_subgraphs")
            legacy_decls = raw_decls if isinstance(raw_decls, list) else []
            seen_decl_keys = {_text(d.get("key")) for d in legacy_decls if isinstance(d, dict)}
            typed_decls = [
                group_wire_fields(g, node) for g in low.structure_subgraphs if g.key not in seen_decl_keys
            ]
            for decl in (*legacy_decls, *typed_decls):
                if not isinstance(decl, dict):
                    raise ModelingError("structure_subgraph_declaration_requires_record")
                key = replica, _text(decl.get("key"))
                if key in declarations and declarations[key] != decl:
                    raise ValueError(f"structure_subgraph_conflicting_declaration:{key}")
                declarations[key] = decl
            for g in _subgraph_keys(_fr.lookup_or(fields, "structure_subgraph_memberships", JsonNull.NULL), low.structure_subgraph_memberships):
                memberships[replica, g].update(_node_id(replica, c.op_id) for c in expanded)
            is_expanded = node.source_boundary == "call" and expand_calls
            parent = _node_id(replica, node.op_id) if is_expanded else None
            call_binding: NativeCallBinding | None = None
            if is_expanded and (
                native_evidence or low.native_call.present or low.aclnn_symbol.present
                or low.execution_core.present or low.invocation_class.present
            ):
                call_binding = _nb.project_native_call(node, children=expanded)
            if is_expanded:
                parent_wire = _logical_node_structure_wire(_nb.structural_native_call(node))
                source_calls.append(_json_record({
                    "node_id": parent, "operator": _without_native_call_evidence(parent_wire),
                    "children": [_node_id(replica, c.op_id) for c in expanded if c.op_id != node.op_id],
                }))
            op_block, role_val = _block_logical(node, wire=op_wire), _json_value(low.structure_role.text_or(""))
            layer_val = _layer_structure_logical(model, node, execution)
            for child in expanded:
                nodes.append(_node(
                    child, replica, source_call=parent, block=op_block, role=role_val, structure=layer_val,
                    kernels=kernels, book=book, geometry=geoms.get((replica, child.stage)),
                    shared_call=None if child.semantic_kind == "barrier" else call_binding, native_sink=native_calls,
                    outputs_by_id=outputs_by_id, lowering_outputs_by_id=lowering_by_id,
                    source_layouts_by_id=Slot.of(source_layouts_by_id),
                    semantic_refs=_semantic_refs_logical(child, replica, parent=parent, block=op_block),
                ))
    ids = {_text(n["node_id"]) for n in nodes}
    if len(ids) != len(nodes):
        raise ValueError("structure_duplicate_node_id")
    external = {d for n in nodes for d in map(_text, _array(n["deps"])) if d not in ids}
    subgraphs = _ss.export_subgraphs(nodes, declarations, memberships, entry_dependencies)
    by_id = {_text(n["node_id"]): n for n in nodes}
    _annotate_subgraphs(subgraphs, by_id)
    resource_operators = _export_resource_operators(resource_graphs, geoms, subgraphs, by_id, kernels, book)
    groups: list[_LegacyRecord] = [dict(_json_record(g)) for g in subgraphs]
    payload: _LegacyRecord = {
        "schema_version": SCHEMA_VERSION, "model": _json_value(model),
        "execution": _json_value({**execution, "expand_calls": expand_calls, "replicas": sorted(graphs),
                                  "kernel_bindings": {} if kernels is None else kernels}),
        "nodes": nodes, "source_calls": source_calls, "subgraphs": list(groups),
        "resource_operators": resource_operators, "external_inputs": sorted(external),
    }
    math_groups: list[WireFields] = [{k: _wire_value(v) for k, v in g.items()} for g in groups]
    math_payload: WireFields = {
        **{k: _wire_value(v) for k, v in payload.items() if k not in {"nodes", "subgraphs", "resource_operators"}},
        "nodes": [_MathRecord(n) for n in nodes], "resource_operators": [_MathRecord(n) for n in resource_operators],
        "subgraphs": math_groups,
    }
    attach_subgraph_math(math_payload)
    for g_rec, m_rec in zip(groups, math_groups, strict=True):
        g_rec["math_summary"] = _legacy_wire(m_rec["math_summary"])
    payload["subgraph_math_by_family"] = _legacy_wire(math_payload["subgraph_math_by_family"])
    from mindie_agent.sim.prediction.network.unmodeled_gate import HINT_KEYS, structure_hints

    blocker_inputs = _blocker_records_for_nodes(n for ops_r in graphs.values() for n in ops_r)
    if hints := structure_hints(blocker_inputs, {"model": project_json(model)}):
        payload[HINT_KEYS] = [dict(h) for h in hints]
    digest = sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    report: _LegacyRecord = {**payload, "graph_id": "sha256:" + digest, "source": _json_value(source)}
    if native_calls is not None:
        report["native_calls"] = [_json_record({"node_id": nid, **call.to_dict()}) for nid, call in native_calls]
        report["native_call_coverage"] = _json_value(_native_call_coverage([c for _, c in native_calls], emitted=len(nodes)))
    return report


def _collect_resource_geometries(
    case: Case, replica_ops: Mapping[int, Sequence[LogicalOpNode]], physical: Mapping[int, Sequence[LogicalOpNode]],
) -> dict[tuple[int, int], Geometry]:
    from mindie_agent.sim.prediction.mechanism import Geometry

    factory: _GeometryFactory = Geometry
    parallel = case.runtime.parallel
    width, geometries = parallel.tp * parallel.pcp, dict[tuple[int, int], Geometry]()
    for replica, ops in replica_ops.items():
        for op in (*ops, *physical[replica]):
            needs = op.source_boundary == "kernel" or op.execution.lowering.program_execution.present
            if needs or op.execution.fusion.fusion_group_key.present:
                key = replica, op.stage
                if key not in geometries:
                    start = (replica * parallel.pp + op.stage) * width
                    geometries[key] = factory.from_devices(
                        case.machine.dies[start:start + width], links=case.machine.links, transfer_channels=case.machine.transfer_channels,
                    )
    return geometries


def _consume_target_graphs(case: Case, graphs: Mapping[int, Sequence[LogicalOpNode]]) -> tuple[Case, BodySelection | None]:
    from mindie_agent.sim.prediction import structure_types as _bd

    if isinstance(graphs, _bd.LogicalTargetGraphSet):
        return _bd.consume_target_declaration(case, graphs), graphs.default_selection
    return _bd.consume_target_declaration(
        case, {r: ops if isinstance(ops, _bd.LogicalTargetOperators) else tuple(ops) for r, ops in graphs.items()},
    ), None


def _plain_canonical_mapping(value: Mapping[str, JsonValue]) -> _LegacyValue:
    match value:
        case {"$f64": str(bits)}:
            return float(struct.unpack(">d", bytes.fromhex(bits.removeprefix("0x")))[0])
        case {"$tuple": list(items)} | {"$frozenset": list(items)}:
            return [_plain_canonical_value(item) for item in items]
        case {"$slot": True, "v": inner} | {"$metric": "present", "v": inner} | {"$enum": _, "v": inner}:
            return _plain_canonical_value(inner)
        case {"$slot": _} | {"$metric": _}:
            return None
        case {"$map": list(pairs)} | {"$type": _, "fields": list(pairs)}:
            return {
                str(k): _plain_canonical_value(v)
                for pair in pairs if isinstance(pair, list) and len(pair) == 2 for k, v in (pair,)
            }
        case _:
            return {str(k): _plain_canonical_value(v) for k, v in value.items()}


def _plain_canonical_value(value: JsonValue) -> _LegacyValue:
    match value:
        case None | JsonNull.NULL:
            return None
        case bool() | int() | float() | str():
            return value
        case list():
            return [_plain_canonical_value(item) for item in value]
        case Mapping():
            return _plain_canonical_mapping(value)
        case _:
            return None


def structure_inputs_from_graphs(
    case: Case, graphs: Mapping[int, Sequence[LogicalOpNode]], *,
    physical_graphs: Mapping[int, Sequence[LogicalOpNode]], phase: Phase, tokens: int, context: int = 0,
    sequences: int | Sequence[int] = 1, scope: Scope = "model",
    source: Mapping[str, JsonValue | PlainJsonValue] | None = None, expand_calls: bool = True,
    apply_body_defaults: bool = True, replicas: Sequence[int] | None = None,
    draft_prepare: bool = False, media_tokens_per_sequence: int | None = None,
) -> tuple[Mapping[int, Sequence[LogicalOpNode]], _StructureOptions]:
    """Build ``build_structure_graph`` inputs from already-lowered cohort graphs."""
    case, selection = _consume_target_graphs(case, graphs)
    cohort_replicas = sorted(graphs)
    projection: _LegacyRecord = {}
    selected_graphs: Mapping[int, Sequence[LogicalOpNode]] = graphs
    if replicas is not None:
        chosen = sorted(set(replicas))
        if not chosen or any(type(r) is not int or r not in graphs for r in chosen):
            raise ValueError("structure_replica_projection_requires_cohort_members")
        projection = {"cohort_replicas": cohort_replicas,
                      "replica_projection": {"selected": chosen, "basis": "serialization_only_after_full_cohort_traffic_binding"}}
        selected_graphs = {r: graphs[r] for r in chosen}
    selected_physical: dict[int, Sequence[LogicalOpNode]] = {r: physical_graphs[r] for r in selected_graphs}
    geometries = _collect_resource_geometries(case, selected_graphs, selected_physical)
    raw_software = _plain_canonical_value(canonical_json_value(case.runtime))
    software = raw_software if isinstance(raw_software, Mapping) else {}
    selected: dict[str, _LegacyValue] = {k: software[k] for k in _SOFTWARE_FIELDS if k in software}
    if "speculative_input" in software:
        selected["speculative_input"] = software["speculative_input"]
    selected["pp_microbatches"], selected["kernels"] = case.runtime.pp_microbatches, case.runtime.kernels
    options: _StructureOptions = {
        "model": case.model.to_dict(), "source": source, "kernels": case.runtime.kernels, "expand_calls": expand_calls,
        "resource_graphs": selected_physical, "resource_geometries": geometries,
        "execution": {
            "phase": phase, "tokens": tokens, "context": context, "sequences": sequences, "scope": scope, "software": selected,
            **({"media_tokens_per_sequence": int(media_tokens_per_sequence)} if media_tokens_per_sequence is not None else {}),
            **({"draft_prepare": True} if draft_prepare else {}),
            **({"apply_body_defaults": apply_body_defaults, "default_mechanisms": selection} if scope == "body" else {}),
            **projection, "replica_scope": "first_independent_dp_cohort", "replica_axis": "data_parallel",
            "shard_scope": "representative_tp_pcp_shard", "stage_scope": "all_pipeline_stages",
            **({"resource_geometry": {f"replica:{r}/stage:{s}": _geometry_fields(v) for (r, s), v in geometries.items()}} if geometries else {}),
        },
    }
    return selected_graphs, options


def _geometry_fields(geometry: Geometry) -> _LegacyRecord:
    fields: _LegacyRecord = asdict(geometry)
    return {k: f for k, f in fields.items() if k not in {"rates", "compute_peaks", "compute_arch", "datapath"}}
