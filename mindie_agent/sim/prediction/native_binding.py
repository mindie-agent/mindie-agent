# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""One normalized actual-invocation identity for declared native call boundaries.

[Role] Join an existing ``OpSpec``/``OperatorPlan`` boundary to the real ACLNN,
  Triton, CANN-kernel or HCCL entry that performs it, and carry the typed call
  arguments and physical work into the structure/profiler consumer.
[Invariants] The record is metadata only: it never prices, selects a core,
  admits/rejects an operator or fabricates a symbol.  A source call may expand
  into several declared kernels; those children keep one ``call_id`` and are
  charged once at their timing owner.  Unknown evidence stays in ``unresolved``.
[Timeouts & Locks] Pure finite metadata arithmetic; no I/O, device or locks.
[Side-Effect Policy] Returns immutable bindings; never imports a hardware
  runtime, weights, the profiler or a model catalogue.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypeGuard

from mindie_agent.contracts.abi_registry.symbols import (
    CANN_CALL_NAMESPACE,
    CANN_ERROR_SYMBOL_UNRESOLVED,
    CANN_NATIVE_KIND_KEY,
)
from mindie_agent.contracts.abi_signatures import lookup_abi_signature
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import CanonicalValueEncoder, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import JsonNull, JsonObject, PlainJsonValue
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.stack import StackValue

if TYPE_CHECKING:
    from .mechanism import OperatorPlan
    from .program.recipes import RecipeBinding

_NativeValue: TypeAlias = (
    "StackValue | CaptureSegmentKey | SourceRef | None | Sequence[_NativeValue] | Mapping[str, _NativeValue]"
)


def _is_record(value: _NativeValue) -> TypeGuard[Mapping[str, _NativeValue]]:
    return isinstance(value, Mapping)


def _record(value: _NativeValue) -> dict[str, _NativeValue]:
    if _is_record(value):
        return {key: None if item is JsonNull.NULL else item for key, item in value.items()}
    return {}


def _is_array(value: _NativeValue) -> TypeGuard[Sequence[_NativeValue]]:
    return isinstance(value, (tuple, list))


def _array(value: _NativeValue) -> Sequence[_NativeValue]:
    if isinstance(value, (list, tuple)):
        return value
    return ()


def _records(value: _NativeValue) -> tuple[dict[str, _NativeValue], ...]:
    return tuple(_record(row) for row in _array(value) if _is_record(row))


class _OperatorFamily(Protocol):
    @property
    def family(self) -> str: ...


def _abi_ecosystem(op_type: str) -> str:
    signature = lookup_abi_signature(op_type=op_type)
    if signature is None:
        raise ModelingError(f"native_call_abi_missing:{op_type}")
    return signature.ecosystem


_CANN_BACKEND = _abi_ecosystem("Matmul")
_CUSTOM_BACKEND = _abi_ecosystem("MoeGatingTopKHash")

SCHEMA = "mindie-sim/native-call-binding/1"
NATIVE_CALL_METADATA_KEY = "native_call_binding"

#: Execution classes a producer may prove.  These are declarations, not a
#: name->core rule; anything else remains unresolved.
PROVED_CORES = frozenset(("aic", "aiv", "mix", "aicpu", "hccl", "host"))
_NAMESPACES = frozenset((
    CANN_CALL_NAMESPACE,
    "torch",
    "torch_npu",
    "hccl",
    "cann_kernel",
    "triton",
    _CUSTOM_BACKEND,
    "catlass",
    "third_party_wheel",
))
_NAMESPACE_TO_ABI_BACKEND: Mapping[str, str] = MappingProxyType({
    CANN_CALL_NAMESPACE: _CANN_BACKEND,
    "hccl": "hccl_mc2",
    "torch": "torch_npu",
    "torch_npu": "torch_npu",
    "triton": "triton",
    _CUSTOM_BACKEND: _CUSTOM_BACKEND,
    "catlass": "catlass",
    "third_party_wheel": "third_party_wheel",
})
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
#: Evidence values that positively resolve a callable or kernel identity.
_POSITIVE_EVIDENCE = frozenset(("established", "source_declared"))


def _is_sha256_hex(value: _NativeValue) -> bool:
    return isinstance(value, str) and bool(_SHA256_HEX_RE.fullmatch(value))


def _positive_callable(evidence: Mapping[str, _NativeValue]) -> bool:
    return (evidence.get("entry") in _POSITIVE_EVIDENCE
            or evidence.get("aclnn_symbol") in _POSITIVE_EVIDENCE)


def _bound_state(
    evidence: Mapping[str, _NativeValue],
    source_sha256: _NativeValue,
    typed: Mapping[str, _NativeValue],
    kernels: Sequence[Mapping[str, _NativeValue]] | None = None,
) -> tuple[bool, list[str]]:
    """True bound = callable/entry OR resolved kernel, plus source and typed ABI."""
    has_callable = _positive_callable(evidence)
    has_resolved_kernel = (
        any(
            isinstance(kernel, dict)
            and bool((_text(kernel.get("name")) or "").strip())
            and kernel.get("evidence") in _POSITIVE_EVIDENCE
            for kernel in kernels
        ) if kernels is not None
        else evidence.get("kernels") in _POSITIVE_EVIDENCE)
    has_kernels = (evidence.get("kernels") in (_POSITIVE_EVIDENCE | {"partial"})
                   and has_resolved_kernel)
    has_call = has_callable or has_kernels
    reasons = []
    if not has_call:
        reasons.append("no_bound_entry_or_kernel")
    if not _is_sha256_hex(source_sha256):
        reasons.append("source_sha256_unresolved")
    if not isinstance(typed, dict) or not _is_sha256_hex(typed.get("signature_hash")):
        reasons.append("typed_abi_unresolved")
    return has_call and not reasons, reasons


def _jsonable(value: _NativeValue) -> PlainJsonValue:
    if value is JsonNull.NULL or value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return ({str(key): _jsonable(item) for key, item in value.items()}
            if _is_record(value) else str(value))


def _digest(value: _NativeValue) -> str:
    payload = json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"),
                         allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def _text(value: _NativeValue) -> str | None:
    return value if isinstance(value, str) and value else None


def _source_record(raw: _NativeValue) -> dict[str, _NativeValue] | None:
    raw = raw.to_dict() if isinstance(raw, SourceRef) else _record(raw)
    if not raw:
        return None
    record: dict[str, _NativeValue] = {"repository": _text(raw.get("repository")),
              "path": _text(raw.get("path") or raw.get("relative_path")),
              "sha256": _text(raw.get("sha256") or raw.get("source_sha256")),
              "symbol": _text(raw.get("symbol")),
              "revision": _text(raw.get("revision") or raw.get("base_revision")),
              "state": _text(raw.get("source_state") or raw.get("state")) or "unknown"}
    return record if record["path"] or record["sha256"] else None


def _first_source(op: OpSpec) -> dict[str, _NativeValue] | None:
    lowering = op.execution.lowering
    source = lowering.source if lowering.source.present else lowering.native_source
    if not source.present and lowering.native_call.present:
        source = lowering.native_call.value.source
    if source.present:
        value = source.value
        return _source_record({
            "repository": value.repository, "relative_path": value.path,
            "source_sha256": value.sha256, "revision": value.revision, "symbol": value.symbol,
            "source_state": (
                lowering.native_call.value.source_state if lowering.native_call.present
                and isinstance(lowering.native_call.value, _CallEvidenceDeclaration) else None
            ),
        })
    if op.kernel_binding.present and op.kernel_binding.value.source_ref.present:
        return _source_record(op.kernel_binding.value.source_ref.value)
    return None


def _typed_payload(
    op: OpSpec,
    *,
    include_launch: bool = True,
) -> dict[str, _NativeValue]:
    """Declared call fields; a fused grid belongs to each selected kernel."""
    shapes: dict[str, _NativeValue] = {
        "local": list(op.local_shape), "padded": list(op.padded_shape),
    }
    if include_launch:
        shapes["launch"] = list(op.launch_shape)
    attrs: dict[str, _NativeValue] = {}
    view = op.execution.attention.attention_tensor_view
    if view.present:
        for name, tensor in (
            ("query", view.value.query), ("key", view.value.key),
            ("value", view.value.value), ("output", view.value.output),
            ("block_table", view.value.block_table), ("sequence_lengths", view.value.sequence_lengths),
        ):
            if tensor.present:
                shapes[name] = list(tensor.value.shape.value_or(()))
        attrs["query_layout"] = view.value.query_layout.text_or("")
        attrs["kv_layout"] = view.value.kv_layout.text_or("")
    operands = op.execution.operands
    if operands.present:
        if operands.value.group_list_shape.present:
            shapes["group_list"] = operands.value.group_list_shape.value
        if operands.value.group_list_dtype.present:
            attrs["group_list_dtype"] = operands.value.group_list_dtype.value
    typed: dict[str, _NativeValue] = {"dtype": op.dtype or None,
             "layout": op.layout or "contiguous",
             "shapes": {key: shapes[key] for key in sorted(shapes) if shapes[key]},
             "attrs": {key: attrs[key] for key in sorted(attrs)},
             "rank_width": max((len(_array(value)) for value in shapes.values()), default=0)}
    payload = (
        {**typed, "matrix_flops": _jsonable(op.matrix_flops)}
        if include_launch
        else dict(typed)
    )
    typed["signature_hash"] = _digest(payload)
    return typed


def _api_payload(op: OpSpec) -> dict[str, _NativeValue]:
    lowering = op.execution.lowering
    call = lowering.native_call.value_or(NativeCallDeclaration())
    symbol = lowering.aclnn_symbol.value.value if lowering.aclnn_symbol.present else None
    entry = symbol or call.abi_id.value_or("") or lowering.api.value_or("") or None
    collective = family_is_hccl(op)
    if collective and symbol is not None:
        raise ModelingError("hccl_call_cannot_carry_aclnn_symbol")
    kinds = (*call.native_kinds, *(kind.value for kind in lowering.native_kinds))
    if lowering.native_kind.present:
        kinds = (*kinds, lowering.native_kind.value.value)
    return {
        "namespace": "hccl" if collective else CANN_CALL_NAMESPACE if symbol else None,
        "entry": entry, "aclnn_symbol": symbol, "version": None,
        "candidates": sorted(set(kinds)) if entry is None else [],
    }


def family_is_hccl(op: OpSpec | _OperatorFamily, meta: Mapping[str, _NativeValue] | None = None) -> bool:
    """Genuine collective boundary by declared family/selection, never by name text."""
    meta = meta or {}
    return (op.family in {"collective", "hccl_boundary", "hccl_local", "allreduce",
                          "allgather", "reduce_scatter", "alltoall", "alltoallv"}
            or "hccl_selection" in meta or "hccl_phase" in meta)


def _normalize_kernels(items: Iterable[_NativeValue]) -> tuple[dict[str, _NativeValue], ...]:
    """Normalize declared kernel rows, keeping the first row for each name."""
    unique: dict[str, dict[str, _NativeValue]] = {}
    for raw in items:
        if _is_record(raw) and raw.get("name"):
            name = str(raw["name"])
            record: dict[str, _NativeValue] = {"name": name, "role": _text(raw.get("role")) or "unknown",
                      "source_path": _text(raw.get("source_path")),
                      "source_sha256": _text(raw.get("source_sha256")),
                      "evidence": _text(raw.get("evidence")) or "source_declared"}
            for key in ("launch_shape", "source_stages", "variant", "count"):
                if raw.get(key) is not None:
                    record[key] = _jsonable(raw[key])
            unique.setdefault(name, record)
    return tuple(unique.values())


def _kernel_records(op: OpSpec, children: Sequence[OpSpec]) -> tuple[dict[str, _NativeValue], ...]:
    records: list[_NativeValue] = []
    for child in (op, *children):
        if child is not op and child.op_id == op.op_id and child.family == "barrier":
            continue
        lowering = child.execution.lowering
        native = lowering.native_call.value_or(NativeCallDeclaration())
        implementation = lowering.native_implementation.value_or(NativeCallDeclaration())
        names = native.native_kinds or implementation.native_kinds or tuple(kind.value for kind in lowering.native_kinds)
        if not names and lowering.native_kind.present:
            names = (lowering.native_kind.value.value,)
        source = _first_source(child) or {}
        records.extend({
            "name": name, "role": lowering.structure_role.text_or("unknown"),
            "source_path": source.get("path"), "source_sha256": source.get("sha256"),
            "launch_shape": list(child.launch_shape) if child.launch_shape else None,
            "evidence": "source_declared",
        } for name in names)
    return _normalize_kernels(records)


def _explicit_core(op: OpSpec) -> str | None:
    lowering = op.execution.lowering
    program = lowering.program_execution
    candidates = (
        lowering.execution_core.text_or(""), lowering.invocation_class.text_or(""),
        program.value.execution_class.text_or("") if program.present else "",
    )
    return next((value for value in candidates if value in PROVED_CORES), None)


def _merges(
    explicit: Mapping[str, _NativeValue],
    derived: Mapping[str, _NativeValue],
) -> dict[str, _NativeValue]:
    """Explicit producer fields win; missing keys still derive from the op."""
    result = dict(derived)
    api = _record(derived.get("api"))
    api.update({key: value for key, value in _record(explicit.get("api")).items()
                if value is not None})
    result["api"] = api
    typed = _record(derived.get("typed"))
    declared_typed = _record(explicit.get("typed"))
    if declared_typed:
        typed.update({key: value for key, value in declared_typed.items()
                      if key not in {"shapes", "attrs"}})
        for key in ("shapes", "attrs"):
            if isinstance(declared_typed.get(key), dict):
                typed[key] = {**_record(typed.get(key)), **_record(declared_typed.get(key))}
        typed["signature_hash"] = _digest({
            key: typed[key] for key in
            ("dtype", "layout", "shapes", "attrs", "occurrence_attrs", "rank_width")
            if key in typed})
    result["typed"] = typed
    for key in ("source", "execution_core", "unresolved", "non_claims"):
        if explicit.get(key) not in (None, (), [], {}):
            result[key] = explicit[key]
    if normalized := _normalize_kernels(_array(explicit.get("kernels"))):
        result["kernels"] = normalized
    if explicit.get("members"):
        result["members"] = explicit["members"]
    if explicit.get("occurrence"):
        result["occurrence"] = _jsonable(explicit["occurrence"])
    if explicit.get("observed_aliases"):
        result["observed_aliases"] = _jsonable(explicit["observed_aliases"])
    return result


_NativeFieldValue: TypeAlias = (
    "JsonNull | bool | int | float | str | CaptureSegmentKey | SourceRef | None"
    " | tuple[_NativeFieldValue, ...] | _NativeArray | _NativeObject"
)


@dataclass(frozen=True, slots=True)
class NativeField:
    name: str
    value: _NativeFieldValue


@dataclass(frozen=True, slots=True)
class _NativeObject:
    fields: tuple[NativeField, ...]


@dataclass(frozen=True, slots=True)
class _NativeArray:
    values: tuple[_NativeFieldValue, ...]


def _freeze_native_value(value: _NativeValue) -> _NativeFieldValue:
    if _is_record(value):
        return _NativeObject(freeze_native_fields(value))
    match value:
        case list():
            return _NativeArray(tuple(map(_freeze_native_value, value)))
        case None | JsonNull() | bool() | int() | float() | str() | CaptureSegmentKey() | SourceRef():
            return value
        case _:
            return tuple(map(_freeze_native_value, value))


def freeze_native_fields(fields: Mapping[str, _NativeValue]) -> tuple[NativeField, ...]:
    return tuple(NativeField(name, _freeze_native_value(value)) for name, value in fields.items())


def _native_value(value: _NativeFieldValue) -> _NativeValue:
    match value:
        case _NativeObject(fields):
            return native_fields(fields)
        case _NativeArray(values):
            return list(map(_native_value, values))
        case tuple():
            return tuple(map(_native_value, value))
        case _:
            return value


def native_fields(fields: tuple[NativeField, ...]) -> dict[str, _NativeValue]:
    return {entry.name: _native_value(entry.value) for entry in fields}


@dataclass(frozen=True, slots=True)
class _NativeBindingFields:
    call_id: str
    op_id: str
    family: str
    recipe: str
    source_boundary: str
    api_fields: tuple[NativeField, ...]
    source_fields: tuple[NativeField, ...] | None
    typed_fields: tuple[NativeField, ...]
    occurrence_fields: tuple[NativeField, ...]
    alias_fields: tuple[_NativeObject, ...]
    kernel_fields: tuple[_NativeObject, ...]
    member_op_ids: tuple[str, ...]
    execution_core: str | None
    owner_fields: tuple[NativeField, ...]
    evidence_fields: tuple[NativeField, ...]
    unresolved: tuple[str, ...]
    physical_fields: tuple[NativeField, ...] | None
    non_claims: tuple[str, ...]


class NativeCallBinding(_NativeBindingFields):
    """Immutable typed description of one actual native invocation."""

    __slots__ = ()

    def __init__(
        self, call_id: str, op_id: str, family: str, recipe: str, source_boundary: str,
        api: Mapping[str, _NativeValue], source: Mapping[str, _NativeValue] | None,
        typed: Mapping[str, _NativeValue], occurrence: Mapping[str, _NativeValue] | None = None,
        observed_aliases: Sequence[Mapping[str, _NativeValue]] = (),
        kernels: Sequence[Mapping[str, _NativeValue]] = (), member_op_ids: tuple[str, ...] = (),
        execution_core: str | None = None, timing_owner: Mapping[str, _NativeValue] | None = None,
        evidence: Mapping[str, _NativeValue] | None = None, unresolved: tuple[str, ...] | None = None,
        physical: Mapping[str, _NativeValue] | None = None,
        non_claims: tuple[str, ...] = ("static", "no_hardware_dispatch_claim", "no_measured_duration_claim"),
    ) -> None:
        super().__init__(
            call_id, op_id, family, recipe, source_boundary,
            freeze_native_fields(api), None if source is None else freeze_native_fields(source),
            freeze_native_fields(typed), freeze_native_fields(occurrence or {}),
            tuple(_NativeObject(freeze_native_fields(row)) for row in observed_aliases),
            tuple(_NativeObject(freeze_native_fields(row)) for row in kernels),
            member_op_ids, execution_core, freeze_native_fields(timing_owner or {}),
            freeze_native_fields(evidence or {}), unresolved or (),
            None if physical is None else freeze_native_fields(physical), non_claims,
        )

    @property
    def api(self) -> dict[str, _NativeValue]:
        return native_fields(self.api_fields)

    @property
    def source(self) -> dict[str, _NativeValue] | None:
        return None if self.source_fields is None else native_fields(self.source_fields)

    @property
    def typed(self) -> dict[str, _NativeValue]:
        return native_fields(self.typed_fields)

    @property
    def occurrence(self) -> dict[str, _NativeValue]:
        return native_fields(self.occurrence_fields)

    @property
    def observed_aliases(self) -> tuple[dict[str, _NativeValue], ...]:
        return tuple(native_fields(row.fields) for row in self.alias_fields)

    @property
    def kernels(self) -> tuple[dict[str, _NativeValue], ...]:
        return tuple(native_fields(row.fields) for row in self.kernel_fields)

    @property
    def timing_owner(self) -> dict[str, _NativeValue]:
        return native_fields(self.owner_fields)

    @property
    def evidence(self) -> dict[str, _NativeValue]:
        return native_fields(self.evidence_fields)

    @property
    def physical(self) -> dict[str, _NativeValue] | None:
        return None if self.physical_fields is None else native_fields(self.physical_fields)

    def with_payload(
        self, *, physical: Mapping[str, _NativeValue], typed: Mapping[str, _NativeValue] | None = None,
        occurrence: Mapping[str, _NativeValue] | None = None,
    ) -> NativeCallBinding:
        return NativeCallBinding(
            self.call_id, self.op_id, self.family, self.recipe, self.source_boundary, self.api,
            self.source, self.typed if typed is None else typed,
            self.occurrence if occurrence is None else occurrence, self.observed_aliases, self.kernels,
            self.member_op_ids, self.execution_core, self.timing_owner, self.evidence,
            self.unresolved, physical, self.non_claims,
        )

    def to_dict(self) -> dict[str, _NativeValue]:
        return {"schema": SCHEMA, "call_id": self.call_id, "op_id": self.op_id,
                "family": self.family, "recipe": self.recipe,
                "source_boundary": self.source_boundary, "api": self.api, "source": self.source,
                "typed": self.typed, "occurrence": dict(self.occurrence),
                "observed_aliases": [dict(row) for row in self.observed_aliases],
                "kernels": [dict(row) for row in self.kernels],
                "members": {"op_ids": list(self.member_op_ids), "charge": "call",
                            "charge_note": "priced once at timing_owner.op_id"},
                "execution_core": self.execution_core, "timing_owner": dict(self.timing_owner),
                "evidence": dict(self.evidence), "unresolved": list(self.unresolved),
                "physical": self.physical, "non_claims": list(self.non_claims)}

    def prepare_args(self) -> dict[str, _NativeValue]:
        """Complete typed invocation arguments for a prepare-only caller."""
        return {"dtype": self.typed.get("dtype"), "layout": self.typed.get("layout"),
                "shapes": _jsonable(self.typed.get("shapes") or {}),
                "attrs": _jsonable({**_record(self.typed.get("attrs")),
                                    **(self.occurrence or {})})}

    def forward(self) -> dict[str, _NativeValue]:
        """Consumer view: typed args + physical work, not a serialized ledger."""
        return {"call_id": self.call_id, "typed": self.typed, "api": self.api,
                "source": self.source, "physical": self.physical,
                "timing_owner": self.timing_owner}

    @property
    def bound(self) -> bool:
        return _bound_state(
            self.evidence, (self.source or {}).get("sha256"), self.typed, self.kernels)[0]

    @property
    def symbol(self) -> str:
        return str(self.api.get("aclnn_symbol") or self.api.get("entry") or "")

    @property
    def backend_kind(self) -> str:
        ns = str(self.api.get("namespace") or "")
        if ns == "cann_kernel":
            return _CANN_BACKEND if self.api.get("aclnn_symbol") else "cann_kernel"
        return _NAMESPACE_TO_ABI_BACKEND.get(ns, ns)

    @property
    def owner_repo(self) -> str:
        return str((self.source or {}).get("repository") or "")

    @property
    def device_kernels(self) -> tuple[str, ...]:
        return tuple(str(row["name"]) for row in self.kernels if row.get("name"))

    def to_metadata(self) -> tuple[tuple[str, dict[str, _NativeValue]], ...]:
        """Serialize this binding into canonical ``native-call wire`` key-value pairs."""
        return ((NATIVE_CALL_METADATA_KEY, self.to_dict()),)

    @classmethod
    def from_metadata(
        cls,
        metadata: Mapping[str, _NativeValue | NativeCallBinding] | Sequence[tuple[str, _NativeValue | NativeCallBinding]],
    ) -> NativeCallBinding:
        """Decode a canonical ``NativeCallBinding`` from ``native-call wire``."""
        raw = _binding_from_entries(metadata)
        if isinstance(raw, NativeCallBinding):
            raw = raw.to_dict()
        if not _is_record(raw):
            raise ModelingError("native_call_binding_metadata_missing")
        raw = _record(raw)
        schema = raw.get("schema")
        if schema is not None and schema != SCHEMA:
            raise ModelingError(f"native_call_metadata_schema_invalid:{schema!r}")
        for required in ("call_id", "op_id", "family", "recipe", "source_boundary", "api", "typed"):
            if raw.get(required) is None:
                raise ModelingError(f"native_call_metadata_missing_field:{required}")
        if not isinstance(raw["api"], Mapping) or not isinstance(raw["typed"], Mapping):
            raise ModelingError("native_call_metadata_api_or_typed_invalid")
        api_dict = _record(raw["api"])
        typed_dict = _record(raw["typed"])
        namespace = api_dict.get("namespace")
        if namespace is not None and namespace not in _NAMESPACES:
            raise ModelingError(f"native_call_namespace_unknown:{namespace}")
        kernels_tuple = _records(raw.get("kernels"))
        has_api_call = bool(
            namespace
            and (
                (_text(api_dict.get("entry")) or "").strip()
                or (_text(api_dict.get("aclnn_symbol")) or "").strip()
            )
        )
        has_named_kernel = any((_text(row.get("name")) or "").strip() for row in kernels_tuple)
        if not has_api_call and not has_named_kernel:
            raise ModelingError("native_call_metadata_missing_callable_or_kernel")
        source_dict = _record(raw["source"]) if isinstance(raw.get("source"), Mapping) else None
        if source_dict is not None and "sha256" in source_dict and source_dict["sha256"] is not None:
            src_sha = source_dict["sha256"]
            if not isinstance(src_sha, str) or not _SHA256_HEX_RE.fullmatch(src_sha):
                raise ModelingError("native_call_metadata_source_sha256_invalid")
        if "signature_hash" in typed_dict and typed_dict["signature_hash"] is not None:
            sig_sha = typed_dict["signature_hash"]
            if not isinstance(sig_sha, str) or not _SHA256_HEX_RE.fullmatch(sig_sha):
                raise ModelingError("native_call_metadata_signature_hash_invalid")
        exec_core = str(raw["execution_core"]) if raw.get("execution_core") is not None else None
        raw_ev = _record(raw["evidence"]) if isinstance(raw.get("evidence"), Mapping) else {}
        if raw_ev:
            derived_ev = _evidence(api_dict, source_dict, kernels_tuple, exec_core)
            if raw_ev.get("entry") in _POSITIVE_EVIDENCE and derived_ev["entry"] not in _POSITIVE_EVIDENCE:
                raise ModelingError("native_call_metadata_evidence_contradicts_api_entry")
            if raw_ev.get("entry") == "established" and derived_ev["entry"] != "established":
                raise ModelingError("native_call_metadata_evidence_unverified_established")
            if raw_ev.get("aclnn_symbol") in _POSITIVE_EVIDENCE and derived_ev["aclnn_symbol"] not in _POSITIVE_EVIDENCE:
                raise ModelingError("native_call_metadata_evidence_contradicts_aclnn_symbol")
            if raw_ev.get("aclnn_symbol") == "established" and derived_ev["aclnn_symbol"] != "established":
                raise ModelingError("native_call_metadata_evidence_unverified_established")
            if raw_ev.get("kernels") in _POSITIVE_EVIDENCE and derived_ev["kernels"] not in _POSITIVE_EVIDENCE:
                raise ModelingError("native_call_metadata_evidence_contradicts_kernels")
        raw_members = raw.get("members")
        member_ids = (
            tuple(str(x) for x in _array(raw_members.get("op_ids")))
            if _is_record(raw_members)
            else tuple(str(x) for x in _array(raw.get("member_op_ids")))
        )
        return cls(
            call_id=str(raw["call_id"]),
            op_id=str(raw["op_id"]),
            family=str(raw["family"]),
            recipe=str(raw["recipe"]),
            source_boundary=str(raw["source_boundary"]),
            api=api_dict,
            source=source_dict,
            typed=typed_dict,
            occurrence=_record(raw.get("occurrence")),
            observed_aliases=_records(raw.get("observed_aliases")),
            kernels=kernels_tuple,
            member_op_ids=member_ids,
            execution_core=exec_core,
            timing_owner=_record(raw.get("timing_owner")),
            evidence=raw_ev,
            unresolved=tuple(str(x) for x in _array(raw.get("unresolved"))),
            physical=_record(raw["physical"]) if isinstance(raw.get("physical"), Mapping) else None,
            non_claims=tuple(str(x) for x in (_array(raw.get("non_claims")) or self_non_claims())),
        )


def _binding_from_entries(
    source: Mapping[str, _NativeValue | NativeCallBinding]
    | Sequence[tuple[str, _NativeValue | NativeCallBinding]],
) -> _NativeValue | NativeCallBinding:
    if isinstance(source, Mapping):
        return source.get(NATIVE_CALL_METADATA_KEY)
    for key, value in reversed(source):
        if key == NATIVE_CALL_METADATA_KEY:
            return value
    return None


def _kernel_evidence(kernels: Sequence[Mapping[str, _NativeValue]]) -> str:
    """Zero evidenced kernels stay unresolved; mixed or binary-only is partial."""
    if not kernels:
        return "unresolved"
    evidences = [row.get("evidence") for row in kernels]
    if all(ev in (None, "", "unresolved") for ev in evidences):
        return "unresolved"
    if all(ev in _POSITIVE_EVIDENCE for ev in evidences):
        return "established" if all(ev == "established" for ev in evidences) else "source_declared"
    return "partial"


def _evidence(
    api: Mapping[str, _NativeValue],
    source: Mapping[str, _NativeValue] | None,
    kernels: Sequence[Mapping[str, _NativeValue]],
    core: str | None,
) -> dict[str, str]:
    # "established" stays reserved for a verified symbol/entry; a declared
    # source identity is source_declared even when the entry string is exact.
    verified = api.get("verified") is True
    entry = ("established" if api.get("entry") and verified else
             "source_declared" if api.get("entry") else "unresolved")
    symbol = ("not_applicable" if api.get("namespace") == "hccl" else
              "established" if api.get("aclnn_symbol") and verified else
              "source_declared" if api.get("aclnn_symbol") else "unresolved")
    return {"entry": entry, "aclnn_symbol": symbol,
            "source": "source_declared" if source else "unresolved",
            "typed_args": "source_declared", "kernels": _kernel_evidence(kernels),
            "core": "proved" if core else "not_declared"}


@dataclass(frozen=True, slots=True)
class _DeclaredKernel:
    name: str
    role: str
    evidence: str
    source_path: str | None
    source_sha256: str | None
    launch_shape: tuple[int, ...]
    source_stages: tuple[int | str, ...]
    variant: str | int | None
    count: int | None

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "name": encode(self.name), "role": encode(self.role), "evidence": encode(self.evidence),
            "source_path": encode(self.source_path), "source_sha256": encode(self.source_sha256),
            "launch_shape": encode(self.launch_shape), "source_stages": encode(self.source_stages),
            "variant": encode(self.variant), "count": encode(self.count),
        }

    @classmethod
    def from_wire(cls, row: Mapping[str, _NativeValue]) -> _DeclaredKernel:
        variant, count = row.get("variant"), row.get("count")
        return cls(
            str(row["name"]), str(row["role"]), str(row["evidence"]),
            _text(row.get("source_path")), _text(row.get("source_sha256")),
            _shape(row.get("launch_shape")),
            tuple(item for item in _array(row.get("source_stages")) if isinstance(item, (int, str))),
            variant if isinstance(variant, (int, str)) else None,
            count if isinstance(count, int) else None,
        )

    def to_wire(self) -> dict[str, _NativeValue]:
        return {key: value for key, value in (
            ("name", self.name), ("role", self.role), ("evidence", self.evidence),
            ("source_path", self.source_path), ("source_sha256", self.source_sha256),
            ("launch_shape", self.launch_shape), ("source_stages", self.source_stages),
            ("variant", self.variant), ("count", self.count),
        ) if value not in (None, ())}


@dataclass(frozen=True, slots=True)
class _ObservedAlias:
    rank_id: str | int | None
    logical_rank: str | int | None
    global_task_id: str | int | None
    stream_id: str | int | None
    task_id: str | int | None
    connection_id: str | int | None
    device_id: str | int | None
    start_ns: str | int | None
    end_ns: str | int | None
    compute_name: str | int | None
    comm_name: str | int | None

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "rank_id": encode(self.rank_id), "logical_rank": encode(self.logical_rank),
            "global_task_id": encode(self.global_task_id), "stream_id": encode(self.stream_id),
            "task_id": encode(self.task_id), "connection_id": encode(self.connection_id),
            "device_id": encode(self.device_id), "start_ns": encode(self.start_ns), "end_ns": encode(self.end_ns),
            "compute_name": encode(self.compute_name), "comm_name": encode(self.comm_name),
        }

    @classmethod
    def from_wire(cls, row: Mapping[str, _NativeValue]) -> _ObservedAlias:
        return cls(
            _identifier(row.get("rank_id")), _identifier(row.get("logical_rank")),
            _identifier(row.get("global_task_id")), _identifier(row.get("stream_id")),
            _identifier(row.get("task_id")), _identifier(row.get("connection_id")),
            _identifier(row.get("device_id")), _identifier(row.get("start_ns")), _identifier(row.get("end_ns")),
            _identifier(row.get("compute_name")), _identifier(row.get("comm_name")),
        )

    def to_wire(self) -> dict[str, _NativeValue]:
        return {key: value for key, value in (
            ("rank_id", self.rank_id), ("logical_rank", self.logical_rank),
            ("global_task_id", self.global_task_id), ("stream_id", self.stream_id), ("task_id", self.task_id),
            ("connection_id", self.connection_id), ("device_id", self.device_id),
            ("start_ns", self.start_ns), ("end_ns", self.end_ns),
            ("compute_name", self.compute_name), ("comm_name", self.comm_name),
        ) if value is not None}


def _identifier(value: _NativeValue) -> str | int | None:
    return value if isinstance(value, (str, int)) else None


def _shape(value: _NativeValue) -> tuple[int, ...]:
    return tuple(_shape_extent(item) for item in _array(value))


def _shape_extent(value: _NativeValue) -> int:
    if isinstance(value, int):
        return value
    raise ModelingError("native_call_shape_extent_requires_integer")


@dataclass(frozen=True, slots=True)
class _CallEvidenceDeclaration(NativeCallDeclaration):
    """Source evidence used by the existing native-call receipt projection."""
    namespace: str | None = None
    version: str | int | None = None
    source_state: str | None = None
    dtype: str | None = None
    layout: str | None = None
    native_kind: str | None = None
    query_layout: str | None = None
    kv_layout: str | None = None
    group_list_dtype: str | None = None
    block_table: tuple[tuple[int, ...], ...] = ()
    context_lengths: tuple[int, ...] = ()
    seq_lengths: tuple[int, ...] = ()
    kernels: tuple[_DeclaredKernel, ...] = ()
    aliases: tuple[_ObservedAlias, ...] = ()
    members: tuple[str, ...] = ()
    unresolved_reasons: tuple[str, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            **NativeCallDeclaration.canonical_fields(self, encode),
            "namespace": encode(self.namespace), "version": encode(self.version),
            "source_state": encode(self.source_state), "dtype": encode(self.dtype), "layout": encode(self.layout),
            "native_kind": encode(self.native_kind), "query_layout": encode(self.query_layout),
            "kv_layout": encode(self.kv_layout), "group_list_dtype": encode(self.group_list_dtype),
            "block_table": encode(self.block_table), "context_lengths": encode(self.context_lengths),
            "seq_lengths": encode(self.seq_lengths), "kernels": encode(self.kernels), "aliases": encode(self.aliases),
            "members": encode(self.members), "unresolved_reasons": encode(self.unresolved_reasons),
        }

    def signature(self) -> NativeCallDeclaration:
        return NativeCallDeclaration(
            abi_id=self.abi_id, source=self.source, native_kinds=self.native_kinds,
        )

    def receipt_fields(self, symbol: str | None) -> dict[str, _NativeValue]:
        attrs = {
            key: value for key, value in (
                (CANN_NATIVE_KIND_KEY, self.native_kind), ("aclnn_symbol", symbol if self.native_kind else None),
                ("query_layout", self.query_layout), ("kv_layout", self.kv_layout),
                ("group_list_dtype", self.group_list_dtype),
            ) if value is not None
        }
        typed = {
            key: value for key, value in (
                ("dtype", self.dtype), ("layout", self.layout), ("attrs", attrs),
                ("shapes", {tensor.port.value: tensor.shape.value for tensor in self.inputs if tensor.shape.present}),
            ) if value
        }
        occurrence = {key: value for key, value in (
            ("block_table", self.block_table), ("context_lengths", self.context_lengths),
            ("seq_lengths", self.seq_lengths),
        ) if value}
        return {
            "api": {"namespace": self.namespace, "version": self.version},
            "typed": typed or None, "kernels": [kernel.to_wire() for kernel in self.kernels],
            "observed_aliases": [alias.to_wire() for alias in self.aliases],
            "members": self.members, "unresolved": self.unresolved_reasons, "occurrence": occurrence,
        }


def declare_native_call(
    op: OpSpec,
    *,
    api: Mapping[str, _NativeValue] | None = None,
    source: Mapping[str, _NativeValue] | None = None,
    typed: Mapping[str, _NativeValue] | None = None,
    kernels: Sequence[_NativeValue] | None = None,
    execution_core: str | None = None,
    unresolved: Sequence[str] = (),
    members: Mapping[str, _NativeValue] | Sequence[str] | None = None,
    occurrence: Mapping[str, _NativeValue] | None = None,
    observed_aliases: Sequence[Mapping[str, _NativeValue]] | None = None,
) -> OpSpec:
    """Attach a producer's provable fields; an empty declaration is rejected."""
    if not any((api, source, typed, kernels, execution_core, unresolved, members, occurrence, observed_aliases)):
        raise ModelingError("native_call_declaration_empty")
    api = api or {}
    source_values = _source_record(source)
    symbol = _text(api.get("aclnn_symbol"))
    entry = _text(api.get("entry")) or symbol
    source_slot: Slot[DeclarationSource]
    if source_values is None:
        source_slot = EMPTY_SLOT
    else:
        source_slot = Slot.of(DeclarationSource(
            name=str(source_values["symbol"] or entry or ""),
            repository=str(source_values["repository"] or ""),
            path=str(source_values["path"] or ""),
            revision=str(source_values["revision"] or ""),
            sha256=str(source_values["sha256"] or ""),
            symbol=str(source_values["symbol"] or ""),
        ))
    lowering = op.execution.lowering
    typed = typed or {}
    attrs = _record(typed.get("attrs"))
    occurrence = occurrence or {}
    declared_kernels = tuple(map(_DeclaredKernel.from_wire, _normalize_kernels(kernels or ())))
    declared_members = members.get("op_ids") if _is_record(members) else members
    declaration = _CallEvidenceDeclaration(
        abi_id=Slot.of(entry) if entry else EMPTY_SLOT,
        source=source_slot,
        native_kinds=tuple(kernel.name for kernel in declared_kernels),
        namespace=_text(api.get("namespace")), version=_identifier(api.get("version")),
        source_state=_text(source_values.get("state")) if source_values else None,
        dtype=_text(typed.get("dtype")), layout=_text(typed.get("layout")),
        native_kind=_text(attrs.get(CANN_NATIVE_KIND_KEY)), query_layout=_text(attrs.get("query_layout")),
        kv_layout=_text(attrs.get("kv_layout")), group_list_dtype=_text(attrs.get("group_list_dtype")),
        inputs=tuple(TensorGeometry(PortName(name), shape=Slot.of(_shape(shape)))
                     for name, shape in _record(typed.get("shapes")).items()),
        block_table=tuple(_shape(row) for row in _array(occurrence.get("block_table"))),
        context_lengths=_shape(occurrence.get("context_lengths")),
        seq_lengths=_shape(occurrence.get("seq_lengths")),
        kernels=declared_kernels, aliases=tuple(map(_ObservedAlias.from_wire, observed_aliases or ())),
        members=tuple(str(member) for member in _array(declared_members)),
        unresolved_reasons=tuple(unresolved),
    )
    return op.with_execution(replace(op.execution, lowering=replace(
        lowering, native_call=Slot.of(declaration),
        aclnn_symbol=Slot.of(SymbolName(symbol)) if symbol else lowering.aclnn_symbol,
        execution_core=Slot.of(op_enums.parse_execution_core(execution_core)) if execution_core else lowering.execution_core,
    )))


def structural_native_call(op: OpSpec) -> OpSpec:
    """Project an observed call to the declaration used in structural identity."""
    lowering = op.execution.lowering
    declaration = lowering.native_call
    if not declaration.present or not isinstance(declaration.value, _CallEvidenceDeclaration):
        return op
    return op.with_execution(replace(
        op.execution, lowering=replace(lowering, native_call=Slot.of(declaration.value.signature())),
    ))


def project_native_call(
    op: OpSpec,
    *,
    contract: Mapping[str, _NativeValue] | None = None,
    implementation: Mapping[str, _NativeValue] | str | None = None,
    children: Sequence[OpSpec] = (),
    plan: OperatorPlan | None = None,
    prepared: OpSpec | None = None,
) -> NativeCallBinding | None:
    """Bind one existing operator/plan boundary to its normalized native call.

    ``children`` are declared kernels of an expanded source call; existing plan
    work is forwarded unchanged as a physical view, never re-charged.
    """
    lowering = op.execution.lowering
    declaration = lowering.native_call.value_or(NativeCallDeclaration())
    if isinstance(declaration, _CallEvidenceDeclaration):
        symbol = lowering.aclnn_symbol.value.value if lowering.aclnn_symbol.present else None
        explicit = declaration.receipt_fields(symbol)
    else:
        explicit = {}
    if not explicit and not lowering.native_call.present:
        if op.family in {"hccl_local", "barrier"}:
            return None
        if op.family == "hccl_boundary":
            from .program.kernel_groups import declaration as kernel_group_declaration

            group = kernel_group_declaration(op)
            if group is None or not group.entry:
                return None
    declared = tuple(child for child in children if child is not op
                     and not (child.op_id == op.op_id and child.family == "barrier"))
    kernels = _kernel_records(op, declared)
    derived: dict[str, _NativeValue] = {
        "api": _api_payload(op),
        "source": _first_source(op),
        "typed": _typed_payload(op, include_launch=len(declared) <= 1 and len(kernels) <= 1),
        "kernels": kernels,
        "execution_core": _explicit_core(op),
    }
    merged = _merges(explicit, derived)
    api = _record(merged.get("api"))
    raw_source = merged.get("source")
    source = _record(raw_source) if _is_record(raw_source) else None
    typed, occurrence = _record(merged.get("typed")), _record(merged.get("occurrence"))
    observed_aliases = _records(merged.get("observed_aliases"))
    kernels, core = _records(merged.get("kernels")), merged.get("execution_core")
    if core is not None and (not isinstance(core, str) or core not in PROVED_CORES):
        raise ModelingError(f"native_call_core_not_proved:{core}")
    if api.get("namespace") == "hccl" and api.get("aclnn_symbol"):
        raise ModelingError("hccl_call_cannot_carry_aclnn_symbol")
    raw_members = merged.get("members")
    raw_ids = _array(raw_members.get("op_ids") if _is_record(raw_members) else raw_members)
    member_ids = tuple(str(value) for value in raw_ids)
    if not member_ids:
        member_ids = tuple(child.op_id for child in declared) or (op.op_id,)
    identity = {
        "namespace": api.get("namespace"), "entry": api.get("entry"),
        "aclnn_symbol": api.get("aclnn_symbol"), "source_path": (source or {}).get("path"),
        "source_sha256": (source or {}).get("sha256"),
        "source_symbol": (source or {}).get("symbol"),
        "typed": typed, "kernels": [row["name"] for row in kernels]}
    call_id = _digest(identity)
    physical: dict[str, _NativeValue] | None = None
    if plan is not None:
        work = plan.work
        physical = {"basis": "existing_operator_plan_work",
                    "matrix": _jsonable(work.matrix),
                    "resources": _jsonable(work.resources),
                    "charged": "once_at_timing_owner"}
        if prepared is not None:
            physical["prepared_flops"] = prepared.flops
    unresolved = [str(value) for value in _array(merged.get("unresolved"))]
    if not api.get("entry"):
        unresolved.append("exact_native_entry_not_selected"
                          if api.get("candidates") else "exact_native_entry_unresolved")
    if api.get("namespace") != "hccl" and not api.get("aclnn_symbol"):
        unresolved.append(CANN_ERROR_SYMBOL_UNRESOLVED)
    if api.get("namespace") == "hccl":
        unresolved.append("hccl_native_c_symbol_unresolved" if not api.get("entry")
                          else "hccl_native_c_symbol_not_claimed")
    if source is None:
        unresolved.append("attributable_source_reference_unresolved")
    elif not source.get("sha256"):
        unresolved.append("source_sha256_unresolved")
    if not kernels:
        unresolved.append("declared_child_kernels_unresolved")
    if core is None:
        unresolved.append("execution_core_not_declared")
    owner = _record(explicit.get("timing_owner"))
    if not owner.get("op_id"):
        owner = {"op_id": op.op_id, "scope": "call"}
    binding = NativeCallBinding(
        call_id=call_id, op_id=op.op_id, family=op.family, recipe=op.recipe,
        source_boundary=op.source_boundary, api=api, source=source, typed=typed,
        occurrence=occurrence, observed_aliases=observed_aliases, kernels=kernels,
        member_op_ids=member_ids, execution_core=core, timing_owner=owner,
        evidence={**_evidence(api, source, kernels, core)}, unresolved=tuple({note: None for note in unresolved}),
        physical=physical,
        non_claims=tuple(str(value) for value in (_array(merged.get("non_claims")) or self_non_claims())))
    selection = selection_delivery_for_op(op)
    return _attach_selection(binding, selection) if selection else binding


def self_non_claims() -> tuple[str, ...]:
    return ("static", "no_hardware_dispatch_claim", "no_measured_duration_claim")


def _is_integer_vector(value: _NativeValue) -> TypeGuard[Sequence[int]]:
    return isinstance(value, (list, tuple)) and bool(value) and all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    )


def _is_integer_matrix(value: _NativeValue) -> TypeGuard[Sequence[Sequence[int]]]:
    return isinstance(value, (list, tuple)) and bool(value) and all(
        _is_integer_vector(row) for row in value
    )


def validate_invocation(
    binding: NativeCallBinding,
    args: Mapping[str, _NativeValue],
) -> dict[str, _NativeValue]:
    """Prepare-only typed invocation check against the declared signature.

    Missing fields and dynamic ``occurrence_attrs`` are rejected before they
    can silently validate as the same call; no kernel is replayed.
    """
    if not isinstance(args, dict) or not args:
        raise ModelingError("native_call_invocation_requires_complete_typed_arguments")
    typed = binding.typed
    invocation = _record(args)
    if invocation.get("shapes") is not None and not isinstance(invocation.get("shapes"), dict):
        raise ModelingError("native_call_invocation_shapes_not_mapping")
    if invocation.get("attrs") is not None and not isinstance(invocation.get("attrs"), dict):
        raise ModelingError("native_call_invocation_attrs_not_mapping")
    shapes, attrs = _record(invocation.get("shapes")), _record(invocation.get("attrs"))
    expected_shapes = _record(typed.get("shapes"))
    expected_attrs = _record(typed.get("attrs"))
    # Preserve mismatch-first diagnostics for an explicitly wrong value.
    for key in ("dtype", "layout"):
        expected, actual = typed.get(key), invocation.get(key)
        if expected is not None and actual is not None and expected != actual:
            raise ModelingError(f"native_call_signature_{key}_mismatch")
    for name, shape in expected_shapes.items():
        if name not in shapes:
            continue
        actual = shapes[name]
        if shape is not None and (not _is_array(actual) or tuple(_array(actual)) != tuple(_array(shape))):
            raise ModelingError(f"native_call_signature_shape_mismatch:{name}")
    for name, value in expected_attrs.items():
        if name not in attrs:
            continue
        actual = attrs[name]
        if (value is not None and actual is None) or _jsonable(actual) != _jsonable(value):
            raise ModelingError(f"native_call_signature_attr_mismatch:{name}")
    missing = [key for key in ("dtype", "layout")
               if typed.get(key) is not None and invocation.get(key) is None]
    missing.extend(name for name in expected_shapes if name not in shapes)
    missing.extend(name for name in expected_attrs if name not in attrs)
    for name, kind in _record(typed.get("occurrence_attrs")).items():
        if name not in attrs:
            missing.append(name)
            continue
        value = attrs[name]
        if isinstance(kind, dict) and "const" in kind:
            if _jsonable(value) != _jsonable(kind["const"]):
                raise ModelingError(f"native_call_occurrence_attr_const_mismatch:{name}")
        elif kind in {"int", "positive_int"}:
            if not isinstance(value, int) or isinstance(value, bool):
                raise ModelingError(f"native_call_occurrence_attr_not_int:{name}")
            if kind == "positive_int" and value < 1:
                raise ModelingError(f"native_call_occurrence_attr_not_positive:{name}")
        elif kind in {"int_list", "positive_int_list"}:
            if not _is_integer_vector(value):
                raise ModelingError(f"native_call_occurrence_attr_not_int_list:{name}")
            if kind == "positive_int_list" and any(item < 1 for item in value):
                raise ModelingError(f"native_call_occurrence_attr_not_positive:{name}")
        elif kind == "int_matrix":
            if not _is_integer_matrix(value):
                raise ModelingError(f"native_call_occurrence_attr_not_int_matrix:{name}")
            if any(item < 0 for row in value for item in row):
                raise ModelingError(f"native_call_occurrence_attr_not_nonnegative:{name}")
        elif kind == "string":
            if not isinstance(value, str) or not value:
                raise ModelingError(f"native_call_occurrence_attr_not_string:{name}")
        elif kind == "typed_ref":
            reference = _record(value)
            rank = reference.get("rank")
            if (not reference.get("ref") or not isinstance(reference.get("dtype"), str)
                    or not isinstance(rank, int) or isinstance(rank, bool) or rank < 1):
                raise ModelingError(f"native_call_occurrence_attr_not_typed_ref:{name}")
        elif kind == "declared" and value is None:
            raise ModelingError(f"native_call_occurrence_attr_missing:{name}")
    if missing:
        raise ModelingError(
            "native_call_invocation_missing_fields:" + ",".join(sorted(set(missing))))
    return {
        "call_id": binding.call_id, "dtype": invocation.get("dtype"),
        "layout": invocation.get("layout"), "shapes": _jsonable(shapes),
        "attrs": _jsonable(attrs)}


class _ExpandedCallPrograms(Protocol):
    def expand(self, ops: tuple[OpSpec, ...], /) -> tuple[OpSpec, ...]: ...
    def select(self, op: OpSpec, /) -> RecipeBinding: ...


def bind_expanded_call(op: OpSpec, book: _ExpandedCallPrograms) -> NativeCallBinding | None:
    """Normal-path binding for a source call: children come from the real book."""
    if op.source_boundary == "call":
        children = tuple(book.expand((op,)))
    elif op.source_boundary == "kernel":
        from .mechanism import PlannedRecipe

        recipe = book.select(op)
        children = book.expand((op,)) if isinstance(recipe, PlannedRecipe) and recipe.kernels is not None else (op,)
    else:
        children = (op,)
    return project_native_call(op, children=children)


def member_physical_view(
    binding: NativeCallBinding,
    plan: OperatorPlan | None,
    prepared: OpSpec | None = None,
) -> NativeCallBinding:
    """Same call identity carrying one member's existing plan work as a view."""
    if plan is None:
        return binding
    work = plan.work
    physical: dict[str, _NativeValue] = {"basis": "member_view_of_shared_call_work",
                "matrix": _jsonable(work.matrix),
                "resources": _jsonable(work.resources),
                "charged": "never_separately; shared call owner"}
    if prepared is not None:
        physical["prepared_flops"] = prepared.flops
    return binding.with_payload(physical=physical)







def _capture_flag(op: OpSpec) -> bool | None:
    flag = op.capture_replay.graph_captured
    return flag.value if flag.present else None


def selection_occurrences(
    matched: Sequence[OpSpec],
) -> tuple[tuple[dict[str, _NativeValue], ...], tuple[dict[str, _NativeValue], ...]]:
    from .program.implementation_audit import capture_segment_key
    from .values.typed import produced_values

    outputs: list[dict[str, _NativeValue]] = []
    for op in matched:
        for value in produced_values(op):
            outputs.append({
                "producer": value.get("producer") or op.op_id,
                "output": value.get("output"),
                "dtype": value.get("dtype"),
                "role": value.get("role"),
                "logical_shape": value.get("logical_shape"),
                "storage_shape": value.get("storage_shape"),
                "materialized": value.get("materialized"),
                "alias_of": value.get("alias_of"),
                "write_bytes": value.get("write_bytes"),
                "state_version": value.get("state_version"),
                "binding": value.get("binding"),
            })
    executions: tuple[dict[str, _NativeValue], ...] = tuple({
        "producer": op.op_id,
        "family": op.family,
        "recipe": op.recipe,
        "deps": tuple(op.deps),
        "stream": op.stream,
        "graph_captured": _capture_flag(op),
        "capture_segment_key": capture_segment_key(op),
        "returns": tuple(op.returns),
    } for op in matched)
    return tuple(outputs), executions


def selection_delivery_for_op(
    op: OpSpec,
    selections: Iterable[Mapping[str, _NativeValue]] | None = None,
) -> dict[str, _NativeValue] | None:
    """Return T11's actual selection delivery for this operator, if any."""
    if selections is None:
        selection = op.execution.lowering.selection
        if not selection.present or not selection.value.pass_id or not selection.value.implementation:
            return None
        value = selection.value
        selected = {"implementation": value.implementation, "kind": value.selector_label, "reason": value.reason}
        plan = {"recipes": (op.recipe,)}
        outputs, executions = selection_occurrences((op,))
        return {
            "selector": value.pass_id, "selected": selected, "plan": plan,
            "delivery": {
                "selector": value.pass_id, "selected": selected, "program": plan,
                "producer_outputs": outputs, "executions": executions, "public_roots": (),
            },
        }
    for record in selections:
        delivery = record.get("delivery")
        if not _is_record(delivery):
            continue
        executions = _records(delivery.get("executions"))
        producers = {str(item.get("producer")) for item in executions
                     if isinstance(item, dict)}
        outputs = _records(delivery.get("producer_outputs"))
        producers.update(str(item.get("producer")) for item in outputs
                         if isinstance(item, dict))
        if op.op_id in producers or not producers:
            return {**record, "delivery": delivery}
    return None




def _attach_selection(
    binding: NativeCallBinding,
    selection: Mapping[str, _NativeValue],
) -> NativeCallBinding:
    delivery = _record(selection.get("delivery"))
    payload: dict[str, _NativeValue] = {**selection, **delivery}
    for key in ("selector", "selected", "program"):
        if selection.get(key) is not None and key not in payload:
            payload[key] = selection[key]
    if selection.get("plan") is not None and "program" not in payload:
        payload["program"] = selection["plan"]
    typed = {**binding.typed, "selection": payload}
    occurrence = {**binding.occurrence, "selection": payload}
    physical = dict(binding.physical or {})
    physical["selection_program"] = payload.get("program")
    physical["selection_public_roots"] = list(
        _array(payload.get("public_roots")))
    physical["input_handles"] = payload.get("input_handles")
    physical["output_handles"] = payload.get("output_handles")
    return binding.with_payload(typed=typed, occurrence=occurrence, physical=physical)




# Compatibility for callers that still use the pre-spine projection name.

__all__ = ("SCHEMA", "NATIVE_CALL_METADATA_KEY", "PROVED_CORES", "NativeCallBinding",
           "declare_native_call",
           "selection_delivery_for_op",
           "project_native_call", "bind_expanded_call", "validate_invocation",
           "member_physical_view", "family_is_hccl", "self_non_claims")
