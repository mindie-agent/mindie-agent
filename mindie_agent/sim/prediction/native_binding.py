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

[Role] Join an existing ``LogicalOpNode``/``OperatorPlan`` boundary to the real ACLNN,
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
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, TypeGuard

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
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.fusion_regions import (
    node_matrix_shape,
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import JsonNull, JsonObject, PlainJsonValue
from mindie_agent.sim.schema.stack_contracts import StackValue

if TYPE_CHECKING:
    from mindie_agent.sim.ir.op_execution_contracts import OpLoweringContract

    from .mechanism import OperatorPlan

_BindingOp: TypeAlias = LogicalOpNode
_SourceOp: TypeAlias = LogicalOpNode | PhysicalKernelOp
_HCCL_FAMILIES = frozenset({
    "collective", "hccl_boundary", "hccl_local", "allreduce",
    "allgather", "reduce_scatter", "alltoall", "alltoallv",
})

_NativeValue: TypeAlias = (
    "StackValue | CaptureSegmentKey | SourceRef | None | Sequence[_NativeValue] | Mapping[str, _NativeValue]"
)


def _is_record(value: _NativeValue) -> TypeGuard[Mapping[str, _NativeValue]]:
    # The recursive wire union has a single record arm. Arrays and scalars
    # (including source and capture tokens) are never coerced to a record.
    match value:
        case Mapping():
            return True
        case _:
            return False


def _record(value: _NativeValue) -> dict[str, _NativeValue]:
    if value is None or value is JsonNull.NULL:
        return {}
    if not _is_record(value):
        raise ModelingError("native_call_record_expected")
    return {key: None if item is JsonNull.NULL else item for key, item in value.items()}


def _array(value: _NativeValue) -> Sequence[_NativeValue]:
    if value is None or value is JsonNull.NULL:
        return ()
    if isinstance(value, (list, tuple)):
        return value
    raise ModelingError("native_call_array_expected")


def _records(value: _NativeValue) -> tuple[dict[str, _NativeValue], ...]:
    return tuple(_record(row) for row in _array(value))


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


@dataclass(frozen=True, slots=True)
class _Evidence:
    entry: str
    aclnn_symbol: str
    kernels: str
    source: str
    core: str

    @classmethod
    def from_wire(
        cls, *, entry: _NativeValue = None, aclnn_symbol: _NativeValue = None,
        kernels: _NativeValue = None, source: _NativeValue = None, core: _NativeValue = None,
        **extensions: _NativeValue,
    ) -> _Evidence:
        return cls(str(entry), str(aclnn_symbol), str(kernels), str(source), str(core))

    @property
    def callable_resolved(self) -> bool:
        return self.entry in _POSITIVE_EVIDENCE or self.aclnn_symbol in _POSITIVE_EVIDENCE

    def validate(self, derived: _Evidence) -> None:
        for name, value, proof in (
            ("api_entry", self.entry, derived.entry),
            ("aclnn_symbol", self.aclnn_symbol, derived.aclnn_symbol),
            ("kernels", self.kernels, derived.kernels),
        ):
            if value in _POSITIVE_EVIDENCE and proof not in _POSITIVE_EVIDENCE:
                raise ModelingError(f"native_call_metadata_evidence_contradicts_{name}")
            if name != "kernels" and value == "established" and proof != "established":
                raise ModelingError("native_call_metadata_evidence_unverified_established")

    def to_wire(self) -> dict[str, _NativeValue]:
        return {"entry": self.entry, "aclnn_symbol": self.aclnn_symbol,
                "kernels": self.kernels, "source": self.source,
                "typed_args": "source_declared", "core": self.core}


def _positive_callable(evidence: Mapping[str, _NativeValue]) -> bool:
    return _Evidence.from_wire(**evidence).callable_resolved


def _bound_state(
    evidence: Mapping[str, _NativeValue],
    source_sha256: _NativeValue,
    typed: Mapping[str, _NativeValue],
    kernels: Sequence[Mapping[str, _NativeValue]] | None = None,
) -> tuple[bool, list[str]]:
    """Compatibility entry for the structure report's native-call wire records."""
    proof = _Evidence.from_wire(**evidence)
    resolved = proof.kernels in _POSITIVE_EVIDENCE if kernels is None else any(
        kernel.name.strip() and kernel.evidence in _POSITIVE_EVIDENCE
        for kernel in (_DeclaredKernel.from_wire(**row) for row in kernels)
    )
    reasons = []
    if not proof.callable_resolved and not (proof.kernels in (_POSITIVE_EVIDENCE | {"partial"}) and resolved):
        reasons.append("no_bound_entry_or_kernel")
    if not _is_sha256_hex(source_sha256):
        reasons.append("source_sha256_unresolved")
    if not _is_sha256_hex(_Arguments.from_wire(**typed).signature_hash):
        reasons.append("typed_abi_unresolved")
    return not reasons, reasons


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


@dataclass(frozen=True, slots=True)
class _CallSource:
    repository: str | None
    path: str | None
    sha256: str | None
    symbol: str | None
    revision: str | None
    state: str

    @classmethod
    def from_wire(
        cls, *, repository: _NativeValue = None, path: _NativeValue = None, relative_path: _NativeValue = None,
        sha256: _NativeValue = None, source_sha256: _NativeValue = None, symbol: _NativeValue = None,
        revision: _NativeValue = None, base_revision: _NativeValue = None, source_state: _NativeValue = None,
        state: _NativeValue = None, **extensions: _NativeValue,
    ) -> _CallSource:
        return cls(
            _text(repository), _text(relative_path if path is None else path),
            _text(source_sha256 if sha256 is None else sha256), _text(symbol),
            _text(base_revision if revision is None else revision),
            _text(state if source_state is None else source_state) or "unknown",
        )

    def to_wire(self) -> dict[str, _NativeValue]:
        return {"repository": self.repository, "path": self.path, "sha256": self.sha256,
                "symbol": self.symbol, "revision": self.revision, "state": self.state}


def _lowering_source(lowering: OpLoweringContract) -> Slot[_CallSource]:
    source = lowering.source if lowering.source.present else lowering.native_source
    if not source.present and lowering.native_call.present:
        source = lowering.native_call.value.source
    if not source.present or not (source.value.path or source.value.sha256):
        return EMPTY_SLOT
    value = source.value
    state = (lowering.native_call.value.source_state if lowering.native_call.present
             and isinstance(lowering.native_call.value, _CallEvidenceDeclaration) else None)
    return Slot.of(_CallSource(
        _text(value.repository), _text(value.path), _text(value.sha256), _text(value.symbol),
        _text(value.revision), state or "unknown",
    ))


@dataclass(frozen=True, slots=True)
class _CallApi:
    namespace: str | None
    entry: str | None
    aclnn_symbol: str | None
    version: str | int | None
    candidates: tuple[str, ...] = ()
    verified: bool = False

    @classmethod
    def from_wire(
        cls, *, namespace: _NativeValue = None, entry: _NativeValue = None,
        aclnn_symbol: _NativeValue = None, version: _NativeValue = None,
        verified: _NativeValue = None, candidates: _NativeValue = None, **extensions: _NativeValue,
    ) -> _CallApi:
        return cls(_text(namespace), _text(entry), _text(aclnn_symbol), _identifier(version),
                   tuple(str(kind) for kind in _array(candidates)), verified is True)

    def to_wire(self) -> dict[str, _NativeValue]:
        return {"namespace": self.namespace, "entry": self.entry, "aclnn_symbol": self.aclnn_symbol,
                "version": self.version, "candidates": list(self.candidates)}


@dataclass(frozen=True, slots=True)
class _Arguments:
    dtype: str | None
    layout: str | None
    shapes: tuple[NativeField, ...]
    attrs: tuple[NativeField, ...]
    rank_width: int
    signature_hash: str | None = None

    @classmethod
    def from_wire(
        cls, *, dtype: _NativeValue = None, layout: _NativeValue = None,
        shapes: _NativeValue = None, attrs: _NativeValue = None, rank_width: _NativeValue = 0,
        signature_hash: _NativeValue = None, **extensions: _NativeValue,
    ) -> _Arguments:
        return cls(_text(dtype), _text(layout), freeze_native_fields(_record(shapes)),
                   freeze_native_fields(_record(attrs)), _shape_extent(rank_width), _text(signature_hash))

    def to_wire(self) -> dict[str, _NativeValue]:
        fields: dict[str, _NativeValue] = {
            "dtype": self.dtype, "layout": self.layout, "shapes": native_fields(self.shapes),
            "attrs": native_fields(self.attrs), "rank_width": self.rank_width,
        }
        if self.signature_hash is not None:
            fields.update(signature_hash=self.signature_hash)
        return fields


def _typed_payload_logical(
    op: _BindingOp, evidence: _CallEvidenceDeclaration, *, include_launch: bool, declared_layout: str,
) -> _Arguments:
    """Join tensor declarations before hashing; each selected kernel owns its grid."""
    primary = node_matrix_shape(op) or node_primary_shape(op)
    layout = declared_layout or ("strided" if op.logical_attrs.view.value_or(False) else "contiguous")
    shapes: dict[str, _NativeValue] = {"local": list(primary), "padded": list(primary)}
    if include_launch:
        shapes.update(launch=list(primary))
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
        attrs.update(query_layout=view.value.query_layout.text_or(""), kv_layout=view.value.kv_layout.text_or(""))
    operands = op.execution.operands
    if operands.present:
        if operands.value.group_list_shape.present:
            shapes.update(group_list=operands.value.group_list_shape.value)
        if operands.value.group_list_dtype.present:
            attrs.update(group_list_dtype=operands.value.group_list_dtype.value)
    width = max((len(_array(value)) for value in shapes.values()), default=0)
    shapes = {key: shapes[key] for key in sorted(shapes) if shapes[key]}
    attrs = {key: attrs[key] for key in sorted(attrs)}
    symbol = op.execution.lowering.aclnn_symbol
    declared_attrs = {key: value for key, value in (
        (CANN_NATIVE_KIND_KEY, evidence.native_kind),
        ("aclnn_symbol", symbol.value.value if evidence.native_kind and symbol.present else None),
        ("query_layout", evidence.query_layout), ("kv_layout", evidence.kv_layout),
        ("group_list_dtype", evidence.group_list_dtype),
    ) if value is not None}
    declared_shapes = {tensor.port.value: tensor.shape.value for tensor in evidence.inputs if tensor.shape.present}
    args = _Arguments(
        evidence.dtype or node_primary_dtype(op).value, evidence.layout or layout,
        freeze_native_fields({**shapes, **declared_shapes}), freeze_native_fields({**attrs, **declared_attrs}), width,
    )
    signature = args.to_wire()
    if include_launch and not (evidence.dtype or evidence.layout or declared_attrs or declared_shapes):
        terms = op.execution.lowering.resource_work.value_or(ResourceWorkTerms())
        signature.update(matrix_flops=tuple((str(dt), float(amt)) for dt, amt in terms.aic_flops))
    return replace(args, signature_hash=_digest(signature))


def _api_payload_logical(op: _BindingOp, evidence: _CallEvidenceDeclaration) -> _CallApi:
    lowering = op.execution.lowering
    call = lowering.native_call.value_or(NativeCallDeclaration())
    symbol = lowering.aclnn_symbol.value.value if lowering.aclnn_symbol.present else None
    entry = symbol or call.abi_id.value_or("") or lowering.api.value_or("") or None
    namespace = evidence.namespace or ("hccl" if family_is_hccl(op) else CANN_CALL_NAMESPACE if symbol else None)
    if symbol is not None and (family_is_hccl(op) or namespace == "hccl"):
        raise ModelingError("hccl_call_cannot_carry_aclnn_symbol")
    kinds = (*call.native_kinds, *(kind.value for kind in lowering.native_kinds))
    if lowering.native_kind.present:
        kinds = (*kinds, lowering.native_kind.value.value)
    return _CallApi(namespace, entry, symbol, evidence.version, tuple(sorted(set(kinds))) if entry is None else ())


def family_is_hccl(
    op: _SourceOp | _OperatorFamily, meta: Mapping[str, _NativeValue] | None = None,
) -> bool:
    """Genuine collective boundary by declared family/selection, never by name text."""
    meta = meta or {}
    fam = op.semantic_kind if isinstance(op, LogicalOpNode) else op.family
    return fam in _HCCL_FAMILIES or "hccl_selection" in meta or "hccl_phase" in meta


def _normalize_kernels(items: Iterable[_NativeValue]) -> tuple[_DeclaredKernel, ...]:
    """Normalize declared kernel rows, keeping the first row for each name."""
    unique: dict[str, _DeclaredKernel] = {}
    for raw in items:
        kernel = _DeclaredKernel.from_wire(**{"evidence": "source_declared", **_record(raw)})
        if not kernel.name:
            raise ModelingError("native_call_kernel_name_required")
        unique.setdefault(kernel.name, kernel)
    return tuple(unique.values())


def _op_family_and_label(op: _BindingOp) -> tuple[str, str]:
    return op.semantic_kind, op.execution.lowering.implementation.value_or(op.semantic_kind)


def _op_launch_shape(op: _BindingOp) -> tuple[int, ...]:
    return node_matrix_shape(op) or node_primary_shape(op)


def _kernel_records_logical(op: _BindingOp, children: Sequence[_BindingOp]) -> tuple[_DeclaredKernel, ...]:
    records: dict[str, _DeclaredKernel] = {}
    for child in (op, *children):
        lowering = child.execution.lowering
        native = lowering.native_call.value_or(NativeCallDeclaration())
        implementation = lowering.native_implementation.value_or(NativeCallDeclaration())
        names = native.native_kinds or implementation.native_kinds or tuple(kind.value for kind in lowering.native_kinds)
        if not names and lowering.native_kind.present:
            names = (lowering.native_kind.value.value,)
        source = _lowering_source(lowering)
        launch = _op_launch_shape(child)
        for name in names:
            records.setdefault(name, _DeclaredKernel(
                name, lowering.structure_role.text_or("unknown"), "source_declared",
                source.value.path if source.present else None, source.value.sha256 if source.present else None,
                launch, (), None, None,
            ))
    return tuple(records.values())


def _explicit_core_logical(op: _BindingOp) -> str | None:
    lowering = op.execution.lowering
    program = lowering.program_execution
    candidates = (
        lowering.execution_core.text_or(""), lowering.invocation_class.text_or(""),
        program.value.execution_class.text_or("") if program.present else "",
    )
    return next((value for value in candidates if value in PROVED_CORES), None)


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


def _binding_from_entries(
    source: Mapping[str, _NativeValue | NativeCallBinding] | Sequence[tuple[str, _NativeValue | NativeCallBinding]],
) -> _NativeValue | NativeCallBinding:
    """Read the declared binding key, respecting last-write order in the pair ABI."""
    if isinstance(source, Sequence):
        for name, entry in reversed(source):
            if name == NATIVE_CALL_METADATA_KEY:
                return entry
    elif NATIVE_CALL_METADATA_KEY in source:
        return source[NATIVE_CALL_METADATA_KEY]
    raise ModelingError("native_call_binding_metadata_missing")


def _freeze_native_value(value: _NativeValue) -> _NativeFieldValue:
    if _is_record(value):
        return _NativeObject(freeze_native_fields(value))
    if isinstance(value, list):
        items: Sequence[_NativeValue] = value
        return _NativeArray(tuple(_freeze_native_value(item) for item in items))
    match value:
        case None | JsonNull() | bool() | int() | float() | str() | CaptureSegmentKey() | SourceRef():
            return value
        case _:
            return tuple(_freeze_native_value(item) for item in value)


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
    def api(self) -> dict[str, _NativeValue]: return native_fields(self.api_fields)
    @property
    def source(self) -> dict[str, _NativeValue] | None: return None if self.source_fields is None else native_fields(self.source_fields)
    @property
    def typed(self) -> dict[str, _NativeValue]: return native_fields(self.typed_fields)
    @property
    def occurrence(self) -> dict[str, _NativeValue]: return native_fields(self.occurrence_fields)
    @property
    def observed_aliases(self) -> tuple[dict[str, _NativeValue], ...]: return tuple(native_fields(row.fields) for row in self.alias_fields)
    @property
    def kernels(self) -> tuple[dict[str, _NativeValue], ...]: return tuple(native_fields(row.fields) for row in self.kernel_fields)
    @property
    def timing_owner(self) -> dict[str, _NativeValue]: return native_fields(self.owner_fields)
    @property
    def evidence(self) -> dict[str, _NativeValue]: return native_fields(self.evidence_fields)
    @property
    def physical(self) -> dict[str, _NativeValue] | None: return None if self.physical_fields is None else native_fields(self.physical_fields)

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
        return {
            "schema": SCHEMA, "call_id": self.call_id, "op_id": self.op_id,
            "family": self.family, "recipe": self.recipe, "source_boundary": self.source_boundary,
            "api": self.api, "source": self.source, "typed": self.typed,
            "occurrence": dict(self.occurrence), "observed_aliases": [dict(row) for row in self.observed_aliases],
            "kernels": [dict(row) for row in self.kernels],
            "members": {"op_ids": list(self.member_op_ids), "charge": "call", "charge_note": "priced once at timing_owner.op_id"},
            "execution_core": self.execution_core, "timing_owner": dict(self.timing_owner),
            "evidence": dict(self.evidence), "unresolved": list(self.unresolved),
            "physical": self.physical, "non_claims": list(self.non_claims),
        }

    def prepare_args(self) -> dict[str, _NativeValue]:
        """Complete typed invocation arguments for a prepare-only caller."""
        args = _Arguments.from_wire(**self.typed)
        return {
            "dtype": args.dtype, "layout": args.layout, "shapes": _jsonable(native_fields(args.shapes)),
            "attrs": _jsonable({**native_fields(args.attrs), **self.occurrence}),
        }

    def forward(self) -> dict[str, _NativeValue]:
        """Consumer view: typed args + physical work, not a serialized ledger."""
        return {"call_id": self.call_id, "typed": self.typed, "api": self.api,
                "source": self.source, "physical": self.physical, "timing_owner": self.timing_owner}

    @property
    def bound(self) -> bool:
        fields = self.source
        source = _CallSource.from_wire(**fields) if fields is not None else None
        return _bound_state(self.evidence, source.sha256 if source else None, self.typed, self.kernels)[0]

    @property
    def symbol(self) -> str:
        api = _CallApi.from_wire(**self.api)
        return api.aclnn_symbol or api.entry or ""

    @property
    def backend_kind(self) -> str:
        api = _CallApi.from_wire(**self.api)
        ns = api.namespace or ""
        if ns == "cann_kernel":
            return _CANN_BACKEND if api.aclnn_symbol else "cann_kernel"
        return _NAMESPACE_TO_ABI_BACKEND.get(ns, ns)

    @property
    def owner_repo(self) -> str:
        source = self.source
        return (_CallSource.from_wire(**source).repository or "") if source is not None else ""

    @property
    def device_kernels(self) -> tuple[str, ...]:
        return tuple(name for row in self.kernels if (name := _DeclaredKernel.from_wire(**row).name))

    def to_metadata(self) -> tuple[tuple[str, dict[str, _NativeValue]], ...]: return ((NATIVE_CALL_METADATA_KEY, self.to_dict()),)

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
        return cls._decode(**_record(raw))

    @classmethod
    def _decode(
        cls, *, schema: _NativeValue = None, call_id: _NativeValue = None, op_id: _NativeValue = None,
        family: _NativeValue = None, recipe: _NativeValue = None, source_boundary: _NativeValue = None,
        api: _NativeValue = None, typed: _NativeValue = None, source: _NativeValue = None,
        occurrence: _NativeValue = None, kernels: _NativeValue = None, observed_aliases: _NativeValue = None,
        execution_core: _NativeValue = None, evidence: _NativeValue = None, timing_owner: _NativeValue = None,
        members: _NativeValue = None, member_op_ids: _NativeValue = None, unresolved: _NativeValue = None,
        physical: _NativeValue = None, non_claims: _NativeValue = None, **extensions: _NativeValue,
    ) -> NativeCallBinding:
        if schema is not None and schema != SCHEMA:
            raise ModelingError(f"native_call_metadata_schema_invalid:{schema!r}")
        for field, value in (
            ("call_id", call_id), ("op_id", op_id), ("family", family), ("recipe", recipe),
            ("source_boundary", source_boundary), ("api", api), ("typed", typed),
        ):
            if value is None:
                raise ModelingError(f"native_call_metadata_missing_field:{field}")
        if not _is_record(api) or not _is_record(typed):
            raise ModelingError("native_call_metadata_api_or_typed_invalid")
        api_dict, typed_dict = _record(api), _record(typed)
        selected = _CallApi.from_wire(**api_dict)
        if selected.namespace is not None and selected.namespace not in _NAMESPACES:
            raise ModelingError(f"native_call_namespace_unknown:{selected.namespace}")
        kernel_rows = _records(kernels)
        declared = tuple(_DeclaredKernel.from_wire(**row) for row in kernel_rows)
        if not (selected.namespace and ((selected.entry or "").strip() or (selected.aclnn_symbol or "").strip())
                or any(kernel.name.strip() for kernel in declared)):
            raise ModelingError("native_call_metadata_missing_callable_or_kernel")
        source_dict = _record(source) if source is not None else None
        if source_dict is not None:
            _validate_digest(source_dict, "sha256", "source_sha256")
        _validate_digest(typed_dict, "signature_hash", "signature_hash")
        core = str(execution_core) if execution_core is not None else None
        proof = _record(evidence)
        if proof:
            _Evidence.from_wire(**proof).validate(_evidence(selected, bool(source_dict), declared, core))
        return cls(
            call_id=str(call_id), op_id=str(op_id), family=str(family), recipe=str(recipe),
            source_boundary=str(source_boundary), api=api_dict, source=source_dict, typed=typed_dict,
            occurrence=_record(occurrence), observed_aliases=_records(observed_aliases), kernels=kernel_rows,
            member_op_ids=_member_ids(members if members is not None else member_op_ids),
            execution_core=core, timing_owner=_record(timing_owner), evidence=proof,
            unresolved=tuple(str(x) for x in _array(unresolved)),
            physical=_record(physical) if physical is not None else None,
            non_claims=self_non_claims() if non_claims is None else tuple(str(x) for x in _array(non_claims)),
        )


def _validate_digest(
    fields: Mapping[str, _NativeValue], key: Literal["sha256", "signature_hash"], label: str,
) -> None:
    if key in fields and fields[key] is not None and not _is_sha256_hex(fields[key]):
        raise ModelingError(f"native_call_metadata_{label}_invalid")


def _member_ids(members: _NativeValue) -> tuple[str, ...]:
    if _is_record(members):
        if "op_ids" not in members:
            raise ModelingError("native_call_members_missing_op_ids")
        members = members["op_ids"]
    return tuple(str(item) for item in _array(members))


def _kernel_evidence(kernels: Sequence[_DeclaredKernel]) -> str:
    """Zero evidenced kernels stay unresolved; mixed or binary-only is partial."""
    if all(kernel.evidence in ("", "unresolved") for kernel in kernels):
        return "unresolved"
    if all(kernel.evidence in _POSITIVE_EVIDENCE for kernel in kernels):
        return "established" if all(kernel.evidence == "established" for kernel in kernels) else "source_declared"
    return "partial"


def _evidence(api: _CallApi, sourced: bool, kernels: Sequence[_DeclaredKernel], core: str | None) -> _Evidence:
    positive = "established" if api.verified else "source_declared"
    return _Evidence(
        positive if api.entry else "unresolved",
        "not_applicable" if api.namespace == "hccl" else positive if api.aclnn_symbol else "unresolved",
        _kernel_evidence(kernels), "source_declared" if sourced else "unresolved",
        "proved" if core else "not_declared",
    )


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
    def from_wire(
        cls, *, name: _NativeValue = None, role: _NativeValue = None, evidence: _NativeValue = None,
        source_path: _NativeValue = None, source_sha256: _NativeValue = None, launch_shape: _NativeValue = None,
        source_stages: _NativeValue = None, variant: _NativeValue = None, count: _NativeValue = None,
        **extensions: _NativeValue,
    ) -> _DeclaredKernel:
        return cls(
            _text(name) or "", _text(role) or "unknown", _text(evidence) or "unresolved",
            _text(source_path), _text(source_sha256), _shape(launch_shape),
            tuple(item for item in _array(source_stages) if isinstance(item, (int, str))),
            _identifier(variant), count if isinstance(count, int) else None,
        )

    def to_wire(self) -> dict[str, _NativeValue]:
        return {
            "name": self.name, "role": self.role, "source_path": self.source_path,
            "source_sha256": self.source_sha256, "evidence": self.evidence,
            **{key: _jsonable(value) for key, value in (
                ("launch_shape", self.launch_shape), ("source_stages", self.source_stages),
                ("variant", self.variant), ("count", self.count),
            ) if value not in (None, ())},
        }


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
    def from_wire(
        cls, *,
        rank_id: _NativeValue = None, logical_rank: _NativeValue = None, global_task_id: _NativeValue = None,
        stream_id: _NativeValue = None, task_id: _NativeValue = None, connection_id: _NativeValue = None,
        device_id: _NativeValue = None, start_ns: _NativeValue = None, end_ns: _NativeValue = None,
        compute_name: _NativeValue = None, comm_name: _NativeValue = None, **extensions: _NativeValue,
    ) -> _ObservedAlias:
        return cls(
            _identifier(rank_id), _identifier(logical_rank), _identifier(global_task_id),
            _identifier(stream_id), _identifier(task_id), _identifier(connection_id),
            _identifier(device_id), _identifier(start_ns), _identifier(end_ns),
            _identifier(compute_name), _identifier(comm_name),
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

    def occurrence_wire(self) -> dict[str, _NativeValue]:
        return {key: _jsonable(value) for key, value in (
            ("block_table", self.block_table), ("context_lengths", self.context_lengths),
            ("seq_lengths", self.seq_lengths),
        ) if value}


@dataclass(frozen=True, slots=True)
class _DeclaredAttributes:
    native_kind: str | None
    query_layout: str | None
    kv_layout: str | None
    group_list_dtype: str | None

    @classmethod
    def from_wire(
        cls, *, query_layout: _NativeValue = None, kv_layout: _NativeValue = None,
        group_list_dtype: _NativeValue = None, **extensions: _NativeValue,
    ) -> _DeclaredAttributes:
        kind = None
        if CANN_NATIVE_KIND_KEY in extensions:
            kind = extensions[CANN_NATIVE_KIND_KEY]
        return cls(_text(kind), _text(query_layout), _text(kv_layout), _text(group_list_dtype))


@dataclass(frozen=True, slots=True)
class _DeclaredOccurrence:
    block_table: tuple[tuple[int, ...], ...]
    context_lengths: tuple[int, ...]
    seq_lengths: tuple[int, ...]

    @classmethod
    def from_wire(
        cls, *, block_table: _NativeValue = None, context_lengths: _NativeValue = None,
        seq_lengths: _NativeValue = None, **extensions: _NativeValue,
    ) -> _DeclaredOccurrence:
        return cls(tuple(_shape(row) for row in _array(block_table)), _shape(context_lengths), _shape(seq_lengths))


def declare_native_call(
    op: _BindingOp, *, api: Mapping[str, _NativeValue] | None = None,
    source: Mapping[str, _NativeValue] | None = None, typed: Mapping[str, _NativeValue] | None = None,
    kernels: Sequence[_NativeValue] | None = None, execution_core: str | None = None,
    unresolved: Sequence[str] = (), members: Mapping[str, _NativeValue] | Sequence[str] | None = None,
    occurrence: Mapping[str, _NativeValue] | None = None,
    observed_aliases: Sequence[Mapping[str, _NativeValue]] | None = None,
) -> _BindingOp:
    """Decode the public producer declaration once, preserving zero-valued identities."""
    if not any((api, source, typed, kernels, execution_core, unresolved, members, occurrence, observed_aliases)):
        raise ModelingError("native_call_declaration_empty")
    selected = _CallApi.from_wire(**(api or {}))
    location = _CallSource.from_wire(**(source or {}))
    symbol = selected.aclnn_symbol
    entry = selected.entry or symbol
    source_slot: Slot[DeclarationSource] = EMPTY_SLOT
    if location.path or location.sha256:
        source_slot = Slot.of(DeclarationSource(
            name=location.symbol or entry or "", repository=location.repository or "",
            path=location.path or "", revision=location.revision or "",
            sha256=location.sha256 or "", symbol=location.symbol or "",
        ))
    args = _Arguments.from_wire(**(typed or {}))
    attrs = _DeclaredAttributes.from_wire(**native_fields(args.attrs))
    instance = _DeclaredOccurrence.from_wire(**(occurrence or {}))
    declared_kernels = _normalize_kernels(kernels or ())
    declaration = _CallEvidenceDeclaration(
        abi_id=Slot.of(entry) if entry else EMPTY_SLOT,
        source=source_slot, native_kinds=tuple(kernel.name for kernel in declared_kernels),
        namespace=selected.namespace, version=selected.version, source_state=location.state if source_slot.present else None,
        dtype=args.dtype, layout=args.layout, native_kind=attrs.native_kind, query_layout=attrs.query_layout,
        kv_layout=attrs.kv_layout, group_list_dtype=attrs.group_list_dtype,
        inputs=tuple(TensorGeometry(PortName(field.name), shape=Slot.of(_shape(_native_value(field.value))))
                     for field in args.shapes),
        block_table=instance.block_table, context_lengths=instance.context_lengths, seq_lengths=instance.seq_lengths,
        kernels=declared_kernels, aliases=tuple(_ObservedAlias.from_wire(**row) for row in observed_aliases or ()),
        members=_member_ids(members), unresolved_reasons=tuple(unresolved),
    )
    lowering = op.execution.lowering
    return replace(op, execution=replace(op.execution, lowering=replace(
        lowering, native_call=Slot.of(declaration),
        aclnn_symbol=Slot.of(SymbolName(symbol)) if symbol else lowering.aclnn_symbol,
        execution_core=Slot.of(op_enums.parse_execution_core(execution_core)) if execution_core else lowering.execution_core,
    )))


def structural_native_call(op: _BindingOp) -> _BindingOp:
    """Project an observed call to the declaration used in structural identity."""
    lowering = op.execution.lowering
    declaration = lowering.native_call
    if not declaration.present or not isinstance(declaration.value, _CallEvidenceDeclaration):
        return op
    return replace(op, execution=replace(
        op.execution, lowering=replace(lowering, native_call=Slot.of(declaration.value.signature())),
    ))


def _prepared_flops(prepared: _BindingOp) -> float:
    return prepared.execution.lowering.resource_work.value_or(ResourceWorkTerms()).total_aic_flops


def _project_native_call_logical(
    op: _BindingOp, *,
    children: Sequence[_BindingOp] = (),
    plan: OperatorPlan | None = None,
    prepared: _BindingOp | None = None,
    declared_layout: str = "",
) -> NativeCallBinding | None:
    lowering = op.execution.lowering
    declaration = lowering.native_call.value_or(NativeCallDeclaration())
    explicit = declaration if isinstance(declaration, _CallEvidenceDeclaration) else _CallEvidenceDeclaration()
    family, label = _op_family_and_label(op)
    if not lowering.native_call.present:
        if family in {"hccl_local", "barrier"}:
            return None
        if family == "hccl_boundary":
            group = lowering.kernel_group
            if not group.present or not group.value.entry:
                return None
    declared = tuple(
        child for child in children
        if child is not op and not (child.op_id == op.op_id and child.semantic_kind == "barrier")
    )
    derived = _kernel_records_logical(op, declared)
    kernels = explicit.kernels or derived
    api = _api_payload_logical(op, explicit)
    source = _lowering_source(lowering)
    args = _typed_payload_logical(
        op, explicit, include_launch=len(declared) <= 1 and len(derived) <= 1, declared_layout=declared_layout,
    )
    core = _explicit_core_logical(op)
    typed = args.to_wire()
    member_ids = explicit.members or tuple(child.op_id for child in declared) or (op.op_id,)
    call_id = _digest({
        "namespace": api.namespace, "entry": api.entry, "aclnn_symbol": api.aclnn_symbol,
        "source_path": source.value.path if source.present else None,
        "source_sha256": source.value.sha256 if source.present else None,
        "source_symbol": source.value.symbol if source.present else None,
        "typed": typed, "kernels": [kernel.name for kernel in kernels],
    })
    physical: dict[str, _NativeValue] | None = None
    if plan is not None:
        work = plan.work
        physical = {
            "basis": "existing_operator_plan_work", "matrix": _jsonable(work.matrix),
            "resources": _jsonable(work.resources), "charged": "once_at_timing_owner",
        }
        if prepared is not None:
            physical.update(prepared_flops=_prepared_flops(prepared))
    unresolved = list(explicit.unresolved_reasons)
    if not api.entry:
        unresolved.append("exact_native_entry_not_selected" if api.candidates else "exact_native_entry_unresolved")
    if api.namespace != "hccl" and not api.aclnn_symbol:
        unresolved.append(CANN_ERROR_SYMBOL_UNRESOLVED)
    if api.namespace == "hccl":
        unresolved.append("hccl_native_c_symbol_unresolved" if not api.entry else "hccl_native_c_symbol_not_claimed")
    if not source.present:
        unresolved.append("attributable_source_reference_unresolved")
    elif not source.value.sha256:
        unresolved.append("source_sha256_unresolved")
    if not kernels:
        unresolved.append("declared_child_kernels_unresolved")
    if core is None:
        unresolved.append("execution_core_not_declared")
    occurrence = explicit.occurrence_wire()
    delivery = _selection(op)
    if delivery.present:
        selection = delivery.value
        payload = selection.to_wire(flatten=True)
        typed.update(selection=payload)
        occurrence.update(selection=payload)
        physical = {
            **(physical or {}), "selection_program": selection.program(), "selection_public_roots": [],
            "input_handles": None, "output_handles": None,
        }
    return NativeCallBinding(
        call_id=call_id, op_id=op.op_id, family=family, recipe=label, source_boundary=op.source_boundary,
        api=api.to_wire(), source=source.value.to_wire() if source.present else None, typed=typed,
        occurrence=occurrence, observed_aliases=tuple(alias.to_wire() for alias in explicit.aliases),
        kernels=tuple(kernel.to_wire() for kernel in kernels), member_op_ids=member_ids, execution_core=core,
        timing_owner={"op_id": op.op_id, "scope": "call"},
        evidence=_evidence(api, source.present, kernels, core).to_wire(),
        unresolved=tuple({note: None for note in unresolved}), physical=physical,
    )


def project_native_call(
    op: _BindingOp, *,
    contract: Mapping[str, _NativeValue] | None = None,
    implementation: Mapping[str, _NativeValue] | str | None = None,
    children: Sequence[_BindingOp] = (),
    plan: OperatorPlan | None = None,
    prepared: _BindingOp | None = None,
) -> NativeCallBinding | None:
    """Bind one existing operator/plan boundary to its normalized native call."""
    del contract, implementation
    return _project_native_call_logical(op, children=children, plan=plan, prepared=prepared)


def self_non_claims() -> tuple[str, ...]:
    return ("static", "no_hardware_dispatch_claim", "no_measured_duration_claim")


def member_physical_view(
    binding: NativeCallBinding, plan: OperatorPlan | None, prepared: _BindingOp | None = None,
) -> NativeCallBinding:
    """Same call identity carrying one member's existing plan work as a view."""
    if plan is None:
        return binding
    work = plan.work
    physical: dict[str, _NativeValue] = {
        "basis": "member_view_of_shared_call_work", "matrix": _jsonable(work.matrix),
        "resources": _jsonable(work.resources), "charged": "never_separately; shared call owner",
    }
    if prepared is not None:
        physical.update(prepared_flops=_prepared_flops(prepared))
    return binding.with_payload(physical=physical)


def _capture_flag_logical(op: _BindingOp) -> bool | None:
    if not op.capture.present:
        return None
    flag = op.capture.value.graph_captured
    return flag.value if flag.present else None


def selection_occurrences(
    matched: Sequence[_BindingOp],
) -> tuple[tuple[dict[str, _NativeValue], ...], tuple[dict[str, _NativeValue], ...]]:
    from .program.implementation_audit import capture_segment_key
    from .values.typed import produced_values_logical

    outputs: list[dict[str, _NativeValue]] = []
    executions_list: list[dict[str, _NativeValue]] = []
    for op in matched:
        vals = produced_values_logical(op)
        deps = (*op.data_deps, *op.control_deps)
        returns = tuple(spec.name for spec in op.logical_outputs[1:])
        for value in vals:
            outputs.append({
                "producer": value.producer or op.op_id, "output": value.output,
                "dtype": value.dtype.value, "role": value.role,
                "logical_shape": list(value.logical_shape), "storage_shape": list(value.storage_shape),
                "materialized": value.materialized, "alias_of": value.alias_of or None,
                "write_bytes": value.write_bytes.value if value.write_bytes.present else None,
                "state_version": value.state_version.value if value.state_version.present else None,
                "binding": value.binding,
            })
        family, label = _op_family_and_label(op)
        executions_list.append({
            "producer": op.op_id, "family": family, "recipe": label,
            "deps": deps, "stream": op.stream, "graph_captured": _capture_flag_logical(op),
            "capture_segment_key": capture_segment_key(op), "returns": returns,
        })
    return tuple(outputs), tuple(executions_list)


@dataclass(frozen=True, slots=True)
class _SelectionDelivery:
    selector: str
    implementation: str
    kind: str
    reason: str
    recipe: str
    op: _BindingOp

    def program(self) -> dict[str, _NativeValue]:
        return {"recipes": (self.recipe,)}

    def to_wire(self, *, flatten: bool = False) -> dict[str, _NativeValue]:
        outputs, executions = selection_occurrences((self.op,))
        selected = {"implementation": self.implementation, "kind": self.kind, "reason": self.reason}
        program = self.program()
        delivery: dict[str, _NativeValue] = {
            "selector": self.selector, "selected": selected, "program": program,
            "producer_outputs": outputs, "executions": executions, "public_roots": (),
        }
        return {"selector": self.selector, "selected": selected, "plan": program,
                "delivery": delivery, **(delivery if flatten else {})}


def _selection(op: _BindingOp) -> Slot[_SelectionDelivery]:
    selection = op.execution.lowering.selection
    if not selection.present or not selection.value.pass_id or not selection.value.implementation:
        return EMPTY_SLOT
    value = selection.value
    _, recipe = _op_family_and_label(op)
    return Slot.of(_SelectionDelivery(
        value.pass_id, value.implementation, value.selector_label, value.reason, recipe, op,
    ))


def selection_delivery_for_op(
    op: _BindingOp, selections: Iterable[Mapping[str, _NativeValue]] | None = None,
) -> dict[str, _NativeValue] | None:
    """Return T11's actual selection delivery for this operator, if any."""
    if selections is None:
        selected = _selection(op)
        return selected.value.to_wire() if selected.present else None
    for record in selections:
        if "delivery" not in record:
            continue
        delivery = _record(record["delivery"])
        producers = {
            str(row["producer"]) for group in ("executions", "producer_outputs") if group in delivery
            for row in _records(delivery[group])
        }
        if op.op_id in producers or not producers:
            return dict(record)
    return None


__all__ = (
    "SCHEMA", "NATIVE_CALL_METADATA_KEY", "PROVED_CORES", "NativeCallBinding",
    "declare_native_call", "selection_delivery_for_op", "project_native_call",
    "member_physical_view", "family_is_hccl", "self_non_claims",
)
