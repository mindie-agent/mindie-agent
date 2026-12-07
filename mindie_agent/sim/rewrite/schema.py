# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical wire contract for immutable rewrite plans.

[Role] Define the eight opcodes, validate their wire representation, and hash plans.
[Invariants] Wire objects are closed, and edits form a dependency DAG.
[Timeouts & Locks] Validation is local and uses no locks or external waits.
[Side-Effect Policy] Serialization and validation are pure.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import MISSING, Field, dataclass, fields, is_dataclass
from functools import cache
from hashlib import sha256
from heapq import heapify, heappop, heappush
from inspect import isclass
from math import isfinite
from operator import lt
from pathlib import Path
from sqlite3 import Row
from types import EllipsisType, MappingProxyType, NotImplementedType, UnionType
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
    TypeAlias,
    TypeGuard,
    TypeVar,
    Union,
    get_args,
    get_origin,
    get_type_hints,
    runtime_checkable,
)

from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.algebraic_traits import OpRef as OpRef
from mindie_agent.sim.ir.algebraic_traits import PortRef as PortRef
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.prediction.runtime.tile_solver import TilePipelineSpec
from mindie_agent.sim.schema.abi import (
    AbiSupportVerdict,
    FusionTier,
    RegionBackendTarget,
    validate_fusion_tier_verdict,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    PlainJsonValue,
    WireEncoder,
    parse_json,
    plain_json_value,
)
from mindie_agent.sim.schema.physical_mechanisms import (
    MAIN_STREAM,
    StreamCoreBudget,
    StreamEvent,
    StreamId,
    StreamLane,
)

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

REWRITE_PLAN_SCHEMA: Literal["mindie-rewrite-plan/2"] = "mindie-rewrite-plan/2"
TemplateTier: TypeAlias = Literal["K1", "K2", "K3"]


@dataclass(frozen=True, slots=True)
class TemplateParameter:
    name: str
    value: str | int | bool

    def as_pair(self) -> tuple[str, str | int | bool]:
        return self.name, self.value


@dataclass(frozen=True, slots=True)
class KernelBoundary:
    abi_id: str
    members: tuple[OpRef, ...]
    params: tuple[TemplateParameter, ...] = ()

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "abi_id": encode(self.abi_id),
            "members": encode(self.members),
            "params": encode(tuple(param.as_pair() for param in self.params)),
        }


@dataclass(frozen=True, slots=True)
class VariantRef:
    variant_id: str

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "variant_id": encode(self.variant_id),
        }


@dataclass(frozen=True, slots=True)
class FuseRegion:
    members: tuple[OpRef, ...]
    preserve_ports: tuple[PortRef, ...]
    kernel_boundaries: tuple[KernelBoundary, ...]
    fusion_tier: FusionTier
    backend_target: RegionBackendTarget | None = None
    abi_verdict: AbiSupportVerdict | None = None
    abi_query_digest: str = ""
    lowering_id: str = ""
    lowering_sha256: str = ""
    ub_peak_bytes: int = 0
    ub_wall_bytes: int = 0

    def __post_init__(self) -> None:
        if self.ub_peak_bytes < 0 or self.ub_wall_bytes < 0:
            raise ModelingError("rewrite_fuse_region_ub_bytes_negative")
        if self.abi_verdict is not None:
            validate_fusion_tier_verdict(self.fusion_tier, self.abi_verdict)
            if self.abi_query_digest and self.abi_query_digest != self.abi_verdict.query_digest:
                raise ModelingError("rewrite_fuse_region_query_digest_mismatch")
            if self.lowering_id and self.abi_verdict.matched_lowering_id and (
                self.lowering_id != self.abi_verdict.matched_lowering_id
            ):
                raise ModelingError("rewrite_fuse_region_lowering_id_mismatch")
            if self.lowering_sha256 and self.abi_verdict.matched_lowering_sha256 and (
                self.lowering_sha256 != self.abi_verdict.matched_lowering_sha256
            ):
                raise ModelingError("rewrite_fuse_region_lowering_sha256_mismatch")

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "members": encode(self.members),
            "preserve_ports": encode(self.preserve_ports),
            "kernel_boundaries": encode(self.kernel_boundaries),
            "fusion_tier": encode(self.fusion_tier),
            "backend_target": encode(self.backend_target),
            "abi_verdict": encode(self.abi_verdict),
            "abi_query_digest": encode(self.abi_query_digest),
            "lowering_id": encode(self.lowering_id),
            "lowering_sha256": encode(self.lowering_sha256),
            "ub_peak_bytes": encode(self.ub_peak_bytes),
            "ub_wall_bytes": encode(self.ub_wall_bytes),
        }


@dataclass(frozen=True, slots=True)
class SelectTemplate:
    target: OpRef
    tier: TemplateTier
    template_id: str
    params: tuple[TemplateParameter, ...] = ()

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "target": encode(self.target),
            "tier": encode(self.tier),
            "template_id": encode(self.template_id),
            "params": encode(tuple(param.as_pair() for param in self.params)),
        }


@dataclass(frozen=True, slots=True)
class PipelineTiles:
    target: OpRef
    tile_spec: TilePipelineSpec | VariantRef | None = None
    cohort_split: Literal["none", "dbo_2cohort"] = "none"

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "target": encode(self.target),
            "tile_spec": encode(self.tile_spec),
            "cohort_split": encode(self.cohort_split),
        }


@dataclass(frozen=True, slots=True)
class StreamSchedule:
    lanes: tuple[StreamLane, ...]
    assignments: tuple[tuple[OpRef, StreamId], ...] = ()
    events: tuple[StreamEvent, ...] = ()

    def __post_init__(self) -> None:
        ids = {lane.stream_id for lane in self.lanes}
        if not self.lanes or len(ids) != len(self.lanes) or MAIN_STREAM not in ids:
            raise ModelingError("rewrite_stream_lanes_invalid")

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "lanes": encode(self.lanes),
            "assignments": encode(self.assignments),
            "events": encode(self.events),
        }


@dataclass(frozen=True, slots=True)
class WeightPrefetch:
    target_port: PortRef
    window_anchor: PortRef
    pool: Literal["l1"] = "l1"
    max_bytes: int | None = None

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "target_port": encode(self.target_port),
            "window_anchor": encode(self.window_anchor),
            "pool": encode(self.pool),
            "max_bytes": encode(self.max_bytes),
        }


COLLECTIVE_TRANSFORM_MODES = frozenset({"ring", "pairwise", "oneshot"})
CollectiveMode: TypeAlias = Literal["ring", "pairwise", "oneshot"]


@dataclass(frozen=True, slots=True)
class CollectiveTransform:
    target: OpRef
    mode: CollectiveMode
    topology_route: str

    def __post_init__(self) -> None:
        if self.mode not in COLLECTIVE_TRANSFORM_MODES:
            raise ModelingError(f"rewrite_collective_mode_invalid:{self.mode}")

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "target": encode(self.target),
            "mode": encode(self.mode),
            "topology_route": encode(self.topology_route),
        }


@dataclass(frozen=True, slots=True)
class QuantizeContract:
    scope: tuple[str, ...]
    w_dtype: str
    a_dtype: str
    kv_dtype: str
    group_size: int | None
    scale_dtype: str | None
    exclusions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not set(self.exclusions) <= set(self.scope):
            raise ModelingError("rewrite_quant_exclusions_outside_scope")

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "scope": encode(self.scope),
            "w_dtype": encode(self.w_dtype),
            "a_dtype": encode(self.a_dtype),
            "kv_dtype": encode(self.kv_dtype),
            "group_size": encode(self.group_size),
            "scale_dtype": encode(self.scale_dtype),
            "exclusions": encode(self.exclusions),
        }


@dataclass(frozen=True, slots=True)
class HoistOrDeduplicate:
    targets: tuple[OpRef, ...]
    scope: Literal["intra_step", "load_time", "device_group_list_elide_d2h"] = "intra_step"

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "targets": encode(self.targets),
            "scope": encode(self.scope),
        }


RewriteOp: TypeAlias = (
    FuseRegion | SelectTemplate | PipelineTiles | StreamSchedule | WeightPrefetch
    | CollectiveTransform | QuantizeContract | HoistOrDeduplicate
)
_OPCODE_TYPES: tuple[type[RewriteOp], ...] = get_args(RewriteOp)
_OPCODES = MappingProxyType({opcode.__name__: opcode for opcode in _OPCODE_TYPES})
_EMPTY_DEPENDENCIES = ()


@dataclass(frozen=True, slots=True)
class Edit:
    edit_id: str
    after: tuple[str, ...] = _EMPTY_DEPENDENCIES
    operation: RewriteOp | EllipsisType = ...
    bundle_id: str | None = None

    def __post_init__(self) -> None:
        if type(self.edit_id) is not str or not self.edit_id or self.edit_id in self.after:
            raise ModelingError(f"rewrite_edit_id_or_dependency_invalid:{self.edit_id}")
        if self.bundle_id is not None and (type(self.bundle_id) is not str or not self.bundle_id.strip()):
            raise ModelingError(f"rewrite_bundle_id_invalid:{self.edit_id}")
        if type(self.operation) not in _OPCODES.values():
            raise ModelingError(f"rewrite_edit_operation_invalid:{self.edit_id}")

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "edit_id": encode(self.edit_id),
            "after": encode(self.after),
            "operation": encode(self.operation),
            "bundle_id": encode(self.bundle_id),
        }


@dataclass(frozen=True, slots=True)
class RewritePlan:
    schema: Literal["mindie-rewrite-plan/2"] = REWRITE_PLAN_SCHEMA
    base_graph_sha256: str = ""
    framing_sha256: str = ""
    edits: tuple[Edit, ...] = ()

    def __post_init__(self) -> None:
        if self.schema != REWRITE_PLAN_SCHEMA:
            raise ModelingError(f"rewrite_schema_unsupported:{self.schema}")
        _edit_transactions(self.edits)

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "schema": encode(self.schema),
            "base_graph_sha256": encode(self.base_graph_sha256),
            "framing_sha256": encode(self.framing_sha256),
            "edits": encode(self.edits),
        }


_T = TypeVar("_T")
_StructuredValue: TypeAlias = (
    "None | DataclassInstance | Hashable | Mapping[str, _StructuredValue] | "
    "Sequence[_StructuredValue]"
)


def _dataclass_values(value: DataclassInstance) -> Iterator[tuple[str, _StructuredValue]]:
    """Read declared fields without recursively copying slotted or dict-backed records."""
    # Frozen slotted dataclasses have a positional state generated by dataclasses.
    # The default Python state stores named fields in a dict or (dict, slots) pair.
    state = value.__getstate__()
    declared: tuple[Field[_StructuredValue], ...] = fields(value)
    named: dict[str, _StructuredValue]
    match state:
        case list():
            positional: list[_StructuredValue] = state
            yield from zip((entry.name for entry in declared), positional, strict=True)
            return
        case tuple():
            stored: dict[str, _StructuredValue] | None = state[0]
            slots: dict[str, _StructuredValue] = state[1]
            named = {**stored, **slots} if stored is not None else slots
        case dict():
            named = state
        case _:
            named = {}
    for entry in declared:
        yield entry.name, named[entry.name]


def _dataclass_instance(value: _T) -> TypeGuard[DataclassInstance]:
    return is_dataclass(value) and not isclass(value)


def _structured_sequence(value: _T) -> TypeGuard[tuple[_StructuredValue, ...] | list[_StructuredValue]]:
    return isinstance(value, (tuple, list))


def _structured_mapping(value: _T) -> TypeGuard[Mapping[str, _StructuredValue]]:
    return isinstance(value, Mapping)


@runtime_checkable
class _OrderedMemoValue(Protocol):
    def __lt__(self, other: _StructuredValue, /) -> bool | NotImplementedType: ...


def _is_ordered(value: _T) -> TypeGuard[_OrderedMemoValue]:
    return isinstance(value, _OrderedMemoValue)


@dataclass(frozen=True, slots=True)
class _MemoSortKey:
    value: _StructuredValue

    def __lt__(self, other: _MemoSortKey) -> bool:
        if _is_ordered(self.value) and _is_ordered(other.value):
            result: bool = lt(self.value, other.value)
            return result
        raise TypeError(f"'<' not supported between instances of '{type(self.value).__name__}' and '{type(other.value).__name__}'")


def _memo_set(value: _T) -> TypeGuard[set[_StructuredValue] | frozenset[_StructuredValue]]:
    return isinstance(value, (set, frozenset))


def canonical_recipe_content(value: _StructuredValue) -> _StructuredValue:
    if isinstance(value, TemplateParameter):
        return value.as_pair()
    if _dataclass_instance(value):
        return (type(value).__qualname__, tuple(
            (name, canonical_recipe_content(item))
            for name, item in sorted(_dataclass_values(value), key=_field_name)
        ))
    if _structured_mapping(value):
        return tuple(sorted((str(k), canonical_recipe_content(v)) for k, v in value.items()))
    if _memo_set(value):
        return tuple(sorted((canonical_recipe_content(v) for v in value), key=_MemoSortKey))
    if _structured_sequence(value):
        return tuple(canonical_recipe_content(v) for v in value)
    return value


def _field_name(entry: tuple[str, _StructuredValue]) -> str:
    return entry[0]


def _references(value: _StructuredValue) -> Iterator[OpRef]:
    if isinstance(value, OpRef):
        yield value
    elif _structured_sequence(value):
        for item in value:
            yield from _references(item)
    elif _dataclass_instance(value):
        for _, item in _dataclass_values(value):
            yield from _references(item)


def _ordered_edits(edits: tuple[Edit, ...], *, handles: bool = False) -> tuple[Edit, ...]:
    by_id = {edit.edit_id: edit for edit in edits}
    if len(by_id) != len(edits):
        raise ModelingError("rewrite_duplicate_edit_id")
    dependencies = {edit.edit_id: _edit_dependencies(edit, handles=handles) for edit in edits}
    return tuple(by_id[key] for key in _stable_order(dependencies, "rewrite_edit_dependency_cycle"))


def _edit_dependencies(edit: Edit, *, handles: bool = True) -> set[str]:
    deps = set(edit.after)
    if handles:
        deps.update(ref.id for ref in _references(edit.operation) if ref.kind == "result_of")
    return deps


def _stable_order(dependencies: Mapping[str, set[str]], cycle_error: str) -> tuple[str, ...]:
    users: dict[str, list[str]] = {key: [] for key in dependencies}
    pending: dict[str, int] = {}
    for key, deps in dependencies.items():
        if deps - dependencies.keys():
            raise ModelingError(f"rewrite_unknown_edit_dependency:{key}")
        pending[key] = len(deps)
        for dep in deps:
            users[dep].append(key)
    ready = [key for key, count in pending.items() if count == 0]
    heapify(ready)
    result = []
    while ready:
        key = heappop(ready)
        result.append(key)
        for user in users[key]:
            pending[user] -= 1
            if pending[user] == 0:
                heappush(ready, user)
    if len(result) != len(dependencies):
        raise ModelingError(cycle_error)
    return tuple(result)


def _edit_transactions(edits: tuple[Edit, ...]) -> tuple[tuple[Edit, ...], ...]:
    ordered = _ordered_edits(edits, handles=True)
    if all(edit.bundle_id is None for edit in ordered):
        return tuple((edit,) for edit in ordered)
    leaders: dict[str, str] = {}
    group_of = {
        edit.edit_id: (leaders.setdefault(edit.bundle_id, edit.edit_id)
                       if edit.bundle_id is not None else edit.edit_id)
        for edit in ordered
    }
    members: dict[str, list[Edit]] = {}
    dependencies: dict[str, set[str]] = {}
    for edit in ordered:
        group = group_of[edit.edit_id]
        members.setdefault(group, []).append(edit)
        dependencies.setdefault(group, set()).update(
            group_of[dep] for dep in _edit_dependencies(edit) if group_of[dep] != group
        )
    return tuple(tuple(members[key]) for key in _stable_order(dependencies, "rewrite_bundle_dependency_cycle"))


def _wire_record(value: DataclassInstance) -> dict[str, PlainJsonValue]:
    match value:
        case StreamCoreBudget():
            return {
                "aic": value.aic.value if value.aic.present else None,
                "aiv": value.aiv.value if value.aiv.present else None,
                "isolation": value.isolation,
            }
        case PortRef():
            _validate_port_ref(value)
            out: dict[str, PlainJsonValue] = {"op": _wire(value.op), "name": value.name, "version": value.version}
            declared: tuple[Field[_StructuredValue], ...] = fields(value)
            defaults = {entry.name: entry.default for entry in declared}
            for name, item in _dataclass_values(value):
                if name not in out and item != defaults[name]:
                    out[name] = _wire(item)
            return out
        case KernelBoundary() if not value.params:
            return {"abi_id": value.abi_id, "members": _wire(value.members)}
        case FuseRegion():
            out = {
                "members": _wire(value.members),
                "preserve_ports": _wire(value.preserve_ports),
                "kernel_boundaries": _wire(value.kernel_boundaries),
                "fusion_tier": _wire(value.fusion_tier),
            }
            for name, item, empty in (
                ("backend_target", value.backend_target, None),
                ("abi_verdict", value.abi_verdict, None),
                ("abi_query_digest", value.abi_query_digest, ""),
                ("lowering_id", value.lowering_id, ""),
                ("lowering_sha256", value.lowering_sha256, ""),
                ("ub_peak_bytes", value.ub_peak_bytes, 0),
                ("ub_wall_bytes", value.ub_wall_bytes, 0),
            ):
                if item != empty:
                    out[name] = _wire(item)
            return out
        case _:
            return {name: _wire(item) for name, item in _dataclass_values(value)}


def _wire(value: _StructuredValue) -> PlainJsonValue:
    match value:
        case TemplateParameter():
            return _wire(value.as_pair())
    if _dataclass_instance(value):
        return _wire_record(value)
    if _structured_sequence(value) and isinstance(value, tuple):
        return [_wire(item) for item in value]
    if _structured_mapping(value) and all(type(key) is str for key in value):
        return {key: _wire(item) for key, item in value.items()}
    if (value is None or isinstance(value, (str, int, bool, float))) and (
        value is None or type(value) in {str, int, bool} or (type(value) is float and isfinite(value))
    ):
        return value
    raise ModelingError("rewrite_wire_value_invalid")


def _validate_port_ref(ref: PortRef) -> None:
    if type(ref.name) is not str or not ref.name.strip() or type(ref.version) is not int or ref.version < 0:
        raise ModelingError("rewrite_port_ref_invalid")
    if len(ref.slice_offset) != len(ref.slice_extent) or (ref.strides and len(ref.strides) != len(ref.slice_extent)):
        raise ModelingError("rewrite_port_slice_rank_mismatch")
    if any(value < 0 for value in (*ref.slice_offset, *ref.slice_extent)) or any(value <= 0 for value in ref.strides):
        raise ModelingError("rewrite_port_slice_invalid")


_WireInput: TypeAlias = "None | bool | int | float | str | Sequence[_WireInput] | Mapping[str, _WireInput]"
_Decoded: TypeAlias = (
    "None | bool | int | float | str | DataclassInstance | tuple[_Decoded, ...] | "
    "dict[_Decoded, _Decoded]"
)
_Record = TypeVar("_Record", bound="DataclassInstance")
_Scalar = TypeVar("_Scalar", str, int)
_RecordCo = TypeVar("_RecordCo", bound="DataclassInstance", covariant=True)


class _RecordConstructor(Protocol[_RecordCo]):
    def __call__(self, **arguments: _Decoded) -> _RecordCo: ...


def _can_construct(cls: type[_Record]) -> TypeGuard[_RecordConstructor[_Record]]:
    return callable(cls)


def _wire_object(value: _WireInput) -> TypeGuard[Mapping[str, _WireInput]]:
    return isinstance(value, Mapping)


def _wire_list(value: _WireInput) -> TypeGuard[list[_WireInput]]:
    return type(value) is list


def _object(
    value: _WireInput, allowed: set[str], required: set[str], path: str,
) -> Mapping[str, _WireInput]:
    if not _wire_object(value):
        raise ModelingError(f"rewrite_wire_object_required:{path}")
    if value.keys() - allowed or not required <= value.keys():
        raise ModelingError(f"rewrite_wire_fields_invalid:{path}")
    return value


_RecordSchema: TypeAlias = tuple[set[str], set[str], dict[str, Hashable]]
_RecordSchemaReader: TypeAlias = Callable[[type["DataclassInstance"]], _RecordSchema]
_cache_record_type: Callable[[_RecordSchemaReader], _RecordSchemaReader] = cache


@_cache_record_type
def _record_type(cls: type[DataclassInstance]) -> _RecordSchema:
    spec: tuple[Field[_StructuredValue], ...] = fields(cls)
    keys = {entry.name for entry in spec}
    required = {entry.name for entry in spec
                if entry.default is MISSING and entry.default_factory is MISSING}
    annotations: dict[str, Hashable] = get_type_hints(cls)
    return keys, required, annotations


def _instantiate(cls: type[_Record], arguments: Mapping[str, _Decoded]) -> _Record:
    # The record's resolved annotations validate every argument before construction.
    if _can_construct(cls):
        return cls(**arguments)
    raise TypeError(f"rewrite_wire_record_not_callable:{cls!r}")


def _record(value: _WireInput, cls: type[_Record], path: str) -> _Record:
    keys, required, annotations = _record_type(cls)
    wire = _object(value, keys, required, path)
    arguments: dict[str, _Decoded]
    if cls is StreamCoreBudget:
        aic, aiv = wire.get("aic"), wire.get("aiv")
        arguments = {
            "aic": Slot.of(_scalar(aic, int, f"{path}.aic")) if aic is not None else EMPTY_SLOT,
            "aiv": Slot.of(_scalar(aiv, int, f"{path}.aiv")) if aiv is not None else EMPTY_SLOT,
            "isolation": _typed(wire.get("isolation", "disjoint"), annotations["isolation"], f"{path}.isolation"),
        }
    else:
        arguments = {
            key: _typed(item, annotations[key], f"{path}.{key}") for key, item in wire.items()
        }
    record = _instantiate(cls, arguments)
    if isinstance(record, PortRef):
        _validate_port_ref(record)
    return record


def _record_class(value: Hashable) -> TypeGuard[type[DataclassInstance]]:
    return is_dataclass(value)


def _typed(value: _WireInput, annotation: Hashable, path: str) -> _Decoded:
    origin: Hashable = get_origin(annotation)
    args: tuple[Hashable, ...] = get_args(annotation)
    if origin in {UnionType, Union}:
        errors = []
        for option in args:
            try:
                return _typed(value, option, path)
            except ModelingError as exc:
                errors.append(exc)
        raise ModelingError(f"rewrite_wire_type_invalid:{path}") from ExceptionGroup(
            "rewrite_wire_union_alternatives", errors,
        )
    elif origin is Literal:
        if any(type(value) is type(option) and value == option for option in args) and (
            value is None or isinstance(value, (bool, int, str, float))
        ):
            return value
    elif origin is tuple and _wire_list(value):
        if args[-1] is Ellipsis:
            return tuple(_typed(item, args[0], path) for item in value)
        if len(value) == len(args):
            return tuple(_typed(item, kind, path) for item, kind in zip(value, args, strict=True))
    elif origin is Mapping and _wire_object(value):
        return {_typed(key, args[0], path): _typed(item, args[1], path)
                for key, item in value.items()}
    elif annotation is TemplateParameter:
        if _wire_list(value) and len(value) == 2:
            name, param = value
            if isinstance(param, (str, int)) and type(param) in {str, int, bool}:
                return TemplateParameter(_scalar(name, str, path), param)
    elif _record_class(annotation):
        return _record(value, annotation, path)
    elif (value is None or isinstance(value, (bool, int, str, float))) and (
        type(value) is annotation and (type(value) is not float or isfinite(value))
    ):
        return value
    raise ModelingError(f"rewrite_wire_type_invalid:{path}")


def _scalar(value: _WireInput, annotation: type[_Scalar], path: str) -> _Scalar:
    if type(value) is annotation and isinstance(value, annotation):
        return value
    raise ModelingError(f"rewrite_wire_type_invalid:{path}")


def _operation_fields(operation: RewriteOp | EllipsisType) -> dict[str, PlainJsonValue]:
    if isinstance(operation, EllipsisType):
        raise ModelingError("rewrite_wire_value_invalid")
    return _wire_record(operation)


def _encode(plan: RewritePlan) -> dict[str, PlainJsonValue]:
    return {
        "schema": plan.schema,
        "base_graph_sha256": plan.base_graph_sha256,
        "framing_sha256": plan.framing_sha256,
        "edits": [
            {"edit_id": edit.edit_id, "after": _wire(edit.after),
             "op": type(edit.operation).__name__, **_operation_fields(edit.operation),
             **({"bundle_id": edit.bundle_id} if edit.bundle_id is not None else {})}
            for edit in plan.edits
        ],
    }


def encode_rewrite_plan(plan: RewritePlan) -> dict[str, PlainJsonValue]:
    """Encode the plan as a closed, flat-opcode JSON object."""
    payload = _encode(plan)
    decode_rewrite_plan(payload)
    return payload


def _decode_dependencies(value: _WireInput) -> tuple[str, ...]:
    if _wire_list(value):
        return tuple(_scalar(item, str, "after") for item in value)
    raise ModelingError("rewrite_wire_type_invalid:after")


def decode_rewrite_plan(payload: Mapping[str, _WireInput]) -> RewritePlan:
    """Decode exact JSON types and reject fields outside the current algebra."""
    keys = {"schema", "base_graph_sha256", "framing_sha256", "edits"}
    _object(payload, keys, keys, "plan")
    _typed(payload["schema"], Literal["mindie-rewrite-plan/2"], "schema")
    values = payload["edits"]
    if not _wire_list(values):
        raise ModelingError("rewrite_wire_type_invalid:edits")
    edits = []
    for value in values:
        if not _wire_object(value) or not {"edit_id", "op"} <= value.keys():
            raise ModelingError("rewrite_wire_edit_fields_invalid")
        opcode = _scalar(value["op"], str, "op")
        if opcode not in _OPCODES:
            raise ModelingError(f"rewrite_unknown_opcode:{opcode}")
        operation = _record({key: item for key, item in value.items()
                             if key not in {"edit_id", "after", "op", "bundle_id"}}, _OPCODES[opcode], opcode)
        edits.append(Edit(_scalar(value["edit_id"], str, "edit_id"),
                          _decode_dependencies(value.get("after", [])), operation,
                          _scalar(value["bundle_id"], str, "bundle_id") if "bundle_id" in value else None))
    return RewritePlan(base_graph_sha256=_scalar(payload["base_graph_sha256"], str, "base_graph_sha256"),
                       framing_sha256=_scalar(payload["framing_sha256"], str, "framing_sha256"),
                       edits=tuple(edits))


def load_rewrite_plan(
    rewrite_plan: RewritePlan | Mapping[str, _WireInput] | str | Path | None,
) -> RewritePlan | None:
    """Load and strictly validate a ``mindie-rewrite-plan/2`` plan (file, mapping, or object)."""
    if rewrite_plan is None:
        return None
    if isinstance(rewrite_plan, RewritePlan):
        if rewrite_plan.schema != REWRITE_PLAN_SCHEMA:
            raise ModelingError(f"rewrite_schema_unsupported:{rewrite_plan.schema}")
        return decode_rewrite_plan(_encode(rewrite_plan))
    if isinstance(rewrite_plan, (str, Path)):
        raw = plain_json_value(parse_json(Path(rewrite_plan).read_text(encoding="utf-8")))
        if not _wire_object(raw):
            raise ModelingError("rewrite_wire_object_required:plan")
        return decode_rewrite_plan(raw)
    if isinstance(rewrite_plan, Mapping):
        return decode_rewrite_plan(rewrite_plan)
    raise ModelingError(f"unsupported_rewrite_plan_type:{type(rewrite_plan).__name__}")


@runtime_checkable
class _Rational(Protocol):
    @property
    def numerator(self) -> int: ...

    @property
    def denominator(self) -> int: ...


def _digest_set(value: _T) -> TypeGuard[set[str] | frozenset[str]]:
    return isinstance(value, (set, frozenset))


def _digest_default(value: _T) -> _StructuredValue:
    if value is JsonNull.NULL:
        return None
    match value:
        case CanonicalOriginSpine.PrimitiveStore():
            digest = sha256()
            rows: Iterable[Row] = value.connection.execute(
                "SELECT condition, identity, run_id, repeat_index, duration_ms, source "
                "FROM primitive_samples WHERE split = 'train' ORDER BY condition, run_id, repeat_index")
            for row in rows:
                items: tuple[PlainJsonValue, ...] = tuple(row)
                digest.update(_json_digest(items).encode("ascii"))
            return {"training_snapshot_sha256": digest.hexdigest()}
    if _digest_set(value):
        return sorted(value)
    if isinstance(value, bytes):
        return {"bytes_hex": value.hex()}
    if _structured_mapping(value):
        return dict(value)
    if _dataclass_instance(value):
        return dict(_dataclass_values(value))
    if isinstance(value, _Rational):
        return {"numerator": value.numerator, "denominator": value.denominator}
    raise TypeError(f"unhashable_scenario_value:{type(value).__name__}")


def _flat(value: _T) -> bool:
    return (value is None or type(value) in {bool, int, str, bytes}
            or (isinstance(value, float) and type(value) is float and isfinite(value))
            or (_structured_sequence(value) and type(value) is tuple
                and all(type(item) is int for item in value)))


def _json_digest(payload: _T, *, default: Callable[[_StructuredValue], _StructuredValue] | None = None) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                         allow_nan=False, default=default)
    return sha256(encoded.encode("utf-8")).hexdigest()


def _encoded_edits(value: PlainJsonValue) -> TypeGuard[list[dict[str, PlainJsonValue]]]:
    return isinstance(value, list) and all(isinstance(edit, dict) for edit in value)


def _edit_sort_key(edit: dict[str, PlainJsonValue]) -> str:
    edit_id = edit["edit_id"]
    if isinstance(edit_id, str):
        return edit_id
    raise ModelingError("rewrite_wire_type_invalid:edit_id")


def _encoded_dependencies(value: PlainJsonValue) -> TypeGuard[list[str]]:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def plan_sha256(plan: RewritePlan) -> str:
    """Hash normalized JSON independently of edit and dependency listing order."""
    payload = _encode(plan)
    edits = payload["edits"]
    if not _encoded_edits(edits):
        raise ModelingError("rewrite_wire_type_invalid:edits")
    edits.sort(key=_edit_sort_key)
    for edit in edits:
        after = edit["after"]
        if not _encoded_dependencies(after):
            raise ModelingError("rewrite_wire_type_invalid:after")
        edit["after"] = [dependency for dependency in sorted(set(after))]
    return _json_digest(payload)


def empty_plan(base_graph_sha256: str, framing_sha256: str) -> RewritePlan:
    return RewritePlan(base_graph_sha256=base_graph_sha256, framing_sha256=framing_sha256)


__all__ = (
    "REWRITE_PLAN_SCHEMA", "COLLECTIVE_TRANSFORM_MODES", "CollectiveMode",
    "TemplateTier", "FusionTier", "OpRef", "PortRef",
    "TemplateParameter", "KernelBoundary", "VariantRef", "FuseRegion", "SelectTemplate", "PipelineTiles",
    "StreamSchedule", "WeightPrefetch", "CollectiveTransform", "QuantizeContract",
    "HoistOrDeduplicate", "RewriteOp", "Edit", "RewritePlan", "encode_rewrite_plan",
    "decode_rewrite_plan", "plan_sha256", "empty_plan", "StreamEvent", "StreamId",
    "StreamLane", "StreamCoreBudget", "MAIN_STREAM", "TilePipelineSpec",
)
