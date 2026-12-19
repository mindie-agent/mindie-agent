# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared frozen bindings, independent of the graphs and protocols that use them.

[Role] Define domain IDs, calibration and physical bindings, and their canonical identity.
"""

from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from dataclasses import Field, dataclass, field, is_dataclass
from dataclasses import fields as dataclass_fields
from enum import Enum, StrEnum
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import pairwise
from json import dumps
from json.encoder import encode_basestring
from math import isfinite, log2, prod
from operator import itemgetter
from re import compile as compile_regex
from struct import Struct
from threading import Lock
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Final,
    Generic,
    Literal,
    Protocol,
    TypeAlias,
    TypeGuard,
    TypeVar,
    get_args,
    runtime_checkable,
)

from mindie_agent.contracts.abi_invocation import L1_BACKEND_KINDS, L1BackendKind
from mindie_agent.contracts.abi_registry.symbols import CANN_API_BACKEND, AbiLaunchPath
from mindie_agent.contracts.calibration_custody import CalibrationReceipt as CalibrationReceipt
from mindie_agent.contracts.cann_abi import CannVersionSpec as CannVersionSpec
from mindie_agent.contracts.ir.types import MeshAxis as MeshAxis
from mindie_agent.contracts.stage_e_admission import (
    AdmissionCommitment,
    CertificationScope,
    FiveTupleKey,
    ProvenanceTier,
    SimulationAdmissionMode,
    is_valid_nonzero_sha256,
)

from .total_values import (
    EMPTY_SLOT,
    JsonNull,
    JsonObject,
    JsonValue,
    LookupResult,
    Metric,
    ScalarMetric,
    Slot,
    scalar_present,
)


class ModelingError(ValueError):
    """Invalid or unsupported modeling input."""

    def __init__(self, reason: str) -> None:
        super().__init__(str(reason))
        self.reason = str(reason)


def _validate_admission_commitment(
    mode: SimulationAdmissionMode, tier: ProvenanceTier, key: Slot[FiveTupleKey],
    scope_sha256: str, ledger_sha256: str,
) -> None:
    if not isinstance(mode, SimulationAdmissionMode) or not isinstance(tier, ProvenanceTier):
        raise ModelingError("invalid_executable_admission_classification")
    if tier == ProvenanceTier.DIAGNOSTIC_UNSEALED:
        raise ModelingError("diagnostic_unsealed_executable_commitment")
    identity = key.value if key.present else None
    if identity is not None and not isinstance(identity, FiveTupleKey):
        raise ModelingError("invalid_executable_five_tuple_key")
    if mode == SimulationAdmissionMode.CERTIFIED_SHIPPING or tier == ProvenanceTier.SEALED_SIMULATION:
        AdmissionCommitment(mode, tier, identity, scope_sha256, ledger_sha256)
        return
    if scope_sha256 != "" and (
        not is_valid_nonzero_sha256(scope_sha256)
        or (identity is not None and scope_sha256 != identity.scope.scope_sha256())
    ):
        raise ModelingError("invalid_executable_admission_scope_sha256")
    if ledger_sha256 != "" and not is_valid_nonzero_sha256(ledger_sha256):
        raise ModelingError("invalid_executable_admission_ledger_sha256")


class CanonicalValueEncoder(Protocol):
    def __call__(self, value: object, /) -> JsonValue: ...


@runtime_checkable
class CanonicalRecord(Protocol):
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject: ...


class CanonicalBytesEncoder(Protocol):
    def __call__(self, value: object, /) -> bytes: ...


CausalMaskKind = Literal["causal", "prefix_lm", "sliding_window", "chunked_causal", "full"]


@dataclass(frozen=True, slots=True)
class RequestTokenSpan:
    request_id: str
    prompt_len: int
    query_tokens: int
    spec_verify_len: int = 0
    causal_mask_kind: CausalMaskKind = "causal"

    def __post_init__(self) -> None:
        if type(self.request_id) is not str:
            raise ModelingError("request_token_span_invalid_request_id")
        if any(type(n) is not int or n < 0 for n in (self.prompt_len, self.query_tokens, self.spec_verify_len)):
            raise ModelingError("request_token_span_requires_nonnegative_integer_lengths")
        if self.causal_mask_kind not in {"causal", "prefix_lm", "sliding_window", "chunked_causal", "full"}:
            raise ModelingError("request_token_span_invalid_causal_mask")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "request_id": encode(self.request_id),
            "prompt_len": encode(self.prompt_len),
            "query_tokens": encode(self.query_tokens),
            "spec_verify_len": encode(self.spec_verify_len),
            "causal_mask_kind": encode(self.causal_mask_kind),
        }


@dataclass(frozen=True, slots=True)
class BatchGeometry:
    """Request spans and the independent local and cross-DP MoE row counts."""

    requests: tuple[RequestTokenSpan, ...]
    caller_forward_num_tokens: int
    per_dp_rank_body_rows: tuple[int, ...]

    def __post_init__(self) -> None:
        if type(self.requests) is not tuple or any(type(span) is not RequestTokenSpan for span in self.requests):
            raise ModelingError("batch_geometry_requires_request_spans")
        if type(self.per_dp_rank_body_rows) is not tuple or any(
            type(n) is not int or n < 0 for n in (self.caller_forward_num_tokens, *self.per_dp_rank_body_rows)
        ):
            raise ModelingError("batch_geometry_requires_nonnegative_integer_rows")

    @property
    def max_tokens_across_dp(self) -> int:
        return max(self.per_dp_rank_body_rows, default=self.caller_forward_num_tokens)

    @property
    def total_query_tokens(self) -> int:
        return sum(span.query_tokens for span in self.requests)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "requests": encode(self.requests),
            "caller_forward_num_tokens": encode(self.caller_forward_num_tokens),
            "per_dp_rank_body_rows": encode(self.per_dp_rank_body_rows),
        }


_Label = TypeVar("_Label", bound=str)


def normalize_provider_names(providers: Iterable[object]) -> tuple[str, ...]:
    """Canonicalize optional provider package names."""
    if isinstance(providers, (str, bytes)):
        raise ModelingError("installed_providers_requires_collection")
    names: set[str] = set()
    for provider in providers:
        if not isinstance(provider, str):
            raise ModelingError("installed_providers_requires_strings")
        if name := provider.strip():
            names.add(name)
    return tuple(sorted(names))


@dataclass(frozen=True, slots=True, init=False, eq=False, repr=False)
class SortedLabels(tuple[_Label, ...]):
    """Canonical tuple with set operations used by existing stack and leaf consumers."""

    def __new__(cls, labels: Iterable[_Label] = ()) -> "SortedLabels[_Label]":
        return tuple.__new__(cls, sorted(set(labels)))

    def __or__(self, other: Set[str]) -> "SortedLabels[str]":
        return SortedLabels((*self, *other))

    __ror__ = __or__

    def __and__(self, other: Set[str]) -> frozenset[_Label]:
        return frozenset(self).intersection(other)

    def __sub__(self, other: Set[str]) -> frozenset[_Label]:
        return frozenset(self).difference(other)

    def __le__(self, other: Sequence[str] | Set[str]) -> bool:
        if isinstance(other, Set):
            return all(label in other for label in self)
        return tuple(self) <= tuple(other)


_DOMAIN_ID_PATTERN = compile_regex(r"[A-Za-z0-9_.:/@+-]+")


@dataclass(frozen=True, slots=True)
class ValidatedDomainId:
    value: str

    def __post_init__(self) -> None:
        if not isinstance(self.value, str) or _DOMAIN_ID_PATTERN.fullmatch(self.value) is None:
            raise ModelingError(f"invalid_domain_id:{type(self).__name__}:{self.value!r}")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "value": encode(self.value),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.value),
        )


def domain_id_text(slot: Slot[ValidatedDomainId], default: str = "") -> str:
    return slot.value.value if slot.present else default


@dataclass(frozen=True, slots=True)
class NodeId(ValidatedDomainId):
    """Validated NodeId identity."""


def state_input_node_id(publication: str) -> NodeId:
    return NodeId(f"state_input.{publication.encode('utf-8').hex()}")


@dataclass(frozen=True, slots=True)
class PortName(ValidatedDomainId):
    """Validated PortName identity."""


L2OperandRole = Literal["activation", "weight", "kv_cache", "scale", "index", "output", "scratch"]
L2AccessKind = Literal["read", "write"]


@dataclass(frozen=True, slots=True)
class L2AccessIdentity:
    die: int
    port_name: PortName
    alloc: str
    range_lo: int
    range_hi: int
    version: int = 0
    operand_role: L2OperandRole = "activation"
    access_kind: L2AccessKind = "read"

    def __post_init__(self) -> None:
        if type(self.die) is not int or self.die < 0:
            raise ModelingError("invalid_l2_access_die")
        if type(self.port_name) is not PortName:
            raise ModelingError("invalid_l2_access_port")
        if type(self.alloc) is not str or not self.alloc:
            raise ModelingError("invalid_l2_access_alloc")
        if type(self.range_lo) is not int or type(self.range_hi) is not int or not 0 <= self.range_lo <= self.range_hi:
            raise ModelingError("invalid_l2_access_range")
        if type(self.version) is not int or self.version < 0:
            raise ModelingError("invalid_l2_access_version")
        if self.operand_role not in ("activation", "weight", "kv_cache", "scale", "index", "output", "scratch"):
            raise ModelingError("invalid_l2_operand_role")
        if self.access_kind not in ("read", "write"):
            raise ModelingError("invalid_l2_access_kind")

    @property
    def byte_span(self) -> int:
        return self.range_hi - self.range_lo

    @property
    def l2_key_tuple(self) -> tuple[int, str, int, int, int]:
        return self.die, self.alloc, self.range_lo, self.range_hi, self.version

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "die": encode(self.die),
            "port_name": encode(self.port_name),
            "alloc": encode(self.alloc),
            "range_lo": encode(self.range_lo),
            "range_hi": encode(self.range_hi),
            "version": encode(self.version),
            "operand_role": encode(self.operand_role),
            "access_kind": encode(self.access_kind),
        }


@dataclass(frozen=True, slots=True)
class ModelKey(ValidatedDomainId):
    """Validated ModelKey identity."""


@dataclass(frozen=True, slots=True)
class CommunicatorId(ValidatedDomainId):
    """Validated CommunicatorId identity."""


@dataclass(frozen=True, slots=True)
class SafetensorsTensorName(ValidatedDomainId):
    """Validated SafetensorsTensorName identity."""


@dataclass(frozen=True, slots=True)
class SocArchId(ValidatedDomainId):
    """Extensible compute architecture identity."""


@dataclass(frozen=True, slots=True)
class StoragePoolId(ValidatedDomainId):
    """Identity of a physical storage pool."""


@dataclass(frozen=True, slots=True)
class ComputeEngineId(ValidatedDomainId):
    """Identity of an independently scheduled compute engine."""


@dataclass(frozen=True, slots=True)
class AdapterGenerationId(ValidatedDomainId):
    """Identity of one installed generation of a stack adapter."""


HBM = StoragePoolId("hbm")
HOST_DRAM = StoragePoolId("host_dram")
SSD_NVME = StoragePoolId("local_nvme")


def parse_soc_arch(value: object) -> str:
    """Normalize an input string to a canonical registry architecture label."""
    if not isinstance(value, str):
        raise ModelingError(f"invalid_domain_id:SocArchId:{value!r}")
    return SocArchId(value.strip()).value.upper()


DomainId: TypeAlias = NodeId | PortName | ModelKey | CommunicatorId | SafetensorsTensorName
SourceKind: TypeAlias = Literal["weight_plane", "state_plane", "step_input", "ephemeral_cut"]
SourcePlaneKind: TypeAlias = Literal[
    "payload", "scale", "zero_point", "bias", "kv_k", "kv_v", "kv_latent", "dsa_index", "ssm", "conv", "offload_tier",
]


@dataclass(frozen=True, slots=True)
class BitAffineIndexMap:
    domain_shape: tuple[int, ...]
    base_offset_bits: int
    stride_bits: tuple[int, ...]
    elem_bits: int

    def __post_init__(self) -> None:
        if (len(self.domain_shape) != len(self.stride_bits)
                or any(type(size) is not int or size < 1 for size in self.domain_shape)
                or any(type(stride) is not int for stride in self.stride_bits)
                or type(self.elem_bits) is not int or self.elem_bits < 1
                or type(self.base_offset_bits) is not int):
            raise ModelingError("invalid_bit_affine_index_map")
        minimum = self.base_offset_bits + sum(
            min(0, (size - 1) * stride) for size, stride in zip(self.domain_shape, self.stride_bits, strict=True)
        )
        if minimum < 0:
            raise ModelingError("negative_bit_affine_offset")

    def bit_offset(self, coords: tuple[int, ...]) -> int:
        if len(coords) != len(self.domain_shape) or any(
            type(coord) is not int or not 0 <= coord < size for coord, size in zip(coords, self.domain_shape, strict=True)
        ):
            raise ModelingError(f"bit_affine_coordinates_out_of_bounds:{coords}")
        return self.base_offset_bits + sum(coord * stride for coord, stride in zip(coords, self.stride_bits, strict=True))

    @staticmethod
    def dense_strides(shape: tuple[int, ...], elem_bits: int) -> tuple[int, ...]:
        strides = []
        step = elem_bits
        for extent in reversed(shape):
            strides.append(step)
            step *= extent
        return tuple(reversed(strides))

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "domain_shape": encode(self.domain_shape),
            "base_offset_bits": encode(self.base_offset_bits),
            "stride_bits": encode(self.stride_bits),
            "elem_bits": encode(self.elem_bits),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.domain_shape), wire(self.base_offset_bits), wire(self.stride_bits), wire(self.elem_bits),
        )


@dataclass(frozen=True, slots=True)
class DirectedInputBinding:
    consumer_replica: int
    consumer_stage: int
    consumer_layer_exec_idx: Slot[int]
    consumer_native_layer_id: Slot[int]
    consumer_role: str
    consumer_port: PortName
    source_kind: SourceKind
    source_id: DomainId
    plane_kind: SourcePlaneKind
    read_version: int
    composed_bit_map: BitAffineIndexMap

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "consumer_replica": encode(self.consumer_replica),
            "consumer_stage": encode(self.consumer_stage),
            "consumer_layer_exec_idx": encode(self.consumer_layer_exec_idx),
            "consumer_native_layer_id": encode(self.consumer_native_layer_id),
            "consumer_role": encode(self.consumer_role),
            "consumer_port": encode(self.consumer_port),
            "source_kind": encode(self.source_kind),
            "source_id": encode(self.source_id),
            "plane_kind": encode(self.plane_kind),
            "read_version": encode(self.read_version),
            "composed_bit_map": encode(self.composed_bit_map),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.consumer_replica), wire(self.consumer_stage), wire(self.consumer_layer_exec_idx), wire(self.consumer_native_layer_id),
            wire(self.consumer_role), wire(self.consumer_port), wire(self.source_kind), wire(self.source_id), wire(self.plane_kind),
            wire(self.read_version), wire(self.composed_bit_map),
        )


@dataclass(frozen=True, slots=True)
class LogicalSourceBinding:
    """An external source binding attached to a specific graph consumer."""

    binding: DirectedInputBinding
    consumer_op_id: str

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "binding": encode(self.binding),
            "consumer_op_id": encode(self.consumer_op_id),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.binding), wire(self.consumer_op_id),
        )


def _encode_null(value: JsonNull) -> None:
    if value is not JsonNull.NULL:
        raise TypeError(f"invalid_canonical_json_null:{value!r}")


def _sorted_json(value: JsonValue) -> str:
    return dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                 allow_nan=False, default=_encode_null)


def _is_mapping(value: object) -> TypeGuard[Mapping[object, object]]:
    return isinstance(value, Mapping)


def _is_tuple(value: object) -> TypeGuard[tuple[object, ...]]:
    return isinstance(value, tuple)


def _is_list(value: object) -> TypeGuard[Sequence[object]]:
    return isinstance(value, list)


def _is_frozenset(value: object) -> TypeGuard[Set[object]]:
    return isinstance(value, frozenset)


def _is_slot(value: object) -> TypeGuard[Slot[object]]:
    return type(value) is Slot or isinstance(value, Slot)


def _is_metric(value: object) -> TypeGuard[Metric[object]]:
    return type(value) is Metric or isinstance(value, Metric)


class _Float64Packer(Protocol):
    def pack(self, value: float, /) -> bytes: ...


_F64_STRUCT: _Float64Packer = Struct(">d")
_F64_PACK = _F64_STRUCT.pack


def _float_bits(value: float) -> str:
    if not isfinite(value):
        raise ModelingError(f"canonical_wire_nonfinite_float:{value!r}")
    normalized = 0.0 if value == 0.0 else value
    return "0x" + _F64_PACK(normalized).hex()


def _mapping_keys(value: Mapping[object, object]) -> list[str]:
    keys: list[str] = []
    for key in value:
        if not isinstance(key, str):
            raise TypeError(f"canonical_json_key_not_string:{key!r}")
        keys.append(key)
    return sorted(keys)


_CANONICAL_LAYOUT_CACHE_SIZE = 512
_Key = TypeVar("_Key")
_Result = TypeVar("_Result")
_Value = TypeVar("_Value")


@dataclass(frozen=True, slots=True, eq=False)
class _IdentityKey(Generic[_Value]):
    value: _Value

    def __hash__(self) -> int:
        return id(self.value)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _IdentityKey) and self.value is other.value


class _CacheDecorator(Protocol):
    def __call__(self, fn: Callable[[_Key], _Result], /) -> Callable[[_Key], _Result]: ...


class _CacheFactory(Protocol):
    def __call__(self, maxsize: int, /) -> _CacheDecorator: ...


_bounded_lru_cache: _CacheFactory = lru_cache


@_bounded_lru_cache(_CANONICAL_LAYOUT_CACHE_SIZE)
def _declares_canonical_fields(cls: type[object]) -> bool:
    return issubclass(cls, CanonicalRecord)


def is_canonical_record(value: object) -> TypeGuard[CanonicalRecord]:
    cls = type(value)
    # External writers can also supply their callback as an instance attribute.
    return _declares_canonical_fields(cls) or (
        not cls.__module__.startswith(_BUILTIN_RECORD_MODULES) and isinstance(value, CanonicalRecord)
    )


def _declared_field_names(cls: type[object]) -> tuple[tuple[str, ...], frozenset[str]]:
    if not is_dataclass(cls):
        return (), frozenset()
    record_fields: tuple[Field[object], ...] = dataclass_fields(cls)
    names = tuple(item.name for item in record_fields if item.compare)
    return names, frozenset(names)


_canonical_field_names = _bounded_lru_cache(_CANONICAL_LAYOUT_CACHE_SIZE)(_declared_field_names)
_BUILTIN_RECORD_MODULES = ("mindie_agent.sim.", "mindie_agent.contracts.")


def _check_field_names(cls: type[object], raw: JsonObject, expected: frozenset[str]) -> None:
    if expected != raw.keys():
        missing = sorted(expected - raw.keys())
        extra = sorted(raw.keys() - expected)
        raise ModelingError(f"canonical_fields_mismatch:{cls.__qualname__}:missing={missing}:extra={extra}")


class _CanonicalEncoder:
    def __init__(self) -> None:
        self.records: dict[int, tuple[CanonicalRecord, JsonObject]] = {}
        self._field_cache: dict[type[object], tuple[tuple[str, ...], frozenset[str]]] = {}
        self._record_classes: set[type[object]] = set()

    def __call__(self, value: object, /) -> JsonValue:
        if type(value) is str or type(value) is int or type(value) is bool:
            return value
        if type(value) is float:
            return self._float(value)
        if type(value) is tuple:
            return {"$tuple": [self(item) for item in value]}
        if value is EMPTY_SLOT:
            return {"$slot": False}
        if type(value) is Slot:
            if TYPE_CHECKING:
                assert _is_slot(value)
            entries = value.entries
            if type(entries) is tuple:
                return {"$slot": True, "v": self(entries[0])} if entries else {"$slot": False}
            return self._slot(value)
        if value is None or value is JsonNull.NULL:
            return JsonNull.NULL
        if type(value) is list:
            return [self(item) for item in value]
        if type(value) is Metric and _is_metric(value):
            return self._metric(value)
        if type(value) is frozenset:
            return {"$frozenset": sorted(map(self, value), key=_sorted_json)}
        if type(value) is Fraction:
            return {"$fraction": [value.numerator, value.denominator]}
        if type(value) is dict:
            return self._mapping(value)
        identity = id(value)
        if (entry := self.records.get(identity)) is not None:
            return entry[1]
        if self._is_known_record(value):
            return self._record(value, identity)
        match value:
            case FiveTupleKey() | CertificationScope():
                return self._admission_record(value)
            case Enum():
                enum_cls = type(value)
                member_value: object = value.value
                return {"$enum": f"{enum_cls.__module__}.{enum_cls.__qualname__}.{value.name}",
                        "value": self(member_value)}
            case str() | int() | bool():
                return value
            case float():
                return self._float(value)
            case Fraction():
                return {"$fraction": [value.numerator, value.denominator]}
        if _is_slot(value):
            return self._slot(value)
        if _is_metric(value):
            return self._metric(value)
        if _is_tuple(value):
            return {"$tuple": [self(item) for item in value]}
        if _is_list(value):
            return [self(item) for item in value]
        if _is_frozenset(value):
            return {"$frozenset": sorted(map(self, value), key=_sorted_json)}
        if _is_mapping(value):
            return self._mapping(value)
        if is_canonical_record(value):
            cls = type(value)
            if _declares_canonical_fields(cls):
                self._record_classes.add(cls)
            return self._record(value, identity)
        raise TypeError(f"canonical_record_writer_required:{type(value).__qualname__}")

    def _is_known_record(self, value: object) -> TypeGuard[CanonicalRecord]:
        return type(value) in self._record_classes

    @staticmethod
    def _float(value: float) -> JsonObject:
        return {"$f64": _float_bits(value)}

    def _slot(self, value: Slot[object]) -> JsonObject:
        return {"$slot": True, "v": self(value.value)} if value.present else {"$slot": False}

    def _metric(self, value: Metric[object]) -> JsonObject:
        if value.status == "present":
            return {"$metric": "present", "v": self(value.value)}
        return {"$metric": value.status}

    def _mapping(self, value: Mapping[object, object]) -> JsonObject:
        return {"$map": [[key, self(value[key])] for key in _mapping_keys(value)]}

    def _admission_record(self, value: FiveTupleKey | CertificationScope) -> JsonObject:
        fields = value.canonical_dict()
        if isinstance(value, FiveTupleKey):
            fields["scope"] = value.scope
        else:
            fields.update(feature_flags=value.feature_flags, batch_range=value.batch_range,
                          context_len_range=value.context_len_range, decode_len_range=value.decode_len_range,
                          prefill_len_range=value.prefill_len_range)
        raw = {key: self(item) for key, item in fields.items()}
        cls = type(value)
        names = self._field_order(cls, raw)
        return {"$type": f"{cls.__module__}.{cls.__qualname__}", "fields": [[key, raw[key]] for key in names]}

    def _record(self, value: CanonicalRecord, identity: int) -> JsonObject:
        raw = value.canonical_fields(self)
        cls = type(value)
        names = self._field_order(cls, raw)
        result: JsonObject = {"$type": f"{cls.__module__}.{cls.__qualname__}",
                              "fields": [[key, raw[key]] for key in names]}
        self.records[identity] = (value, result)
        return result

    def _field_order(self, cls: type[object], raw: JsonObject) -> tuple[str, ...]:
        cached = self._field_cache.get(cls)
        if cached is None:
            if not is_dataclass(cls):
                return tuple(sorted(raw))
            cached = self._field_cache[cls] = (
                _canonical_field_names(cls) if cls.__module__.startswith(_BUILTIN_RECORD_MODULES)
                else _declared_field_names(cls)
            )
        names, expected = cached
        _check_field_names(cls, raw, expected)
        return names


class _WireFragment(str):
    """An already-encoded field from a built-in record writer."""

    __slots__ = ("data",)

    data: bytes

    def __new__(cls, data: bytes) -> "_WireFragment":
        fragment = super().__new__(cls)
        fragment.data = data
        return fragment


class _TupleField(str):
    """Defer a direct tuple field until its position in the sorted wire."""

    __slots__ = ("items",)
    items: tuple[object, ...]

    def __new__(cls, items: tuple[object, ...]) -> "_TupleField":
        field = super().__new__(cls)
        field.items = items
        return field


_ROOT_TUPLE_LIMIT = 8
_RECORD_BATCH_SIZE = 8192
_EMPTY_SLOT_FRAGMENT = _WireFragment(b'{"$slot":false}')
_EMPTY_TUPLE_FRAGMENT = _WireFragment(b'{"$tuple":[]}')
_EMPTY_SLOT_WIRE = _EMPTY_SLOT_FRAGMENT.data
_TUPLE_TAG = b'{"$tuple":['
_SLOT_TAG = b'{"$slot":true,"v":'
_RecordTemplate: TypeAlias = tuple[tuple[str, ...], frozenset[str], bytes]
_SlotWriter: TypeAlias = Callable[[CanonicalRecord, Callable[[object], bytes]], bytes]
_SLOT_WRITERS: Mapping[type[object], _SlotWriter | None] = MappingProxyType({})
_SINGLETONS: tuple[CanonicalRecord, ...] = ()
_SINGLETON_BYTES: Mapping[int, bytes] = MappingProxyType({})
_DEFAULT_FIELDS: Mapping[int, tuple[tuple[str, ...], tuple[str, ...]]] = MappingProxyType({})
_CANONICAL_CACHE_LOCK = Lock()
_CANONICAL_DIGEST_CACHE_SIZE = 8
_SMALL_INT_WIRE_LIMIT = 256
_SMALL_INT_FIELDS = tuple(_WireFragment(str(value).encode("ascii")) for value in range(_SMALL_INT_WIRE_LIMIT))
_TRUE_FIELD = _WireFragment(b"true")
_FALSE_FIELD = _WireFragment(b"false")
_NULL_FIELD = _WireFragment(b"null")
_SHORT_STRING_LIMIT = 96
_STRING_FIELD_CACHE_SIZE = 1024


@_bounded_lru_cache(_STRING_FIELD_CACHE_SIZE)
def _string_field(value: str) -> _WireFragment:
    return _WireFragment(encode_basestring(value).encode("utf-8"))


@_bounded_lru_cache(_CANONICAL_LAYOUT_CACHE_SIZE)
def _record_template(cls: type[object]) -> _RecordTemplate | None:
    if not is_dataclass(cls):
        return None
    names, expected = _canonical_field_names(cls)
    tag = encode_basestring(f"{cls.__module__}.{cls.__qualname__}").encode("utf-8")
    fields = b",".join(
        b"[" + encode_basestring(name).encode("utf-8").replace(b"%", b"%%") + b",%s]" for name in names
    )
    template = b'{"$type":' + tag.replace(b"%", b"%%") + b',"fields":[' + fields + b"]}"
    return names, expected, template


@runtime_checkable
class _SlotRecord(Protocol):
    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]: ...


def _has_canonical_slots(value: object) -> TypeGuard[_SlotRecord]:
    return issubclass(type(value), _SlotRecord)


def _slot_writer(
    value: CanonicalRecord, raw: JsonObject, names: tuple[str, ...], template: bytes,
    encode: Callable[[object], bytes], json_bytes: Callable[[JsonValue], bytes],
) -> _SlotWriter | None:
    # The built-in record opts in by providing a typed slot projection in
    # canonical_fields insertion order. Verify its first wire output before use.
    owner = value.canonical_fields.__qualname__.rpartition(".")[0]
    if not _has_canonical_slots(value):
        return None
    if value.canonical_slots.__qualname__.rpartition(".")[0] != owner:
        return None
    order = tuple(raw)
    slots = value.canonical_slots(encode)
    if len(slots) != len(order) or any(
        slot != json_bytes(raw[name]) for name, slot in zip(order, slots, strict=True)
    ):
        return None
    reorder: Callable[[tuple[bytes, ...]], tuple[bytes, ...]] | None = (
        itemgetter(*(order.index(name) for name in names)) if order != names else None
    )

    def write_slots(record: CanonicalRecord, encode_field: Callable[[object], bytes]) -> bytes:
        if TYPE_CHECKING:
            assert _has_canonical_slots(record)
        encoded = record.canonical_slots(encode_field)
        return template % (reorder(encoded) if reorder is not None else encoded)

    return write_slots


class _CanonicalHashWriter:
    """Write canonical JSON chunks and reuse serialized records within one hash."""

    def __init__(self) -> None:
        self._encoder = _CanonicalEncoder()
        self._record_bytes: dict[int, tuple[CanonicalRecord, bytes]] = {}
        self._enum_bytes: dict[int, tuple[Enum, bytes]] = {}
        self._record_classes: set[type[object]] = set()
        self._strings: dict[str, bytes] = {}
        self._templates: dict[type[object], _RecordTemplate] = {}

    def _string(self, value: str) -> bytes:
        if type(value) is not str:
            return encode_basestring(value).encode("utf-8")
        cached = self._strings.get(value)
        if cached is None:
            cached = self._strings[value] = encode_basestring(value).encode("utf-8")
        return cached

    def _bytes(self, value: object, /) -> bytes:
        if value is EMPTY_SLOT:
            return _EMPTY_SLOT_WIRE
        if type(value) is str:
            if (cached := self._strings.get(value)) is not None:
                return cached
            cached = self._strings[value] = encode_basestring(value).encode("utf-8")
            return cached
        if type(value) is int:
            return (_SMALL_INT_FIELDS[value].data if 0 <= value < _SMALL_INT_WIRE_LIMIT
                    else str(value).encode("ascii"))
        if value is None or value is JsonNull.NULL:
            return b"null"
        if type(value) is bool:
            return b"true" if value else b"false"
        if type(value) is tuple:
            if not value:
                return _EMPTY_TUPLE_FRAGMENT.data
            items = self._bytes(value[0]) if len(value) == 1 else b",".join(map(self._bytes, value))
            return _TUPLE_TAG + items + b"]}"
        if type(value) is Slot:
            if TYPE_CHECKING:
                assert _is_slot(value)
            entries = value.entries
            if type(entries) is tuple:
                return _SLOT_TAG + self._bytes(entries[0]) + b"}" if entries else _EMPTY_SLOT_FRAGMENT.data
            return _SLOT_TAG + self._bytes(value.value) + b"}" if value.present else _EMPTY_SLOT_FRAGMENT.data
        if type(value) is float:
            return b'{"$f64":"' + _float_bits(value).encode("ascii") + b'"}'
        identity = id(value)
        if (singleton := _SINGLETON_BYTES.get(identity)) is not None:
            return singleton
        if (entry := self._record_bytes.get(identity)) is not None:
            return entry[1]
        if (write_slots := _SLOT_WRITERS.get(type(value))) is not None:
            if TYPE_CHECKING:
                assert is_canonical_record(value)
            data = write_slots(value, self._bytes)
            self._record_bytes[identity] = (value, data)
            return data
        if type(value) is list:
            return b"[" + b",".join(map(self._bytes, value)) + b"]"
        if type(value) is Metric and _is_metric(value):
            return self._metric(value)
        if type(value) is frozenset:
            return b'{"$frozenset":[' + b",".join(sorted(map(self._bytes, value))) + b"]}"
        if type(value) is Fraction:
            return f'{{"$fraction":[{value.numerator},{value.denominator}]}}'.encode("ascii")
        if type(value) is dict:
            return self._mapping(value)
        if self._is_known_record(value):
            return self._record_bytes_for(value)
        wire_value: object = value
        match value:
            case Enum():
                if (enum_entry := self._enum_bytes.get(identity)) is not None:
                    return enum_entry[1]
                cls = type(value)
                member: object = value.value
                name = f"{cls.__module__}.{cls.__qualname__}.{value.name}"
                data = b'{"$enum":' + self._string(name) + b',"value":' + self._bytes(member) + b"}"
                if type(member) in (str, int, bool, float) or member is None:
                    self._enum_bytes[identity] = value, data
                return data
            case str() | int() | float() | Fraction() | Slot() | Metric() | tuple() | list() | frozenset() | Mapping():
                return _sorted_json(self._encoder(wire_value)).encode("utf-8")
            case _:
                if is_canonical_record(value):
                    return self._record_bytes_for(value)
                return _sorted_json(self._encoder(value)).encode("utf-8")

    def _metric(self, value: Metric[object]) -> bytes:
        if value.status == "present":
            return b'{"$metric":"present","v":' + self._bytes(value.value) + b"}"
        return b'{"$metric":' + self._string(value.status) + b"}"

    def _mapping(self, value: Mapping[object, object]) -> bytes:
        pairs = (b"[" + self._string(key) + b"," + self._bytes(value[key]) + b"]"
                 for key in _mapping_keys(value))
        return b'{"$map":[' + b",".join(pairs) + b"]}"

    def _is_known_record(self, value: object) -> TypeGuard[CanonicalRecord]:
        return type(value) in self._record_classes

    def _field(self, value: object) -> JsonValue:
        # Typed declarations repeat these defaults across every occurrence.
        if value is EMPTY_SLOT:
            return _EMPTY_SLOT_FRAGMENT
        if type(value) is tuple and not value:
            return _EMPTY_TUPLE_FRAGMENT
        if type(value) is str and len(value) <= _SHORT_STRING_LIMIT:
            return _string_field(value)
        if type(value) is int and 0 <= value < _SMALL_INT_WIRE_LIMIT:
            return _SMALL_INT_FIELDS[value]
        if type(value) is bool:
            return _TRUE_FIELD if value else _FALSE_FIELD
        if value is None or value is JsonNull.NULL:
            return _NULL_FIELD
        return _WireFragment(self._bytes(value))

    def _json_bytes(self, value: JsonValue) -> bytes:
        if type(value) is _WireFragment:
            return value.data
        match value:
            case _TupleField():
                return self._bytes(value.items)
            case _WireFragment():
                return value.data
            case list():
                return b"[" + b",".join(map(self._json_bytes, value)) + b"]"
            case dict():
                return b"{" + b",".join(
                    self._string(key) + b":" + self._json_bytes(value[key]) for key in sorted(value)
                ) + b"}"
            case _:
                if type(value) is str:
                    return self._string(value)
                if type(value) is int:
                    return str(value).encode("ascii")
                if value is None or value is JsonNull.NULL:
                    return b"null"
                if type(value) is bool:
                    return b"true" if value else b"false"
                return _sorted_json(value).encode("utf-8")

    def _record_bytes_for(self, value: CanonicalRecord) -> bytes:
        data = self._write_record(value)
        self._record_bytes[id(value)] = (value, data)
        return data

    def _write_record(self, value: CanonicalRecord) -> bytes:
        global _SLOT_WRITERS
        cls = type(value)
        # Built-in writers place encoded fields directly into the wire object.
        # Keep the JsonValue callback for third-party record implementations.
        layout = self._templates.get(cls)
        if layout is None:
            if not cls.__module__.startswith(_BUILTIN_RECORD_MODULES):
                return _sorted_json(self._encoder(value)).encode("utf-8")
            if cls not in self._record_classes and _declares_canonical_fields(cls):
                self._record_classes.add(cls)
            layout = _record_template(cls)
            if layout is not None:
                self._templates[cls] = layout
        raw = value.canonical_fields(self._field)
        if layout is not None:
            names, expected, template = layout
            if cls not in _SLOT_WRITERS:
                _check_field_names(cls, raw, expected)
                compiled = _slot_writer(value, raw, names, template, self._bytes, self._json_bytes)
                with _CANONICAL_CACHE_LOCK:
                    if cls not in _SLOT_WRITERS:
                        _SLOT_WRITERS = MappingProxyType({**_SLOT_WRITERS, cls: compiled})
            encoded: tuple[bytes, ...] = tuple(map(self._json_bytes, map(raw.__getitem__, names)))
            return template % encoded
        names = self._encoder._field_order(cls, raw)
        name = self._string(f"{cls.__module__}.{cls.__qualname__}")
        fields = b",".join(b"[" + self._string(key) + b"," + self._json_bytes(raw[key]) + b"]" for key in names)
        return b'{"$type":' + name + b',"fields":[' + fields + b"]}"

    def _stream_field(self, value: object) -> JsonValue:
        if type(value) is tuple and value:
            if TYPE_CHECKING:
                assert _is_tuple(value)
            return _TupleField(value)
        return self._field(value)

    def _write_tuple(self, items: tuple[object, ...], out: Callable[[bytes], object]) -> None:
        # A graph contains (rank, (nodes...)) pairs. Never flatten the
        # complete rank or the complete graph into an intermediate bytestring.
        out(_TUPLE_TAG)
        for index, item in enumerate(items):
            if index:
                out(b",")
            if type(item) is tuple:
                if TYPE_CHECKING:
                    assert _is_tuple(item)
                self._write_tuple(item, out)
            else:
                out(self._bytes(item))
                if len(self._record_bytes) >= _RECORD_BATCH_SIZE:
                    self._record_bytes.clear()
        out(b"]}")

    def write(self, value: object, out: Callable[[bytes], object]) -> None:
        if type(value) is tuple:
            if TYPE_CHECKING:
                assert _is_tuple(value)
            if len(value) > _ROOT_TUPLE_LIMIT:
                self._write_tuple(value, out)
                return
            # A normalized plan and its selected feature states share a digest.
            out(_TUPLE_TAG)
            for index, item in enumerate(value):
                if index:
                    out(b",")
                self.write(item, out)
            out(b"]}")
            return
        cls = type(value)
        if (cls.__module__.startswith(_BUILTIN_RECORD_MODULES) and _declares_canonical_fields(cls)
                and (layout := _record_template(cls)) is not None):
            if TYPE_CHECKING:
                assert is_canonical_record(value)
            names, expected, _ = layout
            raw = value.canonical_fields(self._stream_field)
            _check_field_names(cls, raw, expected)
            out(b'{"$type":' + self._string(f"{cls.__module__}.{cls.__qualname__}") + b',"fields":[')
            for index, name in enumerate(names):
                if index:
                    out(b",")
                out(b"[" + self._string(name) + b",")
                field = raw[name]
                if isinstance(field, _TupleField):
                    self._write_tuple(field.items, out)
                else:
                    out(self._json_bytes(field))
                out(b"]")
            out(b"]}")
            return
        out(self._bytes(value))


def _cache_canonical_defaults(*values: CanonicalRecord) -> None:
    """Publish bytes for permanent module-level defaults declared by their owners."""
    global _DEFAULT_FIELDS, _SINGLETONS, _SINGLETON_BYTES
    writer = _CanonicalHashWriter()
    encoded = {id(value): writer._bytes(value) for value in values}
    shapes = {}
    for value in values:
        raw = value.canonical_fields(writer._field)
        if all(item is _EMPTY_SLOT_FRAGMENT or item is _EMPTY_TUPLE_FRAGMENT for item in raw.values()):
            shapes[id(value)] = (tuple(raw), tuple(name for name in raw if raw[name] is _EMPTY_TUPLE_FRAGMENT))
    with _CANONICAL_CACHE_LOCK:
        _SINGLETONS += values
        _SINGLETON_BYTES = MappingProxyType({**_SINGLETON_BYTES, **encoded})
        _DEFAULT_FIELDS = MappingProxyType({**_DEFAULT_FIELDS, **shapes})


def is_empty_canonical_default(value: object) -> bool:
    """Recognize registered defaults containing only absent slots and empty tuples."""
    return id(value) in _DEFAULT_FIELDS


def project_canonical_default(value: object) -> JsonObject | None:
    """Project registered empty-slot records into independent mutable JSON trees."""
    shape = _DEFAULT_FIELDS.get(id(value))
    if shape is None:
        return None
    names, arrays = shape
    fields: JsonObject = dict.fromkeys(names, JsonNull.NULL)
    for name in arrays:
        fields[name] = []
    return fields


def execution_part_encoder(encode: CanonicalValueEncoder) -> Callable[[CanonicalRecord], JsonValue]:
    """Preserve independent structured copies of default execution declarations."""
    if type(encode) is not _CanonicalEncoder:
        return encode

    def encode_part(value: CanonicalRecord) -> JsonValue:
        shape = _DEFAULT_FIELDS.get(id(value))
        if shape is None:
            return encode(value)
        cls = type(value)
        names, _ = _canonical_field_names(cls)
        _, arrays = shape
        return {
            "$type": f"{cls.__module__}.{cls.__qualname__}",
            "fields": [[name, {"$tuple": []} if name in arrays else {"$slot": False}] for name in names],
        }
    return encode_part


CANONICAL_WIRE_VERSION: Literal["sim.canonical_wire/2"] = "sim.canonical_wire/2"


def canonical_json_value(value: object) -> JsonValue:
    """Encode a value according to INV-CANONICAL-WIRE-BIJECTION."""
    if type(value) is str or type(value) is int or type(value) is bool:
        return value
    if value is EMPTY_SLOT:
        return {"$slot": False}
    if type(value) is tuple and not value:
        return {"$tuple": []}
    if value is None or value is JsonNull.NULL:
        return JsonNull.NULL
    return _CanonicalEncoder()(value)


def canonical_sha256(obj: object) -> str:
    """Hash the JSON representation established by INV-CANONICAL-WIRE-BIJECTION."""
    hasher = sha256()
    _CanonicalHashWriter().write(obj, hasher.update)
    return hasher.hexdigest()


class _DataclassParameters(Protocol):
    @property
    def frozen(self) -> bool: ...


@runtime_checkable
class _DataclassType(Protocol):
    @property
    def __dataclass_params__(self) -> _DataclassParameters: ...


def _has_dataclass_parameters(cls: object) -> TypeGuard[_DataclassType]:
    return isinstance(cls, _DataclassType)


@_bounded_lru_cache(_CANONICAL_LAYOUT_CACHE_SIZE)
def _is_frozen_dataclass(cls: type[object]) -> bool:
    return (cls.__module__.startswith(_BUILTIN_RECORD_MODULES)
            and is_dataclass(cls)
            and _has_dataclass_parameters(cls)
            and cls.__dataclass_params__.frozen)


_IMMUTABLE_ATOMS: frozenset[type[object]] = frozenset((str, int, bool, float, Fraction, type(None), type(JsonNull.NULL)))


def _queue_immutable_children(pending: list[object], children: Iterable[object]) -> None:
    atoms = _IMMUTABLE_ATOMS
    for child in children:
        if child is EMPTY_SLOT:
            continue
        ct = type(child)
        if ct in atoms:
            continue
        if ct is Slot:
            if TYPE_CHECKING:
                assert _is_slot(child)
            if child.entries and type(child.entries[0]) not in atoms:
                pending.append(child.entries[0])
            continue
        pending.append(child)


def _has_immutable_fields(obj: object) -> bool:
    seen: set[int] = set()
    atoms = _IMMUTABLE_ATOMS
    singletons = _SINGLETON_BYTES
    pending = [obj]
    while pending:
        value = pending.pop()
        if value is EMPTY_SLOT:
            continue
        cls = type(value)
        if cls in atoms:
            continue
        if cls is Slot:
            if TYPE_CHECKING:
                assert _is_slot(value)
            if value.entries and type(value.entries[0]) not in atoms:
                pending.append(value.entries[0])
            continue
        identity = id(value)
        if identity in singletons or identity in seen:
            continue
        seen.add(identity)
        if cls is tuple or cls is SortedLabels:
            if TYPE_CHECKING:
                assert _is_tuple(value)
            _queue_immutable_children(pending, value)
        elif cls is frozenset:
            if TYPE_CHECKING:
                assert _is_frozenset(value)
            _queue_immutable_children(pending, value)
        elif isinstance(value, Enum) and cls.__module__.startswith(_BUILTIN_RECORD_MODULES):
            member: object = value.value
            if type(member) not in atoms:
                pending.append(member)
        elif _is_frozen_dataclass(cls):
            # The default state supplies actual slots, including fields used
            # by canonical projection but omitted from dataclass equality.
            # Reject instance dictionaries and ignore custom pickle hooks.
            state: object = object.__getstate__(value)
            if state is None:
                continue
            if not _is_tuple(state) or len(state) != 2 or state[0] is not None or not _is_mapping(state[1]):
                return False
            _queue_immutable_children(pending, state[1].values())
        else:
            return False
    return True


class _UncacheableDigest(Exception):
    def __init__(self, digest: str) -> None:
        super().__init__(digest)
        self.digest = digest


@_bounded_lru_cache(_CANONICAL_DIGEST_CACHE_SIZE)
def _immutable_record_digest(key: _IdentityKey[CanonicalRecord]) -> str:
    digest = canonical_sha256(key.value)
    if not _has_immutable_fields(key.value):
        # An uncacheable result cannot pin mutable descendants in the LRU.
        raise _UncacheableDigest(digest)
    return digest


def cached_canonical_sha256(obj: CanonicalRecord) -> str:
    """Reuse the digest of a deeply immutable built-in record by identity."""
    if not _is_frozen_dataclass(type(obj)):
        return canonical_sha256(obj)
    try:
        return _immutable_record_digest(_IdentityKey(obj))
    except _UncacheableDigest as uncached:
        return uncached.digest


class DTypeCode(StrEnum):
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    HF32 = "hf32"
    FP8_E4M3 = "fp8_e4m3"
    FP8_E5M2 = "fp8_e5m2"
    FP8_E8M0 = "fp8_e8m0"
    HIFLOAT8 = "hifloat8"
    MXFP8 = "mxfp8"
    MXFP4 = "mxfp4"
    FP4_E2M1 = "fp4_e2m1"
    INT8 = "int8"
    INT4 = "int4"
    INT32 = "int32"
    INT64 = "int64"
    UINT8 = "uint8"
    BOOL = "bool"


_DTYPE_CODE_ALIASES: Mapping[str, DTypeCode] = MappingProxyType({
    **{member.value: member for member in DTypeCode},
    "bfloat16": DTypeCode.BF16,
    "float16": DTypeCode.FP16,
    "float32": DTypeCode.FP32,
    "fp8": DTypeCode.FP8_E4M3,
    "fp8_e4m3fn": DTypeCode.FP8_E4M3,
    "float8_e4m3": DTypeCode.FP8_E4M3,
    "float8_e4m3fn": DTypeCode.FP8_E4M3,
    "float8_e5m2": DTypeCode.FP8_E5M2,
    "e8m0": DTypeCode.FP8_E8M0,
    "ue8m0": DTypeCode.FP8_E8M0,
    "hif8": DTypeCode.HIFLOAT8,
    "mx_fp8": DTypeCode.MXFP8,
    "mxfp8_e4m3": DTypeCode.MXFP8,
    "fp4": DTypeCode.FP4_E2M1,
    "mx_fp4": DTypeCode.MXFP4,
    "mxfp4_e2m1": DTypeCode.MXFP4,
})


def parse_dtype_code(raw: str | DTypeCode) -> DTypeCode:
    """Parse a canonical dtype token or alias into ``DTypeCode`` (fail-closed)."""
    if isinstance(raw, DTypeCode):
        return raw
    if not isinstance(raw, str):
        raise ModelingError(f"invalid_dtype_code:{raw!r}")
    token = raw.strip().lower()
    if token not in _DTYPE_CODE_ALIASES:
        raise ModelingError(f"invalid_dtype_code:{raw!r}")
    return _DTYPE_CODE_ALIASES[token]


def parse_optional_dtype_code(raw: str | DTypeCode) -> DTypeCode | Literal[""]:
    """Parse an optional dtype token into ``DTypeCode`` or empty string ``""``."""
    if isinstance(raw, DTypeCode):
        return raw
    if not isinstance(raw, str):
        raise ModelingError(f"invalid_dtype_code:{raw!r}")
    if not raw.strip():
        return ""
    return parse_dtype_code(raw)


WeightFormat = Literal[
    "bf16",
    "fp16",
    "fp32",
    "hf32",
    "fp8",
    "fp8_e4m3",
    "fp8_e4m3fn",
    "fp8_e5m2",
    "fp8_block128",
    "hifloat8",
    "mxfp8",
    "mxfp8_e4m3",
    "mxfp4",
    "mxfp4_e2m1",
    "fp4",
    "fp4_e2m1",
    "nvfp4",
    "int8",
    "int4",
    "int4_pack",
    "int32",
    "w8a8",
    "w8a8_dynamic",
    "w8a8_static",
    "w8a16",
    "w4a8",
    "w4a8_dynamic",
    "w4a8_modelslim",
    "w4a8_mxfp",
    "w4a8_mxfp4",
    "w4a16",
]

_WEIGHT_FORMAT_MEMBERS: tuple[WeightFormat, ...] = get_args(WeightFormat)
_WEIGHT_FORMAT_SET: frozenset[str] = frozenset(_WEIGHT_FORMAT_MEMBERS)
_WEIGHT_FORMAT_ALIASES: Mapping[str, WeightFormat] = MappingProxyType({
    **{member: member for member in _WEIGHT_FORMAT_MEMBERS},
    "bfloat16": "bf16",
    "float16": "fp16",
    "float32": "fp32",
    "hif8": "hifloat8",
    "mx_fp8": "mxfp8",
    "mx_fp4": "mxfp4",
    "int4_weight": "int4",
})


def is_format_token(value: str) -> bool:
    """Require a nonempty plain spelling, excluding string-valued enums."""
    return type(value) is str and bool(value)


def parse_weight_format(raw: str | DTypeCode) -> WeightFormat:
    """Parse a checkpoint or post-load weight format token into ``WeightFormat``."""
    if isinstance(raw, DTypeCode):
        token = raw.value
    elif isinstance(raw, str):
        token = raw.strip().lower().replace("-", "_")
    else:
        raise ModelingError(f"invalid_weight_format:{raw!r}")
    if token not in _WEIGHT_FORMAT_ALIASES:
        raise ModelingError(f"invalid_weight_format:{raw!r}")
    return _WEIGHT_FORMAT_ALIASES[token]


def _require_dtype_code(value: object, field_name: str) -> None:
    if not isinstance(value, DTypeCode):
        raise ModelingError(f"{field_name}_requires_dtype_code:{value!r}")


def _require_optional_dtype_code(value: object, field_name: str) -> None:
    if not (isinstance(value, DTypeCode) or (type(value) is str and value == "")):
        raise ModelingError(f"{field_name}_requires_optional_dtype_code:{value!r}")


OccurrenceKey = tuple[int, int, int, str]

PrimitiveId = Literal[
    "P01_datacopy",
    "P02_load_data",
    "P03_fixpipe",
    "P04_mte3_store",
    "P05_l2_residency_reuse",
    "P06_mmad",
    "P07_vec_alu",
    "P08_vec_sfu",
    "P09_vec_reduce_cast",
    "P10_sort_topk",
    "P11_simt",
    "P12_intracore_flag",
    "P13_crosscore_sync",
    "P14_mutex_block_mmad",
    "P15_rts_stars",
    "P16_multistream_core_control",
    "P17_aicpu_metadata_launch",
    "P18_hccl_collective_band",
    "P19_direct_peer_window",
    "P20_host_dma_sync",
]

BandStat = Literal["p05", "p50", "p95", "p99", "trimmed_mean", "certified_upper_capacity"]


@dataclass(frozen=True, slots=True)
class PrimitiveBandKey:
    """Strongly-typed key into PrimitiveTableBinding.bands (zero raw string concatenation)."""

    primitive_id: PrimitiveId
    metric: str
    mode: str = ""
    stat: BandStat = "p50"

    @property
    def canonical_key(self) -> str:
        if self.mode:
            return f"{self.primitive_id}.{self.mode}.{self.metric}.{self.stat}"
        return f"{self.primitive_id}.{self.metric}.{self.stat}"


@dataclass(frozen=True, slots=True)
class GatherColdSurfacePoint:
    """One calibrated point from P01_datacopy.parameters.gather_v2_cold_surface."""

    row_bytes: float
    random_scatter_rw_bps: float
    sequential_rw_bps: float

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "random_scatter_rw_bps": encode(self.random_scatter_rw_bps),
            "row_bytes": encode(self.row_bytes),
            "sequential_rw_bps": encode(self.sequential_rw_bps),
        }


@dataclass(frozen=True, slots=True)
class DispatchEnvelopeSpec:
    """Sealed P12/P13/P15/P16 dispatch & cross-core barrier envelope (replaces resolve_dispatch_envelope)."""

    aiv_count: int
    aic_count: int
    mode4_supported: bool
    issue_interval_ms: float
    aiv_barrier_ms: float
    aic_barrier_ms: float
    paired_sync_ms: float
    stream_event_ms: float
    clock_period_ms: float
    aiv_min_block_floor_ms: float
    aiv_full_die_floor_ms: float
    host_submit_ms: float = field(default=0.0, kw_only=True)  # One eager op.
    host_submit_burst_ms: float = field(default=0.0, kw_only=True)  # Sustained eager launch.
    npugraph_issue_ms: float = field(default=0.0, kw_only=True)  # ACLGraph replay.
    issue_interval_includes_min_kernel: bool = field(default=False, kw_only=True)
    min_kernel_floor_ms: float = field(default=0.0, kw_only=True)
    aic_first_issue_ms: float = field(default=0.0, kw_only=True)
    aiv_first_issue_ms: float = field(default=0.0, kw_only=True)
    stars_queue_depth: int = field(default=64, kw_only=True)
    graph_task_update_ms: float = field(default=0.0, kw_only=True)
    graph_task_issue_ms: float = field(default=0.0, kw_only=True)
    aicpu_launch_floor_ms: float = field(default=0.0, kw_only=True)
    task_queue_level: Literal[0, 1, 2] = field(default=2, kw_only=True)
    provenance: str = field(default="unmeasured", kw_only=True)

    @property
    def mutable_task_update_ms(self) -> float:
        return self.graph_task_update_ms or self.host_submit_ms / 4

    def aiv_floor_ms(self, active_aiv: int) -> float:
        clamped = max(1, min(self.aiv_count, int(active_aiv)))
        if self.aiv_count <= 1:
            return self.aiv_min_block_floor_ms
        frac = float(clamped - 1) / float(self.aiv_count - 1)
        return self.aiv_min_block_floor_ms + frac * (
            self.aiv_full_die_floor_ms - self.aiv_min_block_floor_ms
        )

    def aiv_sync_floor_ms(self, active_aiv: int) -> float:
        return self.aiv_floor_ms(active_aiv) + self.aiv_barrier_ms

    def mix_aic_floor_ms(
        self,
        cube_floor_ms: float,
        *,
        aiv_barrier_rounds: int = 1,
        aic_barrier_rounds: int = 1,
        paired_sync_rounds: int = 2,
    ) -> float:
        handoff = (
            aiv_barrier_rounds * self.aiv_barrier_ms
            + aic_barrier_rounds * self.aic_barrier_ms
            + paired_sync_rounds * self.paired_sync_ms
            + self.stream_event_ms
        )
        return float(cube_floor_ms) + self.aiv_full_die_floor_ms + handoff

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "aic_barrier_ms": encode(self.aic_barrier_ms),
            "aic_count": encode(self.aic_count),
            "aic_first_issue_ms": encode(self.aic_first_issue_ms),
            "aicpu_launch_floor_ms": encode(self.aicpu_launch_floor_ms),
            "aiv_barrier_ms": encode(self.aiv_barrier_ms),
            "aiv_count": encode(self.aiv_count),
            "aiv_first_issue_ms": encode(self.aiv_first_issue_ms),
            "aiv_full_die_floor_ms": encode(self.aiv_full_die_floor_ms),
            "aiv_min_block_floor_ms": encode(self.aiv_min_block_floor_ms),
            "clock_period_ms": encode(self.clock_period_ms),
            "graph_task_update_ms": encode(self.graph_task_update_ms),
            "graph_task_issue_ms": encode(self.graph_task_issue_ms),
            "host_submit_burst_ms": encode(self.host_submit_burst_ms),
            "host_submit_ms": encode(self.host_submit_ms),
            "issue_interval_includes_min_kernel": encode(self.issue_interval_includes_min_kernel),
            "issue_interval_ms": encode(self.issue_interval_ms),
            "min_kernel_floor_ms": encode(self.min_kernel_floor_ms),
            "mode4_supported": encode(self.mode4_supported),
            "npugraph_issue_ms": encode(self.npugraph_issue_ms),
            "paired_sync_ms": encode(self.paired_sync_ms),
            "provenance": encode(self.provenance),
            "stars_queue_depth": encode(self.stars_queue_depth),
            "stream_event_ms": encode(self.stream_event_ms),
            "task_queue_level": encode(self.task_queue_level),
        }


@dataclass(frozen=True, slots=True)
class ObservedClockSpec:
    """Thermal/power dynamic AICore clock specification applied ONCE at env construction."""

    nominal_clock_mhz: float          # From ascend.json source.declaration.configured_clock_mhz
    calibration_clock_mhz: int      # From PrimitiveTable SiliconFingerprint (or nominal if disabled)
    observed_clock_mhz: float         # Effective runtime AICore clock (defaults to nominal_clock_mhz)
    provenance: Literal["nominal", "measured_probe", "caller_override"] = "nominal"

    def __post_init__(self) -> None:
        if type(self.calibration_clock_mhz) is not int or self.calibration_clock_mhz <= 0:
            raise ValueError("calibration_clock_mhz_must_be_positive_int")
        if any(not isfinite(clock) or clock <= 0 for clock in (self.nominal_clock_mhz, self.observed_clock_mhz)):
            raise ValueError("observed_clock_must_be_finite_and_positive")

    @property
    def ratio_vs_nominal(self) -> float:
        return self.observed_clock_mhz / self.nominal_clock_mhz

    @property
    def ratio_vs_calibration(self) -> float:
        return self.observed_clock_mhz / self.calibration_clock_mhz

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "calibration_clock_mhz": encode(self.calibration_clock_mhz),
            "nominal_clock_mhz": encode(self.nominal_clock_mhz),
            "observed_clock_mhz": encode(self.observed_clock_mhz),
            "provenance": encode(self.provenance),
        }


@dataclass(frozen=True, slots=True)
class StridedColdSurfacePoint:
    """One pure P01_datacopy 2D strided cold-HBM measurement point."""

    row_bytes: int
    stride_bytes: int
    bps_p50: float
    l2_cached: bool  # True = L2-allocating 512B line; False = CACHE_MODE_DISABLE HBM burst!

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "bps_p50": encode(self.bps_p50),
            "l2_cached": encode(self.l2_cached),
            "row_bytes": encode(self.row_bytes),
            "stride_bytes": encode(self.stride_bytes),
        }


RateUnitScope = Literal["chip_total", "per_aic", "per_aiv"]


@dataclass(frozen=True, slots=True)
class RegionId(ValidatedDomainId):
    """Logical or captured region identity."""


@dataclass(frozen=True, slots=True)
class SymbolName(ValidatedDomainId):
    """Native callable symbol identity."""


@dataclass(frozen=True, slots=True)
class LayerGroupId(ValidatedDomainId):
    """Layer group identity."""


@dataclass(frozen=True, slots=True)
class BufferName(ValidatedDomainId):
    """Physical buffer identity."""


@dataclass(frozen=True, slots=True)
class ResourceKey(ValidatedDomainId):
    """Hardware service resource identity."""


@dataclass(frozen=True, slots=True)
class OpFamilyId(ValidatedDomainId):
    """Operator family identity."""


@dataclass(frozen=True, slots=True)
class KernelId(ValidatedDomainId):
    """Kernel identity."""


@dataclass(frozen=True, slots=True)
class AxisName(ValidatedDomainId):
    """Tensor, mesh, or communication axis identity."""


@dataclass(frozen=True, slots=True)
class DTypePeakEntry:
    dtype: ResourceKey
    tflops: float
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"dtype": encode(self.dtype), "tflops": encode(self.tflops)}


@dataclass(frozen=True, slots=True)
class PipeRateEntry:
    pipe: ResourceKey
    rate_per_s: float
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"pipe": encode(self.pipe), "rate_per_s": encode(self.rate_per_s)}


@dataclass(frozen=True, slots=True)
class PipeRateScopeEntry:
    pipe: ResourceKey
    scope: RateUnitScope
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"pipe": encode(self.pipe), "scope": encode(self.scope)}


_PIPE_RATE_REL_TOL = 1e-12


@dataclass(frozen=True, slots=True)
class PipeRateContract:
    pipe: ResourceKey
    replay_rate: float
    physical_upper_rate: float
    upper_evidence_ref: str
    scope: RateUnitScope = "chip_total"

    def __post_init__(self) -> None:
        if type(self.pipe) is not ResourceKey:
            raise ModelingError("invalid_pipe_rate_contract_pipe")
        if type(self.replay_rate) not in (int, float) or not isfinite(self.replay_rate) or self.replay_rate <= 0:
            raise ModelingError("invalid_pipe_replay_rate")
        if (type(self.physical_upper_rate) not in (int, float) or not isfinite(self.physical_upper_rate)
                or self.physical_upper_rate <= 0):
            raise ModelingError("invalid_pipe_physical_upper_rate")
        if self.replay_rate > self.physical_upper_rate * (1.0 + _PIPE_RATE_REL_TOL):
            raise ModelingError("pipe_replay_rate_exceeds_physical_upper_rate")
        if type(self.upper_evidence_ref) is not str or not self.upper_evidence_ref:
            raise ModelingError("invalid_pipe_upper_evidence_ref")
        if self.scope not in ("chip_total", "per_aic", "per_aiv"):
            raise ModelingError("invalid_pipe_rate_scope")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "pipe": encode(self.pipe),
            "replay_rate": encode(self.replay_rate),
            "physical_upper_rate": encode(self.physical_upper_rate),
            "upper_evidence_ref": encode(self.upper_evidence_ref),
            "scope": encode(self.scope),
        }


_PIPE_RATE_TABLE_CACHE_SIZE = 64


@_bounded_lru_cache(_PIPE_RATE_TABLE_CACHE_SIZE)
def _pipe_rate_table(
    key: tuple[_IdentityKey[tuple[PipeRateEntry, ...]], _IdentityKey[tuple[PipeRateScopeEntry, ...]]],
) -> Mapping[str, tuple[float, RateUnitScope]]:
    entries_key, scopes_key = key
    entries, scopes = entries_key.value, scopes_key.value
    scope_map: dict[str, RateUnitScope] = {entry.pipe.value: entry.scope for entry in scopes}
    rates: dict[str, tuple[float, RateUnitScope]] = {}
    duplicates: set[str] = set()
    for entry in entries:
        pipe_key = entry.pipe.value
        if pipe_key in rates:
            duplicates.add(pipe_key)
        else:
            rates[pipe_key] = (entry.rate_per_s, scope_map.get(pipe_key, "chip_total"))
    for pipe_key in duplicates:
        del rates[pipe_key]
    return MappingProxyType(rates)


@dataclass(frozen=True, slots=True)
class ServiceModeRateEntry:
    mode: ResourceKey
    rate_per_s: float
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"mode": encode(self.mode), "rate_per_s": encode(self.rate_per_s)}


@dataclass(frozen=True, slots=True)
class ServiceModeRoleEntry:
    mode: ResourceKey
    role: ResourceKey
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"mode": encode(self.mode), "role": encode(self.role)}


@dataclass(frozen=True, slots=True)
class InvocationFloorEntry:
    invocation_class: ResourceKey
    floor_ms: float
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"invocation_class": encode(self.invocation_class), "floor_ms": encode(self.floor_ms)}


@dataclass(frozen=True, slots=True)
class ComputePeakAliasEntry:
    alias: ResourceKey
    dtype: ResourceKey
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"alias": encode(self.alias), "dtype": encode(self.dtype)}


@dataclass(frozen=True, slots=True)
class HcclAlgoOverride:
    collective: ResourceKey
    algorithm: ResourceKey
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"collective": encode(self.collective), "algorithm": encode(self.algorithm)}


@dataclass(frozen=True, slots=True)
class PrimitiveBandEntry:
    band: ResourceKey
    value: float
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"band": encode(self.band), "value": encode(self.value)}

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (wire(self.band), wire(self.value))


@dataclass(frozen=True, slots=True)
class VerifiedMemberHash:
    member_path: str
    sha256: str
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"member_path": encode(self.member_path), "sha256": encode(self.sha256)}


@dataclass(frozen=True, slots=True)
class DieMicroarchSpec:
    """Resolved per-die Ascend microarchitecture constants passed into L3 leaves."""

    aic_count: int
    aiv_count: int
    clock_hz: float
    l1_bytes: int
    l0a_bytes: int
    l0b_bytes: int
    l0c_bytes: int
    ub_bytes: int
    l2_bytes: int
    l2_effective_fraction: float = 0.75
    write_allocate: bool = field(default=True, kw_only=True)
    l2_line_bytes: int = 512
    l2_sector_bytes: int = 32
    hbm_read_gbps: float = 0.0
    hbm_write_gbps: float = 0.0
    hbm_rw_alpha: float = 1.0
    has_l0c_to_ub: bool = False
    has_ub_to_l1: bool = False
    simt_supported: bool = False
    pipe_rate_entries: tuple[PipeRateEntry, ...] = ()
    service_mode_rate_entries: tuple[ServiceModeRateEntry, ...] = ()
    invocation_floor_entries: tuple[InvocationFloorEntry, ...] = ()
    nominal_clock_hz: float = 0.0
    hbm_burst_granule_bytes: int = 128
    simt_ub_carveout_bytes: int = 0
    native_matrix_dtypes: tuple[DTypeCode, ...] = ()
    compute_peak_alias_entries: tuple[ComputePeakAliasEntry, ...] = ()
    pipe_rate_scope_entries: tuple[PipeRateScopeEntry, ...] = ()
    service_mode_role_entries: tuple[ServiceModeRoleEntry, ...] = ()
    pipe_rate_contracts: tuple[PipeRateContract, ...] = ()

    @property
    def service_mode_roles(self) -> tuple[tuple[str, str], ...]:
        return tuple((entry.mode.value, entry.role.value) for entry in self.service_mode_role_entries)

    @property
    def pipe_rate_scopes(self) -> tuple[tuple[str, RateUnitScope], ...]:
        return tuple((entry.pipe.value, entry.scope) for entry in self.pipe_rate_scope_entries)

    @property
    def compute_peak_aliases(self) -> tuple[tuple[str, str], ...]:
        return tuple((entry.alias.value, entry.dtype.value) for entry in self.compute_peak_alias_entries)

    @property
    def invocation_floors_ms(self) -> tuple[tuple[str, float], ...]:
        return tuple((entry.invocation_class.value, entry.floor_ms) for entry in self.invocation_floor_entries)

    @property
    def service_mode_rates_per_s(self) -> tuple[tuple[str, float], ...]:
        return tuple((entry.mode.value, entry.rate_per_s) for entry in self.service_mode_rate_entries)

    @property
    def pipe_rates_per_s(self) -> tuple[tuple[str, float], ...]:
        return tuple((entry.pipe.value, entry.rate_per_s) for entry in self.pipe_rate_entries)

    def __post_init__(self) -> None:
        if any(not isinstance(dtype, DTypeCode) for dtype in self.native_matrix_dtypes):
            raise ModelingError("native_matrix_dtypes_require_dtype_code")
        if self.native_matrix_dtypes != tuple(sorted(set(self.native_matrix_dtypes))):
            raise ModelingError("native_matrix_dtypes_require_sorted_unique_tuple")
        scope_by_pipe = dict(self.pipe_rate_scopes)
        if len(scope_by_pipe) != len(self.pipe_rate_scopes):
            raise ValueError("duplicate_pipe_rate_scope")
        if scope_by_pipe.keys() - dict(self.pipe_rates_per_s).keys():
            raise ValueError("pipe_rate_scope_without_rate")
        if any(scope not in ("chip_total", "per_aic", "per_aiv") for scope in scope_by_pipe.values()):
            raise ValueError("invalid_pipe_rate_scope")
        if len({contract.pipe.value for contract in self.pipe_rate_contracts}) != len(self.pipe_rate_contracts):
            raise ModelingError("duplicate_pipe_rate_contract")

    def pipe_rate_contract(self, pipe: str) -> Slot[PipeRateContract]:
        for contract in self.pipe_rate_contracts:
            if contract.pipe.value == pipe:
                return Slot.of(contract)
        return EMPTY_SLOT

    def chip_physical_upper_rate(self, pipe: str, *, active_units: Slot[int] = EMPTY_SLOT) -> float:
        sealed = self.pipe_rate_contract(pipe)
        if sealed.present:
            contract = sealed.value
            key = _IdentityKey(self.pipe_rate_entries), _IdentityKey(self.pipe_rate_scope_entries)
            if _pipe_rate_table(key).get(pipe) == (contract.replay_rate, contract.scope):
                return self.resolve_chip_rate(contract.physical_upper_rate, contract.scope, active_units=active_units)
        return self.chip_pipe_rate(pipe, active_units=active_units)

    def chip_pipe_rate(self, pipe: str, *, active_units: Slot[int] = EMPTY_SLOT) -> float:
        """Resolve a declared rate to die-wide service, using chip-total for untagged rows."""
        key = _IdentityKey(self.pipe_rate_entries), _IdentityKey(self.pipe_rate_scope_entries)
        resolved = _pipe_rate_table(key).get(pipe)
        if resolved is None:
            raise ValueError(f"pipe_rate_missing_or_ambiguous:{pipe}")
        rate, scope = resolved
        return self.resolve_chip_rate(rate, scope, active_units=active_units)

    def resolve_chip_rate(
        self, rate: float, scope: RateUnitScope, *, active_units: Slot[int] = EMPTY_SLOT,
    ) -> float:
        """Scale per-core service by installed or explicitly active cores."""
        if not isfinite(rate) or rate <= 0:
            raise ValueError("pipe_rate_must_be_finite_and_positive")
        if active_units.present and (type(active_units.value) is not int or active_units.value <= 0):
            raise ValueError("active_pipe_units_must_be_positive_int")
        if scope == "chip_total":
            return rate
        if scope not in ("per_aic", "per_aiv"):
            raise ValueError(f"invalid_pipe_rate_scope:{scope}")
        installed = self.aic_count if scope == "per_aic" else self.aiv_count
        if type(installed) is not int or installed <= 0:
            raise ValueError(f"pipe_units_must_be_positive_int:{scope}")
        if active_units.present and active_units.value > installed:
            raise ValueError(f"active_pipe_units_exceed_installed:{scope}")
        chip_rate = rate * active_units.value_or(installed)
        if not isfinite(chip_rate):
            raise ValueError("chip_pipe_rate_must_be_finite")
        return chip_rate

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        fields = {
            "aic_count": encode(self.aic_count),
            "aiv_count": encode(self.aiv_count),
            "clock_hz": encode(self.clock_hz),
            "compute_peak_alias_entries": encode(self.compute_peak_alias_entries),
            "has_l0c_to_ub": encode(self.has_l0c_to_ub),
            "has_ub_to_l1": encode(self.has_ub_to_l1),
            "hbm_burst_granule_bytes": encode(self.hbm_burst_granule_bytes),
            "hbm_read_gbps": encode(self.hbm_read_gbps),
            "hbm_rw_alpha": encode(self.hbm_rw_alpha),
            "hbm_write_gbps": encode(self.hbm_write_gbps),
            "invocation_floor_entries": encode(self.invocation_floor_entries),
            "l0a_bytes": encode(self.l0a_bytes),
            "l0b_bytes": encode(self.l0b_bytes),
            "l0c_bytes": encode(self.l0c_bytes),
            "l1_bytes": encode(self.l1_bytes),
            "l2_bytes": encode(self.l2_bytes),
            "l2_effective_fraction": encode(self.l2_effective_fraction),
            "write_allocate": encode(self.write_allocate),
            "l2_line_bytes": encode(self.l2_line_bytes),
            "l2_sector_bytes": encode(self.l2_sector_bytes),
            "native_matrix_dtypes": encode(self.native_matrix_dtypes),
            "nominal_clock_hz": encode(self.nominal_clock_hz),
            "pipe_rate_contracts": encode(self.pipe_rate_contracts),
            "pipe_rate_scope_entries": encode(self.pipe_rate_scope_entries),
            "pipe_rate_entries": encode(self.pipe_rate_entries),
            "service_mode_rate_entries": encode(self.service_mode_rate_entries),
            "simt_supported": encode(self.simt_supported),
            "simt_ub_carveout_bytes": encode(self.simt_ub_carveout_bytes),
            "ub_bytes": encode(self.ub_bytes),
            "service_mode_role_entries": encode(self.service_mode_role_entries),
        }
        return fields


def _primitive_band_name(entry: PrimitiveBandEntry) -> str:
    return entry.band.value


@dataclass(frozen=True, slots=True)
class PrimitiveTableBinding:
    """Verified primitive table binding with O(log N) frozen lookup & calibrated surfaces."""

    mode: Literal["bundled", "sealed_overlay", "disabled"]
    sku_id: str
    manifest_sha256: str
    member_hash_entries: tuple[VerifiedMemberHash, ...]
    band_entries: tuple[PrimitiveBandEntry, ...]
    gather_cold_surface: tuple[GatherColdSurfacePoint, ...] = ()
    dispatch_envelope: Slot[DispatchEnvelopeSpec] = Slot()
    strided_cold_surface: tuple[StridedColdSurfacePoint, ...] = ()
    mte2_aic_cold_scaling_bps: tuple[tuple[int, float], ...] = ()
    mte2_aic_warm_scaling_bps: tuple[tuple[int, float], ...] = ()

    def aic_read_bw(self, n_aic: int, *, warm: bool) -> LookupResult[float]:
        """Aggregate bytes/s for active AICs, interpolating only between measured counts."""
        if type(n_aic) is not int or n_aic <= 0:
            raise ModelingError(f"aic_read_count_invalid:{n_aic!r}")
        points = self.mte2_aic_warm_scaling_bps if warm else self.mte2_aic_cold_scaling_bps
        if self.mode == "disabled" or not points:
            return LookupResult.miss()
        index = bisect_left(points, (n_aic, 0.0))
        if index == len(points):
            return LookupResult.miss()
        right_count, right_bw = points[index]
        if right_count == n_aic:
            return LookupResult.hit(right_bw)
        if index == 0:
            return LookupResult.miss()
        left_count, left_bw = points[index - 1]
        weight = (n_aic - left_count) / (right_count - left_count)
        return LookupResult.hit(left_bw + weight * (right_bw - left_bw))

    @property
    def bands(self) -> tuple[tuple[str, float], ...]:
        return tuple((entry.band.value, entry.value) for entry in self.band_entries)

    @property
    def verified_member_hashes(self) -> tuple[tuple[str, str], ...]:
        return tuple((entry.member_path, entry.sha256) for entry in self.member_hash_entries)

    def lookup_band(self, key: PrimitiveBandKey) -> LookupResult[float]:
        if self.mode == "disabled" or not self.band_entries:
            return LookupResult.miss()
        target = key.canonical_key
        idx = bisect_left(self.band_entries, target, key=_primitive_band_name)
        if idx < len(self.band_entries) and self.band_entries[idx].band.value == target:
            val = self.band_entries[idx].value
            return LookupResult.hit(val) if isfinite(val) and val > 0.0 else LookupResult.miss()
        return LookupResult.miss()

    def gather_cold_bw(self, row_bytes: int | float, *, scatter: bool = True) -> LookupResult[float]:
        if self.mode == "disabled" or not self.gather_cold_surface:
            return LookupResult.miss()
        target = float(row_bytes)
        if not isfinite(target) or target <= 0.0:
            raise ValueError(f"gather_cold_bw_row_bytes_invalid:{row_bytes!r}")
        def pick(point: GatherColdSurfacePoint) -> float:
            return point.random_scatter_rw_bps if scatter else point.sequential_rw_bps

        pts = tuple(point for point in self.gather_cold_surface if pick(point) > 0.0)
        if not pts:
            return LookupResult.miss()
        if target <= pts[0].row_bytes:
            return LookupResult.hit(pick(pts[0]))
        if target >= pts[-1].row_bytes:
            return LookupResult.hit(pick(pts[-1]))
        for p0, p1 in pairwise(pts):
            if target == p0.row_bytes:
                return LookupResult.hit(pick(p0))
            if target == p1.row_bytes:
                return LookupResult.hit(pick(p1))
            if p0.row_bytes < target < p1.row_bytes:
                frac = (log2(target) - log2(p0.row_bytes)) / (
                    log2(p1.row_bytes) - log2(p0.row_bytes)
                )
                return LookupResult.hit(pick(p0) + (pick(p1) - pick(p0)) * frac)
        return LookupResult.hit(pick(pts[-1]))

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "band_entries": encode(self.band_entries),
            "dispatch_envelope": encode(self.dispatch_envelope),
            "gather_cold_surface": encode(self.gather_cold_surface),
            "manifest_sha256": encode(self.manifest_sha256),
            "mode": encode(self.mode),
            "sku_id": encode(self.sku_id),
            "strided_cold_surface": encode(self.strided_cold_surface),
            "mte2_aic_cold_scaling_bps": encode(self.mte2_aic_cold_scaling_bps),
            "mte2_aic_warm_scaling_bps": encode(self.mte2_aic_warm_scaling_bps),
            "member_hash_entries": encode(self.member_hash_entries),
        }


FabricTier = Literal[
    "d2d_intra_package",    # Tier 1: A3 dual-die SIO (270 peak / 126.7 P2P / 107.9 2-die AR)
    "d2d_intra_4p",         # Tier 2a: 4P subgroup (A3 4P / A5 Server 4P / A5 PCIe quad)
    "d2d_intra_8p",         # Tier 2b: 8P subgroup (A3 8P / A5 Server 8P / A5 PCIe octa)
    "d2d_intra_node",       # Tier 2c: Intra-node HCCS / Direct-Mesh / UB-Direct / PCIe-16P
    "d2d_superpod",         # Tier 3: SuperPoD optical HCCS (A3 768-die) / UB (A5 8192-die)
    "d2d_inter_node",       # Tier 4: Inter-node RoCE (25/50/200 GB/s)
    "d2d_inter_pod",        # Tier 5: Inter-pod RoCE/Optical (A3 25 GB/s / A5 100 GB/s)
    "host_h2d",             # Tier 6a: Host->Device PCIe-UVA / DMA (Engram / KV offload)
    "host_d2h",             # Tier 6b: Device->Host PCIe-UVA / DMA
]

LinkSemantics = Literal["direct", "per_pair", "per_port", "shared"]
HostDirection = Literal["h2d", "d2h"]
BwProvenance = Literal["declared_nominal", "calibrated_p18", "live_hccl_fit", "caller_override"]

@dataclass(frozen=True, slots=True)
class FabricTierSpec:
    """Single canonical representation of one physical interconnect tier (ZERO double-discounting)."""

    tier: FabricTier
    scope: Literal["package", "node", "cross_node", "host"]
    protocol: str                       # "SIO", "HCCS", "HCCS_SW", "HCCS_OPTICAL_SUPERPOD", "UB", "UB_SUPERPOD", "ROCE", "PCIE_GEN5"
    semantics: LinkSemantics
    physical_peak_gbps: float           # Un-derated wire peak (used ONLY for Law 1 L* physical lower bound!)
    service_bw_gbps: float              # Effective single-link/port service rate (<= physical_peak_gbps; derated ONCE!)
    latency_us: float                   # Per-hop wire/switch propagation alpha
    switch_hops: int = 0
    switch_hop_latency_us: float = 0.0
    switch_capacity_gbps: Slot[float] = Slot()
    rails: int = 1
    domain_max_ranks: int = 1           # Max ranks sharing one domain (2 pkg, 8/16/64 node, 768/8192 pod)
    node_rc_ceiling_gbps: Slot[float] = Slot()  # Host PCIe root-complex ceiling (Tier 6 ONLY; never pre-divided!)
    bw_provenance: BwProvenance = "declared_nominal"
    usable_for_override: bool = True

    def __post_init__(self) -> None:
        if any(not isfinite(bw) or bw <= 0 for bw in (self.service_bw_gbps, self.physical_peak_gbps)):
            raise ValueError(f"fabric_tier_bw_nonpositive:{self.tier}")
        if self.service_bw_gbps > self.physical_peak_gbps * (1.0 + 1e-9):
            raise ValueError(
                f"fabric_tier_service_exceeds_physical_peak:{self.tier}:"
                f"{self.service_bw_gbps}>{self.physical_peak_gbps}"
            )

    def aggregate_physical_peak_gbps(self, group_size: int) -> float:
        """Exact per-rank physical ceiling (GB/s) for a collective of `group_size` ranks."""
        w = max(2, int(group_size))
        if self.semantics == "per_pair":
            cap = self.physical_peak_gbps * float(w - 1) * float(self.rails)
        elif self.semantics == "shared":
            cap = (self.physical_peak_gbps / float(w)) * float(self.rails)
        else:  # "per_port" or "direct"
            cap = self.physical_peak_gbps * float(self.rails)
        if self.switch_capacity_gbps.present:
            cap = min(cap, self.switch_capacity_gbps.value)
        return cap

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "bw_provenance": encode(self.bw_provenance),
            "domain_max_ranks": encode(self.domain_max_ranks),
            "latency_us": encode(self.latency_us),
            "node_rc_ceiling_gbps": encode(self.node_rc_ceiling_gbps),
            "physical_peak_gbps": encode(self.physical_peak_gbps),
            "protocol": encode(self.protocol),
            "rails": encode(self.rails),
            "scope": encode(self.scope),
            "semantics": encode(self.semantics),
            "service_bw_gbps": encode(self.service_bw_gbps),
            "switch_capacity_gbps": encode(self.switch_capacity_gbps),
            "switch_hop_latency_us": encode(self.switch_hop_latency_us),
            "switch_hops": encode(self.switch_hops),
            "tier": encode(self.tier),
            "usable_for_override": encode(self.usable_for_override),
        }


@dataclass(frozen=True, slots=True)
class CommFabricTopology:
    """Domain-indexed interconnect model attached to ResolvedHardwareEnv."""

    dies_per_package: int
    ranks_per_node: int                 # Canonical physical node width (9381/9382 = 8, 9362/9392 = 16, A2 = 8, A5 Pod = 64)
    superpod_size: Slot[int]
    tiers: tuple[FabricTierSpec, ...]   # Sorted, unique by tier name

    def __post_init__(self) -> None:
        if len({item.tier for item in self.tiers}) != len(self.tiers):
            raise ValueError("duplicate_comm_fabric_tiers")

    def tier(self, name: str) -> LookupResult[FabricTierSpec]:
        for item in self.tiers:
            if item.tier == name:
                return LookupResult.hit(item)
        return LookupResult.miss()

    def resolve_tier_for_group(
        self, group_size: int, *, spans_packages: bool, spans_nodes: bool, spans_pods: bool,
    ) -> FabricTierSpec:
        """Deterministic tier selection: package -> 4P/8P/node -> superpod -> inter_node -> inter_pod."""
        if not spans_packages and self.dies_per_package > 1 and (t := self.tier("d2d_intra_package")).found:
            return t.value
        if not spans_nodes:
            if group_size <= 4 and (t := self.tier("d2d_intra_4p")).found:
                return t.value
            if group_size <= 8 and (t := self.tier("d2d_intra_8p")).found:
                return t.value
            if (t := self.tier("d2d_intra_node")).found:
                return t.value
        if not spans_pods and self.superpod_size.present and (t := self.tier("d2d_superpod")).found:
            return t.value
        if spans_pods and (t := self.tier("d2d_inter_pod")).found:
            return t.value
        if (t := self.tier("d2d_inter_node")).found:
            return t.value
        raise ValueError(f"comm_fabric_tier_missing:w={group_size}:nodes={spans_nodes}:pods={spans_pods}")

    def require_host_channel(self, direction: HostDirection) -> FabricTierSpec:
        tier = self.tier("host_h2d" if direction == "h2d" else "host_d2h")
        if not tier.found:
            raise ModelingError(f"host_channel_undeclared:{direction}")
        return tier.value

    def host_channel_service_gbps(self, direction: HostDirection, active_ranks_on_node: int = 1) -> float:
        """PCIe-UVA / DMA ceiling: solo endpoint bounded by shared RC ceiling divided by ACTIVE ranks only."""
        spec = self.require_host_channel(direction)
        if not spec.node_rc_ceiling_gbps.present:
            return spec.service_bw_gbps
        return min(spec.service_bw_gbps, spec.node_rc_ceiling_gbps.value / float(max(1, active_ranks_on_node)))

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "dies_per_package": encode(self.dies_per_package),
            "ranks_per_node": encode(self.ranks_per_node),
            "superpod_size": encode(self.superpod_size),
            "tiers": encode(self.tiers),
        }


@dataclass(frozen=True, slots=True)
class LinkCalibrationOverlay:
    fabric_tier: str
    bw_gbps: float
    latency_us: float
    usable_for_link_override: bool
    provenance: Literal["base_profile", "live_hccl_fit"]
    physical_peak_gbps: float = 0.0
    semantics: LinkSemantics = "per_port"
    rails: int = 1
    switch_capacity_gbps: Slot[float] = Slot()

    @classmethod
    def from_fabric_tier(cls, spec: FabricTierSpec) -> "LinkCalibrationOverlay":
        return cls(
            spec.tier, spec.service_bw_gbps, spec.latency_us, spec.usable_for_override,
            "live_hccl_fit" if spec.bw_provenance == "live_hccl_fit" else "base_profile",
            spec.physical_peak_gbps, spec.semantics, spec.rails, spec.switch_capacity_gbps,
        )

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "bw_gbps": encode(self.bw_gbps),
            "fabric_tier": encode(self.fabric_tier),
            "latency_us": encode(self.latency_us),
            "physical_peak_gbps": encode(self.physical_peak_gbps),
            "provenance": encode(self.provenance),
            "rails": encode(self.rails),
            "semantics": encode(self.semantics),
            "switch_capacity_gbps": encode(self.switch_capacity_gbps),
            "usable_for_link_override": encode(self.usable_for_link_override),
        }


# CANN HCCL default when the launch environment has no explicit override.
DEFAULT_HCCL_BUFFSIZE_MIB: Final[int] = 200


HcclOpExpansionMode = Literal[
    "AIV",        # Vector-core collective execution (A2/A3 default; contends with AIV compute!)
    "AI_CPU",     # AICPU task-scheduler + SDMA execution
    "HOST",       # Host-orchestrated collective dispatch
    "HOST_TS",    # Host task-scheduler dispatch
    "SDMA",       # Pure SDMA copy-engine collective execution
    "CCU_MS",     # A5 dedicated CCU multi-stream one-shot/mesh (zero AIV contention)
    "CCU_SCHED",  # A5 dedicated CCU scheduled collective (A5 shipping default; zero AIV contention)
]

@dataclass(frozen=True, slots=True)
class AllocatorConfSemantics:
    """Parsed PYTORCH_NPU_ALLOC_CONF semantics governing Pillar 6 HBM fragmentation."""
    expandable_segments: bool = True
    max_split_size_mb: Slot[int] = Slot()
    garbage_collection_threshold: Slot[float] = Slot()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "expandable_segments": encode(self.expandable_segments),
            "garbage_collection_threshold": encode(self.garbage_collection_threshold),
            "max_split_size_mb": encode(self.max_split_size_mb),
        }

@dataclass(frozen=True, slots=True)
class _RuntimeEnvSemanticsFields:
    cann_version: CannVersionSpec                  # Normalized (e.g. 8.5, 9.0, 9.3, 26.2.rc1)
    installed_providers: SortedLabels[str] = SortedLabels()
    # Optional wheels explicitly declared present: e.g. "cann_ops_transformer", "fla_npu", "catlass", "mindie_sd"

    # --- Pillar 4: HCCL Execution Engine & Interconnect Physics ---
    hccl_op_expansion_mode: HcclOpExpansionMode = "AIV"
    hccl_op_expansion_origin: Literal["env_explicit", "stack_policy", "arch_default"] = "arch_default"
    hccl_buffsize_mib: int = DEFAULT_HCCL_BUFFSIZE_MIB
    hccl_buffsize_ep_mib: Slot[int] = Slot()         # Optional EP-domain override (e.g. 2048 MiB); None -> inherits hccl_buffsize_mib
    hccl_intra_roce_enable: bool = False           # Forces intra-node RoCE override on A2/A3 (rejected on A5!)
    hccl_intra_pcie_enable: bool = False           # Forces intra-node PCIe P2P on A2/A3 (rejected on A5!)
    hccl_algo_entries: tuple[HcclAlgoOverride, ...] = ()

    # --- Execution Launch / Host Dispatch Physics ---
    task_queue_level: Literal[0, 1, 2] = 2         # TASK_QUEUE_ENABLE: 0=sync, 1=async-1t, 2=async-2t

    # --- Pillar 6: HBM Allocator Physics ---
    allocator_conf: AllocatorConfSemantics = field(default_factory=AllocatorConfSemantics)

    pp_layer_partition: Slot[tuple[int, ...]] = Slot()  # VLLM_PP_LAYER_PARTITION (fixes H1-6-06!)


_DEFAULT_ALLOCATOR_CONF = AllocatorConfSemantics()


@dataclass(frozen=True, slots=True, init=False)
class RuntimeEnvSemantics(_RuntimeEnvSemanticsFields):
    """Frozen, typed runtime environment physics contract (L0).

    Single source of truth parsed ONCE from launch scripts / CLI options / stack profiles
    by `resolve_runtime_env_semantics()` in L2 (`hub/hardware_env.py`), embedded on
    `ResolvedHardwareEnv.runtime_env`, and hashed into `env_sha256`.
    Tier-3 non-physics env vars are intentionally excluded from this physics record.
    """
    # --- CANN & Optional Provider Identity ---

    def __init__(
        self,
        cann_version: CannVersionSpec,
        installed_providers: Iterable[str] = (),
        hccl_op_expansion_mode: HcclOpExpansionMode = 'AIV',
        hccl_op_expansion_origin: Literal['env_explicit', 'stack_policy', 'arch_default'] = 'arch_default',
        hccl_buffsize_mib: int = DEFAULT_HCCL_BUFFSIZE_MIB,
        hccl_buffsize_ep_mib: Slot[int] = EMPTY_SLOT,
        hccl_intra_roce_enable: bool = False,
        hccl_intra_pcie_enable: bool = False,
        hccl_algo_entries: tuple[HcclAlgoOverride, ...] = (),
        task_queue_level: Literal[0, 1, 2] = 2,
        allocator_conf: AllocatorConfSemantics = _DEFAULT_ALLOCATOR_CONF,
        pp_layer_partition: Slot[tuple[int, ...]] = EMPTY_SLOT,
    ) -> None:
        _RuntimeEnvSemanticsFields.__init__(
            self,
            cann_version=cann_version,
            installed_providers=SortedLabels(normalize_provider_names(installed_providers)),
            hccl_op_expansion_mode=hccl_op_expansion_mode,
            hccl_op_expansion_origin=hccl_op_expansion_origin,
            hccl_buffsize_mib=hccl_buffsize_mib,
            hccl_buffsize_ep_mib=hccl_buffsize_ep_mib,
            hccl_intra_roce_enable=hccl_intra_roce_enable,
            hccl_intra_pcie_enable=hccl_intra_pcie_enable,
            hccl_algo_entries=hccl_algo_entries,
            task_queue_level=task_queue_level,
            allocator_conf=allocator_conf,
            pp_layer_partition=pp_layer_partition,
        )

    @property
    def hccl_algo_overrides(self) -> tuple[tuple[str, str], ...]:
        return tuple((entry.collective.value, entry.algorithm.value) for entry in self.hccl_algo_entries)

    def effective_buffsize_bytes(self, comm_axis: str) -> int:
        mib = self.hccl_buffsize_mib
        if comm_axis == "ep":
            mib = self.hccl_buffsize_ep_mib.value_or(mib)
        return mib * 1024 * 1024

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "allocator_conf": encode(self.allocator_conf),
            "cann_version": encode(self.cann_version),
            "hccl_algo_entries": encode(self.hccl_algo_entries),
            "hccl_buffsize_ep_mib": encode(self.hccl_buffsize_ep_mib),
            "hccl_buffsize_mib": encode(self.hccl_buffsize_mib),
            "hccl_intra_pcie_enable": encode(self.hccl_intra_pcie_enable),
            "hccl_intra_roce_enable": encode(self.hccl_intra_roce_enable),
            "hccl_op_expansion_mode": encode(self.hccl_op_expansion_mode),
            "hccl_op_expansion_origin": encode(self.hccl_op_expansion_origin),
            "installed_providers": encode(self.installed_providers),
            "pp_layer_partition": encode(self.pp_layer_partition),
            "task_queue_level": encode(self.task_queue_level),
        }


@dataclass(frozen=True, slots=True)
class CalibratedRateEntry:
    name: str
    rate_per_s: float

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"name": encode(self.name), "rate_per_s": encode(self.rate_per_s)}


@dataclass(frozen=True, slots=True)
class PhysicalRateOverlay:
    """Admitted per-die primitive rates and their calibration custody."""

    sku: str
    cann_version: str
    envelope_sha256: str
    rate_entries: tuple[CalibratedRateEntry, ...] = ()
    compute_peak_entries: tuple[CalibratedRateEntry, ...] = ()
    hbm_read_bytes_per_s: Slot[float] = EMPTY_SLOT
    hbm_write_bytes_per_s: Slot[float] = EMPTY_SLOT
    hbm_rw11_bytes_per_s: Slot[float] = EMPTY_SLOT
    hbm_rw21_bytes_per_s: Slot[float] = EMPTY_SLOT
    hbm_rw_alpha: Slot[float] = EMPTY_SLOT
    l2_die_bytes_per_s: Slot[float] = EMPTY_SLOT
    l2_contiguous_bytes_per_s: Slot[float] = EMPTY_SLOT
    coverage_gaps: tuple[str, ...] = ()

    @property
    def rates(self) -> tuple[tuple[str, float], ...]:
        return tuple((entry.name, entry.rate_per_s) for entry in self.rate_entries)

    @property
    def compute_peaks(self) -> tuple[tuple[str, float], ...]:
        return tuple((entry.name, entry.rate_per_s) for entry in self.compute_peak_entries)

    @property
    def hbm_read_rate(self) -> ScalarMetric:
        value = self.hbm_read_bytes_per_s
        return scalar_present(value.value) if value.present else Metric.unobserved()

    @property
    def hbm_write_rate(self) -> ScalarMetric:
        value = self.hbm_write_bytes_per_s
        return scalar_present(value.value) if value.present else Metric.unobserved()

    @property
    def hbm_interleave_alpha(self) -> ScalarMetric:
        value = self.hbm_rw_alpha
        return scalar_present(value.value) if value.present else Metric.unobserved()

    @property
    def identity(self) -> tuple[
        str, str, str, tuple[tuple[str, float], ...], tuple[tuple[str, float], ...],
        Slot[float], Slot[float], Slot[float], Slot[float], Slot[float], Slot[float], Slot[float],
    ]:
        return (
            self.sku, self.cann_version, self.envelope_sha256,
            self.rates, self.compute_peaks,
            self.hbm_read_bytes_per_s, self.hbm_write_bytes_per_s,
            self.hbm_rw11_bytes_per_s, self.hbm_rw21_bytes_per_s,
            self.hbm_rw_alpha, self.l2_die_bytes_per_s,
            self.l2_contiguous_bytes_per_s,
        )

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cann_version": encode(self.cann_version),
            "compute_peak_entries": encode(self.compute_peak_entries),
            "coverage_gaps": encode(self.coverage_gaps),
            "envelope_sha256": encode(self.envelope_sha256),
            "hbm_read_bytes_per_s": encode(self.hbm_read_bytes_per_s),
            "hbm_rw11_bytes_per_s": encode(self.hbm_rw11_bytes_per_s),
            "hbm_rw21_bytes_per_s": encode(self.hbm_rw21_bytes_per_s),
            "hbm_rw_alpha": encode(self.hbm_rw_alpha),
            "hbm_write_bytes_per_s": encode(self.hbm_write_bytes_per_s),
            "l2_contiguous_bytes_per_s": encode(self.l2_contiguous_bytes_per_s),
            "l2_die_bytes_per_s": encode(self.l2_die_bytes_per_s),
            "rate_entries": encode(self.rate_entries),
            "sku": encode(self.sku),
        }


_TILELANG_DMA_STAGE_SINGLE = 1
_TILELANG_DMA_STAGE_DOUBLE = 2
_TILELANG_DMA_STAGE_TRIPLE = 3
_TILELANG_OPS_PER_GOP = 1_000_000_000.0
_TILELANG_BYTES_PER_KIB = 1024.0
_TILELANG_ACL_UB_OVERFLOW_CODE = "ACL 107000"

_FP8_E4M3_DTYPE_NAMES = frozenset({"fp8", "fp8_e4m3", "fp8_e4m3fn"})
_MXFP8_DTYPE_NAMES = frozenset({"mxfp8", "mxfp8_e4m3", "paired_e8m0"})
_FP32_DTYPE_NAMES = frozenset({"fp32", "float32"})
_BF16_DTYPE_NAMES = frozenset({"bf16", "bfloat16"})
_VALID_CUBE_EPILOGUES = frozenset({"fixpipe", "dual_copy", "atomic_add"})


@dataclass(frozen=True, slots=True)
class TileLangCalibrationBinding:
    """Silicon calibration values admitted to the physical environment."""

    schema_version: str
    arch_preset: str
    observed_silicon: str
    tilelang_version: str
    bisheng_target: str
    envelope_sha256: str
    ascendc_l0_envelope_sha256: str
    total_ub_per_aiv: int
    simd_usable_ub_bytes: int
    simt_usable_ub_bytes: int
    simt_recommended_user_ub_bytes: int
    empirical_simt_launch_fail_dyn_ubuf_bytes: int
    aclgraph_supported: bool
    aclgraph_issue_us: float
    eager_tvm_ffi_prealloc_us: float
    eager_tvm_ffi_callee_alloc_us: float
    jit_compile_ms: Slot[float]
    v_mte3_set_wait_pair_ns: float
    simt_reg_fma_gops_per_aiv: float
    simt_reg_exp_gops_per_aiv: float
    simt_ub_fma_gops_per_aiv: float
    simt_ub_exp_gops_per_aiv: float
    simt_reducer_sum_gops_per_aiv: float
    simd_reg_alu_gops_per_aiv: float
    simd_ub_stream_vadd_gops_per_aiv: float
    simd_sfu_exp_gops_per_aiv: float
    simd_vcvt_bf16_gbps_per_aiv: float
    ascendc_l0_reference_entries: tuple[CalibratedRateEntry, ...]

    @property
    def ascendc_l0_reference_p50(self) -> Mapping[str, float]:
        return {entry.name: entry.rate_per_s for entry in self.ascendc_l0_reference_entries}

    @property
    def eta_copy_rw11_stages1(self) -> float:
        return self.dma_attainment(1)

    @property
    def eta_copy_rw11_stages2(self) -> float:
        return self.dma_attainment(2)

    @property
    def eta_copy_rw11_stages3(self) -> float:
        return self.dma_attainment(3)

    @property
    def eta_copy_rw21_simt(self) -> float:
        return self.dma_attainment(uses_simt=True, rw_pattern="rw21")

    @property
    def eta_copy_rw21_simd(self) -> float:
        return self.dma_attainment(uses_simt=False, rw_pattern="rw21")

    @property
    def eta_cube_bf16_fixpipe(self) -> float:
        return 1.0

    @property
    def eta_cube_bf16_dualcopy_fp32(self) -> float:
        return 1.0

    @property
    def eta_cube_bf16_atomic_fp32(self) -> float:
        return 1.0

    @property
    def eta_cube_fp8_fixpipe(self) -> float:
        return 1.0

    @property
    def eta_cube_fp8_dualcopy_fp32(self) -> float:
        return 1.0

    @property
    def eta_cube_fp32_ieee(self) -> float:
        return 1.0

    @property
    def eta_cube_hf32(self) -> float:
        return 1.0

    @property
    def eta_cube_mxfp8_blockscaled(self) -> float:
        return 1.0

    @property
    def eta_simt_reg_fma_vs_p11(self) -> float:
        return self.simt_reg_fma_gops_per_aiv / self.ascendc_l0_reference_p50["P11_simt_scalar_gflops_per_aiv"]

    @property
    def eta_simt_ub_fma_vs_p11(self) -> float:
        return self.simt_ub_fma_gops_per_aiv / self.ascendc_l0_reference_p50["P11_simt_scalar_gflops_per_aiv"]

    @property
    def eta_simd_sfu_exp_vs_p08(self) -> float:
        return self.simd_sfu_exp_gops_per_aiv / self.ascendc_l0_reference_p50["P08_vec_sfu_gops_per_aiv"]

    def ub_ceiling_bytes(self, *, uses_simt: bool) -> int:
        """Return verified usable UB ceiling for ``T.SimtVF`` vs ``T.SimdVF``."""
        return self.simt_usable_ub_bytes if uses_simt else self.simd_usable_ub_bytes

    def dispatch_floor_us(
        self, *, aclgraph_captured: bool = True, callee_alloc: bool = False,
    ) -> float:
        """Return per-op dispatch latency (us) for ACLGraph replay vs eager tvm_ffi."""
        if aclgraph_captured:
            return self.aclgraph_issue_us
        return self.eager_tvm_ffi_callee_alloc_us if callee_alloc else self.eager_tvm_ffi_prealloc_us

    def cube_attainment(
        self,
        dtype: str,
        *,
        epilogue: str = "fixpipe",
        blockscaled: bool = False,
        hf32: bool = False,
    ) -> float:
        """Return capped (<= 1.0) Cube attainment multiplier vs AscendC L0."""
        dt = str(dtype or "").strip().lower()
        if not dt:
            raise ModelingError("tilelang_cube_attainment_dtype_required")
        epi = str(epilogue or "").strip().lower()
        if epi not in _VALID_CUBE_EPILOGUES:
            raise ModelingError(f"tilelang_cube_attainment_epilogue_unsupported:{epi}")
        if blockscaled:
            if dt not in _MXFP8_DTYPE_NAMES | _FP8_E4M3_DTYPE_NAMES:
                raise ModelingError(f"tilelang_cube_attainment_dtype_unsupported:{dt}:blockscaled")
            if hf32:
                raise ModelingError(f"tilelang_cube_attainment_unsupported:{dt}:hf32")
            if epi != "fixpipe":
                raise ModelingError(f"tilelang_cube_attainment_unsupported:{dt}:{epi}")
            return 1.0
        if dt in _MXFP8_DTYPE_NAMES:
            raise ModelingError(f"tilelang_cube_attainment_dtype_unsupported:{dt}:non_blockscaled")
        if hf32 and dt not in _FP32_DTYPE_NAMES:
            raise ModelingError(f"tilelang_cube_attainment_unsupported:{dt}:hf32")
        if (dt in _FP8_E4M3_DTYPE_NAMES and epi == "atomic_add") or (dt in _FP32_DTYPE_NAMES and epi != "fixpipe"):
            raise ModelingError(f"tilelang_cube_attainment_unsupported:{dt}:{epi}")
        if dt not in _BF16_DTYPE_NAMES | _FP8_E4M3_DTYPE_NAMES | _FP32_DTYPE_NAMES:
            raise ModelingError(f"tilelang_cube_attainment_dtype_unsupported:{dt}")
        # TileLang and AscendC issue on the same physical Cube pipe.
        return 1.0

    def dma_attainment(
        self,
        stages: int = _TILELANG_DMA_STAGE_DOUBLE,
        *,
        uses_simt: bool | Literal["auto"] = "auto",
        rw_pattern: str = "rw11",
    ) -> float:
        """Return capped (<= 1.0) DMA copy attainment for ``T.Pipelined`` stages or RW2:1."""
        if type(stages) is not int or stages < _TILELANG_DMA_STAGE_SINGLE:
            raise ModelingError(f"tilelang_dma_stages_invalid:{stages}")
        pattern = str(rw_pattern or "rw11").strip().lower()
        if pattern not in ("rw11", "rw21"):
            raise ModelingError(f"tilelang_dma_pattern_invalid:{rw_pattern}")
        if pattern == "rw21" and uses_simt in {"auto", None}:
            raise ModelingError("tilelang_dma_rw21_requires_uses_simt")
        reads = 2 if pattern == "rw21" else 1
        reference = self.ascendc_l0_reference_p50
        read_time = reads / reference["P01_hbm_read_gbps"]
        write_time = 1 / reference["P01_hbm_write_gbps"]
        shared_time = (reads + 1) / reference[f"P01_hbm_{pattern}_gbps"]
        pipeline_time = read_time + write_time if stages == _TILELANG_DMA_STAGE_SINGLE else max(read_time, write_time)
        return shared_time / max(shared_time, pipeline_time)

    def vector_gops_per_aiv(self, *, uses_simt: bool, op_kind: str = "") -> float:
        """Return calibrated per-AIV vector throughput (Gops/s/AIV) for SimtVF or SimdVF."""
        kind = str(op_kind or ("ub_fma" if uses_simt else "ub_stream")).strip().lower()
        if uses_simt:
            table = {
                "ub_fma": self.simt_ub_fma_gops_per_aiv,
                "reg_fma": self.simt_reg_fma_gops_per_aiv,
                "ub_exp": self.simt_ub_exp_gops_per_aiv,
                "sfu_exp": self.simt_ub_exp_gops_per_aiv,
                "reg_exp": self.simt_reg_exp_gops_per_aiv,
                "reduce": self.simt_reducer_sum_gops_per_aiv,
            }
        else:
            table = {
                "ub_stream": self.simd_ub_stream_vadd_gops_per_aiv,
                "reg_alu": self.simd_reg_alu_gops_per_aiv,
                "sfu_exp": self.simd_sfu_exp_gops_per_aiv,
                "exp": self.simd_sfu_exp_gops_per_aiv,
            }
        rate = table.get(kind)
        if rate is None:
            raise ModelingError(f"tilelang_vector_mode_invalid:{kind}")
        return float(rate)

    def vector_ops_per_s_per_aiv(self, *, uses_simt: bool, op_kind: str = "") -> float:
        """Return calibrated per-AIV vector throughput in elementary ops/s/AIV."""
        return self.vector_gops_per_aiv(uses_simt=uses_simt, op_kind=op_kind) * _TILELANG_OPS_PER_GOP

    def simt_vs_simd_ub_wall_warning(self, ub_live_bytes: int) -> LookupResult[str]:
        """Return explicit ACL 107000 UB-wall warning when live bytes fall in (216 KiB, 248 KiB]."""
        live = int(ub_live_bytes)
        if self.simt_usable_ub_bytes < live <= self.simd_usable_ub_bytes:
            live_kib = float(live) / _TILELANG_BYTES_PER_KIB
            simt_kib = float(self.simt_usable_ub_bytes) / _TILELANG_BYTES_PER_KIB
            simd_kib = float(self.simd_usable_ub_bytes) / _TILELANG_BYTES_PER_KIB
            return LookupResult.hit(
                f"UB live footprint {live} B ({live_kib:.1f} KiB) exceeds T.SimtVF "
                f"{simt_kib:.0f} KiB ({self.simt_usable_ub_bytes} B) ceiling "
                f"({_TILELANG_ACL_UB_OVERFLOW_CODE}); requires T.SimdVF "
                f"(<= {simd_kib:.0f} KiB / {self.simd_usable_ub_bytes} B) or AscendC."
            )
        return LookupResult.miss()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "aclgraph_issue_us": encode(self.aclgraph_issue_us),
            "aclgraph_supported": encode(self.aclgraph_supported),
            "arch_preset": encode(self.arch_preset),
            "ascendc_l0_envelope_sha256": encode(self.ascendc_l0_envelope_sha256),
            "ascendc_l0_reference_entries": encode(self.ascendc_l0_reference_entries),
            "bisheng_target": encode(self.bisheng_target),
            "eager_tvm_ffi_callee_alloc_us": encode(self.eager_tvm_ffi_callee_alloc_us),
            "eager_tvm_ffi_prealloc_us": encode(self.eager_tvm_ffi_prealloc_us),
            "empirical_simt_launch_fail_dyn_ubuf_bytes": encode(self.empirical_simt_launch_fail_dyn_ubuf_bytes),
            "envelope_sha256": encode(self.envelope_sha256),
            "jit_compile_ms": encode(self.jit_compile_ms),
            "observed_silicon": encode(self.observed_silicon),
            "schema_version": encode(self.schema_version),
            "simd_reg_alu_gops_per_aiv": encode(self.simd_reg_alu_gops_per_aiv),
            "simd_sfu_exp_gops_per_aiv": encode(self.simd_sfu_exp_gops_per_aiv),
            "simd_ub_stream_vadd_gops_per_aiv": encode(self.simd_ub_stream_vadd_gops_per_aiv),
            "simd_usable_ub_bytes": encode(self.simd_usable_ub_bytes),
            "simd_vcvt_bf16_gbps_per_aiv": encode(self.simd_vcvt_bf16_gbps_per_aiv),
            "simt_recommended_user_ub_bytes": encode(self.simt_recommended_user_ub_bytes),
            "simt_reducer_sum_gops_per_aiv": encode(self.simt_reducer_sum_gops_per_aiv),
            "simt_reg_exp_gops_per_aiv": encode(self.simt_reg_exp_gops_per_aiv),
            "simt_reg_fma_gops_per_aiv": encode(self.simt_reg_fma_gops_per_aiv),
            "simt_ub_exp_gops_per_aiv": encode(self.simt_ub_exp_gops_per_aiv),
            "simt_ub_fma_gops_per_aiv": encode(self.simt_ub_fma_gops_per_aiv),
            "simt_usable_ub_bytes": encode(self.simt_usable_ub_bytes),
            "tilelang_version": encode(self.tilelang_version),
            "total_ub_per_aiv": encode(self.total_ub_per_aiv),
            "v_mte3_set_wait_pair_ns": encode(self.v_mte3_set_wait_pair_ns),
        }


@dataclass(frozen=True, slots=True)
class ResolvedHardwareEnv:
    canonical_sku: str
    soc_arch: str
    die_count_per_node: int
    installed_hbm_bytes: int
    usable_hbm_ratio: float
    cube_peak_entries: tuple[DTypePeakEntry, ...]
    vector_peak_entries: tuple[DTypePeakEntry, ...]
    hbm_peak_gbps: float
    links: tuple[LinkCalibrationOverlay, ...]
    primitive_binding: PrimitiveTableBinding
    microarch: Slot[DieMicroarchSpec] = Slot()

    fabric: Slot[CommFabricTopology] = Slot()
    runtime_env: Slot[RuntimeEnvSemantics] = Slot()
    calibration_receipt: Slot[CalibrationReceipt] = Slot()
    observed_clock: Slot[ObservedClockSpec] = Slot()
    rate_overlay: Slot[PhysicalRateOverlay] = Slot()
    tilelang_calibration: Slot[TileLangCalibrationBinding] = Slot()
    arch_preset: str = ""
    aicpu_count: float = 0.0
    routing_dma_ramps: tuple[tuple[tuple[int, float], ...], tuple[tuple[int, float], ...]] = ((), ())

    @property
    def vector_peaks_tflops(self) -> tuple[tuple[str, float], ...]:
        return tuple((entry.dtype.value, entry.tflops) for entry in self.vector_peak_entries)

    @property
    def cube_peaks_tflops(self) -> tuple[tuple[str, float], ...]:
        return tuple((entry.dtype.value, entry.tflops) for entry in self.cube_peak_entries)

    @property
    def cube_peak_aliases(self) -> tuple[tuple[str, str], ...]:
        return self.microarch.value.compute_peak_aliases if self.microarch.present else ()

    def require_host_solo_bw_gbps(self, direction: HostDirection) -> float:
        if not self.fabric.present:
            raise ModelingError(f"host_channel_undeclared:{direction}")
        return self.fabric.value.require_host_channel(direction).service_bw_gbps

    def require_host_root_complex_ceiling_gbps(self, direction: HostDirection) -> float:
        if not self.fabric.present:
            raise ModelingError(f"host_channel_undeclared:{direction}")
        ceiling = self.fabric.value.require_host_channel(direction).node_rc_ceiling_gbps
        if not ceiling.present:
            raise ModelingError(f"host_root_complex_ceiling_undeclared:{direction}")
        return ceiling.value

    def native_cube_peak_tflops(self, dtype: str) -> float:
        key = dtype.strip().lower().replace("-", "_")
        mode = next((alias for dtype_key, alias in self.cube_peak_aliases if dtype_key == key), key)
        native = self.microarch.value.native_matrix_dtypes if self.microarch.present else ()
        peak = next((rate for dtype_key, rate in self.cube_peaks_tflops if dtype_key == mode), None)
        if native:
            try:
                supported = parse_dtype_code(mode) in native
            except ModelingError:
                supported = False
        else:
            supported = True
        if (not supported) or peak is None:
            raise ValueError(f"native_compute_mode_unsupported:matrix:{dtype}")
        return peak

    def primitive_band(
        self,
        primitive_id: PrimitiveId,
        metric: str,
        *,
        mode: str = "",
        stat: BandStat = "p50",
    ) -> LookupResult[float]:
        return self.primitive_binding.lookup_band(
            PrimitiveBandKey(primitive_id=primitive_id, metric=metric, mode=mode, stat=stat)
        )

    def gather_cold_bw(self, row_bytes: int | float, *, scatter: bool = True) -> LookupResult[float]:
        return self.primitive_binding.gather_cold_bw(row_bytes, scatter=scatter)

    def cold_aic_hbm_bw(self, n_aic: int) -> LookupResult[float]:
        """Return measured aggregate cold GM read throughput in bytes/s."""
        measured = self.primitive_binding.aic_read_bw(n_aic, warm=False)
        if self.microarch.present and n_aic > self.microarch.value.aic_count:
            return LookupResult.miss()
        if measured.found and self.rate_overlay.present:
            limit = self.rate_overlay.value.hbm_read_bytes_per_s
            if limit.present:
                return LookupResult.hit(min(measured.value, limit.value))
        return measured

    def warm_aic_mte2_bw(self, n_aic: int) -> LookupResult[float]:
        """Return aggregate warm MTE2 bytes/s at the active core clock."""
        measured = self.primitive_binding.aic_read_bw(n_aic, warm=True)
        if self.microarch.present and n_aic > self.microarch.value.aic_count:
            return LookupResult.miss()
        if measured.found and self.observed_clock.present:
            return LookupResult.hit(measured.value * self.observed_clock.value.ratio_vs_calibration)
        return measured

    @property
    def dispatch_envelope(self) -> Slot[DispatchEnvelopeSpec]:
        return self.primitive_binding.dispatch_envelope

    def _chip_overlay_rate(self, pipe: str, active_units: Slot[int]) -> Slot[float]:
        # Overlay measurements describe the entire die.
        if self.rate_overlay.present and not active_units.present:
            for entry in self.rate_overlay.value.rate_entries:
                if entry.name == pipe:
                    return Slot.of(entry.rate_per_s)
        return EMPTY_SLOT

    def chip_physical_upper_rate(self, pipe: str, *, active_units: Slot[int] = EMPTY_SLOT) -> float:
        upper = self.microarch.value.chip_physical_upper_rate(pipe, active_units=active_units)
        return max(upper, self._chip_overlay_rate(pipe, active_units).value_or(upper))

    def pipe_rate_contract(self, pipe: str, *, active_units: Slot[int] = EMPTY_SLOT) -> Slot[PipeRateContract]:
        if not self.microarch.present:
            return EMPTY_SLOT
        arch = self.microarch.value
        if not any(entry.pipe.value == pipe for entry in arch.pipe_rate_entries):
            return EMPTY_SLOT
        overlay_rate = self._chip_overlay_rate(pipe, active_units)
        replay = overlay_rate.value if overlay_rate.present else arch.chip_pipe_rate(pipe, active_units=active_units)
        upper = arch.chip_physical_upper_rate(pipe, active_units=active_units)
        if overlay_rate.present and overlay_rate.value > upper:
            overlay = self.rate_overlay.value
            upper, evidence_ref = overlay_rate.value, (
                f"overlay:{overlay.sku}:{overlay.cann_version}:{overlay.envelope_sha256}:{pipe}"
            )
        else:
            sealed = arch.pipe_rate_contract(pipe)
            evidence_ref = sealed.value.upper_evidence_ref if sealed.present else "microarch_pipe_rate"
        return Slot.of(PipeRateContract(ResourceKey(pipe), replay, upper, evidence_ref))

    @property
    def l2_service_bytes_per_s(self) -> float:
        if self.rate_overlay.present:
            for pipe, rate in self.rate_overlay.value.rates:
                if pipe == "l2":
                    return rate
        measured = self.primitive_band("P05_l2_residency_reuse", "l2_die_bytes_per_s")
        if measured.found:
            return measured.value
        if self.microarch.present:
            for pipe, rate in self.microarch.value.pipe_rates_per_s:
                if pipe == "l2":
                    return rate
        return 0.0

    @property
    def measured_clock_mhz(self) -> ScalarMetric:
        if self.observed_clock.present:
            clock = self.observed_clock.value
            if clock.provenance == "measured_probe":
                return scalar_present(clock.observed_clock_mhz)
        return Metric.unobserved()

    @property
    def env_sha256(self) -> str:
        return cached_canonical_sha256(self)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "calibration_receipt": encode(self.calibration_receipt),
            "canonical_sku": encode(self.canonical_sku),
            "cube_peak_entries": encode(self.cube_peak_entries),
            "die_count_per_node": encode(self.die_count_per_node),
            "fabric": encode(self.fabric),
            "hbm_peak_gbps": encode(self.hbm_peak_gbps),
            "installed_hbm_bytes": encode(self.installed_hbm_bytes),
            "links": encode(self.links),
            "microarch": encode(self.microarch),
            "observed_clock": encode(self.observed_clock),
            "primitive_binding": encode(self.primitive_binding),
            "rate_overlay": encode(self.rate_overlay),
            "runtime_env": encode(self.runtime_env),
            "soc_arch": encode(self.soc_arch),
            "tilelang_calibration": encode(self.tilelang_calibration),
            "arch_preset": encode(self.arch_preset),
            "aicpu_count": encode(self.aicpu_count),
            "routing_dma_ramps": encode(self.routing_dma_ramps),
            "usable_hbm_ratio": encode(self.usable_hbm_ratio),
            "vector_peak_entries": encode(self.vector_peak_entries),
        }


_CANN_L1_BACKEND = L1BackendKind(CANN_API_BACKEND)
DeclaredCoreType: TypeAlias = Literal["AIC", "AIV", "MIX", "HCCL", "AICPU"]
DeclaredLaunchLayout: TypeAlias = Literal["", "ND", "FRACTAL_NZ"]
OptionalDTypeCode: TypeAlias = DTypeCode | Literal[""]
_DECLARED_LAUNCH_LAYOUTS: frozenset[DeclaredLaunchLayout] = frozenset({"", "ND", "FRACTAL_NZ"})
_SCALE_PORT_NAMES = frozenset({"activation_scales", "scale", "x2_scale", "weight_scale", "pertoken_scale", "per_token_scale"})
_GAMMA_PORT_NAMES = frozenset({"gamma", "weight"})


class _LaunchPortLike(Protocol):
    """Launch projection only reads the sealed tensor contract."""

    @property
    def port_name(self) -> str: ...

    @property
    def physical_shape(self) -> tuple[int, ...]: ...

    @property
    def dtype(self) -> DTypeCode: ...

    @property
    def storage_format(self) -> str: ...


@runtime_checkable
class _ExplicitStorageViewPort(Protocol):
    storage_numel: int
    storage_offset: int


@runtime_checkable
class _ProducerTrackedPort(Protocol):
    producer_op_id: str
    producer_port_name: str


def _launch_layout(raw: str) -> DeclaredLaunchLayout:
    tok = raw.strip().upper()
    return "FRACTAL_NZ" if tok in {"NZ", "FRACTAL_NZ", "FRACTAL_ZN", "PA_NZ"} or tok.startswith("FRACTAL_NZ_") else "ND"


def _packed_storage_view_shape(port_idx: int, input_ports: Sequence[_LaunchPortLike]) -> tuple[int, ...]:
    """Project a genuine packed ND storage view to ``(storage_numel - storage_offset,)``."""
    port = input_ports[port_idx]
    shape = port.physical_shape
    if len(shape) < 2 or any(dim <= 0 for dim in shape) or _launch_layout(port.storage_format) != "ND":
        return shape
    view_numel = prod(shape)
    if isinstance(port, _ExplicitStorageViewPort):
        storage_numel, storage_offset = port.storage_numel, port.storage_offset
        if (
            storage_offset >= 0
            and storage_numel > storage_offset
            and (storage_numel > view_numel or storage_offset > 0)
        ):
            return (storage_numel - storage_offset,)
        return shape
    if not isinstance(port, _ProducerTrackedPort) or not port.producer_op_id:
        return shape
    producer_key = (port.producer_op_id, port.producer_port_name)
    group = tuple(
        (idx, candidate)
        for idx, candidate in enumerate(input_ports)
        if isinstance(candidate, _ProducerTrackedPort)
        and (candidate.producer_op_id, candidate.producer_port_name) == producer_key
    )
    if len(group) < 2:
        return shape
    rows = shape[0]
    if any(
        candidate.dtype != port.dtype
        or _launch_layout(candidate.storage_format) != "ND"
        or len(candidate.physical_shape) < 2
        or any(dim <= 0 for dim in candidate.physical_shape)
        or candidate.physical_shape[0] != rows
        for _, candidate in group
    ):
        return shape
    row_widths = tuple(prod(candidate.physical_shape[1:]) for _, candidate in group)
    pos = next(order for order, (idx, _) in enumerate(group) if idx == port_idx)
    storage_numel = rows * sum(row_widths)
    storage_offset = sum(row_widths[:pos])
    if storage_numel > storage_offset and (storage_numel > view_numel or storage_offset > 0):
        return (storage_numel - storage_offset,)
    return shape


@dataclass(frozen=True, slots=True)
class ProjectedLaunchPort:
    physical_shape: tuple[int, ...]
    dtype: DTypeCode
    storage_format: DeclaredLaunchLayout


@dataclass(frozen=True, slots=True)
class DeclaredLaunchPort:
    role: str
    dtype: OptionalDTypeCode = ""
    storage_format: DeclaredLaunchLayout = ""
    source: str = ""

    def to_token(self) -> str:
        dt = self.dtype.value if isinstance(self.dtype, DTypeCode) else ""
        return f"{self.role}:{dt}:{self.storage_format}" + (f":{self.source}" if self.source else "")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"dtype": encode(self.dtype), "role": encode(self.role), "source": encode(self.source), "storage_format": encode(self.storage_format)}


def parse_declared_launch_port(raw: str) -> DeclaredLaunchPort:
    """Parse ``role:dtype:layout[:source]`` declaratively (fail-closed)."""
    parts = raw.split(":", 3)
    if len(parts) not in {3, 4} or not parts[0].strip():
        raise ModelingError(f"abi_launch_port_token_invalid:{raw!r}")
    role, dt_raw, layout, source = parts[0].strip(), parts[1].strip().lower(), parts[2].strip().upper(), (parts[3].strip() if len(parts) == 4 else "")
    if layout not in _DECLARED_LAUNCH_LAYOUTS or (source and not source.startswith("@")):
        raise ModelingError(f"abi_launch_port_invalid:{raw!r}")
    return DeclaredLaunchPort(role, parse_optional_dtype_code(dt_raw), "FRACTAL_NZ" if layout == "FRACTAL_NZ" else ("ND" if layout == "ND" else ""), source)


@dataclass(frozen=True, slots=True)
class DeclaredLaunchPortContract:
    inputs: tuple[DeclaredLaunchPort, ...]
    outputs: tuple[DeclaredLaunchPort, ...]

    def with_weight_nz(self, enabled: bool) -> "DeclaredLaunchPortContract":
        if enabled or not any(p.storage_format == "FRACTAL_NZ" for p in (*self.inputs, *self.outputs)):
            return self
        return DeclaredLaunchPortContract(
            tuple(DeclaredLaunchPort(p.role, p.dtype, "ND" if p.storage_format == "FRACTAL_NZ" else p.storage_format, p.source) for p in self.inputs),
            tuple(DeclaredLaunchPort(p.role, p.dtype, "ND" if p.storage_format == "FRACTAL_NZ" else p.storage_format, p.source) for p in self.outputs),
        )

    def project(self, input_ports: Sequence[_LaunchPortLike], output_ports: Sequence[_LaunchPortLike]) -> tuple[tuple[ProjectedLaunchPort, ...], tuple[ProjectedLaunchPort, ...]]:
        in0, out0 = input_ports[0], output_ports[0]
        weights = tuple(p for p in input_ports if p.port_name.startswith("weight"))
        scales = tuple(p for p in input_ports if p.port_name in _SCALE_PORT_NAMES)
        gammas = tuple(p for p in input_ports if p.port_name in _GAMMA_PORT_NAMES)
        tail = (in0.physical_shape[-1],) if in0.physical_shape else (1,)
        derived: dict[str, tuple[int, ...]] = {
            "@rows": in0.physical_shape[:-1] or (1,), "@rows1": (*in0.physical_shape[:-1], 1) if in0.physical_shape else (1,),
            "@cols": (out0.physical_shape[-1],) if out0.physical_shape else tail, "@rank": (max(1, len(in0.physical_shape)),),
            "@groups": (weights[0].physical_shape[0],) if weights and len(weights[0].physical_shape) >= 3 else (1,), "@scalar": (1,),
        }

        def _bind(b: _LaunchPortLike, s: DeclaredLaunchPort, mode: str = "", *, port_idx: int = -1) -> ProjectedLaunchPort:
            sh, osh = b.physical_shape, out0.physical_shape
            if mode == "flat" and len(sh) >= 2 and _launch_layout(b.storage_format) == "ND" and (len(input_ports) < 2 or input_ports[0].physical_shape == input_ports[1].physical_shape or sh[-1] == 1):
                sh = (prod(sh),)
            elif mode == "packed" and port_idx >= 0:
                sh = _packed_storage_view_shape(port_idx, input_ports)
            elif mode == "2d" and len(sh) == 3 and sh[0] == 1:
                sh = sh[1:]
            elif mode == "slice" and len(sh) == 2 and len(osh) == 3 and sh[0] == osh[0] and osh[2] > 0 and sh[1] % osh[2] == 0:
                sh = (sh[0], sh[1] // osh[2], osh[2])
            elif mode == "out_shape" and osh:
                sh = osh
            return ProjectedLaunchPort(sh, s.dtype if isinstance(s.dtype, DTypeCode) else b.dtype, s.storage_format or _launch_layout(b.storage_format))

        def _resolve(s: DeclaredLaunchPort, same: Sequence[_LaunchPortLike]) -> ProjectedLaunchPort:
            src, dt, lay = s.source, (s.dtype if isinstance(s.dtype, DTypeCode) else in0.dtype), (s.storage_format or "ND")
            if src == "@in0_out_shape":
                return _bind(in0, s, "out_shape")
            if not src or src in {"@0", "@in0", "@out0", "@in1", "@in1_flat"}:
                t = same[0] if (not src or src == "@0") else (in0 if src == "@in0" else (out0 if src == "@out0" else (input_ports[1] if len(input_ports) > 1 else in0)))
                return _bind(t, s, "flat" if src == "@in1_flat" else "")
            base, _, mode = src[1:].partition("_")
            if base.isdecimal() and mode in {"", "flat", "2d", "slice", "packed"}:
                if (idx := int(base)) >= len(same):
                    raise ModelingError(f"abi_launch_port_index_oob:{s.role}:{idx}:{len(same)}")
                return _bind(same[idx], s, mode, port_idx=idx if same is input_ports else -1)
            if src == "@weight":
                if not weights:
                    raise ModelingError(f"abi_launch_port_weight_missing:{s.role}")
                return _bind(weights[0], s)
            if src.startswith("@ref:"):
                ref_name = src[5:]
                for pool in (same, input_ports):
                    matched = next((p for p in pool if p.port_name == ref_name), None)
                    if matched is not None:
                        return _bind(matched, s)
                raise ModelingError(f"abi_launch_port_ref_missing:{s.role}:{ref_name}")
            if src in {"@scale", "@gamma"} or src.startswith("@name:"):
                pool = scales if src == "@scale" else (gammas if src == "@gamma" else tuple(p for p in same if p.port_name == src[6:]))
                if pool:
                    return _bind(pool[0], s)
                return ProjectedLaunchPort(derived["@rows"] if src == "@scale" else tail, (s.dtype if isinstance(s.dtype, DTypeCode) else (DTypeCode.FP32 if src == "@scale" else in0.dtype)), lay)
            if src not in derived:
                raise ModelingError(f"abi_launch_port_source_unknown:{src!r}")
            return ProjectedLaunchPort(derived[src], dt, lay)

        return tuple(_resolve(s, input_ports) for s in self.inputs), tuple(_resolve(s, output_ports) for s in self.outputs)

    def to_dict(self) -> JsonObject:
        return {"inputs": [p.to_token() for p in self.inputs], "outputs": [p.to_token() for p in self.outputs]}

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"inputs": encode(self.inputs), "outputs": encode(self.outputs)}


_SLICE_LAUNCH_PORTS = Slot.of(DeclaredLaunchPortContract((DeclaredLaunchPort("self", "", "ND", "@0_slice"), DeclaredLaunchPort("offsets", DTypeCode.INT64, "ND", "@rank"), DeclaredLaunchPort("size", DTypeCode.INT64, "ND", "@rank")), (DeclaredLaunchPort("out", "", "ND", "@0"),)))
_CAST_LAUNCH_PORTS = Slot.of(DeclaredLaunchPortContract((DeclaredLaunchPort("x", "", "ND", "@in0_out_shape"),), (DeclaredLaunchPort("y", "", "ND", "@0"),)))


@dataclass(frozen=True, slots=True)
class _ResolvedAbiCapabilityFields:
    implementation_id: str
    aclnn_symbol: str
    abi_available: bool
    fallback_reason: Slot[str]
    launch_path: AbiLaunchPath
    binding_origin: Literal["caller", "stack_policy", "auto_default", "ideal_hardware_primitive"]
    comm_quant_mode: Slot[int]
    fused_mc2_mode: int = 0
    mc2_comm_alg: str = "default"
    upstream_source_ref: str = ""
    active_feature_flags: SortedLabels[str] = SortedLabels()
    abi_id: str = ""
    abi_verification_basis: Literal[
        "verified_shipping", "range_inferred_shipping", "proposed_pr", "caller_unverified", "composite_fallback",
        "theoretical_hardware_envelope",
    ] = "composite_fallback"
    hccl_expansion_mode: Slot[HcclOpExpansionMode] = Slot()
    device_kernel_expansion: tuple[str, ...] = field(default_factory=tuple)
    l1_backend: L1BackendKind = _CANN_L1_BACKEND
    declared_core_type: Slot[DeclaredCoreType] = EMPTY_SLOT
    declared_launch_ports: Slot[DeclaredLaunchPortContract] = EMPTY_SLOT


@dataclass(frozen=True, slots=True, init=False)
class ResolvedAbiCapability(_ResolvedAbiCapabilityFields):

    def __init__(
        self,
        implementation_id: str,
        aclnn_symbol: str,
        abi_available: bool,
        fallback_reason: Slot[str],
        launch_path: AbiLaunchPath,
        binding_origin: Literal["caller", "stack_policy", "auto_default", "ideal_hardware_primitive"],
        comm_quant_mode: Slot[int],
        fused_mc2_mode: int = 0,
        mc2_comm_alg: str = 'default',
        upstream_source_ref: str = '',
        active_feature_flags: Iterable[str] = (),
        abi_id: str = '',
        abi_verification_basis: Literal[
            "verified_shipping", "range_inferred_shipping", "proposed_pr", "caller_unverified", "composite_fallback",
            "theoretical_hardware_envelope",
        ] = "composite_fallback",
        hccl_expansion_mode: Slot[HcclOpExpansionMode] = EMPTY_SLOT,
        device_kernel_expansion: Iterable[str] = (),
        l1_backend: L1BackendKind | str = _CANN_L1_BACKEND,
        declared_core_type: Slot[DeclaredCoreType] = EMPTY_SLOT,
        declared_launch_ports: Slot[DeclaredLaunchPortContract] = EMPTY_SLOT,
    ) -> None:
        exp = tuple(device_kernel_expansion)
        if not declared_launch_ports.present:
            declared_launch_ports = _SLICE_LAUNCH_PORTS if exp == ("Slice",) else (_CAST_LAUNCH_PORTS if exp == ("Cast",) else declared_launch_ports)
        _ResolvedAbiCapabilityFields.__init__(
            self, implementation_id=implementation_id, aclnn_symbol=aclnn_symbol, abi_available=abi_available, fallback_reason=fallback_reason, launch_path=launch_path, binding_origin=binding_origin, comm_quant_mode=comm_quant_mode, fused_mc2_mode=fused_mc2_mode, mc2_comm_alg=mc2_comm_alg, upstream_source_ref=upstream_source_ref, active_feature_flags=SortedLabels(active_feature_flags), abi_id=abi_id, abi_verification_basis=abi_verification_basis, hccl_expansion_mode=hccl_expansion_mode, device_kernel_expansion=exp, l1_backend=L1BackendKind(l1_backend), declared_core_type=declared_core_type, declared_launch_ports=declared_launch_ports,
        )

    def project_launch_ports(self, input_ports: Sequence[_LaunchPortLike], output_ports: Sequence[_LaunchPortLike]) -> tuple[tuple[ProjectedLaunchPort, ...], tuple[ProjectedLaunchPort, ...]]:
        if self.declared_launch_ports.present and input_ports and output_ports:
            return self.declared_launch_ports.value.project(input_ports, output_ports)
        return tuple(ProjectedLaunchPort(p.physical_shape, p.dtype, _launch_layout(p.storage_format)) for p in input_ports), tuple(ProjectedLaunchPort(p.physical_shape, p.dtype, _launch_layout(p.storage_format)) for p in output_ports)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "abi_available": encode(self.abi_available),
            "abi_id": encode(self.abi_id),
            "abi_verification_basis": encode(self.abi_verification_basis),
            "aclnn_symbol": encode(self.aclnn_symbol),
            "active_feature_flags": encode(self.active_feature_flags),
            "binding_origin": encode(self.binding_origin),
            "comm_quant_mode": encode(self.comm_quant_mode),
            "declared_core_type": encode(self.declared_core_type),
            "declared_launch_ports": encode(self.declared_launch_ports),
            "device_kernel_expansion": encode(self.device_kernel_expansion),
            "fallback_reason": encode(self.fallback_reason),
            "fused_mc2_mode": encode(self.fused_mc2_mode),
            "hccl_expansion_mode": encode(self.hccl_expansion_mode),
            "implementation_id": encode(self.implementation_id),
            "l1_backend": encode(self.l1_backend),
            "launch_path": encode(self.launch_path),
            "mc2_comm_alg": encode(self.mc2_comm_alg),
            "upstream_source_ref": encode(self.upstream_source_ref),
        }


COMPOSITE_PLACEHOLDER_SUFFIX = "_composite"


def assert_non_composite_implementation_id(impl_id: str) -> str:
    """Validate the implementation ID at an executable binding boundary."""
    if impl_id.strip().casefold() == "analytical":
        raise ValueError(f"analytical_implementation_id:{impl_id}")
    if not impl_id or impl_id != impl_id.strip():
        raise ValueError(f"invalid_implementation_id:{impl_id!r}")
    if impl_id.casefold().endswith(COMPOSITE_PLACEHOLDER_SUFFIX):
        raise ValueError(f"composite_implementation_id:{impl_id}")
    return impl_id


def validate_executable_abi(cap: ResolvedAbiCapability, *, allow_ideal: bool = False) -> ResolvedAbiCapability:
    """Admit only a concrete, available ABI binding with a nonblank symbol."""
    impl_id = assert_non_composite_implementation_id(cap.implementation_id)
    if not isinstance(cap.l1_backend, L1BackendKind) or cap.l1_backend not in L1_BACKEND_KINDS:
        raise ValueError(f"executable_abi_invalid_l1_backend:{cap.l1_backend!r}:{impl_id}")
    ideal_origin = cap.binding_origin == "ideal_hardware_primitive"
    ideal_basis = cap.abi_verification_basis == "theoretical_hardware_envelope"
    if ideal_origin != ideal_basis:
        raise ValueError(f"executable_abi_ideal_origin_basis_mismatch:{impl_id}")
    if ideal_origin and not allow_ideal:
        raise ValueError(f"executable_abi_ideal_binding_forbidden:{impl_id}")
    if not cap.launch_path:
        raise ValueError(f"executable_abi_launch_path_required:{impl_id}")
    if cap.launch_path == "torch_composite":
        raise ValueError(f"composite_abi_launch_path:{impl_id}")
    if not cap.abi_available:
        raise ValueError(f"executable_abi_unavailable:{impl_id}")
    if not cap.aclnn_symbol.strip():
        raise ValueError(f"executable_abi_symbol_required:{impl_id}")
    return cap


@dataclass(frozen=True, slots=True)
class CachePoolRegion:
    """One cache owner's view of a rank-local slab.

    The byte offset and slab size are expressed per manager block. Multiply
    them by the coupled block count to get offsets in the allocated slab.
    """

    producer_key: str
    backing_id: str
    offset_bytes_per_pool_block: int
    block_stride_bytes: int
    slab_bytes_per_pool_block: int

    def to_dict(self) -> JsonObject:
        return {
            "producer_key": self.producer_key,
            "backing_id": self.backing_id,
            "offset_bytes_per_pool_block": self.offset_bytes_per_pool_block,
            "block_stride_bytes": self.block_stride_bytes,
            "slab_bytes_per_pool_block": self.slab_bytes_per_pool_block,
        }

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "producer_key": encode(self.producer_key),
            "backing_id": encode(self.backing_id),
            "offset_bytes_per_pool_block": encode(self.offset_bytes_per_pool_block),
            "block_stride_bytes": encode(self.block_stride_bytes),
            "slab_bytes_per_pool_block": encode(self.slab_bytes_per_pool_block),
        }


@dataclass(frozen=True, slots=True)
class CacheDtypeBinding:
    """Resolved storage formats and residency for a checkpoint's cache planes."""
    main_kv_dtype: DTypeCode
    prefill_kv_handoff_dtype: Slot[DTypeCode]
    index_cache_dtype: Slot[DTypeCode]
    mamba_ssm_state_dtype: DTypeCode | Literal[""]
    mamba_conv_state_dtype: DTypeCode | Literal[""]
    gdn_prefill_checkpoint_enabled: bool
    kv_layout: Literal[
        "ND",
        "NZ",
        "PA_BSND",
        "PA_BBND",
        "PA_BNBD",
        "PACKED_LATENT",
        "TURBOQUANT_V4",
        "TURBOQUANT_SFA",
        "C8_MXFP",
    ]
    fa_quant_mode: Literal[
        "none", "int8_c8", "mxfp8_qfa", "fp8", "turboquant_v4", "turboquant_sfa"
    ]


    kv_block_size_tokens: int = 128
    index_scale_dtype: Slot[DTypeCode] = Slot()
    fa_quant_layer_indices: tuple[int, ...] = ()
    packed_row_bytes_override: int = 0
    kpool_tail_rows: int = 0
    static_kv_scale_bytes_per_layer: int = 0
    kvpp_layer_owner_rank: tuple[int, ...] = field(default_factory=tuple)
    kvpp_scratch_slots_per_rank: int = 0
    engram_residency: Literal["none", "hbm", "host_uva", "host_pinned"] = "none"
    kv_pool_num_blocks: Slot[int] = EMPTY_SLOT
    kv_pool_regions: tuple[CachePoolRegion, ...] = ()

    def __post_init__(self) -> None:
        _require_dtype_code(self.main_kv_dtype, "cache_main_kv_dtype")
        if self.prefill_kv_handoff_dtype.present:
            _require_dtype_code(self.prefill_kv_handoff_dtype.value, "cache_prefill_kv_handoff_dtype")
        if self.index_cache_dtype.present:
            _require_dtype_code(self.index_cache_dtype.value, "cache_index_cache_dtype")
        _require_optional_dtype_code(self.mamba_ssm_state_dtype, "cache_mamba_ssm_state_dtype")
        _require_optional_dtype_code(self.mamba_conv_state_dtype, "cache_mamba_conv_state_dtype")
        if self.index_scale_dtype.present:
            _require_dtype_code(self.index_scale_dtype.value, "cache_index_scale_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "engram_residency": encode(self.engram_residency),
            "fa_quant_layer_indices": encode(self.fa_quant_layer_indices),
            "fa_quant_mode": encode(self.fa_quant_mode),
            "gdn_prefill_checkpoint_enabled": encode(self.gdn_prefill_checkpoint_enabled),
            "index_cache_dtype": encode(self.index_cache_dtype),
            "index_scale_dtype": encode(self.index_scale_dtype),
            "kpool_tail_rows": encode(self.kpool_tail_rows),
            "kv_block_size_tokens": encode(self.kv_block_size_tokens),
            "kv_layout": encode(self.kv_layout),
            "kvpp_layer_owner_rank": encode(self.kvpp_layer_owner_rank),
            "kvpp_scratch_slots_per_rank": encode(self.kvpp_scratch_slots_per_rank),
            "main_kv_dtype": encode(self.main_kv_dtype),
            "mamba_conv_state_dtype": encode(self.mamba_conv_state_dtype),
            "mamba_ssm_state_dtype": encode(self.mamba_ssm_state_dtype),
            "packed_row_bytes_override": encode(self.packed_row_bytes_override),
            "prefill_kv_handoff_dtype": encode(self.prefill_kv_handoff_dtype),
            "static_kv_scale_bytes_per_layer": encode(self.static_kv_scale_bytes_per_layer),
            "kv_pool_num_blocks": encode(self.kv_pool_num_blocks),
            "kv_pool_regions": encode(self.kv_pool_regions),
        }


CacheStorageBinding = CacheDtypeBinding


@dataclass(frozen=True, slots=True)
class PostLoadWeightABI:
    """Separates checkpoint source format from post-load device storage & auxiliary scales
    (closes H1-5-07/08/09/10/11/12 + live A2/A3 FRACTAL_NZ padding).
    """

    role: str                                # e.g. "attn.qkv", "routed_expert", "lm_head", "engram_table"
    source_format: WeightFormat              # e.g. "fp8_block128", "w4a8_modelslim", "w8a8_dynamic", "bf16"
    resident_format: WeightFormat            # post-load format: "mxfp8", "mxfp4", "int8", "int4_pack", "bf16"
    storage_format: Literal["ND", "FRACTAL_NZ", "INT4PACK"]
    nz_m_align: int = 1                      # 16 when FRACTAL_NZ, 1 when ND
    nz_k_align: int = 1                      # C0: 64(4b), 32(1B), 16(2B), 8(4B) when FRACTAL_NZ, else 1
    aux_bytes_per_out_channel: int = 0       # W4A8=16 (8B INT64 scale + 4B offset + 4B bias); W8A8_dyn_lin=8; W8A8_static=14
    aux_bytes_per_in_channel: int = 0        # W8A8_static=6
    aux_bytes_fixed_per_tensor: int = 0      # W8A8_static=3
    scale_group_size: int = 0                # 32 for A5 E8M0 MXFP, 128 for group-wise W4A8/FP8
    scale_elem_bytes: int = 0                # 1 for E8M0, 2 for FP16, 4 for FP32
    scale_pair_padded: bool = False          # True for A5 MX E8M0 (rounds odd K/32 up to even: H1-5-12)
    pdmix_mode: Literal["none", "static_decode_consumer", "dynamic"] = "none"  # H1-5-09: role-based only!
    host_offloaded: bool = False             # True for Engram cpu_offload=True tables

    def __post_init__(self) -> None:
        if not is_format_token(self.source_format) or self.source_format not in _WEIGHT_FORMAT_SET:
            raise ModelingError(f"invalid_post_load_source_format:{self.source_format!r}")
        if not is_format_token(self.resident_format) or self.resident_format not in _WEIGHT_FORMAT_SET:
            raise ModelingError(f"invalid_post_load_resident_format:{self.resident_format!r}")

    def physical_matrix_bytes(self, rows: int, cols: int, elem_bits: int) -> tuple[int, int, int]:
        """Return exact (logical_payload_bytes, nz_pad_bytes, aux_scale_bytes)."""
        logical_payload = (rows * cols * elem_bits + 7) // 8
        pad_rows = ((rows + self.nz_m_align - 1) // self.nz_m_align) * self.nz_m_align
        pad_cols = ((cols + self.nz_k_align - 1) // self.nz_k_align) * self.nz_k_align
        physical_payload = (pad_rows * pad_cols * elem_bits + 7) // 8
        nz_pad = max(0, physical_payload - logical_payload)
        aux = (
            rows * self.aux_bytes_per_out_channel
            + cols * self.aux_bytes_per_in_channel
            + self.aux_bytes_fixed_per_tensor
        )
        if self.scale_group_size > 0 and self.scale_elem_bytes > 0:
            groups = (cols + self.scale_group_size - 1) // self.scale_group_size
            if self.scale_pair_padded and (groups % 2 == 1):
                groups += 1
            aux += rows * groups * self.scale_elem_bytes
        return logical_payload, nz_pad, aux

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "aux_bytes_fixed_per_tensor": encode(self.aux_bytes_fixed_per_tensor),
            "aux_bytes_per_in_channel": encode(self.aux_bytes_per_in_channel),
            "aux_bytes_per_out_channel": encode(self.aux_bytes_per_out_channel),
            "host_offloaded": encode(self.host_offloaded),
            "nz_k_align": encode(self.nz_k_align),
            "nz_m_align": encode(self.nz_m_align),
            "pdmix_mode": encode(self.pdmix_mode),
            "resident_format": encode(self.resident_format),
            "role": encode(self.role),
            "scale_elem_bytes": encode(self.scale_elem_bytes),
            "scale_group_size": encode(self.scale_group_size),
            "scale_pair_padded": encode(self.scale_pair_padded),
            "source_format": encode(self.source_format),
            "storage_format": encode(self.storage_format),
        }


@dataclass(frozen=True, slots=True)
class LayerQuantBinding:
    layer_idx: int
    attn_qkv_weight: str
    attn_o_weight: str
    ffn_routed_weight: str
    ffn_shared_weight: str
    activation_dtype: DTypeCode
    quant_origin: Literal["curated_checkpoint", "hf_config", "runtime_override", "stack_default"]
    post_load_weight_abi: Slot[PostLoadWeightABI] = Slot()
    routed_activation_dtype: Slot[DTypeCode] = EMPTY_SLOT

    def __post_init__(self) -> None:
        _require_dtype_code(self.activation_dtype, "layer_quant_activation_dtype")
        if self.routed_activation_dtype.present:
            _require_dtype_code(self.routed_activation_dtype.value, "layer_quant_routed_activation_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation_dtype": encode(self.activation_dtype),
            "attn_o_weight": encode(self.attn_o_weight),
            "attn_qkv_weight": encode(self.attn_qkv_weight),
            "ffn_routed_weight": encode(self.ffn_routed_weight),
            "ffn_shared_weight": encode(self.ffn_shared_weight),
            "layer_idx": encode(self.layer_idx),
            "post_load_weight_abi": encode(self.post_load_weight_abi),
            "quant_origin": encode(self.quant_origin),
            "routed_activation_dtype": encode(self.routed_activation_dtype),
        }


@dataclass(frozen=True, slots=True)
class ResolvedWeightQuant:
    model_id: str
    curated_checkpoint_id: Slot[str]
    layer_bindings: tuple[LayerQuantBinding, ...]
    post_load_weight_abi: Slot[PostLoadWeightABI] = Slot()

    @property
    def weight_quant_sha256(self) -> str:
        return canonical_sha256(self)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "curated_checkpoint_id": encode(self.curated_checkpoint_id),
            "layer_bindings": encode(self.layer_bindings),
            "model_id": encode(self.model_id),
            "post_load_weight_abi": encode(self.post_load_weight_abi),
        }


@dataclass(frozen=True, slots=True)
class ResolvedCheckpointQuant:
    model_id: str
    curated_checkpoint_id: Slot[str]
    layer_bindings: tuple[LayerQuantBinding, ...]
    cache_state_abi: CacheStorageBinding
    post_load_weight_abi: Slot[PostLoadWeightABI] = Slot()

    @property
    def quant_sha256(self) -> str:
        return canonical_sha256(self)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cache_state_abi": encode(self.cache_state_abi),
            "curated_checkpoint_id": encode(self.curated_checkpoint_id),
            "layer_bindings": encode(self.layer_bindings),
            "model_id": encode(self.model_id),
            "post_load_weight_abi": encode(self.post_load_weight_abi),
        }


@dataclass(frozen=True, slots=True)
class PhysicalRouteKey:
    """Directed flow identity (src_die -> dst_die); NEVER used alone as a shared contention key."""

    src_die: int
    dst_die: int
    fabric_tier: FabricTier
    port_or_rail_id: str
    direction: Literal["tx", "rx", "bidir"] = "tx"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "direction": encode(self.direction),
            "dst_die": encode(self.dst_die),
            "fabric_tier": encode(self.fabric_tier),
            "port_or_rail_id": encode(self.port_or_rail_id),
            "src_die": encode(self.src_die),
        }


@dataclass(frozen=True, slots=True)
class FabricPortKey:
    """Shared physical contention resource key registered on the single Engine (closes 3P1D/NIC incast!)."""

    resource_kind: Literal["nic_port", "pcie_rc", "switch_rail", "hccs_port", "sio_link", "die_hbm"]
    node_id: int
    port_or_rail_id: str
    direction: Literal["tx", "rx", "d2h", "h2d", "rw", "bidir"]

    @property
    def engine_resource_name(self) -> str:
        return f"{self.resource_kind}:{self.node_id}:{self.port_or_rail_id}:{self.direction}"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "direction": encode(self.direction),
            "node_id": encode(self.node_id),
            "port_or_rail_id": encode(self.port_or_rail_id),
            "resource_kind": encode(self.resource_kind),
        }
