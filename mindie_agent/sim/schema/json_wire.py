# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Strict JSON lexical boundary and legacy metric projections."""

from __future__ import annotations

import json
import re
import struct
from collections.abc import Callable, Mapping, Sequence, Set
from fractions import Fraction
from math import isfinite
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
    TypeAlias,
    TypeGuard,
    TypeVar,
    final,
    get_args,
    runtime_checkable,
)

from mindie_agent.contracts import reconciliation
from mindie_agent.contracts.ir.capability import CapabilityGap
from mindie_agent.contracts.sim_screen import SimScreenEntry, SimScreenResult
from mindie_agent.sim.ir.bindings import (
    ModelingError,
    is_canonical_record,
    project_canonical_default,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot, metric_v1_value
from mindie_agent.sim.ir.total_values import JsonNull as JsonNull
from mindie_agent.sim.ir.total_values import JsonObject as JsonObject
from mindie_agent.sim.ir.total_values import JsonValue as JsonValue

PlainJsonValue: TypeAlias = (
    None | bool | int | float | str | list["PlainJsonValue"] | dict[str, "PlainJsonValue"]
)

# Read-only declarations can use tuples and either null representation.
JsonTree: TypeAlias = (
    JsonNull | None | bool | int | float | str
    | Mapping[str, "JsonTree"] | Sequence["JsonTree"]
)


def encode_json(
    value: JsonValue, *, sort_keys: bool = True, compact: bool = True, ensure_ascii: bool = False,
) -> str:
    """Encode the complete wire tree with one JSON encoder."""
    if sort_keys and compact:
        encoder = _COMPACT_ASCII_ENCODER if ensure_ascii else _COMPACT_UNICODE_ENCODER
        return encoder.encode(value)
    return json.dumps(
        value, sort_keys=sort_keys, separators=(",", ":") if compact else (", ", ": "),
        ensure_ascii=ensure_ascii, allow_nan=False, default=_encode_null,
    )


def _encode_null(value: object) -> None:
    if value is not JsonNull.NULL:
        raise TypeError(f"unsupported JSON value of type {type(value).__name__}")


_COMPACT_ASCII_ENCODER = json.JSONEncoder(
    sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False, default=_encode_null,
)
_COMPACT_UNICODE_ENCODER = json.JSONEncoder(
    sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False, default=_encode_null,
)


def _array(raw: object) -> TypeGuard[Sequence[object]]:
    return isinstance(raw, (list, tuple))


def _mapping(raw: object) -> TypeGuard[Mapping[object, object]]:
    return isinstance(raw, Mapping)


def is_wire_null(value: JsonValue) -> bool:
    """Recognize both null representations at an existing Python wire boundary."""
    return value is None or value is JsonNull.NULL


def wire_mapping(value: JsonValue, label: str) -> JsonObject:
    if isinstance(value, dict):
        return value
    if _mapping(value):
        return normalize_json_object(value)
    raise ModelingError(label)


def wire_number(value: JsonValue, label: str) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    raise ModelingError(label)


def wire_integer(value: JsonValue, label: str) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise ModelingError(label)


def wire_array(value: JsonValue, label: str) -> Sequence[JsonValue]:
    if _array(value):
        # Validate elements here for Python producers that still use tuples.
        return [normalize_json(item) for item in value]
    raise ModelingError(label)


def slot_wire_value(slot: Slot[int | float | str]) -> JsonValue:
    return slot.value if slot.present else JsonNull.NULL


def decode_slot(value: JsonValue, decode: Callable[[JsonValue, str], T], label: str) -> Slot[T]:
    return Slot.empty() if is_wire_null(value) else Slot.of(decode(value, label))


def wire_number_field(record: Mapping[str, JsonValue], key: str) -> Slot[float]:
    return decode_slot(record.get(key, JsonNull.NULL), wire_number, f"invalid_number:{key}")


def normalize_json_object(raw: object, *, path: str = "$") -> JsonObject:
    return wire_mapping(normalize_json(raw, path=path), f"{path}: expected a JSON object")


def normalize_json(raw: object, *, path: str = "$") -> JsonValue:
    """Validate a JSON-shaped tree and preserve its explicit nulls."""
    return _normalize_json(raw, path, ())


def _json_path(root: str, trail: tuple[int | str, ...]) -> str:
    return root + "".join(
        f"[{index}]" if isinstance(index, int) else f"[{json.dumps(index, ensure_ascii=False)}]"
        for index in trail
    )


def _normalize_json(raw: object, root: str, trail: tuple[int | str, ...]) -> JsonValue:
    if raw is None or raw is JsonNull.NULL:
        return JsonNull.NULL
    if isinstance(raw, (str, int)):
        return raw
    if isinstance(raw, float):
        if not isfinite(raw):
            raise ValueError(f"{_json_path(root, trail)}: non-finite JSON number")
        return raw
    if type(raw) is list or type(raw) is tuple or _array(raw):
        array: Sequence[object] = raw
        return [
            item if type(item) is str or type(item) is int or type(item) is bool
            else _normalize_json(item, root, (*trail, index))
            for index, item in enumerate(array)
        ]
    if type(raw) is dict or _mapping(raw):
        mapping: Mapping[object, object] = raw
        result: JsonObject = {}
        for key, item in mapping.items():
            if not isinstance(key, str):
                raise ValueError(f"{_json_path(root, trail)}: JSON object key must be a string: {key!r}")
            result[key] = (item if type(item) is str or type(item) is int or type(item) is bool
                           else _normalize_json(item, root, (*trail, key)))
        return result
    raise ValueError(f"{_json_path(root, trail)}: unsupported JSON value of type {type(raw).__name__}")


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_constant(token: str) -> JsonValue:
    raise ValueError(f"$: invalid JSON number {token}")


def parse_json(text: str | bytes) -> JsonValue:
    raw: object = json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    return normalize_json(raw)


def decode_json_object(text: str) -> JsonObject:
    value = parse_json(text)
    if not isinstance(value, dict):
        raise ValueError("$: expected a JSON object")
    return value


def encode_metric_v1(metric: Metric[JsonValue]) -> JsonValue:
    """Project evidence to its original nullable JSON field."""
    return metric_v1_value(metric)


def encode_metric_status(metric: Metric[JsonValue]) -> JsonObject:
    result: JsonObject = {"status": metric.status}
    if metric.status == "present":
        result["value"] = metric.value
    return result


def decode_metric_v1(
    value: JsonValue, *, missing_status: Literal["unobserved", "not_applicable"] = "unobserved",
) -> Metric[JsonValue]:
    """Decode a historical field using independently established applicability."""
    if value is JsonNull.NULL:
        return Metric(missing_status, ())
    return Metric.present(value)


T = TypeVar("T")
_Literal = TypeVar("_Literal", bound=str)


def is_json_object(value: JsonValue) -> TypeGuard[JsonObject]:
    """Narrow a validated JSON token when the grammar permits several shapes."""
    return isinstance(value, dict)


def is_json_record(
    value: Mapping[str, T] | Sequence[JsonTree] | JsonNull | None | bool | int | float,
) -> TypeGuard[Mapping[str, T]]:
    """Recognize read-only records in Python wire trees, including frozen mappings."""
    return isinstance(value, Mapping)


def is_json_tree_object(value: JsonTree) -> TypeGuard[dict[str, JsonTree]]:
    """Narrow a Python wire tree to its concrete JSON record form."""
    return isinstance(value, dict)


def is_plain_object(value: PlainJsonValue) -> TypeGuard[dict[str, PlainJsonValue]]:
    """Recognize mutable records after projection to the standard JSON types."""
    return isinstance(value, dict)


def require_wire_record(value: Mapping[str, T], label: str) -> Mapping[str, T]:
    """Check a Python record without projecting its already bound section values."""
    if not isinstance(value, Mapping):
        raise ModelingError(label)
    return value


def named_wire_fields(pairs: JsonValue, path: str) -> JsonObject:
    if not isinstance(pairs, list):
        raise ModelingError(f"invalid_record_fields:{path}")
    result: JsonObject = {}
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str) or not pair[0]:
            raise ModelingError(f"invalid_record_pair:{path}")
        name, value = pair[0], pair[1]
        if name in result:
            raise ModelingError(f"duplicate_record_field:{path}.{name}")
        result[name] = value
    return result


def unpack_wire_slot(value: JsonValue, path: str) -> Slot[JsonValue]:
    """Canonical wire uses v. Persisted C7 envelopes can also spell it value."""
    if is_wire_null(value):
        return EMPTY_SLOT
    if not isinstance(value, dict) or "$slot" not in value:
        return Slot.of(value)
    present = value["$slot"]
    if present is False and len(value) == 1:
        return EMPTY_SLOT
    if present is not True or set(value) not in ({"$slot", "v"}, {"$slot", "value"}):
        raise ModelingError(f"invalid_slot_envelope:{path}")
    item = value["v"] if "v" in value else value["value"]
    if is_wire_null(item):
        raise ModelingError(f"null_present_slot:{path}")
    return Slot.of(item)


def strict_wire_integer(value: JsonValue, path: str) -> int:
    if type(value) is not int:
        raise ModelingError(f"integer_required:{path}")
    return value


def wire_flag(value: JsonValue, path: str) -> bool:
    if type(value) is not bool:
        raise ModelingError(f"boolean_required:{path}")
    return value


def wire_text(value: JsonValue, path: str) -> str:
    if not isinstance(value, str):
        raise ModelingError(f"string_required:{path}")
    return value


def finite_wire_number(value: JsonValue, path: str) -> float:
    match value:
        case dict() if value.keys() == {"$f64"}:
            token = wire_text(value["$f64"], path)
            if not re.fullmatch(r"0x[0-9a-f]{16}", token):
                raise ModelingError(f"invalid_canonical_float:{path}")
            decoded: tuple[float] = struct.unpack(">d", bytes.fromhex(token[2:]))
            number = decoded[0]
        case int() | float() if type(value) is not bool:
            try:
                number = float(value)
            except OverflowError as exc:
                raise ModelingError(f"finite_number_required:{path}") from exc
        case _:
            raise ModelingError(f"finite_number_required:{path}")
    if not isfinite(number):
        raise ModelingError(f"finite_number_required:{path}")
    return number


def wire_items(value: JsonValue, path: str) -> list[JsonValue]:
    if isinstance(value, dict) and set(value) == {"$tuple"}:
        value = value["$tuple"]
    if not isinstance(value, list):
        raise ModelingError(f"array_required:{path}")
    return value


def canonical_wire_tree(value: JsonValue, path: str) -> JsonValue:
    """Decode the map, tuple and number tags inside canonical JSON-valued fields."""
    if isinstance(value, list):
        return [canonical_wire_tree(item, path) for item in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {"$f64"}:
        return finite_wire_number(value, path)
    if set(value) == {"$tuple"}:
        return [canonical_wire_tree(item, path) for item in wire_items(value, path)]
    if set(value) != {"$map"}:
        raise ModelingError(f"invalid_canonical_map:{path}")
    return {name: canonical_wire_tree(item, path) for name, item in named_wire_fields(value["$map"], path).items()}


@final
class WireFields:
    """Transient parser over a normalized wire record. Never part of the bound graph."""

    __slots__ = ("_data", "_path")

    def __init__(self, data: JsonObject, path: str) -> None:
        self._data = data
        self._path = path

    @classmethod
    def from_tree(cls, data: Mapping[str, JsonTree], path: str, *, fields: tuple[str, ...] = ()) -> WireFields:
        """Project the requested columns of a Python wire record once, including tuples and nulls."""
        keys = fields or tuple(data)
        return cls({key: project_json(data[key]) for key in keys if key in data}, path)

    @property
    def data(self) -> JsonObject:
        return self._data

    @property
    def path(self) -> str:
        return self._path

    def declared(self, name: str) -> Slot[JsonValue]:
        """Preserve an explicit wire null when forwarding a declaration to a section codec."""
        return Slot.of(self.data[name]) if name in self.data else EMPTY_SLOT

    def only(self, allowed: frozenset[str]) -> None:
        extra = self.data.keys() - allowed
        if extra:
            raise ModelingError(f"unexpected_{self.path}_fields:{','.join(sorted(extra))}")

    def require_absent(self, *names: str) -> None:
        for name in names:
            if name in self.data and unpack_wire_slot(self.data[name], f"{self.path}.{name}").present:
                raise ModelingError(f"unsupported_wire_field:{self.path}.{name}")

    def field(self, name: str, decode: Callable[[JsonValue, str], T], default: T) -> T:
        if name not in self.data:
            return default
        return decode(self.data[name], f"{self.path}.{name}")

    def optional(self, name: str, decode: Callable[[JsonValue, str], T]) -> Slot[T]:
        if name not in self.data:
            return EMPTY_SLOT
        path = f"{self.path}.{name}"
        item = unpack_wire_slot(self.data[name], path)
        return Slot.of(decode(item.value, path)) if item.present else EMPTY_SLOT

    def section(self, name: str) -> JsonObject:
        if name not in self.data:
            return {}
        value = wire_mapping(self.data[name], f"invalid_{self.path}_{name}")
        if "$map" in value:
            return wire_mapping(canonical_wire_tree(value, name), f"invalid_{self.path}_{name}")
        return value

    def integer(self, name: str, default: int = 0, *, minimum: int = 0) -> int:
        value = self.field(name, strict_wire_integer, default)
        if value < minimum:
            raise ModelingError(f"invalid_{self.path}_{name}:{value}")
        return value

    def flag(self, name: str, default: bool = False) -> bool:
        return self.field(name, wire_flag, default)

    def number(self, name: str, default: float = 0.0) -> float:
        return self.field(name, finite_wire_number, default)

    def text(self, name: str, default: str = "") -> str:
        return self.field(name, wire_text, default)

    def alias_text(self, name: str, alias: str, default: str = "") -> str:
        if alias not in self.data:
            return self.text(name, default)
        value = self.text(alias)
        if name in self.data and self.text(name) != value:
            raise ModelingError(f"{self.path}.{name}_{alias}_conflict")
        return value

    def choice(self, name: str, choices: tuple[_Literal, ...], default: str = "") -> _Literal:
        token = self.text(name, default)
        for choice in choices:
            if token == choice:
                return choice
        raise ModelingError(f"invalid_{self.path}_{name}:{token}")


class WireEncoder(Protocol):
    def __call__(self, value: object, /) -> JsonValue: ...


class RawJsonRecordReader(Protocol):
    """Look up a record supplied by an external registry."""

    def __call__(self, key: str, /) -> object: ...


@runtime_checkable
class WireRecord(Protocol):
    def wire_fields(self, encode: WireEncoder) -> JsonObject: ...


def _wire_record(value: object) -> TypeGuard[WireRecord]:
    cls = type(value)
    declared = _WIRE_RECORD_CACHE.get(cls)
    if declared is None:
        declared = _WIRE_RECORD_CACHE[cls] = issubclass(cls, WireRecord)
    return declared or (
        not cls.__module__.startswith(("mindie_agent.", "builtins")) and isinstance(value, WireRecord)
    )


_WIRE_RECORD_CACHE: dict[type[object], bool] = {}


def _set(value: object) -> TypeGuard[Set[object]]:
    return isinstance(value, (set, frozenset))


def _slot(value: object) -> TypeGuard[Slot[object]]:
    return type(value) is Slot or isinstance(value, Slot)


def _metric(value: object) -> TypeGuard[Metric[object]]:
    return type(value) is Metric or isinstance(value, Metric)


class _LaunchCheckpointRecord(Protocol):
    identity: str
    source: str
    weight_inventory_verified: bool
    content_digest: str
    inventory_diagnostic: str


class _LaunchFlagRecord(Protocol):
    name: str
    values: tuple[str, ...]
    disposition: str
    parameter: str


@runtime_checkable
class _LaunchIngressRecord(Protocol):
    """Fields supplied by LaunchConfigIngress at the JSON boundary."""
    stack_id: str
    source_label: str
    model_ref: str
    checkpoint_hint: str
    parallel: object
    deployment_mode_hint: Slot[str]
    runtime_limits: Sequence[tuple[str, object]]
    raw_stack_flags: Sequence[tuple[str, object]]
    field_origins: tuple[tuple[str, str], ...]
    checkpoint: Slot[_LaunchCheckpointRecord]
    launch_flags: tuple[_LaunchFlagRecord, ...]
    model_parameter: str


def _domain_record(value: object, encode: WireEncoder) -> JsonObject | None:
    from .export_format import (
        ArtifactDescriptor,
        ArtifactSetReceipt,
        HbmCapacityFailure,
        ServingDeliveryReceipt,
    )

    match value:
        case SimScreenResult():
            return {
                "schema_version": value.schema_version, "metric_name": value.metric_name,
                "direction": value.direction, "baseline_metric": encode(value.baseline_metric),
                "execution_backend": value.execution_backend, "candidates": encode(value.candidates),
                "unit": encode(value.unit),
            }
        case SimScreenEntry():
            return {
                "candidate_id": value.candidate_id, "status": value.status,
                "hbm_feasible": encode(value.hbm_feasible), "predicted_metric": encode(value.predicted_metric),
                "baseline_metric": encode(value.baseline_metric), "predicted_ratio": encode(value.predicted_ratio),
                "hbm_used_gib": encode(value.hbm_used_gib), "hbm_budget_gib": encode(value.hbm_budget_gib),
                "reject_reason": encode(value.reject_reason), "infra_error_reason": encode(value.infra_error_reason),
                "target_knobs": encode(value.target_knobs), "sim_headroom_ratio": encode(value.sim_headroom_ratio),
                "source_digest": encode(value.source_digest), "config_key": encode(value.config_key),
            }
        case ArtifactDescriptor():
            return {
                "role": value.role, "lang": value.lang, "path": value.path, "rel_path": value.rel_path,
                "artifact_id": value.artifact_id, "schema": value.schema, "bytes_written": value.bytes_written,
                "sha256": value.sha256, "retention_class": value.retention_class, "alias_of": value.alias_of,
            }
        case ArtifactSetReceipt():
            return {
                "schema": value.schema, "run_id": value.run_id, "generation_dir": value.generation_dir,
                "manifest_pointer_path": encode(value.manifest_pointer_path), "atomicity_scope": value.atomicity_scope,
                "status": value.status, "data_manifest_sha256": value.data_manifest_sha256,
                "envelope_bytes": value.envelope_bytes, "spill_threshold_bytes": value.spill_threshold_bytes,
                "artifacts": encode(value.artifacts), "failed_roles": encode(value.failed_roles),
                "receipt_unconfirmed": value.receipt_unconfirmed, "warnings": encode(value.warnings),
                "destinations": encode(value.destinations),
            }
        case HbmCapacityFailure() | ServingDeliveryReceipt():
            return value.to_dict()
        case CapabilityGap():
            return {
                "gap_id": value.gap_id, "code": value.code, "gap_scope": value.gap_scope,
                "stack_id": value.stack_id, "stack_revision": value.stack_revision,
                "feature_or_knob": value.feature_or_knob, "reason": value.reason,
                "severity": value.severity, "blocking_shipping": value.blocking_shipping,
                "phase": value.phase, "role": value.role, "hw_arch": value.hw_arch,
                "remediation": value.remediation,
            }
        case reconciliation.ReconciliationReport():
            return {
                "schema_version": encode(value.schema_version),
                "receipt_sha256": encode(value.receipt_sha256),
                "physical_plan_sha256": encode(value.physical_plan_sha256),
                "hardware_env_sha256": encode(value.hardware_env_sha256),
                "scope": encode(value.scope),
                "sku_id": encode(value.sku_id),
                "driver_version": encode(value.driver_version),
                "capture_uri": encode(value.capture_uri),
                "capture_sha256": encode(value.capture_sha256),
                "disjoint_from_fit_lineage": encode(value.disjoint_from_fit_lineage),
                "layer1_ops": encode(value.layer1_ops),
                "layer2_regions": encode(value.layer2_regions),
                "layer3_comms": encode(value.layer3_comms),
                "layer4_host_bubble": encode(value.layer4_host_bubble),
                "overall_step_ape_pct": encode(value.overall_step_ape_pct),
                "overall_step_signed_bias_pct": encode(value.overall_step_signed_bias_pct),
                "overall_op_mape_pct": encode(value.overall_op_mape_pct),
                "overall_op_p90_ape_pct": encode(value.overall_op_p90_ape_pct),
                "regression_flags": encode(value.regression_flags),
                "dvfs": encode(value.dvfs),
                "waterfall": encode(value.waterfall),
                "accuracy_gate": encode(value.accuracy_gate),
                "non_kernel_records": encode(value.non_kernel_records),
                "non_kernel_sidecar": encode(value.non_kernel_sidecar),
                "exposed_bucket_gates": encode(value.exposed_bucket_gates),
                "op_residuals": encode(value.op_residuals),
                "supporting_capture_sha256s": encode(value.supporting_capture_sha256s),
                "decode_step_selection": encode(value.decode_step_selection),
                "scorecard_3d": encode(value.scorecard_3d),
            }
        case reconciliation.Layer1OpDiff():
            return {
                "occurrence_key": encode(value.occurrence_key),
                "semantic_region": encode(value.semantic_region),
                "family": encode(value.family),
                "pred_aclnn_symbol": encode(value.pred_aclnn_symbol),
                "obs_kernel_name": encode(value.obs_kernel_name),
                "obs_kernel_type": encode(value.obs_kernel_type),
                "match_status": encode(value.match_status),
                "pred_core_type": encode(value.pred_core_type),
                "obs_core_type": encode(value.obs_core_type),
                "pred_duration_us": encode(value.pred_duration_us),
                "obs_duration_us": encode(value.obs_duration_us),
                "obs_wait_time_us": encode(value.obs_wait_time_us),
                "pred_l_star_us": encode(value.pred_l_star_us),
                "ratio_obs_over_pred": encode(value.ratio_obs_over_pred),
                "ape_pct": encode(value.ape_pct),
                "signed_bias_pct": encode(value.signed_bias_pct),
                "pred_mfu": encode(value.pred_mfu),
                "obs_mfu": encode(value.obs_mfu),
                "pred_mbu": encode(value.pred_mbu),
                "obs_mbu": encode(value.obs_mbu),
                "pred_bound_type": encode(value.pred_bound_type),
                "obs_bound_type": encode(value.obs_bound_type),
                "l_star_floor_breach": encode(value.l_star_floor_breach),
                "fuzzy_match": encode(value.fuzzy_match),
                "communication": encode(value.communication),
                "abi_diff": encode(value.abi_diff),
                "one_click_repro_cmd": encode(value.one_click_repro_cmd),
                "pred_duration_ns": encode(value.pred_duration_ns),
                "obs_duration_ns": encode(value.obs_duration_ns),
                "obs_dominant_pipe": encode(value.obs_dominant_pipe),
                "obs_block_num": encode(value.obs_block_num),
                "obs_mix_block_num": encode(value.obs_mix_block_num),
                "pipe_bottleneck_match": encode(value.pipe_bottleneck_match),
                "pred_block_num": encode(value.pred_block_num),
                "pred_mix_block_num": encode(value.pred_mix_block_num),
            }
        case reconciliation.Layer2RegionDiff():
            return {
                "layer_index": encode(value.layer_index),
                "region_kind": encode(value.region_kind),
                "pred_kernel_count": encode(value.pred_kernel_count),
                "obs_kernel_count": encode(value.obs_kernel_count),
                "matched_count": encode(value.matched_count),
                "missing_pred_symbols": encode(value.missing_pred_symbols),
                "extra_obs_kernels": encode(value.extra_obs_kernels),
                "pred_subtotal_us": encode(value.pred_subtotal_us),
                "obs_subtotal_us": encode(value.obs_subtotal_us),
                "subtotal_ape_pct": encode(value.subtotal_ape_pct),
                "subtotal_signed_bias_pct": encode(value.subtotal_signed_bias_pct),
                "pred_share_pct": encode(value.pred_share_pct),
                "obs_share_pct": encode(value.obs_share_pct),
                "region_id": encode(value.region_id),
                "obs_busy_union_us": encode(value.obs_busy_union_us),
                "obs_wall_span_us": encode(value.obs_wall_span_us),
                "obs_overlap_saved_us": encode(value.obs_overlap_saved_us),
                "obs_compute_busy_us": encode(value.obs_compute_busy_us),
                "obs_comm_busy_us": encode(value.obs_comm_busy_us),
            }
        case reconciliation.Layer3CommDiff():
            return {
                "collective_kind": encode(value.collective_kind),
                "fabric_tier": encode(value.fabric_tier),
                "group_size": encode(value.group_size),
                "pred_wire_bytes": encode(value.pred_wire_bytes),
                "obs_payload_bytes": encode(value.obs_payload_bytes),
                "wire_bytes_ratio": encode(value.wire_bytes_ratio),
                "pred_total_comm_us": encode(value.pred_total_comm_us),
                "obs_total_comm_us": encode(value.obs_total_comm_us),
                "pred_exposed_comm_us": encode(value.pred_exposed_comm_us),
                "obs_exposed_comm_us": encode(value.obs_exposed_comm_us),
                "pred_overlap_ratio": encode(value.pred_overlap_ratio),
                "obs_overlap_ratio": encode(value.obs_overlap_ratio),
                "pred_eff_busbw_gbps": encode(value.pred_eff_busbw_gbps),
                "obs_eff_busbw_gbps": encode(value.obs_eff_busbw_gbps),
                "rank_straggler_ratio": encode(value.rank_straggler_ratio),
                "link_service_gbps": encode(value.link_service_gbps),
                "rank_straggler_rank_count": encode(value.rank_straggler_rank_count),
            }
        case reconciliation.Layer4HostBubbleDiff():
            return {
                "capture_mode": encode(value.capture_mode),
                "pred_step_span_us": encode(value.pred_step_span_us),
                "obs_wall_span_us": encode(value.obs_wall_span_us),
                "pred_device_busy_union_us": encode(value.pred_device_busy_union_us),
                "obs_device_busy_union_us": encode(value.obs_device_busy_union_us),
                "pred_exposed_host_bubble_us": encode(value.pred_exposed_host_bubble_us),
                "obs_exposed_host_bubble_us": encode(value.obs_exposed_host_bubble_us),
                "obs_largest_internal_bubble_us": encode(value.obs_largest_internal_bubble_us),
                "obs_underfeed_bubble_ratio": encode(value.obs_underfeed_bubble_ratio),
                "obs_exposed_aicpu_us": encode(value.obs_exposed_aicpu_us),
                "obs_median_wait_time_us": encode(value.obs_median_wait_time_us),
                "pred_eager_over_aclgraph_speedup": encode(value.pred_eager_over_aclgraph_speedup),
                "obs_eager_over_aclgraph_speedup": encode(value.obs_eager_over_aclgraph_speedup),
                "suspected_driver_wait_bias": encode(value.suspected_driver_wait_bias),
                "pred_host_dispatch_work_us": encode(value.pred_host_dispatch_work_us),
                "obs_host_dispatch_gap_us": encode(value.obs_host_dispatch_gap_us),
                "obs_exposed_device_wait_us": encode(value.obs_exposed_device_wait_us),
            }
        case reconciliation.DvfsEstimate():
            return {
                "dvfs_estimation_mode": encode(value.dvfs_estimation_mode),
                "nominal_mhz": encode(value.nominal_mhz),
                "calibration_mhz": encode(value.calibration_mhz),
                "intervals": encode(value.intervals),
                "provenance": encode(value.provenance),
            }
        case reconciliation.ClockIntervalSample():
            return {
                "start_ns": encode(value.start_ns),
                "mhz": encode(value.mhz),
            }
        case reconciliation.ReconciliationWaterfall():
            return {
                "delta1_dvfs_ns": encode(value.delta1_dvfs_ns),
                "delta2_host_bubble_ns": encode(value.delta2_host_bubble_ns),
                "delta3_lowering_ns": encode(value.delta3_lowering_ns),
                "delta4_extra_ns": encode(value.delta4_extra_ns),
                "delta5_missing_ns": encode(value.delta5_missing_ns),
                "delta6_communication_ns": encode(value.delta6_communication_ns),
                "delta7_matched_physics_ns": encode(value.delta7_matched_physics_ns),
                "delta8_overlap_ns": encode(value.delta8_overlap_ns),
                "waterfall_residual_ns": encode(value.waterfall_residual_ns),
                "integer_conservation_ns": encode(value.integer_conservation_ns),
                "flags": encode(value.flags),
            }
        case reconciliation.AccuracyGateSummary():
            return {
                "tier": encode(value.tier),
                "threshold_pct": encode(value.threshold_pct),
                "measured_mape_pct": encode(value.measured_mape_pct),
                "kendall_tau": encode(value.kendall_tau),
                "passed": encode(value.passed),
                "status": encode(value.status),
            }
        case reconciliation.ObservedNonKernelRecord():
            return {
                "record_kind": encode(value.record_kind),
                "op_or_event_name": encode(value.op_or_event_name),
                "capture_window_id": encode(value.capture_window_id),
                "rank": encode(value.rank),
                "device_id": encode(value.device_id),
                "stream_id": encode(value.stream_id),
                "task_id": encode(value.task_id),
                "event_gen": encode(value.event_gen),
                "parent_edge_id": encode(value.parent_edge_id),
                "start_ns": encode(value.start_ns),
                "duration_ns": encode(value.duration_ns),
                "join_status": encode(value.join_status),
            }
        case reconciliation.LedgerSidecar():
            return {
                "filename": encode(value.filename),
                "sha256": encode(value.sha256),
                "record_counts": encode(value.record_counts),
            }
        case reconciliation.OpResidualSummary():
            return {
                "symbol": encode(value.symbol),
                "family": encode(value.family),
                "count": encode(value.count),
                "p50_ape_pct": encode(value.p50_ape_pct),
                "p95_ape_pct": encode(value.p95_ape_pct),
                "max_ape_pct": encode(value.max_ape_pct),
            }
        case reconciliation.ObservedStepSelection():
            return {
                "status": encode(value.status),
                "reason": encode(value.reason),
                "selected_step_index": encode(value.selected_step_index),
                "candidate_count": encode(value.candidate_count),
                "row_indices": encode(value.row_indices),
                "start_ns": encode(value.start_ns),
                "end_ns": encode(value.end_ns),
                "layer_count": encode(value.layer_count),
                "draft_layer_counts": encode(value.draft_layer_counts),
                "device_op_count": encode(value.device_op_count),
                "forward_device_span_ms": encode(value.forward_device_span_ms),
                "forward_device_busy_ms": encode(value.forward_device_busy_ms),
                "inter_kernel_gap_ms": encode(value.inter_kernel_gap_ms),
                "collective_entry_skew_ms": encode(value.collective_entry_skew_ms),
                "draft_proposal_span_ms": encode(value.draft_proposal_span_ms),
                "step_post_forward_ms": encode(value.step_post_forward_ms),
                "observed_batch_size": encode(value.observed_batch_size),
                "observed_query_tokens": encode(value.observed_query_tokens),
            }
        case reconciliation.Scorecard3DReport():
            return {
                "schema_version": encode(value.schema_version),
                "families": encode(value.families),
                "real_pmu_ops": encode(value.real_pmu_ops),
                "prior_fallback_ops": encode(value.prior_fallback_ops),
                "source_label": encode(value.source_label),
            }
        case reconciliation.ScorecardFamilyRow():
            return {
                "label": encode(value.label),
                "sample_count": encode(value.sample_count),
                "total_obs_ms": encode(value.total_obs_ms),
                "p50_ape_pct": encode(value.p50_ape_pct),
                "p90_ape_pct": encode(value.p90_ape_pct),
                "weighted_abs_err_pct": encode(value.weighted_abs_err_pct),
                "weighted_signed_err_pct": encode(value.weighted_signed_err_pct),
                "plus_minus_cancel_pct": encode(value.plus_minus_cancel_pct),
                "l_star_gt_obs_breaches": encode(value.l_star_gt_obs_breaches),
                "block_num_exact_pct": encode(value.block_num_exact_pct),
                "block_num_within10_pct": encode(value.block_num_within10_pct),
                "pipe_bottleneck_match_pct": encode(value.pipe_bottleneck_match_pct),
            }
        case _LaunchIngressRecord():
            checkpoint: JsonValue = JsonNull.NULL
            if value.checkpoint.present:
                evidence = value.checkpoint.value
                checkpoint = {
                    "identity": evidence.identity,
                    "source": evidence.source,
                    "weight_inventory_verified": evidence.weight_inventory_verified,
                    "content_digest": evidence.content_digest,
                    "inventory_diagnostic": evidence.inventory_diagnostic,
                }
            return {
                "stack_id": value.stack_id,
                "source_label": value.source_label,
                "model_ref": value.model_ref,
                "checkpoint_hint": value.checkpoint_hint,
                "parallel": encode(value.parallel),
                "deployment_mode_hint": encode(value.deployment_mode_hint),
                "runtime_limits": encode(value.runtime_limits),
                "raw_stack_flags": encode(value.raw_stack_flags),
                "field_origins": encode(value.field_origins),
                "checkpoint": checkpoint,
                "launch_flags": [{
                    "name": flag.name,
                    "values": encode(flag.values),
                    "disposition": flag.disposition,
                    "parameter": flag.parameter,
                } for flag in value.launch_flags],
                "model_parameter": value.model_parameter,
            }
    return None


def project_json(value: object, /) -> JsonValue:
    """Project domain values onto the legacy JSON shape."""
    if value is EMPTY_SLOT:
        return JsonNull.NULL
    if type(value) is str or type(value) is int or type(value) is bool:
        return value
    if value is None or value is JsonNull.NULL:
        return JsonNull.NULL
    if type(value) is tuple or type(value) is list:
        entries: Sequence[object] = value
        return [
            item if type(item) is int or type(item) is str or type(item) is bool else project_json(item)
            for item in entries
        ]
    if type(value) is dict:
        mapping: Mapping[object, object] = value
        return {
            key if type(key) is str else str(key):
            item if type(item) is str or type(item) is int or type(item) is bool else project_json(item)
            for key, item in mapping.items()
        }
    if type(value) is Slot:
        if TYPE_CHECKING:
            assert _slot(value)
        entries = value.entries
        if type(entries) is tuple:
            return project_json(entries[0]) if entries else JsonNull.NULL
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError("$: non-finite JSON number")
        return value

    if _slot(value):
        return project_json(value.value) if value.present else JsonNull.NULL
    if _metric(value):
        return project_json(value.value) if value.status == "present" else JsonNull.NULL
    if (default := project_canonical_default(value)) is not None:
        return default
    if _wire_record(value):
        return value.wire_fields(project_json)

    from .workload import RequestView

    if isinstance(value, RequestView):
        return project_json(value.to_dict())
    if isinstance(value, Fraction):
        return {"numerator": value.numerator, "denominator": value.denominator}
    if isinstance(value, Path):
        return str(value)
    if _mapping(value):
        return {str(key): project_json(item) for key, item in value.items()}
    if _array(value):
        return [project_json(item) for item in value]
    if _set(value):
        return [project_json(item) for item in sorted(value, key=repr)]
    if is_canonical_record(value):
        return value.canonical_fields(project_json)
    if (record := _domain_record(value, project_json)) is not None:
        return record
    return normalize_json(value)


def project_sparse_field(value: object, /) -> JsonValue:
    """Project a field whose containing export omits absence and empty arrays."""
    if value is EMPTY_SLOT or (type(value) is tuple and not value):
        return JsonNull.NULL
    if _slot(value) and not value.present:
        return JsonNull.NULL
    return project_json(value)


def json_payload(value: object, /) -> object:
    """Return the legacy Python representation for standard JSON consumers."""
    return plain_json_value(project_json(value))


def plain_json_object(value: JsonObject) -> dict[str, PlainJsonValue]:
    """Convert JSON null tokens to Python None for stdlib JSON encoding."""
    return {key: plain_json_value(item) for key, item in value.items()}



def plain_json_default(value: object, *, fallback: Callable[[object], object]) -> object:
    """Project typed absence when used as a stdlib JSON encoder's default."""
    if _slot(value):
        return value.value if value.present else None
    if value is JsonNull.NULL:
        return None
    return fallback(value)


def plain_json_value(value: JsonValue) -> PlainJsonValue:
    """Convert a typed wire value to the standard Python JSON representation."""
    if type(value) is str or type(value) is int or type(value) is bool:
        return value
    if value is JsonNull.NULL:
        return None
    if isinstance(value, dict):
        return {key: plain_json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return list(map(plain_json_value, value))
    return value


def literal_names(annotation: object) -> tuple[str, ...]:
    """Validate the string values of a provenance or axis literal."""
    raw: tuple[object, ...] = get_args(annotation)
    names: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise TypeError("literal_name_must_be_string")
        names.append(item)
    return tuple(names)



def plain_structure_wire(value: object, /) -> object:
    """Project structure records while retaining the tuple layouts of their wire format."""
    if value is JsonNull.NULL:
        return None
    if _mapping(value):
        return {key: plain_structure_wire(item) for key, item in value.items()}
    if _array(value):
        if isinstance(value, tuple):
            return tuple(plain_structure_wire(item) for item in value)
        return [plain_structure_wire(item) for item in value]
    return value



def wire_required_integer(record: Mapping[str, JsonValue], key: str) -> int:
    value = record.get(key, JsonNull.NULL)
    if is_wire_null(value):
        raise ModelingError(f"model_config_missing:{key}")
    return wire_integer(value, f"model_config_invalid:{key}")
