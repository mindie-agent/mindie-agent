# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compile profiler receipts (v1 and v2) into the four maintained ``mindie_sim`` packets.

[Role]
  Stream raw JSONL observation receipts produced by device-side bench runners
  (``mindie-bench-observation/1``, ``mindie-bench-observation/2``, and
  ``mindie-fabric-probe-sample/3``), reject unsafe provenance, caller-supplied
  ``predicted_*`` leakage, and unqualified/split-less rows, and emit the four
  CLI formats: ``fit-service`` JSON, ``fit-rate`` JSON, ``calibrate`` JSONL,
  and ``accuracy`` JSON. Never fits, predicts, or invents a duration.

[Invariants]
  * Raw receipts are recursively scrubbed before any field is projected;
    percent-encoded paths, private hosts/IPs, device nodes, registry locators,
    and ``predicted_*`` / ``sim_reference`` keys are rejected fail-closed, and
    sources must be explicit ``capture://`` URIs.
  * Fabric collective ABI resolution uses packaged L0/L1 ABI contracts
    (``mindie_sim.schema.bench_matrix`` / ``mindie_sim.backends.abi_registry``)
    with ZERO dependency on unpackaged ``tools/`` modules.
  * Guarded v2 ``case_outcome`` records (``abi_rejected``, ``abi_unsupported``,
    ``over_budget``) with ``duration_ms=None`` are counted cleanly without
    fabricating durations; explicit packet kinds and qualified streams still
    fail closed on missing split/status/source or validation failure.
  * ``calibrate`` lines contain strictly the six maintained top-level keys and
    a validated ``PrimitiveKey``. Heldout rows never enter training packets.

[Timeouts & Locks]
  Line-oriented bounded reads of local JSONL; no subprocess, device, network,
  or lock is used.

[Side-Effect Policy]
  Writes only the requested packet files under ``--out``; never mutates input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import TypeAlias, TypedDict, TypeGuard

from mindie_agent.contracts.codec import load_json
from mindie_agent.contracts.errors import CodecError
from mindie_agent.contracts.wire import FABRIC_PROFILE, envelope
from mindie_agent.sim.backends.ascend import DERIVED_ASCEND_SKUS, profiles, resolve_ascend_sku
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.observations.captures import stream_jsonl
from mindie_agent.sim.prediction.program.primitives import PrimitiveKey
from mindie_agent.sim.reconciliation.campaign_integrity import (
    PacketError as PacketError,
)
from mindie_agent.sim.reconciliation.campaign_integrity import (
    assert_public_provenance as assert_public_provenance,
)
from mindie_agent.sim.reconciliation.campaign_integrity import (
    is_public_provenance as is_public_provenance,
)
from mindie_agent.sim.reconciliation.campaign_integrity import (
    observation_duration_us,
)
from mindie_agent.sim.schema.bench_matrix import (
    BENCH_OBSERVATION_V2_SCHEMA,
    BenchJson,
    assert_no_forbidden_prediction_keys,
    resolve_fabric_collective_abi,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonValue,
    PlainJsonValue,
    normalize_json,
    parse_json,
    plain_json_value,
)

# Python callers and the streaming reader supply None and may use tuples or mappings.
_PacketValue: TypeAlias = JsonValue | PlainJsonValue | Sequence["_PacketValue"] | Mapping[str, "_PacketValue"]
_PacketRecord: TypeAlias = dict[str, _PacketValue]


def _is_mapping(value: _PacketValue) -> TypeGuard[Mapping[str, _PacketValue]]:
    return isinstance(value, Mapping)


def _is_array(value: _PacketValue) -> TypeGuard[Sequence[_PacketValue]]:
    return isinstance(value, (list, tuple))


def _bench_wire(value: _PacketValue) -> BenchJson:
    # Only the null representation differs for the shared provenance check.
    if value is None:
        return JsonNull.NULL
    if _is_mapping(value):
        return {key: _bench_wire(item) for key, item in value.items()}
    if isinstance(value, (str, int, float, JsonNull)):
        return value
    return [_bench_wire(item) for item in value]


def _record(value: _PacketValue) -> _PacketRecord:
    if _is_mapping(value):
        return dict(value)
    if not isinstance(value, Sequence):
        raise TypeError(f"'{type(value).__name__}' object is not iterable")
    result: _PacketRecord = {}
    for index, pair in enumerate(value):
        if not isinstance(pair, (Sequence, Mapping)):
            raise TypeError(f"cannot convert dictionary update sequence element #{index} to a sequence")
        items: tuple[_PacketValue, ...] = tuple(pair)
        if len(items) != 2:
            raise ValueError(f"dictionary update sequence element #{index} has length {len(items)}; 2 is required")
        key, item = items
        if not isinstance(key, str):
            raise TypeError("expected a string dictionary key")
        result[key] = item
    return result


def _packet_items(value: _PacketValue) -> Sequence[_PacketValue]:
    assert _is_array(value)
    return value


SCHEMA = "mindie-sim.bench-packets/1"
OBSERVATION_V1_SCHEMA = "mindie-bench-observation/1"
OBSERVATION_V2_SCHEMA = BENCH_OBSERVATION_V2_SCHEMA
FABRIC_SAMPLE_SCHEMA = "mindie-fabric-probe-sample/3"
FABRIC_SUMMARY_SCHEMA = "mindie-fabric-probe-samples/3"
CALIBRATED_FABRIC_PROFILE_SCHEMA = FABRIC_PROFILE.identity
VALID_CALIBRATED_FABRIC_STATUSES = frozenset({"calibrated", "partial"})
MAX_FABRIC_PROFILE_BYTES = 50 * 1024 * 1024
FIT_SERVICE_NAME, FIT_RATE_NAME = "fit-service.json", "fit-rate.json"
CALIBRATE_NAME, ACCURACY_NAME, MANIFEST_NAME = "calibrate.jsonl", "accuracy.json", "manifest.json"
SERVICE_BOUNDARIES = frozenset({"resource_phase", "device_kernel"})
ACCURACY_LEVELS = frozenset({"operator", "subgraph", "model"})
IDENTITY_FIELDS = ("level", "boundary", "hardware", "implementation", "phase", "shape", "dtype", "layout", "execution")
PRIMITIVE_KEY_FIELDS = ("hardware", "implementation", "kernel", "dtype", "shape", "scope")
OK_STATUSES = frozenset({"ok", "completed", "passed", "success", "measured"})
GUARDED_OUTCOME_STATUSES = frozenset({"abi_rejected", "abi_unsupported", "over_budget", "unsupported", "blocked"})
SKIP_KINDS = frozenset({"status", "control"})
SKIP_RECORD_TYPES = frozenset({"case_complete", "control", "summary"})
REQUIRED_IDENTITY_KEYS = ("hardware", "implementation", "phase", "dtype")
FABRIC_GROUP_FIELDS = (
    "run_id", "tier", "op", "group_size", "bytes", "protocol", "regime",
    "timing_mode", "split_style", "trial_index", "repeat_index", "pair_index", "round_index",
)
CURVE_SWEEP_KEYS = frozenset({"bytes", "work_bytes", "length", "tokens", "m", "work"})
EXPLICIT_PACKET_KINDS = frozenset({"service", "rate", "primitive", "accuracy"})
V2_LEVEL_ALIASES: Mapping[str, str] = {"L1": "operator", "L2": "subgraph", "L3": "model"}
VALID_V2_SPLITS = frozenset({"train", "heldout", "matrix"})
BULKY_RAW_DROP_KEYS = frozenset({
    "raw_events", "trace_events", "samples_us", "raw_samples", "kernel_events", "device_events",
})
SAMPLE_DIGEST_HEX_LEN = 20
US_TO_MS_DIVISOR = 1000.0


def _canonical(value: _PacketValue) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: _PacketValue, prefix: str = "") -> str:
    return prefix + hashlib.sha256(_canonical(value).encode()).hexdigest()[:SAMPLE_DIGEST_HEX_LEN]


def _positive(value: _PacketValue, name: str) -> float:
    if not (type(value) is int or type(value) is float) or not math.isfinite(value) or value <= 0:
        raise PacketError(f"{name}_requires_positive_finite_number")
    return float(value)


def _positive_int(value: _PacketValue, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise PacketError(f"{name}_requires_positive_integer")
    return value


def _validate_fabric_reciprocals(value: _PacketValue) -> None:
    if _is_mapping(value):
        if "bandwidth_gbps" in value:
            beta = value.get("beta_ns_per_byte")
            bandwidth = value["bandwidth_gbps"]
            if beta is None or (type(beta) in (int, float) and beta == 0):
                if bandwidth is not None:
                    raise PacketError("calibrated_fabric_reciprocal_mismatch")
            elif not math.isclose(
                _positive(beta, "beta_ns_per_byte") * _positive(bandwidth, "bandwidth_gbps"),
                1.0, rel_tol=1e-6,
            ):
                raise PacketError("calibrated_fabric_reciprocal_mismatch")
        for child in value.values():
            _validate_fabric_reciprocals(child)
    elif _is_array(value):
        for child in value:
            _validate_fabric_reciprocals(child)


def load_calibrated_fabric_profile(
    source: str | Path | Mapping[str, _PacketValue],
    *,
    expected_sku: str | None = None,
    expected_env_fingerprint_id: str | None = None,
    require_usable: bool = False,
) -> _PacketRecord:
    """Validate calibrated fabric evidence and expose each tier's operations."""
    try:
        if isinstance(source, Mapping):
            profile = dict(source)
            envelope(FABRIC_PROFILE, profile, writing=False, blind=False)
        else:
            with Path(source).open("rb") as stream:
                loaded = load_json(stream.read(MAX_FABRIC_PROFILE_BYTES + 1), max_bytes=MAX_FABRIC_PROFILE_BYTES)
                envelope(FABRIC_PROFILE, loaded, writing=False, blind=False)
                decoded = plain_json_value(normalize_json(loaded))
                assert isinstance(decoded, dict)
                profile = dict(decoded)
        assert_no_forbidden_prediction_keys(_bench_wire(profile))
    except (CodecError, ModelingError) as exc:
        raise PacketError(f"calibrated_fabric_invalid:{exc}") from exc
    assert_public_provenance(profile)

    sku = profile.get("sku")
    if not isinstance(sku, str) or not sku.strip():
        raise PacketError("calibrated_fabric_sku_required")
    if expected_sku is not None and sku != expected_sku:
        raise PacketError("calibrated_fabric_sku_mismatch")
    env_id = profile.get("env_fingerprint_id")
    if not isinstance(env_id, str) or not env_id.strip():
        raise PacketError("calibrated_fabric_env_fingerprint_id_required")
    if expected_env_fingerprint_id is not None and env_id != expected_env_fingerprint_id:
        raise PacketError("calibrated_fabric_env_fingerprint_id_mismatch")
    status = profile.get("status")
    if not isinstance(status, str) or status not in VALID_CALIBRATED_FABRIC_STATUSES:
        raise PacketError("calibrated_fabric_invalid_status")
    tiers = profile.get("tiers")
    if not _is_mapping(tiers):
        raise PacketError("calibrated_fabric_invalid_tiers")
    operations_by_tier = {}
    for tier, block in tiers.items():
        operations = block.get("operations", block) if _is_mapping(block) else None
        if not isinstance(operations, Mapping) or not all(
            _is_mapping(operation) for operation in operations.values()
        ):
            raise PacketError(f"calibrated_fabric_invalid_operations:{tier}")
        operations_by_tier[tier] = dict(operations)
    if require_usable and (
        status != "calibrated" or profile.get("usable_for_link_override") is not True
        or not any(operations_by_tier.values())
    ):
        raise PacketError("calibrated_fabric_not_usable")
    _validate_fabric_reciprocals(profile)
    return {**profile, "tiers": operations_by_tier}


def _repeat_index(value: _PacketValue) -> int:
    if value is None:
        return 0
    if type(value) is not int or value < 0:
        raise PacketError("repeat_index_requires_nonnegative_integer")
    return value


def _sample_id(raw: Mapping[str, _PacketValue]) -> str:
    explicit = raw.get("sample_id")
    if explicit is not None:
        assert_public_provenance(str(explicit), "$.sample_id")
        return str(explicit)
    return _digest({key: raw.get(key) for key in (
        "case_id", "run_id", "repeat_index", "trial", "rank", "arm", "timing_mode", "residency")}, "sample-")


def _source(raw: Mapping[str, _PacketValue], sample_id: str, *, fabric: bool = False) -> str:
    del fabric
    value = raw.get("source")
    if value is None or not str(value).strip():
        raise PacketError(f"observation_requires_explicit_source:{sample_id}")
    source = str(value).strip()
    if not source.startswith("capture://"):
        raise PacketError(f"observation_source_requires_capture_uri:{sample_id}:{source}")
    assert_public_provenance(source, "$.source")
    return source


def _run_id(raw: Mapping[str, _PacketValue], sample_id: str) -> str:
    run_id = raw.get("run_id")
    if run_id is None or not str(run_id).strip():
        return f"run-{sample_id}"
    assert_public_provenance(str(run_id), "$.run_id")
    return str(run_id)


def _normalize_layout(value: _PacketValue) -> str:
    text = str(value or "").strip()
    return "contiguous" if text in {"", "declared"} else text


def _is_matrix_observation(identity: Mapping[str, _PacketValue], raw: Mapping[str, _PacketValue] | None = None) -> bool:
    shape = identity.get("shape")
    impl = str(identity.get("implementation") or "").lower()
    res = str((raw or {}).get("resource") or "").lower()
    return (res == "cube" or "matmul" in impl or "gemm" in impl
            or (_is_mapping(shape) and {"n", "k"} <= set(shape)))


def _validate_identity_fields(identity: Mapping[str, _PacketValue], sample_id: str,
                              raw: Mapping[str, _PacketValue] | None = None) -> _PacketRecord:
    missing = [
        key for key in REQUIRED_IDENTITY_KEYS
        if not identity.get(key) or str(identity.get(key)).strip() in {"", "declared"}
    ]
    if missing:
        raise PacketError(f"identity_missing_required_fields:{sample_id}:{','.join(missing)}")
    if str(identity.get("layout") or "").strip() == "declared" and _is_matrix_observation(identity, raw):
        raise PacketError(f"identity_declared_placeholder_forbidden:{sample_id}:layout")
    out = deepcopy(dict(identity))
    out["layout"] = _normalize_layout(out.get("layout"))
    return out


def _normalize_v2_level(value: _PacketValue, raw: Mapping[str, _PacketValue]) -> _PacketValue:
    if (raw.get("schema") or raw.get("schema_version")) != OBSERVATION_V2_SCHEMA:
        return value
    return V2_LEVEL_ALIASES.get(str(value or "").strip(), value)


def _identity(raw: Mapping[str, _PacketValue], sample_id: str) -> _PacketRecord:
    identity = raw.get("service_identity") or raw.get("identity")
    if _is_mapping(identity):
        out = _validate_identity_fields(identity, sample_id, raw)
        if "level" in out:
            out["level"] = _normalize_v2_level(out["level"], raw)
        return out
    candidate: _PacketRecord = {
        "level": _normalize_v2_level(str(raw.get("level") or "operator"), raw),
        "boundary": str(raw.get("boundary") or "device_kernel"),
        "hardware": raw.get("hardware") or raw.get("sku"),
        "implementation": raw.get("implementation") or raw.get("upstream_abi"),
        "phase": raw.get("phase"),
        "shape": deepcopy(raw.get("shape") or raw.get("actual_executed_shape") or {}),
        "dtype": raw.get("dtype"), "layout": raw.get("layout"),
        "execution": raw.get("execution") or {"mode": str(raw.get("capture_mode") or "eager")},
    }
    return _validate_identity_fields(candidate, sample_id, raw)


def _curve_identity(raw: Mapping[str, _PacketValue], sample_id: str, *, kind_key: str) -> _PacketRecord:
    declared = raw.get(kind_key)
    identity = (_validate_identity_fields(declared, sample_id, raw)
                if _is_mapping(declared) else _identity(raw, sample_id))
    shape = identity.get("shape")
    if _is_mapping(shape):
        identity["shape"] = {key: value for key, value in shape.items() if key not in CURVE_SWEEP_KEYS}
    return identity


def _accuracy_identity(raw: Mapping[str, _PacketValue], sample_id: str) -> _PacketRecord:
    identity = _record(raw.get("identity") or {})
    for field in IDENTITY_FIELDS:
        if not identity.get(field) and raw.get(field) is not None:
            identity[field] = raw[field]
    if not identity:
        raise PacketError(f"accuracy_observation_requires_full_identity:{sample_id}")
    identity["layout"] = _normalize_layout(identity.get("layout"))
    identity["level"] = _normalize_v2_level(identity.get("level"), raw)
    missing = [
        field for field in IDENTITY_FIELDS
        if not identity.get(field) or str(identity.get(field)).strip() == "declared"
        or (field == "execution" and _is_mapping(execution := identity.get(field))
            and str(execution.get("mode") or "").strip() == "declared")
    ]
    if missing:
        raise PacketError(f"accuracy_identity_missing:{sample_id}:{','.join(missing)}")
    if identity["level"] not in ACCURACY_LEVELS:
        raise PacketError(f"accuracy_level_invalid:{sample_id}:{identity['level']}")
    return deepcopy(dict(identity))


def _status(raw: Mapping[str, _PacketValue]) -> str:
    value = raw.get("status")
    if value is None:
        raise PacketError("observation_requires_explicit_status")
    status = str(value).strip().lower()
    if status not in OK_STATUSES:
        raise PacketError(f"observation_status_invalid:{status}")
    return status


def _split(raw: Mapping[str, _PacketValue]) -> str:
    value = raw.get("split")
    allowed = VALID_V2_SPLITS if raw.get("schema") == OBSERVATION_V2_SCHEMA else {"train", "heldout"}
    if value not in allowed:
        raise PacketError("observation_requires_explicit_split")
    return str(value)


_DEVICE_TIMING_MODES = frozenset({
    "eager", "stream_saturated", "aclgraph", "aclgraph_full", "aclgraph_full_decode", "aclgraph_piecewise",
})
_DEVICE_TIMER_SOURCES = frozenset({"torch.npu.Event(enable_timing=True)", "device_event"})


def _assert_qualified(raw: Mapping[str, _PacketValue], sample_id: str) -> bool:
    if raw.get("validated") is not True:
        raise PacketError(f"observation_validation_failed:{sample_id}")
    mode = raw.get("timing_mode")
    blocker = raw.get("blocker")
    blocker_source = blocker.get("mode") if _is_mapping(blocker) else None
    timer_source = raw.get("timer_source", blocker_source)
    if mode == "host_fallback" or "perf_counter_host_fallback" in (timer_source, blocker_source):
        raise PacketError(f"observation_host_fallback_rejected:{sample_id}")
    if not isinstance(mode, str) or mode not in _DEVICE_TIMING_MODES or (
        not isinstance(timer_source, str) or timer_source not in _DEVICE_TIMER_SOURCES
    ):
        raise PacketError(f"observation_device_timing_unverified:{sample_id}")
    if blocker_source is not None and (
        not isinstance(blocker_source, str) or blocker_source not in _DEVICE_TIMER_SOURCES
    ):
        raise PacketError(f"observation_device_timing_unverified:{sample_id}")
    if raw.get("qualified") is not True:
        if raw.get("kind") in EXPLICIT_PACKET_KINDS:
            raise PacketError(f"observation_unqualified:{sample_id}")
        return False
    sat_proof = raw.get("saturated_qualified")
    if (mode == "stream_saturated" or sat_proof is not None) and sat_proof is not True:
        raise PacketError(f"observation_saturated_unqualified:{sample_id}")
    cold = str(raw.get("residency") or "").startswith("cold")
    if (cold or "cold_coverage_verified" in raw) and raw.get("cold_coverage_verified") is not True:
        raise PacketError(f"observation_cold_coverage_unverified:{sample_id}")
    return True


def _is_control(raw: Mapping[str, _PacketValue]) -> bool:
    return (raw.get("record_type") in SKIP_RECORD_TYPES
            or raw.get("schema") == FABRIC_SUMMARY_SCHEMA
            or raw.get("kind") in SKIP_KINDS)


def _is_guarded_v2_outcome(raw: Mapping[str, _PacketValue]) -> bool:
    """Detect expected non-timed v2 ``case_outcome`` rows (e.g. ``abi_rejected``, ``over_budget``)."""
    if (raw.get("schema") or raw.get("schema_version")) != OBSERVATION_V2_SCHEMA:
        return False
    status = str(raw.get("status") or "").strip().lower()
    split = str(raw.get("split") or "").strip().lower()
    if split == "abi_rejection" and (
        raw.get("abi_rejected") is False or status in {"failed", "abi_rejection_unexpected_pass"}
    ):
        raise PacketError(f"abi_rejection_unexpected_pass:{_sample_id(raw)}")
    if status in GUARDED_OUTCOME_STATUSES:
        if raw.get("duration_ms") is not None:
            raise PacketError(f"guarded_outcome_must_not_carry_duration:{_sample_id(raw)}")
        return True
    if raw.get("record_type") == "case_outcome":
        raise PacketError(f"unexpected_case_outcome_status:{_sample_id(raw)}:{status}")
    return False


def _validate_v2_envelope(raw: Mapping[str, _PacketValue], sample_id: str) -> None:
    if (raw.get("schema") or raw.get("schema_version")) != OBSERVATION_V2_SCHEMA:
        return
    rank = raw.get("rank")
    if rank is not None and (isinstance(rank, bool) or not isinstance(rank, int) or rank < 0):
        raise PacketError(f"observation_v2_rank_invalid:{sample_id}:{rank!r}")


def _observation(raw: Mapping[str, _PacketValue]) -> tuple[_PacketRecord | None, str | None, bool]:
    if _is_control(raw):
        return None, None, False
    sample_id = _sample_id(raw)
    _validate_v2_envelope(raw, sample_id)
    if _is_guarded_v2_outcome(raw):
        return None, None, True
    _status(raw)
    split = _split(raw)
    if not _assert_qualified(raw, sample_id):
        return None, sample_id, False
    _source(raw, sample_id)
    fabric_identity = None
    fabric_duration_us = 0.0
    if raw.get("op") is not None and raw.get("tier") is not None:
        fabric_identity = _fabric_rate_identity(raw)
        fabric_duration_us = _positive(raw.get("device_completion_us"), "fabric_device_completion_us")
    if raw.get("kind") == "accuracy":
        _accuracy_identity(raw, sample_id)
    elif (not isinstance(raw.get("key"), Mapping)
          or raw.get("identity") is not None
          or raw.get("service_identity") is not None
          or raw.get("rate_identity") is not None):
        if raw.get("kind") == "rate" and _is_mapping(rate_identity := raw.get("rate_identity")):
            _validate_identity_fields(rate_identity, sample_id)
        else:
            _identity(raw, sample_id)
    slim = {k: v for k, v in raw.items() if k not in BULKY_RAW_DROP_KEYS}
    slim["split"] = split
    if fabric_identity is not None:
        size = _positive_int(raw.get("bytes"), "fabric_bytes")
        slim["rate_identity"] = fabric_identity
        slim["identity"] = _fabric_sample_identity(fabric_identity, size)
        slim["duration_ms"] = fabric_duration_us / US_TO_MS_DIVISOR
        slim["protocol"] = _fabric_protocol(fabric_identity)
    if raw.get("duration_ms") is None and raw.get("duration_us") is not None:
        duration_us = raw["duration_us"]
        duration = observation_duration_us(
            {"duration_us": duration_us} if isinstance(duration_us, (int, float)) else {},
        )
        if duration is None:
            raise PacketError(f"observation_duration_invalid:{sample_id}")
        slim["duration_ms"] = duration / 1000
    return slim, None, False


# HCCL ABI placement domains corresponding to the probe's transport labels.
_FABRIC_PROTOCOL_PLACEMENTS = {
    "hccs": {"A2": {"hccs_single_node", "a2_switched_multinode"},
             "A3": {"hccs_single_node", "hccs_supernode_a3"}},
    "roce": {"A2": {"roce_flat_cross_node"}, "A3": {"roce_flat_cross_node"},
             "A5": {"roce_flat_cross_node", "layered_ub_roce"}},
    "ub": {"A5": {"ub_ccu_intramachine", "ub_aicpu_supernode"}},
    "urma": {"A5": {"urma_cross_supernode"}},
}


_cache_fabric_hardware: Callable[
    [Callable[[str], tuple[str, str]]], Callable[[str], tuple[str, str]],
] = lru_cache(maxsize=64)


@_cache_fabric_hardware
def _fabric_hardware(sku: str) -> tuple[str, str]:
    canonical = resolve_ascend_sku(sku)[0]
    derivation = DERIVED_ASCEND_SKUS.get(canonical)
    base = derivation["base"] if derivation is not None else canonical
    architecture = profiles()[base]["architecture"]
    assert isinstance(architecture, str)
    return canonical, architecture


def _fabric_identity_field(
    sample: Mapping[str, _PacketValue], nested: Mapping[str, _PacketValue], key: str,
) -> _PacketValue:
    if key in sample and key in nested and _canonical(sample[key]) != _canonical(nested[key]):
        raise PacketError(f"fabric_sample_conflicting_identity:{key}")
    return sample.get(key, nested.get(key))


def _fabric_text(value: _PacketValue, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or value.strip().lower() in {"declared", "unspecified"}:
        raise PacketError(f"fabric_sample_missing_identity:{field}")
    return value.strip()


def _fabric_implementation(
    sample: Mapping[str, _PacketValue], nested: Mapping[str, _PacketValue],
    op_name: str, arch: str, release: str, protocol: str,
) -> tuple[str, str]:
    """Resolve the declared symbol in the exact architecture, release and transport domain."""
    expected = resolve_fabric_collective_abi(op_name)[1]
    placements_by_arch = _FABRIC_PROTOCOL_PLACEMENTS.get(protocol)
    placements = placements_by_arch.get(arch, ()) if placements_by_arch is not None else {protocol}
    placement = _fabric_identity_field(sample, nested, "rank_placement")
    if placement is not None:
        placement = _fabric_text(placement, "rank_placement")
        if placement not in placements:
            raise PacketError(f"fabric_sample_protocol_placement_conflict:{protocol}:{placement}")
        placements = {placement}
    registry = resolve_abi_registry()
    snapshot = registry.snapshot_for(arch, release)
    entries = [entry for entry in snapshot.entries if entry.backend_kind == "hccl_mc2"
               and entry.symbol_or_kernel.casefold() == expected.casefold()
               and entry.allowed_rank_placements.intersection(placements)]
    if len(entries) != 1:
        raise PacketError(f"fabric_abi_unregistered_or_ambiguous:{op_name}:{arch}:{release}:{protocol}")
    entry = entries[0]
    exact_names = {entry.abi_id.casefold(), entry.symbol_or_kernel.casefold()}
    for declaration in (nested.get("implementation"), sample.get("implementation"), sample.get("upstream_abi")):
        if declaration is not None and _fabric_text(declaration, "implementation").casefold() not in exact_names:
            raise PacketError(f"fabric_abi_declaration_mismatch:{declaration}:{entry.symbol_or_kernel}")
    return entry.symbol_or_kernel, entry.entry_id


def _fabric_rate_identity(sample: Mapping[str, _PacketValue]) -> _PacketRecord:
    nested = sample.get("identity", {})
    if not _is_mapping(nested):
        raise PacketError("fabric_sample_requires_identity_mapping")
    hardware, arch = _fabric_hardware(_fabric_text(_fabric_identity_field(sample, nested, "hardware"), "hardware"))
    if sample.get("soc_arch", arch) != arch:
        raise PacketError(f"fabric_sample_arch_conflict:{hardware}:{arch}")
    release = _fabric_text(_fabric_identity_field(sample, nested, "cann_version"), "cann_version")
    protocol = _fabric_text(_fabric_identity_field(sample, nested, "protocol"), "protocol").casefold()
    execution = _fabric_identity_field(sample, nested, "execution")
    if not _is_mapping(execution):
        raise PacketError("fabric_sample_requires_execution_mapping")
    mode = _fabric_text(execution.get("mode"), "execution.mode")
    if mode != sample["timing_mode"]:
        raise PacketError("fabric_sample_execution_timing_conflict")
    if "protocol" in execution and _fabric_text(execution["protocol"], "execution.protocol").casefold() != protocol:
        raise PacketError("fabric_sample_execution_protocol_conflict")
    boundary = _fabric_text(_fabric_identity_field(sample, nested, "boundary"), "boundary")
    op = _fabric_text(sample.get("op"), "op")
    implementation, entry_id = _fabric_implementation(sample, nested, op, arch, release, protocol)
    return {
        "level": "operator", "phase": "fabric", "hardware": hardware,
        "boundary": boundary,
        "shape": {"group_size": _positive_int(sample.get("group_size"), "fabric_group_size")},
        "dtype": _fabric_text(_fabric_identity_field(sample, nested, "dtype"), "dtype"),
        "layout": _fabric_text(_fabric_identity_field(sample, nested, "layout"), "layout"),
        "execution": {**execution, "protocol": protocol},
        "implementation": implementation, "abi_entry_id": entry_id, "cann_version": release,
    }


def _fabric_ranks(value: _PacketValue, field: str) -> tuple[int, ...]:
    if not _is_array(value):
        raise PacketError(f"fabric_sample_invalid_ranks:{field}")
    ranks = tuple(rank for rank in value if type(rank) is int and rank >= 0)
    if len(ranks) != len(value):
        raise PacketError(f"fabric_sample_invalid_ranks:{field}")
    if len(ranks) != len(set(ranks)):
        raise PacketError(f"fabric_sample_duplicate_ranks:{field}")
    return ranks


class _FabricGroup(TypedDict):
    rows: list[tuple[Mapping[str, _PacketValue], float]]
    ranks: set[int]
    group_ranks: set[int]
    pair: tuple[int, ...]
    sample: Mapping[str, _PacketValue]
    repeat_key: tuple[_PacketValue, ...]
    identity: _PacketRecord
    size: int


def _fabric_sample_identity(identity: _PacketRecord, size: int) -> _PacketRecord:
    shape = identity["shape"]
    assert _is_mapping(shape)
    return {**identity, "shape": {**shape, "bytes": size}}


def _fabric_protocol(identity: _PacketRecord) -> _PacketValue:
    execution = identity["execution"]
    assert _is_mapping(execution)
    return execution["protocol"]


def _fabric_reduced(raws: Sequence[Mapping[str, _PacketValue]]) -> tuple[list[_PacketRecord], int, str | None]:
    groups: dict[tuple[_PacketValue, ...], _FabricGroup] = {}
    repeat_splits: dict[tuple[_PacketValue, ...], set[str]] = {}
    repeat_comm_ranks: dict[tuple[_PacketValue, ...], set[int]] = {}
    rejected_count = 0
    last_unqualified: str | None = None
    for raw in raws:
        group_ranks = _fabric_ranks(raw.get("group_ranks"), "group_ranks")
        pair = _fabric_ranks(raw.get("pair") if raw.get("pair") is not None else (), "pair")
        size = _positive_int(raw.get("bytes"), "fabric_bytes")
        raw_split = raw.get("split")
        if raw_split not in {"train", "heldout"}:
            raise PacketError(f"fabric_sample_requires_explicit_split:{raw_split}")
        row_split = str(raw_split)
        _source(raw, _sample_id(raw))
        split_key = (
            raw.get("run_id"), raw.get("tier"), raw.get("op"), raw.get("group_size"),
            size, raw.get("protocol"), raw.get("regime"), raw.get("split_style"),
            raw.get("trial_index"), raw.get("repeat_index"), raw.get("pair_index"),
            raw.get("round_index"), group_ranks, pair,
        )
        repeat_splits.setdefault(split_key, set()).add(row_split)
        if len(repeat_splits[split_key]) != 1:
            raise PacketError(f"conflicting_fabric_repeat_splits:{split_key}")
        if not _assert_qualified(raw, _sample_id(raw)):
            rejected_count += 1
            last_unqualified = str(raw.get("run_id") or "fabric")
            continue
        completion_us = _positive(raw.get("device_completion_us"), "fabric_device_completion_us")
        for field in ("run_id", "tier", "regime"):
            _fabric_text(raw.get(field), field)
        if raw.get("repeat_index") is None:
            raise PacketError("fabric_sample_missing_identity:repeat_index")
        _repeat_index(raw["repeat_index"])
        identity = _fabric_rate_identity(raw)
        key = (*tuple(raw.get(name) for name in FABRIC_GROUP_FIELDS), group_ranks, pair)
        repeat_key = (*tuple(raw.get(name) for name in FABRIC_GROUP_FIELDS if name != "pair_index"), group_ranks)
        group = groups.setdefault(key, {"rows": [], "ranks": set(), "group_ranks": set(), "pair": pair,
                                        "sample": raw, "repeat_key": repeat_key, "identity": identity, "size": size})
        if group["identity"] != identity or any(raw.get(field) != group["sample"].get(field)
                                                for field in ("route", "residency", "env_fingerprint_id")):
            raise PacketError(f"conflicting_fabric_repeat_identity:{key}")
        rank = raw.get("rank")
        if type(rank) is not int or rank < 0 or rank in group["ranks"]:
            raise PacketError(f"fabric_sample_invalid_or_duplicate_rank:{key}:{rank}")
        group["rows"].append((raw, completion_us))
        group["ranks"].add(rank)
        repeat_comm_ranks.setdefault(repeat_key, set()).add(rank)
        group["group_ranks"].update(group_ranks)
    reduced: list[_PacketRecord] = []
    for key, group in groups.items():
        declared_group_size = _positive_int(key[3], "fabric_group_size")
        if group["pair"]:
            pair_set = set(group["pair"])
            if len(pair_set) < 2 or group["ranks"] != pair_set:
                raise PacketError(f"incomplete_fabric_repeat_ranks:{key}")
            comm_ranks = repeat_comm_ranks.get(group["repeat_key"], set())
            if len(comm_ranks) != declared_group_size or (group["group_ranks"] and comm_ranks != group["group_ranks"]):
                raise PacketError(f"fabric_group_size_rank_count_mismatch:declared={declared_group_size},observed={len(comm_ranks)}")
        else:
            if not group["group_ranks"] or group["ranks"] != group["group_ranks"]:
                raise PacketError(f"incomplete_fabric_repeat_ranks:{key}")
            if len(group["ranks"]) != declared_group_size:
                raise PacketError(f"fabric_group_size_rank_count_mismatch:declared={declared_group_size},observed={len(group['ranks'])}")
        sample = group["sample"]
        size = group["size"]
        duration = max(completion for _, completion in group["rows"]) / US_TO_MS_DIVISOR
        row_splits = {str(row["split"]) for row, _ in group["rows"]}
        if len(row_splits) != 1:
            raise PacketError(f"conflicting_fabric_repeat_splits:{key}")
        rate_identity = group["identity"]
        sample_id = _digest({"fabric": key, "identity": rate_identity}, "fabric-")
        split = next(iter(row_splits))
        reduced.append({
            "kind": "fabric", "record_type": "observation", "sample_id": sample_id,
            "run_id": sample.get("run_id"), "repeat_index": _repeat_index(sample.get("repeat_index")),
            "case_id": f"fabric:{key[2]}:{key[3]}:{size}:{key[6]}:{key[8]}",
            "work_bytes": size, "duration_ms": duration,
            "source": _source(sample, sample_id, fabric=True), "status": "ok", "split": split,
            "route": sample.get("route"), "tier": key[1], "protocol": _fabric_protocol(rate_identity),
            "boundary": rate_identity["boundary"], "residency": sample.get("residency"),
            "env_fingerprint_id": sample.get("env_fingerprint_id"),
            "split_style": key[8], "regime": key[6],
            **({"pair_index": key[11]} if group["pair"] else {}),
            "identity": _fabric_sample_identity(rate_identity, size),
            "rate_identity": rate_identity,
        })
    return reduced, rejected_count, last_unqualified


def _observations(records: Iterable[Mapping[str, _PacketValue]]) -> tuple[list[_PacketRecord], int, int, int]:
    fabric: list[_PacketRecord] = []
    plain: list[_PacketRecord] = []
    count, rejected, guarded_outcomes = 0, 0, 0
    last_unqualified: str | None = None
    for index, item in enumerate(records):
        raw = dict(item)
        count += 1
        assert_public_provenance(raw, f"$[{index}]")
        try:
            assert_no_forbidden_prediction_keys(_bench_wire(raw), f"$[{index}]")
        except ModelingError as exc:
            raise PacketError(str(exc)) from exc
        if raw.get("schema") == FABRIC_SAMPLE_SCHEMA:
            fabric.append(raw)
        else:
            observation, unqualified_id, is_guarded = _observation(raw)
            if is_guarded:
                guarded_outcomes += 1
            elif unqualified_id is not None:
                rejected += 1
                last_unqualified = unqualified_id
            elif observation is not None:
                plain.append(observation)
    fab_obs, fab_rejected, fab_last = _fabric_reduced(fabric)
    rejected += fab_rejected
    if fab_last is not None:
        last_unqualified = fab_last
    observations = plain + fab_obs
    if rejected > 0 and not observations:
        raise PacketError(f"observation_unqualified:{last_unqualified}")
    return observations, count, rejected, guarded_outcomes


def _dedupe(observations: Sequence[Mapping[str, _PacketValue]]) -> list[_PacketRecord]:
    unique: list[_PacketRecord] = []
    seen: dict[str, tuple[_PacketValue, _PacketValue]] = {}
    for raw in observations:
        sample_id = _sample_id(raw)
        signature = (raw["split"], raw.get("duration_ms"))
        if sample_id in seen:
            if seen[sample_id] != signature:
                raise PacketError(f"conflicting_sample:{sample_id}")
            continue
        seen[sample_id] = signature
        unique.append(dict(raw))
    return unique


def iter_receipts(paths: Sequence[str | Path]) -> Iterable[_PacketRecord]:
    """Stream non-empty JSONL object lines; reject arrays and blank objects."""
    for path in paths:
        try:
            for row in stream_jsonl(path):
                yield dict(row)
        except ModelingError as exc:
            raise PacketError(str(exc)) from exc


_CurveSample: TypeAlias = tuple[tuple[float, str, int], _PacketRecord]


def _curve_sample_order(entry: _CurveSample) -> tuple[float, str, int]:
    return entry[0]


class _CurveGroup(TypedDict):
    identity: _PacketRecord
    boundary: str
    residency: _PacketValue
    env_fingerprint_id: _PacketValue
    samples: list[_CurveSample]
    explicit: bool


class _ServiceGroup(_CurveGroup):
    resource: str
    work_unit: str
    active_units: int
    seen: dict[tuple[str, int, float], float]


class _RateGroup(_CurveGroup):
    route: _PacketValue
    tier: _PacketValue
    protocol: _PacketValue
    split_style: _PacketValue
    regime: _PacketValue
    seen: dict[tuple[str, int, float, _PacketValue], float]


def _service_packets(receipts: Sequence[Mapping[str, _PacketValue]]) -> tuple[list[_PacketRecord], int]:
    groups: dict[str, _ServiceGroup] = {}
    for raw in receipts:
        if raw.get("work") is None or raw["split"] != "train":
            continue
        if raw.get("mixed_domains") is True and raw.get("kind") != "service":
            continue
        sample_id = _sample_id(raw)
        if raw.get("resource") is None or raw.get("work_unit") is None:
            raise PacketError(f"fit_service_requires_resource_and_work_unit:{sample_id}")
        boundary = str(raw.get("boundary") or "device_kernel")
        if boundary not in SERVICE_BOUNDARIES:
            raise PacketError(f"service_boundary_invalid:{sample_id}:{boundary}")
        identity = _curve_identity(raw, sample_id, kind_key="service_identity")
        active_units = _positive_int(raw.get("active_units", raw.get("units", 1)), "active_units")
        residency = raw.get("residency")
        env_fp_id = raw.get("env_fingerprint_id")
        key = _canonical([raw["resource"], raw["work_unit"], identity, boundary, active_units, residency, env_fp_id])
        group = groups.setdefault(key, {
            "resource": str(raw["resource"]), "work_unit": str(raw["work_unit"]),
            "identity": identity, "boundary": boundary, "active_units": active_units,
            "residency": residency, "env_fingerprint_id": env_fp_id,
            "samples": [], "seen": {}, "explicit": False,
        })
        group["explicit"] = group["explicit"] or raw.get("kind") == "service"
        work = _positive(raw["work"], "work")
        duration_ms = _positive(raw["duration_ms"], "duration_ms")
        run_id = _run_id(raw, sample_id)
        repeat_index = _repeat_index(raw.get("repeat_index"))
        sample: _PacketRecord = {
            "work": work, "duration_ms": duration_ms,
            "run_id": run_id, "repeat_index": repeat_index,
            "source": _source(raw, sample_id), "split": "train",
        }
        repeat_key = (run_id, repeat_index, work)
        if repeat_key in group["seen"] and group["seen"][repeat_key] != duration_ms:
            raise PacketError(f"service_repeat_conflict:{sample_id}")
        group["seen"][repeat_key] = duration_ms
        group["samples"].append(((work, run_id, repeat_index), sample))
    packets: list[_PacketRecord] = []
    skipped = 0
    for group in groups.values():
        if len({order[0] for order, _ in group["samples"]}) < 2:
            if group["explicit"]:
                raise PacketError("fit_service_requires_two_distinct_training_work_values")
            skipped += 1
            continue
        provenance: _PacketRecord = {"source_kind": "mindie-profiler.bench", "export": "fit-service/1"}
        if group["residency"] is not None:
            provenance["residency"] = group["residency"]
        if group["env_fingerprint_id"] is not None:
            provenance["env_fingerprint_id"] = group["env_fingerprint_id"]
        packets.append({
            "resource": group["resource"], "work_unit": group["work_unit"],
            "identity": group["identity"], "boundary": group["boundary"],
            "active_units": group["active_units"],
            "provenance": provenance,
            "samples": [sample for _, sample in sorted(group["samples"], key=_curve_sample_order)],
        })
    return packets, skipped


def _rate_packets(receipts: Sequence[Mapping[str, _PacketValue]]) -> tuple[list[_PacketRecord], list[_PacketRecord], int]:
    groups: dict[str, _RateGroup] = {}
    for raw in receipts:
        work_bytes = raw.get("work_bytes")
        if work_bytes is None or raw["split"] != "train":
            continue
        if type(work_bytes) is int and work_bytes == 0 and raw.get("kind") != "rate":
            continue
        sample_id = _sample_id(raw)
        identity = _curve_identity(raw, sample_id, kind_key="rate_identity")
        boundary = str(raw.get("boundary") or "device_kernel")
        route, tier, protocol = raw.get("route"), raw.get("tier"), raw.get("protocol")
        split_style, regime = raw.get("split_style"), raw.get("regime")
        residency, env_fp_id = raw.get("residency"), raw.get("env_fingerprint_id")
        key = _canonical([identity, boundary, route, tier, protocol, split_style, regime, residency, env_fp_id])
        group = groups.setdefault(key, {
            "identity": identity, "boundary": boundary, "route": route, "tier": tier,
            "protocol": protocol, "split_style": split_style, "regime": regime,
            "residency": residency, "env_fingerprint_id": env_fp_id,
            "seen": {}, "samples": [], "explicit": False,
        })
        group["explicit"] = group["explicit"] or raw.get("kind") in {"rate", "fabric"}
        work = _positive(work_bytes, "work_bytes")
        duration_ms = _positive(raw["duration_ms"], "duration_ms")
        run_id = _run_id(raw, sample_id)
        repeat_index = _repeat_index(raw.get("repeat_index"))
        sample: _PacketRecord = {
            "work_bytes": work, "duration_ms": duration_ms,
            "run_id": run_id, "repeat_index": repeat_index,
            "source": _source(raw, sample_id, fabric=raw.get("kind") == "fabric"), "split": "train",
        }
        repeat_key = (run_id, repeat_index, work, raw.get("pair_index"))
        if repeat_key in group["seen"] and group["seen"][repeat_key] != duration_ms:
            raise PacketError(f"rate_repeat_conflict:{sample_id}")
        group["seen"][repeat_key] = duration_ms
        group["samples"].append(((work, run_id, repeat_index), sample))
    packets: list[_PacketRecord] = []
    conditions: list[_PacketRecord] = []
    skipped = 0
    for group in groups.values():
        if len({order[0] for order, _ in group["samples"]}) < 2:
            if group["explicit"]:
                raise PacketError("fit_rate_requires_two_distinct_training_work_sizes")
            skipped += 1
            continue
        packets.append({
            "samples": [sample for _, sample in sorted(group["samples"], key=_curve_sample_order)],
        })
        cond: _PacketRecord = {
            "identity": group["identity"], "boundary": group["boundary"], "route": group["route"],
            "tier": group["tier"], "protocol": group["protocol"], "split_style": group["split_style"],
        }
        for opt_name, value in (("regime", group["regime"]), ("residency", group["residency"]),
                                ("env_fingerprint_id", group["env_fingerprint_id"])):
            if value is not None:
                cond[opt_name] = value
        conditions.append(cond)
    return packets, conditions, skipped


_CalibrationSample: TypeAlias = tuple[tuple[str, int, str], _PacketRecord]


def _calibration_sample_order(entry: _CalibrationSample) -> tuple[str, int, str]:
    return entry[0]


def _calibrate_samples(receipts: Sequence[Mapping[str, _PacketValue]]) -> list[_PacketRecord]:
    samples: list[_CalibrationSample] = []
    seen: dict[tuple[str, int, str], float] = {}
    for raw in receipts:
        key = raw.get("key")
        if key is None or raw["split"] != "train":
            continue
        sample_id = _sample_id(raw)
        if not _is_mapping(key):
            raise PacketError(f"primitive_key_requires_mapping:{sample_id}")
        missing = [field for field in PRIMITIVE_KEY_FIELDS if key.get(field) is None]
        if missing:
            raise PacketError(f"primitive_key_missing:{','.join(missing)}")
        try:
            PrimitiveKey.from_mapping({name: plain_json_value(normalize_json(value)) for name, value in key.items()})
        except (TypeError, ValueError, KeyError) as error:
            raise PacketError(f"primitive_key_invalid:{sample_id}:{error}") from error
        sample_key = deepcopy(dict(key))
        duration_ms = _positive(raw["duration_ms"], "duration_ms")
        run_id = _run_id(raw, sample_id)
        repeat_index = _repeat_index(raw.get("repeat_index"))
        sample: _PacketRecord = {
            "key": sample_key, "duration_ms": duration_ms,
            "run_id": run_id, "repeat_index": repeat_index,
            "source": _source(raw, sample_id), "split": "train",
        }
        if set(sample) != {"key", "duration_ms", "run_id", "repeat_index", "source", "split"}:
            raise PacketError(f"calibrate_top_level_keys_invalid:{sample_id}")
        repeat_key = (run_id, repeat_index, _canonical(sample_key))
        if repeat_key in seen and seen[repeat_key] != duration_ms:
            raise PacketError(f"calibrate_repeat_conflict:{sample_id}")
        seen[repeat_key] = duration_ms
        samples.append((repeat_key, sample))
    samples.sort(key=_calibration_sample_order)
    return [sample for _, sample in samples]


def _prediction_rows(predictions: Iterable[Mapping[str, _PacketValue]]) -> list[tuple[str, _PacketRecord]]:
    rows: list[tuple[str, _PacketRecord]] = []
    for raw in predictions:
        if not isinstance(raw, Mapping):
            raise PacketError("accuracy_prediction_requires_mapping")
        point_id = str(raw.get("point_id") or raw.get("sample_id") or "")
        if not point_id:
            raise PacketError("accuracy_prediction_requires_point_id")
        identity = raw.get("identity")
        if not _is_mapping(identity):
            raise PacketError(f"accuracy_prediction_requires_identity:{point_id}")
        norm_identity = {**deepcopy(dict(identity)), "layout": _normalize_layout(identity.get("layout"))}
        missing = [
            field for field in IDENTITY_FIELDS
            if not norm_identity.get(field) or str(norm_identity.get(field)).strip() == "declared"
        ]
        if missing:
            raise PacketError(f"accuracy_prediction_identity_missing:{point_id}:{','.join(missing)}")
        if norm_identity["level"] not in ACCURACY_LEVELS:
            raise PacketError(f"accuracy_prediction_level_invalid:{point_id}")
        row: _PacketRecord = {
            "point_id": point_id, "identity": norm_identity,
            "duration_ms": _positive(raw["duration_ms"], "prediction_duration_ms"),
        }
        if "occurrences" in raw:
            row["occurrences"] = _positive_int(raw["occurrences"], "occurrences")
        rows.append((point_id, row))
    return rows


def _accuracy_packet(receipts: Sequence[Mapping[str, _PacketValue]], predictions: Sequence[Mapping[str, _PacketValue]],
                     training_ids: set[str]) -> _PacketRecord:
    observations: list[tuple[str, _PacketRecord]] = []
    for raw in receipts:
        if raw["split"] != "heldout":
            continue
        sample_id = _sample_id(raw)
        identity = raw.get("identity")
        if not _is_mapping(identity):
            raise PacketError(f"accuracy_observation_requires_full_identity:{sample_id}")
        identity = _accuracy_identity(raw, sample_id)
        sample: _PacketRecord = {
            "sample_id": sample_id, "identity": identity,
            "duration_ms": _positive(raw["duration_ms"], "observation_duration_ms"),
            "run_id": _run_id(raw, sample_id),
            "source": _source(raw, sample_id, fabric=raw.get("kind") == "fabric"),
            "split": "heldout",
        }
        if sample_id in training_ids:
            raise PacketError(f"accuracy_observation_reused_for_training:{sample_id}")
        observations.append((sample_id, sample))
    rows = _prediction_rows(predictions)
    if len({point_id for point_id, _ in rows}) != len(rows):
        raise PacketError("duplicate_accuracy_prediction_point")
    def row_id(row: tuple[str, _PacketRecord]) -> str:
        return row[0]

    packet: _PacketRecord = {
        "training_sample_ids": sorted(training_ids),
        "predictions": [row for _, row in sorted(rows, key=row_id)],
        "observations": [row for _, row in sorted(observations, key=row_id)],
    }
    assert_public_provenance(packet, "$.accuracy")
    return packet


def build_packets(receipts: Iterable[Mapping[str, _PacketValue]],
                  predictions: Sequence[Mapping[str, _PacketValue]] = ()) -> _PacketRecord:
    """Project one immutable receipt stream (v1 or v2) into the four CLI packet shapes."""
    raw_observations, receipt_count, rejected_unqualified, guarded_outcomes = _observations(receipts)
    observations = _dedupe(raw_observations)
    training_ids = {_sample_id(raw) for raw in observations if raw["split"] == "train"}
    matrix_count = sum(1 for raw in observations if raw["split"] == "matrix")
    service, skipped_service = _service_packets(observations)
    rate, rate_conditions, skipped_rate = _rate_packets(observations)
    calibrate = _calibrate_samples(observations)
    accuracy = _accuracy_packet(observations, predictions, training_ids)
    for packet in (*service, *rate, *calibrate):
        assert_public_provenance(packet, "$.packet")
    return {
        "fit-service": service, "fit-rate": rate, "calibrate": calibrate,
        "accuracy": accuracy, "rate_conditions": rate_conditions,
        "manifest": {
            "schema": SCHEMA, "receipts": receipt_count, "observations": len(observations),
            "matrix_observations": matrix_count,
            "rejected_unqualified_observations": rejected_unqualified,
            "guarded_case_outcomes": guarded_outcomes,
            "fit-service_conditions": len(service), "fit-rate_conditions": len(rate),
            "calibrate_samples": len(calibrate), "skipped_single_point_service_groups": skipped_service,
            "skipped_single_point_rate_groups": skipped_rate,
            "training_sample_ids": len(_packet_items(accuracy["training_sample_ids"])),
            "heldout_observations": len(_packet_items(accuracy["observations"])), "predictions": len(_packet_items(accuracy["predictions"])),
        },
    }


def _write_json(path: Path, payload: _PacketValue) -> None:
    path.write_text(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_packets(bundle: Mapping[str, _PacketValue], output: str | Path) -> _PacketRecord:
    """Write one condition per service/rate file and the three single packets."""
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    files, rate_files = [], []
    for name, packets in (("fit-service", _packet_items(bundle["fit-service"])),
                          ("fit-rate", _packet_items(bundle["fit-rate"]))):
        for index, packet in enumerate(packets):
            filename = f"{name}.json" if len(packets) == 1 else f"{name}.{index:03d}.json"
            _write_json(out_dir / filename, packet)
            files.append(filename)
            if name == "fit-rate":
                rate_files.append(filename)
    with (out_dir / CALIBRATE_NAME).open("w", encoding="utf-8") as stream:
        for sample in _packet_items(bundle["calibrate"]):
            stream.write(json.dumps(sample, sort_keys=True, allow_nan=False) + "\n")
    files.append(CALIBRATE_NAME)
    _write_json(out_dir / ACCURACY_NAME, bundle["accuracy"])
    files.append(ACCURACY_NAME)
    manifest_record = bundle["manifest"]
    assert _is_mapping(manifest_record)
    manifest: _PacketRecord = {
        **manifest_record, "files": files,
        "rate_conditions": dict(zip(rate_files, _packet_items(bundle.get("rate_conditions", [])), strict=True)),
    }
    _write_json(out_dir / MANIFEST_NAME, manifest)
    files.append(MANIFEST_NAME)
    return manifest


def _decode_predictions(text: str) -> _PacketValue:
    return plain_json_value(parse_json(text))


def _predictions(path: str | Path | None) -> list[_PacketRecord]:
    if path is None:
        return []
    value = _decode_predictions(Path(path).read_text(encoding="utf-8"))
    if _is_mapping(value):
        value = value.get("predictions", value.get("points", []))
    if not _is_array(value):
        raise PacketError("predictions_must_be_a_list_or_contain_a_predictions_list")
    return [_record(item) for item in value]


class _Arguments(argparse.Namespace):
    receipts: list[str]
    predictions: str | None
    out: Path


def main(argv: Sequence[str] | None = None, *, prog: str = "mindie-sim obs bench-packets") -> int:
    assert __doc__ is not None
    parser = argparse.ArgumentParser(prog=prog, description=__doc__.splitlines()[0])
    parser.add_argument("--receipts", nargs="+", required=True, help="One or more raw profiler/bench JSONL receipt files")
    parser.add_argument("--predictions", default=None, help="Frozen accuracy prediction JSON (list or predictions list)")
    parser.add_argument("--out", type=Path, required=True)
    args = _Arguments()
    parser.parse_args(argv, namespace=args)
    try:
        bundle = build_packets(iter_receipts(args.receipts), _predictions(args.predictions))
        manifest = write_packets(bundle, args.out)
    except TimeoutError:
        raise
    except (PacketError, ValueError, OSError, KeyError) as error:
        failure: dict[str, str] = {"status": "failed", "error": str(error)}
        print(json.dumps(failure), file=sys.stderr)
        return 2
    result: _PacketRecord = {"status": "ok", **manifest}
    print(json.dumps(result, sort_keys=True))
    return 0


__all__ = [
    "ACCURACY_NAME",
    "CALIBRATE_NAME",
    "CALIBRATED_FABRIC_PROFILE_SCHEMA",
    "FABRIC_SAMPLE_SCHEMA",
    "FABRIC_SUMMARY_SCHEMA",
    "FIT_RATE_NAME",
    "FIT_SERVICE_NAME",
    "MANIFEST_NAME",
    "MAX_FABRIC_PROFILE_BYTES",
    "OBSERVATION_V1_SCHEMA",
    "OBSERVATION_V2_SCHEMA",
    "PacketError",
    "SCHEMA",
    "VALID_CALIBRATED_FABRIC_STATUSES",
    "assert_public_provenance",
    "build_packets",
    "is_public_provenance",
    "iter_receipts",
    "load_calibrated_fabric_profile",
    "main",
    "write_packets",
]


if __name__ == "__main__":
    raise SystemExit(main())
