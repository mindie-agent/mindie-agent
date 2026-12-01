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
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
import hashlib
import ipaddress
import json
import math
from pathlib import Path
import re
import sys
from typing import Any
from urllib.parse import unquote, urlsplit

from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.prediction.program.primitives import PrimitiveKey
from mindie_agent.sim.reconciliation.ingest import observation_duration_us, observation_schema
from mindie_agent.sim.schema.bench_matrix import (
    BENCH_OBSERVATION_V2_SCHEMA,
    assert_no_forbidden_prediction_keys,
    resolve_fabric_collective_abi,
)
from mindie_agent.sim.schema.common import ModelingError

SCHEMA = "mindie-sim.bench-packets/1"
OBSERVATION_V1_SCHEMA = "mindie-bench-observation/1"
OBSERVATION_V2_SCHEMA = BENCH_OBSERVATION_V2_SCHEMA
FABRIC_SAMPLE_SCHEMA = "mindie-fabric-probe-sample/3"
FABRIC_SUMMARY_SCHEMA = "mindie-fabric-probe-samples/3"
FIT_SERVICE_NAME, FIT_RATE_NAME = "fit-service.json", "fit-rate.json"
CALIBRATE_NAME, ACCURACY_NAME, MANIFEST_NAME = "calibrate.jsonl", "accuracy.json", "manifest.json"
SERVICE_BOUNDARIES = frozenset({"resource_phase", "device_kernel"})
ACCURACY_LEVELS = frozenset({"operator", "subgraph", "model"})
IDENTITY_FIELDS = ("level", "boundary", "hardware", "implementation", "phase", "shape", "dtype", "layout", "execution")
PRIMITIVE_KEY_FIELDS = ("hardware", "implementation", "kernel", "dtype", "shape", "scope")
SENSITIVE_KEYS = frozenset({
    "host", "host_name", "hostname", "host_ip", "ip", "ip_address",
    "device_node", "device_path", "container", "container_id", "container_name",
    "image", "image_id", "image_locator", "ssh", "ssh_destination",
    "checkpoint", "checkpoint_path", "checkpoint_location",
})
HOME_MARKERS = ("$HOME", "${HOME}", "~/", "/home/", "/Users/", "/root/", "/Volumes/", "/mnt/", "\\Users\\")
DEVICE_MARKERS = ("/dev/davinci", "/dev/davinci_manager", "/dev/devmm_svm")
REGISTRY_MARKERS = ("docker" + ".io/", "swr" + ".cn-", "quay" + ".io/")
DIGEST_MARKER = "@sha" + "256:"
IPV4_RE = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
IPV6_RE = re.compile(r"(?<![\w:.])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?![\w:.])")
CAPTURE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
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
VERSION_DOTTED_KEYS = frozenset({
    "cann_version",
    "driver_version",
    "torch_version",
    "torch_npu_version",
    "triton_version",
    "profiler_version",
    "env_fingerprint_id",
    "cann_packages",
    "custom_op_libs",
})
SAMPLE_DIGEST_HEX_LEN = 20
IPV4_OCTET_MAX = 255
IPV6_ADDR_VERSION = 6
US_TO_MS_DIVISOR = 1000.0


class PacketError(ValueError):
    """A receipt, condition, or provenance fact that cannot be exported safely."""


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: Any, prefix: str = "") -> str:
    return prefix + hashlib.sha256(_canonical(value).encode()).hexdigest()[:SAMPLE_DIGEST_HEX_LEN]


def _scan_ip_literals(text: str, path: str, *, allow_version_dotted: bool = False) -> None:
    skip_v4 = allow_version_dotted and "://" not in text and "/" not in text and ":" not in text
    if not skip_v4:
        for match in IPV4_RE.findall(text):
            if all(0 <= int(part) <= IPV4_OCTET_MAX for part in match.split(".")):
                raise PacketError(f"private_provenance_ipv4:{path}")
    for match in IPV6_RE.findall(text):
        try:
            address = ipaddress.ip_address(match)
        except ValueError:
            continue
        if address.version == IPV6_ADDR_VERSION:
            raise PacketError(f"private_provenance_ipv6:{path}")


def _scan_uri(text: str, path: str) -> None:
    if "://" not in text:
        return
    parsed = urlsplit(text)
    if parsed.scheme != "capture":
        raise PacketError(f"provenance_requires_capture_uri:{path}:{parsed.scheme}")
    if (not parsed.netloc or not CAPTURE_ID_RE.match(parsed.netloc)
            or IPV4_RE.search(parsed.netloc) or ":" in parsed.netloc):
        raise PacketError(f"capture_uri_requires_opaque_id:{path}")


def _scan_string(text: str, path: str, *, allow_version_dotted: bool = False) -> None:
    cur = text
    while (nxt := unquote(cur)) != cur:
        cur = nxt
    lowered, raw = cur.lower(), text.lower()
    for marker in HOME_MARKERS:
        if marker in cur or marker in text:
            raise PacketError(f"private_provenance_home_path:{path}:{marker}")
    if cur == "/root" or cur.startswith("/root/"):
        raise PacketError(f"private_provenance_home_path:{path}:/root")
    for marker in DEVICE_MARKERS:
        if marker in cur or marker in text:
            raise PacketError(f"private_provenance_device_node:{path}:{marker}")
    if DIGEST_MARKER in lowered or DIGEST_MARKER in raw:
        raise PacketError(f"private_provenance_image_digest:{path}")
    for marker in REGISTRY_MARKERS:
        if marker in lowered or marker in raw:
            raise PacketError(f"private_provenance_registry:{path}:{marker}")
    _scan_ip_literals(cur, path, allow_version_dotted=allow_version_dotted)
    _scan_uri(cur, path)


def assert_public_provenance(value: Any, path: str = "$", *, allow_version_dotted: bool = False) -> Any:
    """Recursively reject private paths, hosts, devices, and image locators."""
    if isinstance(value, str):
        _scan_string(value, path, allow_version_dotted=allow_version_dotted)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            child_allow = allow_version_dotted
            if isinstance(key, str):
                _scan_string(key, f"{path}.<key>")
                low = key.lower()
                if low in SENSITIVE_KEYS and item not in (None, "", {}, []):
                    raise PacketError(f"private_provenance_sensitive_key:{path}.{key}")
                child_allow = allow_version_dotted or (low in VERSION_DOTTED_KEYS)
            assert_public_provenance(item, f"{path}.{key}", allow_version_dotted=child_allow)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            assert_public_provenance(item, f"{path}[{index}]", allow_version_dotted=allow_version_dotted)
    return value


def is_public_provenance(value: Any) -> bool:
    try:
        assert_public_provenance(value)
    except PacketError:
        return False
    return True


def _positive(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise PacketError(f"{name}_requires_positive_finite_number")
    return float(value)


def _positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise PacketError(f"{name}_requires_positive_integer")
    return value


def _repeat_index(value: Any) -> int:
    if value is None:
        return 0
    if type(value) is not int or value < 0:
        raise PacketError("repeat_index_requires_nonnegative_integer")
    return value


def _sample_id(raw: Mapping[str, Any]) -> str:
    explicit = raw.get("sample_id")
    if explicit is not None:
        assert_public_provenance(str(explicit), "$.sample_id")
        return str(explicit)
    return _digest({key: raw.get(key) for key in (
        "case_id", "run_id", "repeat_index", "trial", "rank", "arm", "timing_mode", "residency")}, "sample-")


def _source(raw: Mapping[str, Any], sample_id: str, *, fabric: bool = False) -> str:
    del fabric
    value = raw.get("source")
    if value is None or not str(value).strip():
        raise PacketError(f"observation_requires_explicit_source:{sample_id}")
    source = str(value).strip()
    if not source.startswith("capture://"):
        raise PacketError(f"observation_source_requires_capture_uri:{sample_id}:{source}")
    assert_public_provenance(source, "$.source")
    return source


def _run_id(raw: Mapping[str, Any], sample_id: str) -> str:
    run_id = raw.get("run_id")
    if run_id is None or not str(run_id).strip():
        return f"run-{sample_id}"
    assert_public_provenance(str(run_id), "$.run_id")
    return str(run_id)


def _normalize_layout(value: Any) -> str:
    text = str(value or "").strip()
    return "contiguous" if text in {"", "declared"} else text


def _is_matrix_observation(identity: Mapping[str, Any], raw: Mapping[str, Any] | None = None) -> bool:
    shape = identity.get("shape")
    impl = str(identity.get("implementation") or "").lower()
    res = str((raw or {}).get("resource") or "").lower()
    return (res == "cube" or "matmul" in impl or "gemm" in impl
            or (isinstance(shape, Mapping) and {"n", "k"} <= set(shape)))


def _validate_identity_fields(identity: Mapping[str, Any], sample_id: str,
                              raw: Mapping[str, Any] | None = None) -> dict[str, Any]:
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


def _normalize_v2_level(value: Any, raw: Mapping[str, Any]) -> Any:
    if observation_schema(raw) != OBSERVATION_V2_SCHEMA:
        return value
    return V2_LEVEL_ALIASES.get(str(value or "").strip(), value)


def _identity(raw: Mapping[str, Any], sample_id: str) -> dict[str, Any]:
    identity = raw.get("service_identity") or raw.get("identity")
    if isinstance(identity, Mapping):
        out = _validate_identity_fields(identity, sample_id, raw)
        if "level" in out:
            out["level"] = _normalize_v2_level(out["level"], raw)
        return out
    candidate = {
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


def _curve_identity(raw: Mapping[str, Any], sample_id: str, *, kind_key: str) -> dict[str, Any]:
    declared = raw.get(kind_key)
    identity = (_validate_identity_fields(declared, sample_id, raw)
                if isinstance(declared, Mapping) else _identity(raw, sample_id))
    shape = identity.get("shape")
    if isinstance(shape, Mapping):
        identity["shape"] = {key: value for key, value in shape.items() if key not in CURVE_SWEEP_KEYS}
    return identity


def _accuracy_identity(raw: Mapping[str, Any], sample_id: str) -> dict[str, Any]:
    identity = dict(raw.get("identity") or {})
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
        or (field == "execution" and isinstance(identity.get(field), Mapping)
            and str(identity[field].get("mode") or "").strip() == "declared")
    ]
    if missing:
        raise PacketError(f"accuracy_identity_missing:{sample_id}:{','.join(missing)}")
    if identity["level"] not in ACCURACY_LEVELS:
        raise PacketError(f"accuracy_level_invalid:{sample_id}:{identity['level']}")
    return deepcopy(dict(identity))


def _status(raw: Mapping[str, Any]) -> str:
    value = raw.get("status")
    if value is None:
        raise PacketError("observation_requires_explicit_status")
    status = str(value).strip().lower()
    if status not in OK_STATUSES:
        raise PacketError(f"observation_status_invalid:{status}")
    return status


def _split(raw: Mapping[str, Any]) -> str:
    value = raw.get("split")
    allowed = VALID_V2_SPLITS if raw.get("schema") == OBSERVATION_V2_SCHEMA else {"train", "heldout"}
    if value not in allowed:
        raise PacketError("observation_requires_explicit_split")
    return str(value)


def _assert_qualified(raw: Mapping[str, Any], sample_id: str) -> bool:
    if raw.get("validated") is False:
        raise PacketError(f"observation_validation_failed:{sample_id}")
    if raw.get("timing_mode") == "host_fallback":
        raise PacketError(f"observation_host_fallback_rejected:{sample_id}")
    if raw.get("saturated_qualified") is False and raw.get("qualified") is not False:
        raise PacketError(f"observation_saturated_unqualified:{sample_id}")
    if raw.get("cold_coverage_verified") is False and raw.get("qualified") is not False:
        raise PacketError(f"observation_cold_coverage_unverified:{sample_id}")
    if raw.get("qualified") is False or raw.get("timer_source") == "perf_counter_host_fallback":
        if raw.get("kind") in EXPLICIT_PACKET_KINDS:
            raise PacketError(f"observation_unqualified:{sample_id}")
        return False
    return True


def _is_control(raw: Mapping[str, Any]) -> bool:
    return (raw.get("record_type") in SKIP_RECORD_TYPES
            or raw.get("schema") == FABRIC_SUMMARY_SCHEMA
            or raw.get("kind") in SKIP_KINDS)


def _is_guarded_v2_outcome(raw: Mapping[str, Any]) -> bool:
    """Detect expected non-timed v2 ``case_outcome`` rows (e.g. ``abi_rejected``, ``over_budget``)."""
    if observation_schema(raw) != OBSERVATION_V2_SCHEMA:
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


def _validate_v2_envelope(raw: Mapping[str, Any], sample_id: str) -> None:
    if observation_schema(raw) != OBSERVATION_V2_SCHEMA:
        return
    rank = raw.get("rank")
    if rank is not None and (isinstance(rank, bool) or not isinstance(rank, int) or rank < 0):
        raise PacketError(f"observation_v2_rank_invalid:{sample_id}:{rank!r}")


def _observation(raw: Mapping[str, Any]) -> tuple[dict[str, Any] | None, str | None, bool]:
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
    if raw.get("kind") == "accuracy":
        _accuracy_identity(raw, sample_id)
    elif (not isinstance(raw.get("key"), Mapping)
          or raw.get("identity") is not None
          or raw.get("service_identity") is not None
          or raw.get("rate_identity") is not None):
        if raw.get("kind") == "rate" and isinstance(raw.get("rate_identity"), Mapping):
            _validate_identity_fields(raw["rate_identity"], sample_id)
        else:
            _identity(raw, sample_id)
    slim = {k: v for k, v in raw.items() if k not in BULKY_RAW_DROP_KEYS}
    slim["split"] = split
    if raw.get("duration_ms") is None and raw.get("duration_us") is not None:
        duration = observation_duration_us(raw)
        if duration is None:
            raise PacketError(f"observation_duration_invalid:{sample_id}")
        slim["duration_ms"] = duration / 1000
    return slim, None, False


def _fabric_hardware(raw: Mapping[str, Any]) -> str:
    nested = raw.get("identity") if isinstance(raw.get("identity"), Mapping) else {}
    return str(raw.get("hardware") or nested.get("hardware") or "").strip()


def _lookup_packaged_hccl_abi(op_name: str) -> str | None:
    """Consult packaged ``ProbedAbiRegistry`` HCCL entries without touching ``tools/``."""
    try:
        registry = default_abi_registry()
    except ModelingError:
        return None
    low = op_name.strip().lower().replace("_", "")
    for arch in ("A5", "A3", "A2"):
        for entry in registry.entries_for_arch(arch):
            if entry.backend_kind != "hccl_mc2":
                continue
            if low and (low in entry.abi_id.lower().replace("_", "")
                        or low in entry.symbol_or_kernel.lower().replace("_", "")):
                return entry.symbol_or_kernel
    return None


def _fabric_implementation(sample: Mapping[str, Any], nested: Mapping[str, Any], op_name: str) -> str:
    """Preserve certified upstream ABI on fabric samples or resolve via packaged ABI contracts."""
    for candidate in (nested.get("implementation"), sample.get("upstream_abi"), sample.get("implementation")):
        text = str(candidate or "").strip()
        if text and text != "declared" and text != op_name:
            return text
    try:
        return resolve_fabric_collective_abi(op_name)[1]
    except ModelingError:
        packaged = _lookup_packaged_hccl_abi(op_name)
        if packaged:
            return packaged
        return str(nested.get("implementation") or sample.get("implementation") or op_name)


def _fabric_reduced(raws: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], int, str | None]:
    groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    repeat_splits: dict[tuple[Any, ...], set[str]] = {}
    repeat_comm_ranks: dict[tuple[Any, ...], set[int]] = {}
    rejected_count, last_unqualified = 0, None
    for raw in raws:
        if raw.get("validated") is not True:
            raise PacketError("fabric_sample_validation_failed")
        if raw.get("timing_mode") == "host_fallback":
            raise PacketError("fabric_sample_host_fallback_rejected")
        if raw.get("device_completion_us") is None:
            raise PacketError("fabric_sample_missing_device_completion_us")
        group_ranks = tuple(int(rank) for rank in (raw.get("group_ranks") or ()))
        pair = tuple(int(rank) for rank in (raw.get("pair") or ()))
        size = int(raw.get("bytes") or 0)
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
        if (raw.get("qualified") is False
                or (raw.get("timing_mode") == "stream_saturated" and raw.get("saturated_qualified") is not True)):
            rejected_count += 1
            last_unqualified = str(raw.get("run_id") or "fabric")
            continue
        key = (*tuple(raw.get(name) for name in FABRIC_GROUP_FIELDS), group_ranks, pair)
        repeat_key = (*tuple(raw.get(name) for name in FABRIC_GROUP_FIELDS if name != "pair_index"), group_ranks)
        group = groups.setdefault(key, {"rows": [], "ranks": set(), "group_ranks": set(), "pair": pair, "sample": raw, "repeat_key": repeat_key})
        group["rows"].append(raw)
        if raw.get("rank") is not None:
            rk = int(raw["rank"])
            group["ranks"].add(rk)
            repeat_comm_ranks.setdefault(repeat_key, set()).add(rk)
        group["group_ranks"].update(group_ranks)
    reduced = []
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
        size = int(key[4])
        duration = max(float(row["device_completion_us"]) for row in group["rows"]) / US_TO_MS_DIVISOR
        row_splits = {str(row["split"]) for row in group["rows"]}
        if len(row_splits) != 1:
            raise PacketError(f"conflicting_fabric_repeat_splits:{key}")
        hardwares = {_fabric_hardware(row) for row in group["rows"]}
        if len(hardwares) != 1 or not (hardware := next(iter(hardwares))) or hardware == "declared":
            raise PacketError("fabric_sample_requires_consistent_hardware")
        nested = sample.get("identity") if isinstance(sample.get("identity"), Mapping) else {}
        raw_layout = sample.get("layout") if sample.get("layout") is not None else nested.get("layout")
        if str(raw_layout or "").strip() == "declared":
            raise PacketError("fabric_sample_declared_layout_rejected")
        execution = (deepcopy(dict(nested["execution"])) if isinstance(nested.get("execution"), Mapping) else {"mode": "eager"})
        sample_id = _digest({"fabric": [list(item) if isinstance(item, tuple) else item for item in key]}, "fabric-")
        rate_identity = {
            "level": "operator", "boundary": str(nested.get("boundary") or "device_kernel"), "hardware": hardware,
            "implementation": _fabric_implementation(sample, nested, str(key[2])), "phase": "fabric",
            "shape": {"group_size": int(key[3] or 0)}, "dtype": str(sample.get("dtype") or nested.get("dtype") or "fp32"),
            "layout": _normalize_layout(raw_layout), "execution": execution,
        }
        split = next(iter(row_splits))
        reduced.append({
            "kind": "fabric", "record_type": "observation", "sample_id": sample_id,
            "run_id": sample.get("run_id"), "repeat_index": _repeat_index(sample.get("repeat_index")),
            "case_id": f"fabric:{key[2]}:{key[3]}:{size}:{key[6]}:{key[8]}",
            "work_bytes": size, "duration_ms": duration,
            "source": _source(sample, sample_id, fabric=True), "status": "ok", "split": split,
            "route": sample.get("route"), "tier": key[1], "protocol": key[5],
            "split_style": key[8], "regime": key[6],
            **({"pair_index": key[11]} if group["pair"] else {}),
            "identity": {**rate_identity, "shape": {**rate_identity["shape"], "bytes": size}},
            "rate_identity": rate_identity,
        })
    return reduced, rejected_count, last_unqualified


def _observations(records: Iterable[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], int, int, int]:
    fabric, plain, count, rejected, guarded_outcomes, last_unqualified = [], [], 0, 0, 0, None
    for index, item in enumerate(records):
        raw = dict(item)
        count += 1
        assert_public_provenance(raw, f"$[{index}]")
        try:
            assert_no_forbidden_prediction_keys(raw, f"$[{index}]")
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


def _dedupe(observations: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    unique, seen = [], {}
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


def iter_receipts(paths: Sequence[str | Path]) -> Iterable[dict[str, Any]]:
    """Stream non-empty JSONL object lines; reject arrays and blank objects."""
    for path in paths:
        with Path(path).open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise PacketError(f"receipt_json_invalid:{path}:{line_number}") from error
                if not isinstance(record, Mapping):
                    raise PacketError(f"receipt_requires_object:{path}:{line_number}")
                yield dict(record)


def _service_packets(receipts: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    groups: dict[str, dict[str, Any]] = {}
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
        sample = {
            "work": _positive(raw["work"], "work"),
            "duration_ms": _positive(raw["duration_ms"], "duration_ms"),
            "run_id": _run_id(raw, sample_id), "repeat_index": _repeat_index(raw.get("repeat_index")),
            "source": _source(raw, sample_id), "split": "train",
        }
        repeat_key = (sample["run_id"], sample["repeat_index"], sample["work"])
        if repeat_key in group["seen"] and group["seen"][repeat_key] != sample["duration_ms"]:
            raise PacketError(f"service_repeat_conflict:{sample_id}")
        group["seen"][repeat_key] = sample["duration_ms"]
        group["samples"].append(sample)
    packets, skipped = [], 0
    for group in groups.values():
        if len({sample["work"] for sample in group["samples"]}) < 2:
            if group["explicit"]:
                raise PacketError("fit_service_requires_two_distinct_training_work_values")
            skipped += 1
            continue
        provenance: dict[str, Any] = {"source_kind": "mindie-profiler.bench", "export": "fit-service/1"}
        if group["residency"] is not None:
            provenance["residency"] = group["residency"]
        if group["env_fingerprint_id"] is not None:
            provenance["env_fingerprint_id"] = group["env_fingerprint_id"]
        packets.append({
            "resource": group["resource"], "work_unit": group["work_unit"],
            "identity": group["identity"], "boundary": group["boundary"],
            "active_units": group["active_units"],
            "provenance": provenance,
            "samples": sorted(group["samples"], key=lambda s: (s["work"], s["run_id"], s["repeat_index"])),
        })
    return packets, skipped


def _rate_packets(receipts: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    groups: dict[str, dict[str, Any]] = {}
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
        sample = {
            "work_bytes": _positive(work_bytes, "work_bytes"),
            "duration_ms": _positive(raw["duration_ms"], "duration_ms"),
            "run_id": _run_id(raw, sample_id), "repeat_index": _repeat_index(raw.get("repeat_index")),
            "source": _source(raw, sample_id, fabric=raw.get("kind") == "fabric"), "split": "train",
        }
        repeat_key = (sample["run_id"], sample["repeat_index"], sample["work_bytes"], raw.get("pair_index"))
        if repeat_key in group["seen"] and group["seen"][repeat_key] != sample["duration_ms"]:
            raise PacketError(f"rate_repeat_conflict:{sample_id}")
        group["seen"][repeat_key] = sample["duration_ms"]
        group["samples"].append(sample)
    packets, conditions, skipped = [], [], 0
    for group in groups.values():
        if len({sample["work_bytes"] for sample in group["samples"]}) < 2:
            if group["explicit"]:
                raise PacketError("fit_rate_requires_two_distinct_training_work_sizes")
            skipped += 1
            continue
        packets.append({
            "samples": sorted(group["samples"], key=lambda s: (s["work_bytes"], s["run_id"], s["repeat_index"])),
        })
        cond = {name: group[name] for name in ("identity", "boundary", "route", "tier", "protocol", "split_style")}
        for opt_name in ("regime", "residency", "env_fingerprint_id"):
            if group[opt_name] is not None:
                cond[opt_name] = group[opt_name]
        conditions.append(cond)
    return packets, conditions, skipped


def _calibrate_samples(receipts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    samples, seen = [], {}
    for raw in receipts:
        key = raw.get("key")
        if key is None or raw["split"] != "train":
            continue
        sample_id = _sample_id(raw)
        if not isinstance(key, Mapping):
            raise PacketError(f"primitive_key_requires_mapping:{sample_id}")
        missing = [field for field in PRIMITIVE_KEY_FIELDS if key.get(field) is None]
        if missing:
            raise PacketError(f"primitive_key_missing:{','.join(missing)}")
        try:
            PrimitiveKey.from_mapping(key)
        except (TypeError, ValueError, KeyError, AttributeError) as error:
            raise PacketError(f"primitive_key_invalid:{sample_id}:{error}") from error
        sample = {
            "key": deepcopy(dict(key)),
            "duration_ms": _positive(raw["duration_ms"], "duration_ms"),
            "run_id": _run_id(raw, sample_id), "repeat_index": _repeat_index(raw.get("repeat_index")),
            "source": _source(raw, sample_id), "split": "train",
        }
        if set(sample) != {"key", "duration_ms", "run_id", "repeat_index", "source", "split"}:
            raise PacketError(f"calibrate_top_level_keys_invalid:{sample_id}")
        repeat_key = (_canonical(sample["key"]), sample["run_id"], sample["repeat_index"])
        if repeat_key in seen and seen[repeat_key] != sample["duration_ms"]:
            raise PacketError(f"calibrate_repeat_conflict:{sample_id}")
        seen[repeat_key] = sample["duration_ms"]
        samples.append(sample)
    return sorted(samples, key=lambda s: (s["run_id"], s["repeat_index"], _canonical(s["key"])))


def _prediction_rows(predictions: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for raw in predictions:
        if not isinstance(raw, Mapping):
            raise PacketError("accuracy_prediction_requires_mapping")
        point_id = str(raw.get("point_id") or raw.get("sample_id") or "")
        if not point_id:
            raise PacketError("accuracy_prediction_requires_point_id")
        identity = raw.get("identity")
        if not isinstance(identity, Mapping):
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
        row: dict[str, Any] = {
            "point_id": point_id, "identity": norm_identity,
            "duration_ms": _positive(raw["duration_ms"], "prediction_duration_ms"),
        }
        if "occurrences" in raw:
            row["occurrences"] = _positive_int(raw["occurrences"], "occurrences")
        rows.append(row)
    return rows


def _accuracy_packet(receipts: Sequence[Mapping[str, Any]], predictions: Sequence[Mapping[str, Any]],
                     training_ids: set[str]) -> dict[str, Any]:
    observations = []
    for raw in receipts:
        if raw["split"] != "heldout":
            continue
        sample_id = _sample_id(raw)
        identity = raw.get("identity")
        if not isinstance(identity, Mapping):
            raise PacketError(f"accuracy_observation_requires_full_identity:{sample_id}")
        identity = _accuracy_identity(raw, sample_id)
        sample = {
            "sample_id": sample_id, "identity": identity,
            "duration_ms": _positive(raw["duration_ms"], "observation_duration_ms"),
            "run_id": _run_id(raw, sample_id),
            "source": _source(raw, sample_id, fabric=raw.get("kind") == "fabric"),
            "split": "heldout",
        }
        if sample_id in training_ids:
            raise PacketError(f"accuracy_observation_reused_for_training:{sample_id}")
        observations.append(sample)
    rows = _prediction_rows(predictions)
    if len({row["point_id"] for row in rows}) != len(rows):
        raise PacketError("duplicate_accuracy_prediction_point")
    packet = {
        "training_sample_ids": sorted(training_ids),
        "predictions": sorted(rows, key=lambda row: row["point_id"]),
        "observations": sorted(observations, key=lambda row: row["sample_id"]),
    }
    assert_public_provenance(packet, "$.accuracy")
    return packet


def build_packets(receipts: Iterable[Mapping[str, Any]],
                  predictions: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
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
            "training_sample_ids": len(accuracy["training_sample_ids"]),
            "heldout_observations": len(accuracy["observations"]), "predictions": len(accuracy["predictions"]),
        },
    }


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_packets(bundle: Mapping[str, Any], output: str | Path) -> dict[str, Any]:
    """Write one condition per service/rate file and the three single packets."""
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    files, rate_files = [], []
    for name, packets in (("fit-service", bundle["fit-service"]), ("fit-rate", bundle["fit-rate"])):
        for index, packet in enumerate(packets):
            filename = f"{name}.json" if len(packets) == 1 else f"{name}.{index:03d}.json"
            _write_json(out_dir / filename, packet)
            files.append(filename)
            if name == "fit-rate":
                rate_files.append(filename)
    with (out_dir / CALIBRATE_NAME).open("w", encoding="utf-8") as stream:
        for sample in bundle["calibrate"]:
            stream.write(json.dumps(sample, sort_keys=True, allow_nan=False) + "\n")
    files.append(CALIBRATE_NAME)
    _write_json(out_dir / ACCURACY_NAME, bundle["accuracy"])
    files.append(ACCURACY_NAME)
    manifest = {
        **bundle["manifest"], "files": files,
        "rate_conditions": dict(zip(rate_files, bundle.get("rate_conditions", []))),
    }
    _write_json(out_dir / MANIFEST_NAME, manifest)
    files.append(MANIFEST_NAME)
    return manifest


def _predictions(path: str | Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(value, Mapping):
        value = value.get("predictions", value.get("points", []))
    if not isinstance(value, list):
        raise PacketError("predictions_must_be_a_list_or_contain_a_predictions_list")
    return [dict(item) for item in value]


def main(argv: Sequence[str] | None = None, *, prog: str = "mindie-sim obs bench-packets") -> int:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__.splitlines()[0])
    parser.add_argument("--receipts", nargs="+", required=True, help="One or more raw profiler/bench JSONL receipt files")
    parser.add_argument("--predictions", default=None, help="Frozen accuracy prediction JSON (list or predictions list)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        bundle = build_packets(iter_receipts(args.receipts), _predictions(args.predictions))
        manifest = write_packets(bundle, args.out)
    except TimeoutError:
        raise
    except (PacketError, ValueError, OSError, KeyError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}), file=sys.stderr)
        return 2
    print(json.dumps({"status": "ok", **manifest}, sort_keys=True))
    return 0


__all__ = [
    "ACCURACY_NAME",
    "CALIBRATE_NAME",
    "FABRIC_SAMPLE_SCHEMA",
    "FABRIC_SUMMARY_SCHEMA",
    "FIT_RATE_NAME",
    "FIT_SERVICE_NAME",
    "MANIFEST_NAME",
    "OBSERVATION_V1_SCHEMA",
    "OBSERVATION_V2_SCHEMA",
    "PacketError",
    "SCHEMA",
    "assert_public_provenance",
    "build_packets",
    "is_public_provenance",
    "iter_receipts",
    "main",
    "write_packets",
]


if __name__ == "__main__":
    raise SystemExit(main())
