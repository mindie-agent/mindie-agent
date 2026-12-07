# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Cohesive native operator observation, request normalization, and T12 prediction bridge.

[Role]
  Consolidate ``kernel_details.csv`` source selection, timing-free native
  prediction request projection, ordered-slot / QBMM invocation lowering, and
  canonical ``mindie_sim.simulate_native_call`` execution into one cohesive
  module (replacing the legacy ``sim_bridge_{case,native_obs,predict}`` shards).
[Invariants]
  * Pure CPU at import time (``DEV-ZERO-CTX``); imports ``mindie_sim`` lazily
    only inside execution helpers.
  * Observed durations never enter timing-free prediction requests or
    invocations; any timing key leak fails closed.
  * Preserves deterministic schemas, explicit ``Missing`` / ``None`` semantics,
    source provenance, and condition conflict reporting with zero hidden state.
  * Every ``except OSError:`` / broad exception boundary propagates
    ``TimeoutError``.
[Timeouts & Locks]
  Inherits caller query/scan budgets; acquires no module-level locks.
[Side-Effect Policy]
  Pure in-memory transforms and bounded read-only source discovery; callers own
  any persisted files.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from ...contracts.digest import canonical_bytes, canonical_sha256
from ..abi.native_abi_model import NativeOpSpec, build_plan
from ..sources import _dfx_trace
from ..sources.assets import profile_section
from ..sources.events import Event, ProfilerError, ProfilerUsageError
from ..sources.normalized import KernelRow
from .sim_bridge_catalog import _resolve_hw_spec
from .sim_bridge_observed import NATIVE_REQUEST_SCHEMA, _native_timing_path

if TYPE_CHECKING:
    from ...contracts.abi_invocation import AbiInvocationSpec


@runtime_checkable
class _SupportsToDict(Protocol):
    def to_dict(self) -> Mapping[str, Any]: ...


@runtime_checkable
class _InvocationResult(Protocol):
    @property
    def invocation(self) -> Any: ...


@runtime_checkable
class _T12Projection(_InvocationResult, Protocol):
    @property
    def program(self) -> Any: ...

    @property
    def binding(self) -> object: ...

    @property
    def spec(self) -> Any: ...


@runtime_checkable
class _ExecutionCase(Protocol):
    @property
    def case(self) -> Any: ...


@runtime_checkable
class _EnvironmentFactory(Protocol):
    def from_hardware(self, machine: Any, *, runtime: Any) -> Any: ...


@runtime_checkable
class _MachineContext(Protocol):
    @property
    def machine(self) -> Any: ...


@runtime_checkable
class _HardwareKey(Protocol):
    @property
    def hardware_key(self) -> str: ...


@dataclass(frozen=True, slots=True)
class _DictBinding:
    payload: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return dict(self.payload)


@dataclass(frozen=True, slots=True)
class _CanonicalSimResult:
    status: str
    reasons: list[str]
    binding_bound: bool
    invocation: Mapping[str, Any]
    program: Mapping[str, Any]
    binding: _DictBinding
    environment: Mapping[str, Any]
    spec: Mapping[str, Any]
    prediction: Mapping[str, Any]
    payload: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return dict(self.payload)


_ABI_STAT_OUTPUT_SLOTS: dict[str, str] = {
    "rstd": "fp32",
    "softmax_lse": "fp32",
    "dyn_quant_scale_out": "fp32",
}

_MEASURED_SUPPLY_CFG = profile_section("measured_supply")
_QBMM_INPUT_SLOTS = int(_MEASURED_SUPPLY_CFG["matrix_input_slots"])
_FRACTAL_NZ_RANK = _QBMM_INPUT_SLOTS
_MXFP8_GROUP_SIZE = int(_MEASURED_SUPPLY_CFG["nz_tile_mx"])

_NATIVE_EXECUTION_CORES = {
    "AI_CORE",
    "AI_VECTOR_CORE",
    "MIX_AIC",
    "MIX_AIV",
    "AI_CPU",
    "AICPU",
    "COMMUNICATION",
    "HCCL",
}

_T12_CONDITION_KEYS = {
    "variant",
    "owner",
    "members",
    "layer",
    "sequence_rows",
    "sequence_ranks",
    "phase",
}

_DTYPE_STORAGE_ALIASES = {"uint8": "fp8_e8m0"}

_CAPTURE_ABI_FIELDS = (
    "op_type", "name", "task_type",
    "input_shapes", "input_dtypes", "input_formats",
    "output_shapes", "output_dtypes", "output_formats",
)


# ---------------------------------------------------------------------------
# Capture selection & timing-free request projection
# ---------------------------------------------------------------------------

def _native_capture_selection(
    value: str | Path, *, rank: str | None
) -> tuple[Path, dict[str, Any]]:
    """Select one ``kernel_details`` CSV without hiding sibling-rank facts.

    Directory inputs consume CLOCK's inventory (the same bounded source/capture
    relation as T03), retain every rank candidate and read error, then require
    one unambiguous ``kernel_details`` source.  A sibling rank with only
    ``op_summary``/``task_time`` is a native-source gap, not silently omitted.
    """
    path = Path(value).expanduser().resolve()
    if path.is_file():
        if path.suffix.lower() not in {".csv", ".gz"}:
            raise ProfilerUsageError(
                f"native observations require a kernel_details CSV; got {path.name}"
            )
        return path, {
            "kind": "explicit_file",
            "path": str(path),
            "selected_path": str(path),
            "rank_count": 1,
            "selected_rank": None,
            "selected_rank_index": None,
            "ranks": [],
        }
    if not path.is_dir():
        raise ProfilerUsageError(f"native observation input does not exist: {path}")
    from ..analyze.inventory import inventory_profile

    try:
        inventory = inventory_profile(path)
    except ProfilerError as exc:
        raise ProfilerUsageError(
            f"native observations: inventory discovery failed for {path}: {exc}"
        ) from exc
    ranks = list(inventory.get("ranks") or ())
    facts = []
    for item in ranks:
        files = [
            file
            for file in item.get("files") or ()
            if str(file.get("basename") or "").lower()
            in {"kernel_details.csv", "kernel_details.csv.gz"}
        ]
        facts.append({
            "rank_id": item.get("rank_id"),
            "rank_index": item.get("rank_index"),
            "rank_dir": item.get("rank_dir"),
            "kernel_details": [str(file.get("path")) for file in files],
            "csv_candidates": list(item.get("csv_candidates") or ()),
            "selected_csv": list(item.get("selected_csv") or ()),
            "db_candidates": list(item.get("db_candidates") or ()),
            "trace_candidates": list(item.get("trace_candidates") or ()),
            "limitations": list(item.get("limitations") or ()),
            "files": [
                dict(file) for file in (item.get("files") or ()) if isinstance(file, Mapping)
            ],
        })
    discovery = {
        "kind": "clock_inventory",
        "root": str(path),
        "rank_count": len(ranks),
        "ranks": facts,
        "source_identity": inventory.get("capture_ids"),
        "selected_rank": rank,
        "selected_path": None,
        "sibling_rank_gaps": [
            {
                "rank_id": item.get("rank_id"),
                "reason": "no_kernel_details_csv",
                "rank_dir": item.get("rank_dir"),
                "csv_candidates": item.get("csv_candidates"),
                "limitations": item.get("limitations"),
            }
            for item in facts
            if not item.get("kernel_details")
        ],
    }
    wanted = str(rank) if rank is not None else None

    def matches(item: Mapping[str, Any]) -> bool:
        return (
            str(item.get("rank_id")) == wanted
            or str(item.get("rank_index")) == wanted
            or str(item.get("rank_id") or "").rsplit("_", 1)[-1] == wanted
            or Path(str(item.get("rank_dir") or "")).name == f"rank_{wanted}"
        )

    chosen = [item for item in facts if matches(item)] if wanted is not None else facts
    if wanted is not None and not chosen:
        raise ProfilerUsageError(
            "native observations: requested rank not found in inventory; available="
            + ",".join(str(item.get("rank_id")) for item in facts)
        )
    available = [item for item in chosen if item["kernel_details"]]
    missing = [item for item in chosen if not item["kernel_details"]]
    if not available:
        raise ProfilerUsageError(
            "native observations: no kernel_details.csv for requested rank scope; available="
            + ",".join(str(item.get("rank_id")) for item in facts)
        )
    if missing:
        raise ProfilerUsageError(
            "native observations: sibling rank has no kernel_details source; missing="
            + ",".join(str(item.get("rank_id")) for item in missing)
            + "; candidates="
            + json.dumps(discovery["ranks"], sort_keys=True)
        )
    if len(available) > 1:
        available_ids = [str(item["rank_id"]) for item in available]
        raise ProfilerUsageError(
            "native observations: multiple ranks have kernel_details.csv; "
            f"pass --rank {available_ids[0]}; available={','.join(available_ids)}"
        )
    candidates = available[0]["kernel_details"]
    if len(candidates) != 1:
        raise ProfilerUsageError(
            "native observations: rank has multiple kernel_details.csv candidates; "
            "pass the explicit file: " + ", ".join(candidates)
        )
    discovery["selected_rank"] = available[0]["rank_id"]
    discovery["selected_rank_index"] = available[0]["rank_index"]
    discovery["selected_path"] = candidates[0]
    return Path(candidates[0]), discovery


def _native_operator_identity(row: KernelRow, event: Event) -> tuple[str | None, str | None]:
    """Separate a captured Type from an execution-core fallback.

    The CSV adapter uses ``Type or Accelerator Core``.  Treating that fallback
    as a native operator would invent an ABI identity from the execution engine.
    """
    kind = row.kind.strip()
    core = (row.core or event.core).strip()
    if not kind:
        return None, "native_type_missing"
    if kind.upper() in _NATIVE_EXECUTION_CORES:
        return None, "native_type_missing_used_execution_core"
    if core and kind.upper() == core.upper() and core.upper() in _NATIVE_EXECUTION_CORES:
        return None, "native_type_missing_used_execution_core"
    return kind, None


def _native_conditions(
    conditions: Mapping[str, Any] | None,
    *,
    hardware: str | None,
    phase: str | None,
    model: str | None,
    quant: str | None,
    deployment_image_id: str | None,
    execution: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, list[str]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge declared conditions and explicit arguments without losing sources."""
    result: dict[str, Any] = {}
    sources: dict[str, list[str]] = {}
    conflicts: list[dict[str, Any]] = []
    if conditions is not None:
        if not isinstance(conditions, Mapping):
            raise ProfilerUsageError("native conditions must be a mapping")
        for key, value in conditions.items():
            result[str(key)] = value
            sources[str(key)] = ["export.conditions"]
    explicit = {
        "hardware": hardware,
        "phase": phase,
        "model": model,
        "quant": quant,
        "deployment_image_id": deployment_image_id,
    }
    for key, value in explicit.items():
        if value is None or not str(value).strip():
            continue
        value = str(value).strip()
        if key in result and canonical_bytes(result[key]) != canonical_bytes(value):
            conflicts.append({
                "field": key,
                "values": [result[key], value],
                "sources": [*sources.get(key, ()), f"export.argument.{key}"],
            })
        result[key] = value
        sources[key] = [f"export.argument.{key}"]
    if execution is not None:
        if not isinstance(execution, Mapping):
            raise ProfilerUsageError("native execution conditions must be a mapping")
        execution = dict(execution)
        if "execution" in result and canonical_bytes(result["execution"]) != canonical_bytes(
            execution
        ):
            conflicts.append({
                "field": "execution",
                "values": [result["execution"], execution],
                "sources": [*sources.get("execution", ()), "export.argument.execution"],
            })
        result["execution"] = execution
        sources["execution"] = ["export.argument.execution"]
    found = _native_timing_path(result, "conditions")
    if found:
        raise ProfilerUsageError(f"native conditions must not contain target timing: {found}")
    try:
        canonical_bytes(result)
    except (TypeError, ValueError) as exc:
        raise ProfilerUsageError(f"native conditions are not JSON-canonical: {exc}") from exc
    gaps = [
        {"field": field_name, "reason": "not_declared"}
        for field_name in ("hardware",)
        if field_name not in result
        or not isinstance(result.get(field_name), str)
        or not result[field_name].strip()
    ]
    return result, sources, gaps, conflicts


def _native_request_identity(
    boundary: Mapping[str, Any],
    abi: Mapping[str, Any],
    conditions: Mapping[str, Any],
    occurrence: Mapping[str, Any],
    clock: Mapping[str, Any],
    window_id: str | None,
    *,
    condition_gaps: Sequence[Mapping[str, Any]] = (),
    condition_conflicts: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    del condition_gaps, condition_conflicts
    fusion = boundary.get("fusion") if isinstance(boundary.get("fusion"), Mapping) else {}
    return {
        "schema": "mindie-profiler-native-request-identity/1",
        "boundary": {
            "kind": boundary.get("kind"),
            "native_operator": boundary.get("native_operator"),
            "scope": boundary.get("scope"),
            "expansion": boundary.get("expansion"),
            "fusion_members": list(fusion.get("members", ())),
        },
        "native_abi_sha256": abi.get("digest"),
        "conditions": dict(conditions),
        "rank": occurrence.get("rank"),
        "stream": occurrence.get("stream_id"),
        "device": occurrence.get("device_id"),
        "clock_domain": clock.get("domain"),
        "window_id": window_id,
    }


def _native_row_abi_deriver() -> Callable[..., AbiInvocationSpec]:
    """Resolve the canonical ABI row enrichment adapter."""
    from ..abi.abi_enrichment import derive_row_abi_invocation

    return derive_row_abi_invocation


def _native_observation_abi_row(observation: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Recover captured ABI facts from a row or a legacy ordered-slot observation."""
    row = observation.get("row")
    if isinstance(row, Mapping):
        return row
    if any(field in observation for field in _CAPTURE_ABI_FIELDS):
        return observation
    abi = observation.get("abi")
    if not isinstance(abi, Mapping) or not (abi.get("inputs") or abi.get("outputs")):
        return None
    boundary = observation.get("boundary") or {}
    facts = {
        "op_type": boundary.get("native_operator") or abi.get("native_operator"),
        "name": boundary.get("raw_kernel_name"),
        "task_type": boundary.get("raw_task_type"),
    }
    for direction in ("input", "output"):
        slots = abi.get(f"{direction}s") or ()
        if not isinstance(slots, (tuple, list)) or not all(
            isinstance(slot, Mapping) for slot in slots
        ):
            return None
        facts[f"{direction}_shapes"] = [
            {
                "shape": None if slot.get("quality") == "undefined" else slot.get("shape"),
                "dtype": slot.get("dtype_raw", slot.get("dtype")),
                "format": slot.get("layout_raw", slot.get("layout", slot.get("format"))),
            }
            for slot in slots
        ]
    return facts


def native_prediction_requests(
    source: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Project observations into timing-free requests for an independent native entry."""
    observations = (
        list(source.get("observations", ())) if isinstance(source, Mapping) else list(source)
    )
    requests, seen = [], {}
    derive_row_abi_invocation = None
    grids: dict[str, set[int]] = {}
    for observation in observations:
        if not isinstance(observation, Mapping):
            continue
        request_id = observation.get("request_id")
        block = (observation.get("evidence") or {}).get("block_num")
        try:
            block = int(block)
        except (TypeError, ValueError):
            continue
        if isinstance(request_id, str) and request_id and block > 0:
            grids.setdefault(request_id, set()).add(block)
    for observation in observations:
        if not isinstance(observation, Mapping):
            raise ProfilerUsageError("native observation must be a mapping")
        request_id = observation.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise ProfilerUsageError("native observation has no request_id")
        conditions = dict(observation.get("conditions") or {})
        condition_sources = dict(observation.get("condition_sources") or {})
        declared_grids = grids.get(request_id) or set()
        if len(declared_grids) == 1 and "block_num" not in conditions:
            conditions["block_num"] = next(iter(declared_grids))
            condition_sources["block_num"] = ["observation.evidence.block_num"]
        request = {
            "schema": "mindie-profiler-native-prediction-request/1",
            "request_id": request_id,
            "boundary": dict(observation.get("boundary") or {}),
            "abi": dict(observation.get("abi") or {}),
            "conditions": conditions,
            "condition_sources": condition_sources,
            "condition_gaps": list(observation.get("condition_gaps") or ()),
            "condition_conflicts": list(observation.get("condition_conflicts") or ()),
            "occurrence": {
                key: (observation.get("occurrence") or {}).get(key)
                for key in ("rank", "device_id", "stream_id")
            },
            "clock": dict(observation.get("clock") or {}),
            "window_id": (observation.get("timing") or {}).get("window_id"),
        }
        abi_invocation = observation.get("abi_invocation")
        if abi_invocation is None:
            row = _native_observation_abi_row(observation)
            if row is not None:
                if derive_row_abi_invocation is None:
                    derive_row_abi_invocation = _native_row_abi_deriver()
                abi_invocation = derive_row_abi_invocation(
                    row, source_origin="captured_csv",
                ).to_compact_dict()
        if abi_invocation is not None:
            if not isinstance(abi_invocation, Mapping):
                raise ProfilerUsageError("native observation abi_invocation must be a mapping")
            request["abi_invocation"] = dict(abi_invocation)
        found = _native_timing_path(request, "request")
        if found:
            raise ProfilerUsageError(
                f"native prediction request would leak target timing: {found}"
            )
        payload = canonical_bytes(request)
        if request_id not in seen:
            seen[request_id] = payload
            requests.append(request)
        elif seen[request_id] != payload:
            raise ProfilerUsageError(f"conflicting native request identity: {request_id}")
    report = {
        "schema": NATIVE_REQUEST_SCHEMA,
        "requests": requests,
        "counts": {"requests": len(requests), "observations": len(observations)},
        "excluded_fields": [
            "timing.duration_ms",
            "timing.duration_ns",
            "occurrence.start_ns",
            "occurrence.end_ns",
            "occurrence.event_id",
            "evidence.pipe_times_us",
        ],
        "interpretation": (
            "Only ABI and declared conditions are exposed. Observed durations stay "
            "in the profiler observation report and cannot flow into prediction."
        ),
    }
    if isinstance(source, Mapping) and source.get("source_identity"):
        report["source_identity"] = dict(source["source_identity"])
    return report


# ---------------------------------------------------------------------------
# Request condition merging, QBMM lowering, and ordered-slot ABI binding
# ---------------------------------------------------------------------------

def _native_request_condition_parts(
    request: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, list[str]], list[dict[str, Any]]]:
    """Split request-level and condition-level declarations without loss."""
    conditions = dict(request.get("conditions") or {})
    sources: dict[str, list[str]] = {}
    raw_sources = request.get("condition_sources")
    if isinstance(raw_sources, Mapping):
        for key, value in raw_sources.items():
            labels = value if isinstance(value, (list, tuple)) else [value]
            sources[str(key)] = [str(item) for item in labels if str(item)]
    for key in conditions:
        sources.setdefault(str(key), ["request.conditions"])
    parts: dict[str, Any] = {}
    conflicts: list[dict[str, Any]] = []
    for name in ("api", "version", "attrs"):
        top = request.get(name)
        nested = conditions.pop(name, None)
        if isinstance(top, Mapping) and isinstance(nested, Mapping):
            merged = dict(nested)
            for key, value in top.items():
                if key in merged and canonical_bytes(merged[key]) != canonical_bytes(value):
                    conflicts.append({
                        "field": f"{name}.{key}",
                        "values": [merged[key], value],
                        "sources": [f"request.conditions.{name}", f"request.{name}"],
                    })
                merged[key] = value
            parts[name] = merged
            sources[name] = [f"request.conditions.{name}", f"request.{name}"]
        elif top is not None:
            if nested is not None and canonical_bytes(top) != canonical_bytes(nested):
                conflicts.append({
                    "field": name,
                    "values": [nested, top],
                    "sources": [f"request.conditions.{name}", f"request.{name}"],
                })
            parts[name] = dict(top) if isinstance(top, Mapping) else top
            sources[name] = [f"request.{name}"]
        elif nested is not None:
            parts[name] = dict(nested) if isinstance(nested, Mapping) else nested
            sources[name] = [f"request.conditions.{name}"]
        else:
            parts[name] = {}
    source_revision = request.get("source_revision")
    if source_revision and isinstance(parts.get("version"), Mapping):
        parts["version"].setdefault("source", source_revision)
        sources.setdefault("version.source", ["request.source_revision"])
    for key in ("software", "runtime", "runner_source", "producer"):
        if key in conditions:
            sources.setdefault(key, ["request.conditions"])
    return parts, conditions, sources, conflicts


def _native_api_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str) and value:
        return {
            "namespace": "torch" if value.startswith("torch") else "aclnn",
            "entry": value,
            "aclnn_symbol": value,
        }
    return {}


def _native_merge_explicit_invocation(
    explicit: Mapping[str, Any],
    parts: Mapping[str, Any],
    conditions: Mapping[str, Any],
    sources: Mapping[str, list[str]],
    conflicts: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Merge a complete explicit invocation with request declarations."""
    invocation = dict(explicit)
    meta_sources: dict[str, list[str]] = {}
    for name in ("api", "version", "attrs"):
        actual = invocation.get(name)
        declared = parts.get(name)
        if actual is None and declared:
            invocation[name] = declared
            meta_sources[name] = list(sources.get(name, [f"request.{name}"]))
        elif actual is not None and declared:
            if canonical_bytes(actual) != canonical_bytes(declared):
                conflicts.append({
                    "field": name,
                    "values": [declared, actual],
                    "sources": [*sources.get(name, ()), f"t12_invocation.{name}"],
                })
            meta_sources[name] = [f"t12_invocation.{name}"]
        elif actual is not None:
            meta_sources[name] = [f"t12_invocation.{name}"]
    raw_conditions = invocation.get("conditions")
    explicit_conditions = dict(raw_conditions) if isinstance(raw_conditions, Mapping) else {}
    merged_conditions = dict(conditions)
    for key, value in explicit_conditions.items():
        key = str(key)
        if key in merged_conditions and canonical_bytes(
            merged_conditions[key]
        ) != canonical_bytes(value):
            conflicts.append({
                "field": key,
                "values": [merged_conditions[key], value],
                "sources": [
                    *sources.get(key, ("request.conditions",)),
                    "t12_invocation.conditions",
                ],
            })
        merged_conditions[key] = value
        meta_sources.setdefault(key, []).append("t12_invocation.conditions")
    for key in ("api", "version", "attrs"):
        merged_conditions.pop(key, None)
    invocation["conditions"] = merged_conditions
    for key, labels in sources.items():
        if key not in {"api", "version", "attrs"}:
            meta_sources.setdefault(key, list(labels))
    return invocation, {
        "sources": meta_sources,
        "conflicts": conflicts,
        "t12_condition_keys": list((invocation.get("conditions") or {}).keys()),
    }


def _qbmm_w8a8_invocation(
    abi: Mapping[str, Any],
    *,
    version: Mapping[str, Any] | None = None,
    attrs: Mapping[str, Any] | None = None,
    conditions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Map a real 4-slot W8A8 QuantBatchMatmul ABI to a declared invocation."""
    inputs, outputs = list(abi.get("inputs") or ()), list(abi.get("outputs") or ())
    if len(inputs) != _QBMM_INPUT_SLOTS or len(outputs) != 1:
        raise ProfilerUsageError("native_qbmm_w8a8_slot_count")
    x, weight, weight_scale, pertoken = inputs
    output = outputs[0]

    def slot(row: Mapping[str, Any], name: str, role: str) -> dict[str, Any]:
        present = row.get("present", True) is not False
        return {
            "name": name,
            "shape": list(row.get("shape") or ()) if present else None,
            "dtype": row.get("dtype") if present else None,
            "layout": (row.get("layout") or "ND") if present else "ND",
            "role": role,
            "present": present,
            "dtype_present": bool(row.get("dtype")) if present else False,
            "layout_present": bool(row.get("layout")) if present else False,
        }

    weight_name = (
        "weight_nz" if str(weight.get("layout") or "").upper() == "FRACTAL_NZ" else "weight"
    )
    tensors = {
        "x": slot(x, "x", "input"),
        weight_name: slot(weight, weight_name, "weight"),
        "weight_scale": slot(weight_scale, "weight_scale", "scale"),
        "pertoken_scale": slot(pertoken, "pertoken_scale", "scale"),
        "output": slot(output, "output", "output"),
    }
    actual_attrs = dict(attrs or {})
    scale_dtype = str(weight_scale.get("dtype") or "").lower()
    if scale_dtype in {"bf16", "bfloat16"}:
        actual_attrs.setdefault("weight_scale_storage_format", "bf16")
    elif scale_dtype in {"fp32", "float32"}:
        actual_attrs.setdefault("weight_scale_storage_format", "fp32")
    return {
        "api": {
            "namespace": "aclnn",
            "entry": "aclnnQuantMatmulWeightNz",
            "aclnn_symbol": "aclnnQuantMatmulWeightNz",
        },
        "version": dict(version or {}),
        "tensors": tensors,
        "attrs": actual_attrs,
        "conditions": dict(conditions or {}),
    }


def _qbmm_t12_invocation(
    request: Mapping[str, Any],
    *,
    source_revision: str | None,
    parts: Mapping[str, Any],
    conditions: Mapping[str, Any],
    sources: Mapping[str, list[str]],
    conflicts: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, str | None, dict[str, Any]]:
    """Map the 4-slot QuantBatchMatmul ABI to its ``mindie-sim`` native leaf."""
    meta = {
        "sources": dict(sources),
        "conflicts": conflicts,
        "t12_condition_keys": list(conditions),
    }
    abi = request.get("abi")
    if not isinstance(abi, Mapping):
        return None, "t12_invocation_unavailable:qbmm_abi_missing", meta
    inputs, outputs = list(abi.get("inputs") or ()), list(abi.get("outputs") or ())
    if len(inputs) != _QBMM_INPUT_SLOTS or len(outputs) != 1:
        return None, "t12_invocation_unavailable:qbmm_slot_count", meta
    raw_version = parts.get("version")
    if isinstance(raw_version, Mapping):
        version = dict(raw_version)
    elif isinstance(raw_version, str) and raw_version:
        version = {"api": raw_version}
    else:
        version = {}
    actual_source = (
        source_revision
        or version.get("source")
        or version.get("source_revision")
        or version.get("revision")
        or request.get("source_revision")
    )
    attrs = dict(parts.get("attrs") or {}) if isinstance(parts.get("attrs"), Mapping) else {}
    declared_api = _native_api_mapping(parts.get("api"))
    weight_scale = inputs[2] if isinstance(inputs[2], Mapping) else {}
    is_w8a8 = (
        str(inputs[0].get("dtype") if isinstance(inputs[0], Mapping) else "").lower()
        in {"int8", "int8_t"}
        or str(weight_scale.get("dtype") or "").lower() in {"bf16", "bfloat16", "fp32"}
        or len(weight_scale.get("shape") or ()) == 1
    )
    if is_w8a8:
        try:
            invocation = _qbmm_w8a8_invocation(
                abi, version=version, attrs=attrs, conditions=conditions
            )
            if declared_api:
                invocation["api"] = declared_api
                meta["sources"]["api"] = list(sources.get("api", ["request.conditions.api"]))
            return invocation, None, meta
        except TimeoutError:
            raise
        except Exception as exc:
            return (
                None,
                f"t12_invocation_unavailable:qbmm_w8a8:{type(exc).__name__}:{exc}",
                meta,
            )
    try:
        x, legacy_weight, legacy_weight_scale, pertoken = inputs
        output = outputs[0]
        x_shape = [int(v) for v in x["shape"]]
        output_shape = [int(v) for v in output["shape"]]
        device_shape = [int(v) for v in legacy_weight["shape"]]
        scale_shape = [int(v) for v in legacy_weight_scale["shape"]]
        pertoken_shape = [int(v) for v in pertoken["shape"]]
    except (KeyError, TypeError, ValueError):
        return None, "t12_invocation_unavailable:qbmm_slot_descriptor", meta
    if len(x_shape) != 2 or len(output_shape) != 2:
        return None, "t12_invocation_unavailable:qbmm_rank", meta
    m, k = x_shape
    if len(device_shape) == _FRACTAL_NZ_RANK:
        n, k2 = device_shape[0] * device_shape[-1], device_shape[1] * device_shape[2]
    elif len(device_shape) == 2:
        if device_shape[1] == k and output_shape == [m, device_shape[1]]:
            k2, n = device_shape
        elif device_shape[0] == k and output_shape == [m, device_shape[0]]:
            n, k2 = device_shape
        elif device_shape[0] == k:
            k2, n = device_shape
        elif device_shape[1] == k:
            n, k2 = device_shape
        else:
            return None, "t12_invocation_unavailable:qbmm_weight_layout", meta
    else:
        return None, "t12_invocation_unavailable:qbmm_weight_layout", meta
    if k2 != k or output_shape != [m, n]:
        return None, "t12_invocation_unavailable:qbmm_geometry", meta
    pairs = ((k + _MXFP8_GROUP_SIZE - 1) // _MXFP8_GROUP_SIZE + 1) // 2
    if scale_shape != [n, pairs, 2] and scale_shape != [pairs, n, 2]:
        return None, "t12_invocation_unavailable:qbmm_scale_geometry", meta
    if pertoken_shape != [m, pairs, 2]:
        return None, "t12_invocation_unavailable:qbmm_scale_geometry", meta

    def tensor(shape: Sequence[int], dtype: Any, layout: str, role: str) -> dict[str, Any]:
        return {
            "shape": list(shape),
            "dtype": dtype,
            "layout": layout,
            "role": role,
            "present": True,
            "dtype_present": True,
            "layout_present": True,
        }

    tensors = {
        "x": tensor([m, k], x.get("dtype"), "ND", "input"),
        "weight": tensor([k, n], legacy_weight.get("dtype"), "ND", "weight"),
        "weight_scale": tensor([pairs, n, 2], "uint8", "ND", "scale"),
        "pertoken_scale": tensor(pertoken_shape, pertoken.get("dtype"), "ND", "scale"),
        "output": tensor([m, n], output.get("dtype"), "ND", "output"),
    }
    actual_version = dict(version)
    if actual_source:
        actual_version.setdefault("source", actual_source)
    physical_w_layout = (
        "FRACTAL_NZ"
        if len(device_shape) == _FRACTAL_NZ_RANK
        or str(legacy_weight.get("layout") or "").upper() == "FRACTAL_NZ"
        else "ND"
    )
    actual_attrs = {
        "group_size": _MXFP8_GROUP_SIZE,
        "output_dtype": "bf16",
        "scale_group": _MXFP8_GROUP_SIZE,
        "weight_scale_storage_format": "fp8_e8m0",
        "weight_scale_storage_bytes": 1,
        "weight_layout": physical_w_layout,
        **attrs,
    }
    api = declared_api or {"namespace": "torch", "entry": "torch_npu.npu_quant_matmul"}
    return {
        "api": api,
        "version": actual_version,
        "tensors": tensors,
        "attrs": actual_attrs,
        "conditions": dict(conditions),
    }, None, meta


def _t12_invocation_from_request(
    request: Mapping[str, Any], *, source_revision: str | None = None
) -> tuple[dict[str, Any] | None, str | None, dict[str, Any]]:
    """Build one timing-free native operator invocation from an exported request."""
    from ..abi.native_abi_model import catalog_spec

    parts, request_conditions, sources, conflicts = _native_request_condition_parts(request)
    declared_conditions = dict(request_conditions)
    meta = {
        "sources": sources,
        "conflicts": conflicts,
        "declared_conditions": declared_conditions,
    }
    explicit = None
    explicit_name = None
    for name in ("t12_invocation", "invocation"):
        candidate = request.get(name)
        if isinstance(candidate, Mapping):
            explicit, explicit_name = candidate, name
            break
    if explicit is not None:
        found = _native_timing_path(explicit, explicit_name or "invocation")
        if found:
            return None, f"t12_invocation_contains_timing:{found}", meta
        invocation, merged_meta = _native_merge_explicit_invocation(
            explicit, parts, request_conditions, sources, conflicts
        )
        meta = {
            **meta,
            "sources": merged_meta["sources"],
            "conflicts": merged_meta["conflicts"],
        }
        return invocation, None, meta
    boundary = request.get("boundary") if isinstance(request.get("boundary"), Mapping) else {}
    if boundary.get("native_operator") == "QuantBatchMatmulV3":
        return _qbmm_t12_invocation(
            request,
            source_revision=source_revision,
            parts=parts,
            conditions=request_conditions,
            sources=sources,
            conflicts=conflicts,
        )
    api = _native_api_mapping(parts.get("api"))
    entry = api.get("entry") or api.get("aclnn_symbol") or request.get("entry")
    native_operator = boundary.get("native_operator") or request.get("native_operator")
    if not entry:
        entry = native_operator
    if not entry:
        return None, "t12_invocation_unavailable:api_entry_not_declared", meta
    resolved = catalog_spec(entry, native_operator)
    if resolved is None:
        return None, "t12_invocation_unavailable:operator_not_in_catalogue", meta
    entry_record = resolved.get("entry") or {}
    slots = (
        entry_record.get("c_abi_slots")
        if isinstance(entry_record.get("c_abi_slots"), Mapping)
        else {}
    )
    slot_specs = (
        slots.get("slot_specs") if isinstance(slots.get("slot_specs"), Mapping) else {}
    )
    declared_inputs = [
        dict(item) for item in slot_specs.get("inputs") or () if isinstance(item, Mapping)
    ]
    declared_outputs = [
        dict(item) for item in slot_specs.get("outputs") or () if isinstance(item, Mapping)
    ]
    if not declared_inputs and not declared_outputs:
        return None, "t12_invocation_unavailable:descriptors_missing", meta
    if not api.get("entry"):
        api = {
            "namespace": "native",
            "entry": resolved.get("name") or entry,
            "aclnn_symbol": None,
        }
    abi = request.get("abi") if isinstance(request.get("abi"), Mapping) else {}
    input_slots = list(abi.get("inputs") or ())
    output_slots = list(abi.get("outputs") or ())
    if len(input_slots) > len(declared_inputs) or len(output_slots) > len(declared_outputs):
        return None, "t12_invocation_unavailable:tensor_slot_count_mismatch", meta
    tensors: dict[str, Any] = {}

    def bind_slot(declared: Mapping[str, Any], slot: Any, *, output: bool = False) -> None:
        name = str(declared.get("name") or declared.get("c_name") or "tensor")
        role = "output" if output else str(declared.get("role") or "input")
        if slot is None:
            tensors[name] = {
                "shape": None,
                "dtype": None,
                "layout": declared.get("layout") or "ND",
                "role": role,
                "optional": True,
                "present": False,
            }
            return
        if isinstance(slot, Mapping):
            present = slot.get("present", True) is not False
            if str(slot.get("presence") or "").lower() in {"absent", "not_present"}:
                present = False
            if str(slot.get("quality") or "").strip() == "undefined":
                present = False
            if not slot.get("shape") and slot.get("dtype") is None and declared.get("optional"):
                present = False
            shape = slot.get("shape") if present else None
            dtype = slot.get("dtype") if present else None
            layout = slot.get("layout") if present else None
        else:
            present = True
            shape, dtype, layout = slot
        tensors[name] = {
            "shape": list(shape) if shape is not None else None,
            "dtype": dtype,
            "layout": layout or declared.get("layout") or "ND",
            "role": role,
            "optional": bool(declared.get("optional")),
            "present": present,
        }

    for index, declared in enumerate(declared_inputs):
        if index < len(input_slots):
            bind_slot(declared, input_slots[index])
        elif declared.get("optional"):
            bind_slot(declared, None)
        else:
            return None, "t12_invocation_unavailable:tensor_slot_count_mismatch", meta
    _DTYPE_PRESERVING_OPS = frozenset({
        "aclnnMatmul",
        "aclnnSwiGlu",
        "aclnnGroupedMatmulV4",
        "aclnnFusedInferAttentionScoreV2",
        "aclnnFusedInferAttentionScoreV3",
        "aclnnRmsNorm",
        "aclnnAddRmsNorm",
    })
    primary_in_dtype = None
    if declared_inputs:
        first_slot_name = str(declared_inputs[0].get("name") or declared_inputs[0].get("c_name") or "")
        first_slot = tensors.get(first_slot_name) or {}
        first_dt = str(first_slot.get("dtype") or "").lower()
        if first_slot.get("present") and first_dt in {"bf16", "fp16", "fp32"}:
            primary_in_dtype = first_dt
    resolved_op_name = str(resolved.get("name") or "")
    for index, declared in enumerate(declared_outputs):
        if index < len(output_slots):
            slot_val = output_slots[index]
            if (
                isinstance(slot_val, Mapping)
                and slot_val.get("shape")
                and slot_val.get("dtype") is None
                and resolved_op_name in _DTYPE_PRESERVING_OPS
                and primary_in_dtype is not None
            ):
                slot_name = str(declared.get("name") or declared.get("c_name") or "")
                inferred_dtype = _ABI_STAT_OUTPUT_SLOTS.get(slot_name, primary_in_dtype)
                slot_val = {**slot_val, "dtype": inferred_dtype}
                sources.setdefault(f"outputs.{slot_name or index}.dtype", []).append("csv_input_dtype_propagation")
            bind_slot(declared, slot_val, output=True)
        elif declared.get("optional"):
            bind_slot(declared, None, output=True)
        else:
            return None, "t12_invocation_unavailable:tensor_slot_count_mismatch", meta
    raw_version = parts.get("version")
    version = (
        dict(raw_version)
        if isinstance(raw_version, Mapping)
        else ({"api": raw_version} if isinstance(raw_version, str) and raw_version else {})
    )
    attrs = dict(parts.get("attrs") or {}) if isinstance(parts.get("attrs"), Mapping) else {}
    if str(boundary.get("kind") or "") == "kernel" and str(
        api.get("aclnn_symbol") or api.get("entry") or ""
    ) in {"aclnnMatmul", "torch.matmul", "MatMulV3", "MatMulV2"}:
        x1_slot = tensors.get("x1") or {}
        x2_slot = tensors.get("x2") or {}
        out_slot = tensors.get("out") or tensors.get("output") or {}
        x1_shape = x1_slot.get("shape") if x1_slot.get("present") else None
        x2_shape = x2_slot.get("shape") if x2_slot.get("present") else None
        out_shape = out_slot.get("shape") if out_slot.get("present") else None
        if (
            isinstance(x1_shape, list)
            and len(x1_shape) >= 2
            and isinstance(x2_shape, list)
            and len(x2_shape) >= 2
            and isinstance(out_shape, list)
            and len(out_shape) >= 2
            and str(x1_slot.get("layout") or "ND").upper() == "ND"
            and str(x2_slot.get("layout") or "ND").upper() == "ND"
        ):
            def _gemm_closes(tx1: bool, tx2: bool) -> bool:
                a_m, a_k = (x1_shape[-1], x1_shape[-2]) if tx1 else (x1_shape[-2], x1_shape[-1])
                b_k, b_n = (x2_shape[-1], x2_shape[-2]) if tx2 else (x2_shape[-2], x2_shape[-1])
                return a_k == b_k and a_m == out_shape[-2] and b_n == out_shape[-1]

            cur_tx1 = bool(attrs.get("transpose_x1") is True)
            cur_tx2 = bool(attrs.get("transpose_x2") is True)
            if not _gemm_closes(cur_tx1, cur_tx2):
                tx1_opts = [cur_tx1] if "transpose_x1" in attrs else [False, True]
                tx2_opts = [cur_tx2] if "transpose_x2" in attrs else [False, True]
                matches = [
                    (tx1, tx2)
                    for tx1 in tx1_opts
                    for tx2 in tx2_opts
                    if _gemm_closes(tx1, tx2)
                ]
                if matches:
                    if "transpose_x1" not in attrs and {m[0] for m in matches} == {True}:
                        attrs["transpose_x1"] = True
                        sources.setdefault("attrs.transpose_x1", []).append("kernel_nd_shape_unambiguous")
                    if "transpose_x2" not in attrs and {m[1] for m in matches} == {True}:
                        attrs["transpose_x2"] = True
                        sources.setdefault("attrs.transpose_x2", []).append("kernel_nd_shape_unambiguous")
    conditions = dict(request_conditions)
    for key in ("epsilon", "eps", "norm_eps"):
        if key in conditions:
            if key not in attrs:
                attrs[key] = conditions[key]
            conditions.pop(key)
            sources.setdefault(f"attrs.{key}", [])
            sources[f"attrs.{key}"].append(f"request.conditions.{key}")
    meta = {
        "sources": sources,
        "conflicts": conflicts,
        "declared_conditions": declared_conditions,
        "t12_condition_keys": list(conditions),
        "catalog_state": resolved.get("state") or "",
    }
    return {
        "api": api,
        "version": version,
        "tensors": tensors,
        "attrs": attrs,
        "conditions": conditions,
    }, None, meta


def _t12_duration_ms(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        if isinstance(value, str) and "/" in value:
            return float(Fraction(value))
        number = float(value)
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        _dfx_trace.record_degraded("native_sim_duration_invalid", str(exc))
        return None
    return number


def _dtype_identity(dtype: Any) -> str:
    text = str(dtype or "").lower()
    return _DTYPE_STORAGE_ALIASES.get(text, text)


def _declared_slot_signature(abi: Mapping[str, Any]) -> list[str]:
    """Ordered present tensor signature ``(shape, dtype)`` of one declared ABI."""
    out: list[str] = []
    for direction in ("inputs", "outputs"):
        for slot in abi.get(direction) or ():
            if not isinstance(slot, Mapping) or not slot.get("present"):
                continue
            shape = slot.get("shape")
            if not isinstance(shape, (list, tuple)) or not shape:
                continue
            out.append(canonical_bytes([list(shape), _dtype_identity(slot.get("dtype"))]).decode("ascii"))
    return out


def _invocation_slots(invocation: Mapping[str, Any]) -> list[str]:
    """Ordered present tensor signature ``(shape, dtype)`` of one invocation."""
    out: list[str] = []
    for tensor in (invocation.get("tensors") or {}).values():
        if not isinstance(tensor, Mapping) or tensor.get("present") is False:
            continue
        shape = tensor.get("shape")
        if not isinstance(shape, (list, tuple)) or not shape:
            continue
        out.append(canonical_bytes([list(shape), _dtype_identity(tensor.get("dtype"))]).decode("ascii"))
    return out


def _slot_shape_equivalent(declared: Any, actual: Any) -> bool:
    """True when two declared slot shapes describe the same physical buffer."""
    left = list(declared or ())
    right = list(actual or ())
    if left == right:
        return True
    if len(left) != len(right):
        return False
    if len(left) == 2:
        return left == [right[1], right[0]]
    if len(left) > 2:
        return left[0] == right[1] and left[1] == right[0] and left[2:] == right[2:]
    return False


def _slots_equivalent(declared: list, actual: list) -> bool:
    """Ordered slot equivalence under the declared storage-transpose rule."""
    if len(declared) != len(actual):
        return False
    for left, right in zip(declared, actual, strict=True):
        try:
            lshape, ldtype = json.loads(left)
            rshape, rdtype = json.loads(right)
        except (TypeError, ValueError) as exc:
            _dfx_trace.record_degraded("native_sim_tensor_slot_invalid", str(exc))
            return False
        if ldtype != rdtype:
            return False
        if not _slot_shape_equivalent(lshape, rshape):
            return False
    return True


def _request_abi_lowered(result: object, request_abi: Any) -> bool:
    """True when the selected program consumed exactly the declared request ABI."""
    if not isinstance(request_abi, Mapping):
        return False
    if str(request_abi.get("status") or "") != "complete":
        return False
    if not request_abi.get("digest") or not request_abi.get("verified"):
        return False
    invocation = result.invocation if isinstance(result, _InvocationResult) else None
    if not isinstance(invocation, Mapping):
        return False
    declared = _declared_slot_signature(request_abi)
    actual = _invocation_slots(invocation)
    return bool(declared) and _slots_equivalent(declared, actual)


def _t12_abi(result: object) -> dict[str, Any] | None:
    """Project the actual declared invocation sequence, not a compressed dict."""
    if not isinstance(result, _T12Projection):
        return None
    invocation, program, binding, spec = result.invocation, result.program, result.binding, result.spec
    if not isinstance(invocation, Mapping):
        return None
    declared = invocation.get("tensors")
    if not isinstance(declared, Mapping) or not declared:
        return None
    physical = program.get("physical") if isinstance(program, Mapping) else None
    physical_tensors = physical.get("tensors") if isinstance(physical, Mapping) else None
    physical_tensors = physical_tensors if isinstance(physical_tensors, Mapping) else {}
    binding_dict = binding.to_dict() if isinstance(binding, _SupportsToDict) else {}
    kernels = binding_dict.get("kernels") or []
    operator = kernels[0].get("name") if kernels and isinstance(kernels[0], Mapping) else None
    if not operator:
        spec = spec or {}
        kernels = spec.get("kernels") or ()
        operator = (
            kernels[0].get("name")
            if kernels and isinstance(kernels[0], Mapping)
            else spec.get("entry")
        )
    if not operator:
        return None
    inputs, outputs = [], []
    for name, tensor in declared.items():
        if not isinstance(tensor, Mapping):
            return None
        present = tensor.get("present", True) is not False
        if not present and tensor.get("optional") is True:
            continue
        selected = physical_tensors.get(name)
        if isinstance(selected, Mapping):
            views = selected.get("views") if isinstance(selected.get("views"), Mapping) else {}
            device = views.get("device") if isinstance(views.get("device"), Mapping) else {}
            logical = views.get("logical") if isinstance(views.get("logical"), Mapping) else {}
            storage = views.get("storage") if isinstance(views.get("storage"), Mapping) else {}
            interp = (
                views.get("interpretation")
                if isinstance(views.get("interpretation"), Mapping)
                else {}
            )
            shape = (
                device.get("shape")
                or selected.get("shape")
                or logical.get("shape")
                or storage.get("shape")
            )
            dtype = (
                interp.get("dtype")
                or device.get("dtype")
                or selected.get("dtype")
                or logical.get("dtype")
                or storage.get("dtype")
            )
            layout = (
                device.get("layout")
                or selected.get("layout")
                or logical.get("layout")
                or storage.get("layout")
                or "ND"
            )
        else:
            shape = tensor.get("shape") if present else None
            dtype = tensor.get("dtype") if present else None
            layout = tensor.get("layout") if present else None
        slot = {
            "shape": list(shape) if isinstance(shape, (list, tuple)) else None,
            "dtype": dtype,
            "layout": layout,
            "present": present,
            "dtype_present": present and bool(dtype),
            "layout_present": present and bool(layout),
        }
        (outputs if tensor.get("role") == "output" else inputs).append(slot)
    from ..abi.native_tensor_abi import native_abi_from_slots

    return native_abi_from_slots(operator, inputs, outputs)


def _native_prediction_request_fields(request: Mapping[str, Any]) -> dict[str, Any]:
    """Request-side facts retained on every prediction, modelled or not."""
    timing = request.get("timing")
    timing = timing if isinstance(timing, Mapping) else {}
    fields = {
        "boundary": dict(request.get("boundary") or {}),
        "occurrence": dict(request.get("occurrence") or {}),
        "clock": dict(request.get("clock") or {}),
        "window_id": request.get("window_id") or timing.get("window_id"),
        "request_conditions": dict(request.get("conditions") or {}),
        "request_condition_sources": dict(request.get("condition_sources") or {}),
        "condition_gaps": list(request.get("condition_gaps") or ()),
        "condition_conflicts": list(request.get("condition_conflicts") or ()),
        "conditions": {},
    }
    abi_invocation = request.get("abi_invocation")
    if isinstance(abi_invocation, Mapping) and _native_timing_path(abi_invocation) is None:
        fields["abi_invocation"] = dict(abi_invocation)
    return fields


def _native_json_safe(value: Any) -> Any:
    """Project a receipt onto JSON values without dropping its fields."""
    if isinstance(value, Mapping):
        return {str(key): _native_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_native_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


# ---------------------------------------------------------------------------
# Canonical ExecutionEnvironment construction & native prediction execution
# ---------------------------------------------------------------------------

def _canonical_environment(hardware: Any, execution: Any = None) -> tuple[Any, str | None]:
    """Use the simulator's from_hardware(machine, runtime=...) contract."""
    from . import current_sim_export_services

    services = current_sim_export_services()
    if services is None:
        return None, "t12_environment_unavailable:simulation_service_required"
    if services.environment_contract != "from_hardware/1":
        return None, "t12_environment_unavailable:environment_service_contract_mismatch"
    environment_type = services.execution_environment()
    if not isinstance(environment_type, type):
        return None, "t12_environment_unavailable:environment_service_contract_mismatch"
    if isinstance(hardware, environment_type):
        return hardware, None
    runtime = None
    if hardware is None and isinstance(execution, _ExecutionCase) and execution.case is not None:
        hardware, runtime = execution.case.machine, execution.case.runtime
    if isinstance(hardware, str):
        try:
            resolved = _resolve_hw_spec(hardware, strict=True)
        except ProfilerUsageError as exc:
            return None, f"t12_environment_unavailable:{exc}"
        if resolved is None:
            return None, f"t12_environment_unavailable:unsupported hardware:{hardware}"
        sku, preset = resolved
        hardware = {"backend": "ascend", "sku": sku}
        if preset:
            hardware["topology_preset"] = preset
    if isinstance(hardware, Mapping) and isinstance(hardware.get("machine"), Mapping):
        runtime = hardware.get("runtime")
        hardware = hardware["machine"]
    if hardware is None:
        return None, "t12_environment_unavailable:hardware_required"
    if not isinstance(environment_type, _EnvironmentFactory) or not callable(environment_type.from_hardware):
        return None, "t12_environment_unavailable:environment_service_contract_mismatch"
    try:
        return environment_type.from_hardware(hardware, runtime=runtime), None
    except TimeoutError:
        raise
    except Exception as exc:
        return None, f"t12_environment_unavailable:{type(exc).__name__}:{exc}"


def _binding_state(plan: Any) -> tuple[str | None, str | None]:
    """Resolve a source reference through the admitted binding provider."""
    from . import current_sim_export_services

    if plan.unresolved:
        return None, "attributable_source_reference_unresolved:" + ",".join(plan.unresolved)
    services = current_sim_export_services()
    if services is None or services.resolve_native_source is None:
        return None, "attributable_source_reference_missing"
    source = services.resolve_native_source(plan)
    if not isinstance(source, str) or not source.strip():
        return None, "attributable_source_reference_unverified"
    return source.strip(), None


def _canonical_result(
    plan: Any,
    report: Mapping[str, Any] | None,
    *,
    duration: float | None,
    execute: bool,
    submitted: bool = False,
    execution_receipt: Mapping[str, Any] | None = None,
) -> Any:
    """Project one canonical call report onto the retained prediction receipt."""
    source, gap = _binding_state(plan)
    bound = source is not None
    call_id = "native:" + canonical_sha256({
        "operator": plan.operator,
        "slots": [
            [
                tensor.get("shape"),
                tensor.get("dtype"),
                tensor.get("layout"),
                bool(tensor.get("present", True)),
            ]
            for tensor in plan.tensors.values()
        ],
        "api": plan.api,
        "attrs": plan.attrs,
    })
    kernel = {"name": plan.operator}
    binding = {
        "call_id": call_id,
        "api": dict(plan.api),
        "typed": {
            "source": source,
            "kernels": [kernel],
            "variant": plan.conditions.get("variant"),
            "relation": "declared_native_call",
            "shapes": {
                str(name): list(tensor.get("shape"))
                for name, tensor in plan.tensors.items()
                if tensor.get("present") is not False
                and isinstance(tensor.get("shape"), (list, tuple))
            },
        },
        "unresolved": list(plan.unresolved)
        + ([gap] if gap else []),
    }
    physical = {"tensors": plan.tensors}
    program = {
        "caller_plan": {"variant": plan.conditions.get("variant")},
        "physical": physical,
    }
    environment = {
        "basis": "canonical_declared_call",
        "arch": plan.family,
        "dtype": next((str(t.get("dtype")) for t in plan.tensors.values() if t.get("dtype")), ""),
        "policy": "simulate_native_call",
    }
    status_label = "predicted" if bound else "declared_work_only"
    reasons_list = [gap] if gap is not None else []
    invocation_map: dict[str, Any] = {
        "api": dict(plan.api),
        "version": dict(plan.version),
        "tensors": plan.tensors,
        "attrs": dict(plan.attrs),
        "conditions": dict(plan.conditions),
    }
    spec_map: dict[str, Any] = {"entry": plan.operator, "kernels": [kernel]}
    prediction_map: dict[str, Any] = {
        "duration_ms": duration if bound else None,
        "declared_duration_ms": duration,
        "work": plan.work,
    }
    payload_dict: dict[str, Any] = {
        "status": status_label,
        "reasons": reasons_list,
        "binding_bound": bound,
        "invocation": invocation_map,
        "program": program,
        "binding": binding,
        "environment": environment,
        "spec": spec_map,
        "prediction": prediction_map,
        "execution_receipt": (
            dict(execution_receipt) if isinstance(execution_receipt, Mapping) else None
        ),
        "execution_handle_available": bool(submitted),
        "canonical": {
            "entry": 'mindie_agent.sim.simulate_native_call',
            "executed": bool(execute),
            "report": dict(report) if isinstance(report, Mapping) else None,
        },
    }
    return _CanonicalSimResult(
        status=status_label,
        reasons=reasons_list,
        binding_bound=bool(bound),
        invocation=invocation_map,
        program=program,
        binding=_DictBinding(binding),
        environment=environment,
        spec=spec_map,
        prediction=prediction_map,
        payload=payload_dict,
    )


def _materialize_sim_ops(ops: Sequence[Any]) -> tuple[Any, ...]:
    'Convert standalone profiler ``NativeOpSpec`` rows to ``mindie_agent.sim.public.OpSpec``.'
    from . import require_sim_export_services

    OpSpec = require_sim_export_services().op_spec()
    materialized: list[Any] = []
    for item in ops:
        if isinstance(item, OpSpec):
            materialized.append(item)
        elif isinstance(item, NativeOpSpec):
            materialized.append(
                OpSpec(
                    op_id=item.op_id,
                    family=item.family,
                    phase=item.phase,
                    stage=item.stage,
                    layer=item.layer,
                    requests=item.requests,
                    semantic_shape=item.semantic_shape,
                    local_shape=item.local_shape,
                    padded_shape=item.padded_shape,
                    launch_shape=item.launch_shape,
                    flops=item.flops,
                    hbm_bytes=item.hbm_bytes,
                    mte2_bytes=item.mte2_bytes,
                    mte3_bytes=item.mte3_bytes,
                    vector_ops=item.vector_ops,
                    dtype=item.dtype,
                    matrix_flops=item.matrix_flops,
                    metadata=item.metadata,
                )
            )
        else:
            materialized.append(item)
    return tuple(materialized)


def _simulate_canonical(
    environment: Any,
    plan: Any,
    *,
    execute: bool,
    execution: Any = None,
    blocking: bool = True,
) -> tuple[Any, float | None]:
    """Run one declared call through the canonical simulator entry point."""
    if not execute:
        return _canonical_result(plan, None, duration=None, execute=False), None
    sim_ops = _materialize_sim_ops(plan.ops)
    if execution is not None:
        if blocking:
            report = environment.graph_report(sim_ops, execution=execution)
            duration = _t12_duration_ms(report.get("duration_ms"))
            receipt = {
                "basis": "caller_supplied_execution",
                "blocking": True,
                "submitted": True,
                "duration_ms": duration,
                "operator_events": report.get("operator_events"),
                "complete_ms": report.get("complete_ms"),
            }
        else:
            step, _actual, _result, normalized = environment.submit_graph(
                sim_ops, execution=execution
            )
            completion = step.completion
            receipt = {
                "basis": "caller_supplied_execution",
                "blocking": False,
                "submitted": True,
                "duration_ms": None,
                "duration_basis": "deferred_until_caller_advances_engine",
                "operator_events": len(normalized),
                "replica": step.replica,
                "iteration": step.iteration,
                "start_ms": step.start_ms,
                "completion_event": completion.name if completion is not None else None,
                "completion_pending": completion is None or not completion.done,
            }
            duration = None
            report = {
                "schema": "mindie-sim.call-costs/1",
                "boundary": "standalone_declared_graph",
                "duration_ms": None,
                "duration_deferred": True,
                "operator_events": len(normalized),
                "step": {
                    key: receipt[key]
                    for key in (
                        "replica",
                        "iteration",
                        "start_ms",
                        "completion_event",
                        "completion_pending",
                    )
                },
            }
        return (
            _canonical_result(
                plan,
                report,
                duration=duration,
                execute=True,
                submitted=True,
                execution_receipt=receipt,
            ),
            duration,
        )
    from . import require_sim_export_services

    report = require_sim_export_services().simulate_native_call(environment, sim_ops)
    duration = _t12_duration_ms(report.get("duration_ms"))
    return _canonical_result(plan, report, duration=duration, execute=True), duration


def predict_native_requests(
    requests: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    hardware: Any = None,
    supply: Any = None,
    policy: Any = None,
    phase: str | None = None,
    source_revision: str | None = None,
    execution: Any = None,
    execute: bool | None = None,
    blocking: bool = True,
) -> dict[str, Any]:
    """[Cohesive-Pipeline] Run timing-free requests through ``mindie-sim`` native execution."""
    del policy
    if execute is None:
        execute = bool(hardware is not None or supply is not None or execution is not None)
    rows = list(requests.get("requests", ())) if isinstance(requests, Mapping) else list(requests)
    environment, environment_gap = _canonical_environment(hardware, execution)
    predictions = []
    for request in rows:
        if not isinstance(request, Mapping):
            raise ProfilerUsageError("native prediction request must be a mapping")
        request_id = request.get("request_id")
        leak = _native_timing_path(request, "request")
        if leak:
            predictions.append({
                "prediction_id": "t12:" + str(request_id or "unidentified"),
                "request_id": request_id,
                "status": "unmodeled",
                "reason": "t12_request_contains_timing:" + leak,
                "duration_ms": None,
                "evidence": ["timing-free request rejected before T12 binding"],
                "t12": {"status": "not_invoked", "reason": "request_timing_present"},
                **_native_prediction_request_fields(request),
            })
            continue
        invocation, gap, invocation_meta = _t12_invocation_from_request(
            request, source_revision=source_revision
        )
        if invocation is None:
            predictions.append({
                "prediction_id": "t12:" + str(request_id or "unidentified"),
                "request_id": request_id,
                "status": "unmodeled",
                "reason": gap,
                "duration_ms": None,
                "evidence": [
                    "T12 invocation not constructible without explicit ABI/dispatch facts"
                ],
                "t12": {"status": "not_invoked", "reason": gap},
                **_native_prediction_request_fields(request),
            })
            continue
        boundary = request.get("boundary") if isinstance(request.get("boundary"), Mapping) else {}
        plan, plan_gap = build_plan(
            invocation,
            native_operator=boundary.get("native_operator") or request.get("native_operator"),
            phase=phase,
            cann_version=(invocation.get("version") or {}).get("api"),
        )
        if plan is None:
            predictions.append({
                "prediction_id": "t12:" + str(request_id or "unidentified"),
                "request_id": request_id,
                "status": "unmodeled",
                "reason": plan_gap,
                "duration_ms": None,
                "evidence": ["canonical ABI normalization preserved an explicit gap"],
                "t12": {"status": "not_invoked", "reason": plan_gap},
                **_native_prediction_request_fields(request),
            })
            continue
        if environment is None:
            predictions.append({
                "prediction_id": "t12:" + str(request_id or "unidentified"),
                "request_id": request_id,
                "status": "unmodeled",
                "reason": environment_gap,
                "duration_ms": None,
                "evidence": ["canonical ExecutionEnvironment not constructible"],
                "t12": {"status": "environment_unavailable"},
                **_native_prediction_request_fields(request),
            })
            continue
        try:
            result, duration = _simulate_canonical(
                environment,
                plan,
                execute=bool(execute),
                execution=execution,
                blocking=blocking,
            )
        except TimeoutError:
            raise
        except Exception as exc:  # preserve a concrete provider gap
            _dfx_trace.record_degraded("t12_native_simulation_exception", f"{type(exc).__name__}: {exc}")
            predictions.append({
                "prediction_id": "t12:" + str(request_id or "unidentified"),
                "request_id": request_id,
                "status": "unmodeled",
                "reason": f"t12_exception:{type(exc).__name__}:{exc}",
                "duration_ms": None,
                "evidence": ["canonical simulate_native_call raised; no observation used"],
                "t12": {"status": "exception", "exception": type(exc).__name__},
                **_native_prediction_request_fields(request),
            })
            continue
        prediction_payload = result.prediction or {}
        duration = prediction_payload.get("duration_ms")
        if result.status == "predicted" and duration is not None:
            status = "modeled"
        elif result.status in {"predicted", "declared_work_only"}:
            status = "modeled_work_only"
        else:
            status = "unmodeled"
        payload = result.to_dict()
        invocation = result.invocation or {}
        result_environment = result.environment or {}
        binding_payload = payload.get("binding") or {}
        typed = binding_payload.get("typed") or {}
        actual_conditions: dict[str, Any] = {}
        actual_condition_sources: dict[str, list[str]] = {}
        actual_condition_conflicts = list(invocation_meta.get("conflicts") or ())

        def add_actual(
            key: str,
            value: Any,
            source: str,
            *,
            _conds: dict[str, Any] = actual_conditions,
            _srcs: dict[str, list[str]] = actual_condition_sources,
            _conflicts: list[dict[str, Any]] = actual_condition_conflicts,
        ) -> None:
            key = str(key)
            if key in _conds:
                if canonical_bytes(_conds[key]) != canonical_bytes(value):
                    _conflicts.append({
                        "field": key,
                        "values": [_conds[key], value],
                        "sources": [*_srcs.get(key, ()), source],
                    })
                _srcs.setdefault(key, []).append(source)
                return
            _conds[key] = value
            _srcs.setdefault(key, []).append(source)

        for key, value in dict(invocation.get("conditions") or {}).items():
            add_actual(key, value, "t12.invocation.conditions")
        for name in ("api", "version", "attrs"):
            value = invocation.get(name)
            if isinstance(value, Mapping):
                add_actual(name, dict(value), "t12.invocation." + name)
        image_id = (invocation.get("version") or {}).get("image_id")
        if image_id:
            add_actual("deployment_image_id", image_id, "t12.invocation.version.image_id")
        add_actual(
            "implementation",
            {
                "api": binding_payload.get("api"),
                "source": typed.get("source"),
                "kernels": typed.get("kernels"),
                "variant": typed.get("variant"),
                "relation": typed.get("relation"),
            },
            "t12.binding.implementation",
        )
        add_actual(
            "execution",
            {
                "basis": result_environment.get("basis"),
                "arch": result_environment.get("arch"),
                "dtype": result_environment.get("dtype"),
                "policy": result_environment.get("policy"),
            },
            "t12.environment.execution",
        )
        actual_hardware = result_environment.get("hardware") or hardware
        if actual_hardware:
            hardware_label = None
            match actual_hardware:
                case str():
                    hardware_label = actual_hardware
                case _HardwareKey() if actual_hardware.hardware_key:
                    hardware_label = actual_hardware.hardware_key
                case _MachineContext() if actual_hardware.machine is not None:
                    hardware_label = actual_hardware.machine.sku
            add_actual(
                "hardware", hardware_label,
                "t12.environment.hardware"
                if result_environment.get("hardware")
                else "predict.argument.hardware",
            )
        actual_phase = result_environment.get("phase") or phase
        if actual_phase:
            add_actual(
                "phase",
                actual_phase,
                "t12.environment.phase"
                if result_environment.get("phase")
                else "predict.argument.phase",
            )
        declared_conditions = dict(request.get("conditions") or {})
        actual_condition_gaps = [
            {"field": str(key), "reason": "not_consumed_by_t12_invocation"}
            for key in declared_conditions
            if key not in actual_conditions
        ]
        actual_condition_sources = {
            key: list(dict.fromkeys(labels))
            for key, labels in actual_condition_sources.items()
        }
        deduped_conflicts: dict[tuple[str, bytes], dict[str, Any]] = {}
        for row in actual_condition_conflicts:
            field_name = str(row.get("field"))
            deduped_conflicts[(field_name, canonical_bytes(row.get("values")))] = {
                "field": field_name,
                "values": list(row.get("values") or ()),
                "sources": [str(item) for item in row.get("sources") or ()],
            }
        actual_condition_conflicts = [
            deduped_conflicts[key] for key in sorted(deduped_conflicts)
        ]
        declared_keys = set(request.get("conditions") or ())
        actual_keys = set(invocation_meta.get("t12_condition_keys") or ())
        actual_keys.update({"api", "version", "attrs", "hardware", "phase"})
        if (invocation.get("version") or {}).get("image_id"):
            actual_keys.add("deployment_image_id")
        condition_scope = {
            key: ("actual" if key in actual_keys else "declaration") for key in declared_keys
        }
        request_software = request.get("software")
        request_runtime = request.get("runtime")
        runner_source = request.get("runner_source", request.get("producer"))
        source_domains = {
            "request_version": dict(request.get("version") or {}),
            "request_software": dict(request_software)
            if isinstance(request_software, Mapping)
            else {},
            "request_runtime": dict(request_runtime)
            if isinstance(request_runtime, Mapping)
            else {},
            "runner_source": dict(runner_source) if isinstance(runner_source, Mapping) else {},
            "t12_invocation_version": dict(invocation.get("version") or {}),
            "t12_invocation_conditions": dict(invocation.get("conditions") or {}),
            "t12_environment": dict(result_environment),
            "t12_binding_source": typed.get("source"),
        }
        abi_for_eligibility = _t12_abi(result)
        request_abi = request.get("abi")
        same_abi = bool(
            isinstance(request_abi, Mapping)
            and request_abi.get("verified")
            and abi_for_eligibility
            and request_abi.get("digest") == abi_for_eligibility.get("digest")
        )
        if same_abi:
            abi_for_eligibility = dict(request_abi)
            abi_for_eligibility["digest_source"] = (
                "declared_request_slots_lowered_by_selected_program"
            )
        prediction = {
            **_native_prediction_request_fields(request),
            "prediction_id": "t12:"
            + str(request_id or payload.get("spec", {}).get("entry", "native")),
            "request_id": request_id,
            "status": status,
            "duration_ms": duration,
            "duration_available": duration is not None,
            "declared_duration_ms": prediction_payload.get("declared_duration_ms"),
            "work": prediction_payload.get("work"),
            "conditions": actual_conditions,
            "condition_sources": actual_condition_sources,
            "condition_gaps": actual_condition_gaps,
            "condition_conflicts": actual_condition_conflicts,
            "condition_scope": condition_scope,
            "source_domains": source_domains,
            "eligibility": {
                "cpu_mechanism": result.status in {"predicted", "declared_work_only"},
                "selected_plan": bool(payload.get("program")),
                "timed_pairing": duration is not None,
                "capture_pairing": result.binding_bound and same_abi,
            },
            "abi": abi_for_eligibility,
            "evidence": [
                'mindie_agent.sim.simulate_native_call',
                "binding_bound=" + str(bool(result.binding_bound)),
                "request_contains_no_observed_duration",
                *(["actual_submission_receipt"] if payload.get("execution_receipt") else []),
            ],
            "submitted": bool(payload.get("execution_handle_available")),
            "actual_execution": _native_json_safe(payload.get("execution_receipt")),
            "t12": {
                "status": payload.get("status"),
                "binding_bound": bool(result.binding_bound),
                "reasons": list(payload.get("reasons") or ()),
                "binding": payload.get("binding"),
                "occurrence": payload.get("occurrence"),
                "program": payload.get("program"),
                "replay_minimal": payload.get("replay_minimal"),
                "environment": payload.get("environment"),
                "source_establishment": payload.get("source_establishment"),
                "invocation": payload.get("invocation"),
                "actual_conditions": actual_conditions,
            },
        }
        if status == "modeled_work_only":
            prediction["reason"] = next(iter(result.reasons), "t12_timing_free_work_only_no_duration")
        elif status != "modeled":
            prediction["reason"] = "t12_" + str(result.status) + (
                ":" + ";".join(result.reasons) if result.reasons else ""
            )
        predictions.append(prediction)
    statuses: dict[str, int] = {}
    for prediction in predictions:
        statuses[prediction["status"]] = statuses.get(prediction["status"], 0) + 1
    submitted = sum(1 for item in predictions if item.get("submitted"))
    all_modeled = bool(predictions) and all(
        item.get("status") == "modeled" and item.get("duration_ms") is not None
        for item in predictions
    )
    return _native_json_safe({
        "schema": "mindie-profiler-t12-native-predictions/1",
        "predictions": predictions,
        "all_modeled": all_modeled,
        "execution": {
            "requested": bool(execute),
            "caller_execution": execution is not None,
            "blocking": bool(blocking),
            "submitted": submitted,
        },
        "counts": {
            "requests": len(rows),
            "predictions": len(predictions),
            "submitted": submitted,
            **{f"status_{key}": value for key, value in statuses.items()},
        },
        "non_claims": [
            "no_model_case_constructed",
            "no_default_model_or_quantization",
            "no_observation_identity_used_as_prediction",
            "t12_gap_preserved_when_native_binding_not_implemented",
            "cpu_prediction_only_not_device_execution",
        ],
    })


__all__ = [
    "_DTYPE_STORAGE_ALIASES",
    "_NATIVE_EXECUTION_CORES",
    "_T12_CONDITION_KEYS",
    "_binding_state",
    "_canonical_environment",
    "_canonical_result",
    "_declared_slot_signature",
    "_dtype_identity",
    "_invocation_slots",
    "_native_api_mapping",
    "_native_capture_selection",
    "_native_conditions",
    "_native_json_safe",
    "_native_merge_explicit_invocation",
    "_native_operator_identity",
    "_native_prediction_request_fields",
    "_native_request_condition_parts",
    "_native_request_identity",
    "_qbmm_t12_invocation",
    "_qbmm_w8a8_invocation",
    "_request_abi_lowered",
    "_simulate_canonical",
    "_slot_shape_equivalent",
    "_slots_equivalent",
    "_t12_abi",
    "_t12_duration_ms",
    "_t12_invocation_from_request",
    "native_prediction_requests",
    "predict_native_requests",
]
