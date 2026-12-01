# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Memory inefficiency pattern scanner and step-monotonic leak forensics.

[Role]
  Distill Ascend ``msmemscope`` inefficiency/leak analyzers and MindIE memory
  forensics into deterministic, pure in-memory detectors for ``early_allocation``,
  ``late_deallocation``, ``temporary_buffer_spike`` (including temporary
  idleness), ``allocator_fragmentation``, and ``step_monotonic_leak`` versus
  warmup/graph-bucket reservation growth.

[Invariants]
  * All byte and timestamp metrics are derived strictly from caller-supplied
    block events or step snapshots; missing fields remain ``None``.
  * Initial warmup steps and ``reserved_bytes`` caching-allocator bucket step-ups
    where post-warmup ``allocated_bytes`` returns to baseline are never
    misclassified as ``step_monotonic_leak``.
  * ``allocator_fragmentation`` requires inactive split bytes
    only when ``reserved_bytes > 0`` and ``allocated_bytes is not None``.

[Timeouts & Locks]
  Single-pass O(N log N) interval/sequence analysis in memory.  No I/O, no
  subprocesses, no network, and no locks.

[Side-Effect Policy]
  Pure functional transforms returning plain JSON-serializable dicts.
"""

from __future__ import annotations

import math
import re
import statistics
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..sources.errors import ProfilerSchemaError
from ..sources.profiler_configs import DEFAULT_MEMORY_FORENSICS_CONFIG, MemoryForensicsConfig
from .memory_units import to_bytes

MEMORY_FORENSICS_SCHEMA = "mindie-memory-forensics/1"
_BYTES_PER_MIB = float(DEFAULT_MEMORY_FORENSICS_CONFIG.min_leak_bytes)

def _opt_int(value: Any) -> int | None:
    if type(value) is int:
        return value
    if isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]+", value.strip()):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _field_bytes(value: Any, unit: str, field: str) -> float:
    if isinstance(value, str):
        match = re.fullmatch(r"\s*([+-]?\d+(?:\.\d+)?)\s*([a-zA-Z]*)\s*", value)
        if match:
            value, unit = float(match[1]), match[2] or unit
    try:
        amount = to_bytes(value, unit)
    except (ValueError, OverflowError) as exc:
        raise ProfilerSchemaError(f"{field}: {exc}") from exc
    if amount is None or not math.isfinite(amount) or amount < 0:
        raise ProfilerSchemaError(f"{field}: expected a finite non-negative memory size")
    return amount


def _snapshot_bytes(snapshot: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        if snapshot.get(key) is not None:
            unit = "B" if key.endswith("_bytes") else str(snapshot.get("unit", "B"))
            return _field_bytes(snapshot[key], unit, key)
    return None


def _coordinate(raw: Mapping[str, Any], *keys: str, millis: str | None = None) -> int | None:
    values: dict[str, int | None] = {}
    for key in (*keys, *((millis,) if millis else ())):
        if key not in raw:
            continue
        value = raw[key]
        number = _opt_int(value)
        if key == millis and value is not None:
            try:
                number = round(Decimal(str(value)) * 1_000_000)
            except (InvalidOperation, ValueError, OverflowError):
                number = None
        if value is not None and number is None:
            raise ProfilerSchemaError(f"{key}: invalid allocation coordinate {value!r}")
        values[key] = number
    if len(set(values.values())) > 1:
        raise ProfilerSchemaError(f"conflicting allocation coordinates: {', '.join(values)}")
    return next(iter(values.values()), None)


def _normalize_block(raw: Mapping[str, Any], idx: int) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ProfilerSchemaError(f"memory_blocks[{idx}]: expected an object")
    for key in ("size_bytes", "size", "allocated_bytes"):
        if key in raw:
            unit = str(raw.get("unit", "B")) if key == "size" else "B"
            size_b = _field_bytes(raw[key], unit, f"memory_blocks[{idx}].{key}")
            break
    else:
        raise ProfilerSchemaError(f"memory_blocks[{idx}]: block size is missing")
    alloc_api = _coordinate(raw, "malloc_api_id", "alloc_api_id", "alloc_seq", "start_api_id")
    free_api = _coordinate(raw, "free_api_id", "free_seq", "end_api_id")
    first_api = _coordinate(raw, "first_access_api_id", "first_use_api_id", "first_use_seq")
    last_api = _coordinate(raw, "last_access_api_id", "last_use_api_id", "last_use_seq")
    max_api_gap = _coordinate(raw, "max_access_interval", "max_access_api_gap")

    alloc_ns = _coordinate(raw, "alloc_ns", "start_ns", millis="alloc_ms")
    free_ns = _coordinate(raw, "free_ns", "end_ns", millis="free_ms")
    first_ns = _coordinate(raw, "first_use_ns", "first_access_ns", millis="first_use_ms")
    last_ns = _coordinate(raw, "last_use_ns", "last_access_ns", millis="last_use_ms")
    max_idle_ns = _coordinate(raw, "max_idle_gap_ns", millis="max_idle_gap_ms")

    return {
        "block_id": str(raw.get("block_id") or raw.get("addr") or raw.get("ptr") or f"block_{idx}"),
        "addr": str(raw.get("addr") or raw.get("ptr") or f"0x{idx:08x}"),
        "size_bytes": float(size_b),
        "op_name": str(raw.get("op_name") or raw.get("name") or raw.get("owner") or "unknown_op"),
        "tag": str(raw.get("tag") or raw.get("category") or "").lower(),
        "attr": str(raw.get("attr") or raw.get("allocator") or "PTA").upper(),
        "step": _opt_int(raw.get("step")),
        "stream_id": str(raw.get("stream_id")) if raw.get("stream_id") is not None else None,
        "free_stream_id": str(raw.get("free_stream_id")) if raw.get("free_stream_id") is not None else None,
        "malloc_api_id": alloc_api,
        "free_api_id": free_api,
        "first_access_api_id": first_api,
        "last_access_api_id": last_api,
        "max_access_interval": max_api_gap,
        "alloc_ns": alloc_ns,
        "free_ns": free_ns,
        "first_use_ns": first_ns,
        "last_use_ns": last_ns,
        "max_idle_gap_ns": max_idle_ns,
        "shadow": bool(raw.get("shadow", False)),
        "unfreed": bool(raw.get("unfreed", False)) or (free_api is None and free_ns is None and bool(raw.get("is_leaked", False))),
    }


def analyze_memory_inefficiencies(
    memory_blocks: Sequence[Mapping[str, Any]] | None = None,
    *,
    allocator_snapshots: Sequence[Mapping[str, Any]] | None = None,
    min_api_gap: int | None = None,
    idle_api_gap_threshold: int | None = None,
    early_alloc_threshold_ms: float | None = None,
    late_free_threshold_ms: float | None = None,
    idle_gap_threshold_ms: float | None = None,
    early_alloc_ratio_threshold: float | None = None,
    late_free_ratio_threshold: float | None = None,
    spike_ratio_threshold: float | None = None,
    high_fragmentation_threshold: float | None = None,
    moderate_fragmentation_threshold: float | None = None,
    config: MemoryForensicsConfig = DEFAULT_MEMORY_FORENSICS_CONFIG,
) -> dict[str, Any]:
    """Detect early_allocation, late_deallocation, temporary_buffer_spike, and allocator_fragmentation."""
    min_api_gap = config.min_api_gap_count if min_api_gap is None else min_api_gap
    idle_api_gap_threshold = config.idle_api_gap_count if idle_api_gap_threshold is None else idle_api_gap_threshold
    early_alloc_threshold_ms = (config.early_alloc_us / 1000.0) if early_alloc_threshold_ms is None else early_alloc_threshold_ms
    late_free_threshold_ms = (config.late_free_us / 1000.0) if late_free_threshold_ms is None else late_free_threshold_ms
    idle_gap_threshold_ms = (config.idle_gap_us / 1000.0) if idle_gap_threshold_ms is None else idle_gap_threshold_ms
    early_alloc_ratio_threshold = config.early_alloc_ratio if early_alloc_ratio_threshold is None else early_alloc_ratio_threshold
    late_free_ratio_threshold = config.late_free_ratio if late_free_ratio_threshold is None else late_free_ratio_threshold
    spike_ratio_threshold = config.spike_ratio if spike_ratio_threshold is None else spike_ratio_threshold
    high_fragmentation_threshold = config.high_fragmentation_ratio if high_fragmentation_threshold is None else high_fragmentation_threshold
    moderate_fragmentation_threshold = config.moderate_fragmentation_ratio if moderate_fragmentation_threshold is None else moderate_fragmentation_threshold
    blocks = [_normalize_block(b, i) for i, b in enumerate(memory_blocks or [])]
    snapshots = [dict(s) for s in (allocator_snapshots or []) if isinstance(s, Mapping)]

    early_allocations: list[dict[str, Any]] = []
    late_deallocations: list[dict[str, Any]] = []
    temp_spikes: list[dict[str, Any]] = []
    fragmentation_records: list[dict[str, Any]] = []
    idle_reservations: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []

    early_ns_thresh = int(round(early_alloc_threshold_ms * 1_000_000.0))
    late_ns_thresh = int(round(late_free_threshold_ms * 1_000_000.0))
    idle_ns_thresh = int(round(idle_gap_threshold_ms * 1_000_000.0))

    free_apis = sorted(b["free_api_id"] for b in blocks if b["free_api_id"] is not None)
    malloc_apis = sorted(b["malloc_api_id"] for b in blocks if b["malloc_api_id"] is not None)
    free_times = sorted(b["free_ns"] for b in blocks if b["free_ns"] is not None)
    malloc_times = sorted(b["alloc_ns"] for b in blocks if b["alloc_ns"] is not None)

    for b in blocks:
        # 1. Early allocation check
        early_reasons: list[str] = []
        delay_ms: float | None = None
        delay_apis: int | None = None
        if b["malloc_api_id"] is not None and b["first_access_api_id"] is not None:
            gap_api = b["first_access_api_id"] - b["malloc_api_id"]
            intervening_free = any(b["malloc_api_id"] < f_id < b["first_access_api_id"] for f_id in free_apis)
            total_api_life = (
                (b["free_api_id"] - b["malloc_api_id"])
                if b["free_api_id"] is not None and b["free_api_id"] > b["malloc_api_id"]
                else gap_api
            )
            if gap_api >= min_api_gap and (intervening_free or (total_api_life > 0 and gap_api / total_api_life >= early_alloc_ratio_threshold)):
                delay_apis = gap_api
                early_reasons.append(
                    f"allocated {gap_api} API calls before first access"
                    + (" while preceding blocks were freed in between" if intervening_free else "")
                )
        if b["alloc_ns"] is not None and b["first_use_ns"] is not None:
            gap_ns = b["first_use_ns"] - b["alloc_ns"]
            life_ns = (
                (b["free_ns"] - b["alloc_ns"])
                if b["free_ns"] is not None and b["free_ns"] > b["alloc_ns"]
                else gap_ns
            )
            intervening_free_ns = any(b["alloc_ns"] < f_ns < b["first_use_ns"] for f_ns in free_times)
            if gap_ns >= early_ns_thresh and (intervening_free_ns or (life_ns > 0 and gap_ns / life_ns >= early_alloc_ratio_threshold)):
                delay_ms = round(gap_ns / 1_000_000.0, 6)
                early_reasons.append(f"held unused for {delay_ms:.3f} ms before first kernel access")

        if early_reasons:
            early_allocations.append(
                {
                    "pattern": "early_allocation",
                    "block_id": b["block_id"],
                    "addr": b["addr"],
                    "op_name": b["op_name"],
                    "size_bytes": b["size_bytes"],
                    "step": b["step"],
                    "delay_api_calls": delay_apis,
                    "pre_use_idle_ms": delay_ms,
                    "reasons": early_reasons,
                    "guidance": (
                        "Defer tensor allocation until immediately before its first consuming operator so "
                        "freed upstream buffers can be reused by the NPU caching allocator."
                    ),
                }
            )

        # 2. Late deallocation check
        late_reasons: list[str] = []
        retain_ms: float | None = None
        retain_apis: int | None = None
        cross_stream = bool(b["stream_id"] and b["free_stream_id"] and b["stream_id"] != b["free_stream_id"])
        if b["last_access_api_id"] is not None and b["free_api_id"] is not None:
            gap_api = b["free_api_id"] - b["last_access_api_id"]
            intervening_malloc = any(b["last_access_api_id"] < m_id < b["free_api_id"] for m_id in malloc_apis)
            total_api_life = (
                (b["free_api_id"] - b["malloc_api_id"])
                if b["malloc_api_id"] is not None and b["free_api_id"] > b["malloc_api_id"]
                else gap_api
            )
            if gap_api >= min_api_gap and (intervening_malloc or cross_stream or (total_api_life > 0 and gap_api / total_api_life >= late_free_ratio_threshold)):
                retain_apis = gap_api
                late_reasons.append(
                    f"retained {gap_api} API calls after last kernel access"
                    + (" while subsequent allocations competed for HBM" if intervening_malloc else "")
                )
        if b["last_use_ns"] is not None and b["free_ns"] is not None:
            gap_ns = b["free_ns"] - b["last_use_ns"]
            life_ns = (
                (b["free_ns"] - b["alloc_ns"])
                if b["alloc_ns"] is not None and b["free_ns"] > b["alloc_ns"]
                else gap_ns
            )
            intervening_malloc_ns = any(b["last_use_ns"] < m_ns < b["free_ns"] for m_ns in malloc_times)
            if gap_ns >= late_ns_thresh and (intervening_malloc_ns or cross_stream or (life_ns > 0 and gap_ns / life_ns >= late_free_ratio_threshold)):
                retain_ms = round(gap_ns / 1_000_000.0, 6)
                late_reasons.append(
                    f"retained unused for {retain_ms:.3f} ms after last access"
                    + (f" across streams ({b['stream_id']} -> {b['free_stream_id']})" if cross_stream else "")
                )

        if late_reasons:
            late_deallocations.append(
                {
                    "pattern": "late_deallocation",
                    "block_id": b["block_id"],
                    "addr": b["addr"],
                    "op_name": b["op_name"],
                    "size_bytes": b["size_bytes"],
                    "step": b["step"],
                    "cross_stream_retention": cross_stream,
                    "post_use_retain_api_calls": retain_apis,
                    "post_use_retain_ms": retain_ms,
                    "reasons": late_reasons,
                    "guidance": (
                        "Delete intermediate tensor references (del tensor) immediately after last operator use "
                        "and avoid extending tensor lifetimes across stream sync boundaries."
                    ),
                }
            )

        # 3. Temporary buffer spike & temporary idleness check on blocks
        spike_reasons: list[str] = []
        if b["max_access_interval"] is not None and b["max_access_interval"] >= idle_api_gap_threshold:
            spike_reasons.append(f"temporary idleness across {b['max_access_interval']} API calls between accesses")
        if b["max_idle_gap_ns"] is not None and b["max_idle_gap_ns"] >= idle_ns_thresh:
            spike_reasons.append(f"temporary idleness of {b['max_idle_gap_ns'] / 1e6:.3f} ms between accesses")
        if b["tag"] in {"workspace", "temp", "temporary", "comm_buffer", "transient"} and b["size_bytes"] > 0:
            spike_reasons.append(f"transient {b['tag']} buffer spike ({b['size_bytes'] / _BYTES_PER_MIB:.2f} MiB)")
        if spike_reasons:
            temp_spikes.append(
                {
                    "pattern": "temporary_buffer_spike",
                    "sub_type": "temporary_idleness" if "idleness" in spike_reasons[0] else "transient_workspace_spike",
                    "block_id": b["block_id"],
                    "addr": b["addr"],
                    "op_name": b["op_name"],
                    "size_bytes": b["size_bytes"],
                    "step": b["step"],
                    "reasons": spike_reasons,
                    "guidance": (
                        "Cap operator workspace pool size, reuse shared communication/workspace buffers, or "
                        "recompute/offload tensors with long intra-step idle gaps."
                    ),
                }
            )

    # Check allocator snapshots for transient spikes and external fragmentation
    for idx, snap in enumerate(snapshots):
        alloc_b = _snapshot_bytes(snap, "allocated_bytes", "active_bytes", "used_bytes", "allocated")
        res_b = _snapshot_bytes(snap, "reserved_bytes", "reserved", "cached_bytes")
        peak_b = _snapshot_bytes(snap, "peak_allocated_bytes", "max_allocated_bytes", "peak_bytes")
        step = _opt_int(snap.get("step"))

        if peak_b is not None and alloc_b is not None and alloc_b > 0 and peak_b > alloc_b:
            spike_delta = peak_b - alloc_b
            spike_ratio = spike_delta / alloc_b
            if spike_ratio >= spike_ratio_threshold:
                temp_spikes.append(
                    {
                        "pattern": "temporary_buffer_spike",
                        "sub_type": "step_peak_transient_surge",
                        "block_id": f"observation_{idx}_spike",
                        "observation_index": idx,
                        "addr": None,
                        "op_name": str(snap.get("peak_op") or snap.get("op_name") or "step_transient_workspace"),
                        "size_bytes": round(spike_delta, 2),
                        "steady_allocated_bytes": round(alloc_b, 2),
                        "peak_allocated_bytes": round(peak_b, 2),
                        "spike_ratio": round(spike_ratio, 6),
                        "step": step,
                        "reasons": [
                            f"Transient peak surge of {spike_delta / _BYTES_PER_MIB:.2f} MiB ({spike_ratio:.1%} above steady allocated)"
                        ],
                        "guidance": "Inspect peak operator workspace or logits materialization; chunk vocab/LM-head projection or cap HCCL/ACLNN workspace.",
                    }
                )

        if res_b is not None and res_b > 0 and alloc_b is not None and res_b >= alloc_b:
            unallocated_b = res_b - alloc_b
            split_b = _snapshot_bytes(snap, "inactive_split_bytes", "fragmented_bytes")
            if split_b is None and (
                (peak_b is not None and peak_b > alloc_b)
                or snap.get("failed_alloc")
                or snap.get("oom")
            ):
                split_b = unallocated_b
            if split_b is not None and split_b > unallocated_b:
                split_b = None
            idle_b = unallocated_b - (split_b or 0.0)
            if idle_b > 0:
                idle_reservations.append({
                    "step": step,
                    "timestamp_ns": snap.get("timestamp_ns"),
                    "device_id": snap.get("device_id"),
                    "component": snap.get("component"),
                    "bytes": round(idle_b, 2),
                    "reserved_ratio": round(idle_b / res_b, 6),
                    "fragmentation_measured": split_b is not None,
                })
            if not split_b:
                continue
            frag_ratio = split_b / res_b
            if frag_ratio >= high_fragmentation_threshold:
                severity = "high"
            elif frag_ratio >= moderate_fragmentation_threshold:
                severity = "moderate"
            else:
                severity = "low"
            if severity in {"high", "moderate"}:
                fragmentation_records.append(
                    {
                        "pattern": "allocator_fragmentation",
                        "step": step,
                        "allocated_bytes": round(alloc_b, 2),
                        "reserved_bytes": round(res_b, 2),
                        "unallocated_reserved_bytes": round(unallocated_b, 2),
                        "fragmented_bytes": round(split_b, 2),
                        "fragmentation_ratio": round(frag_ratio, 6),
                        "severity": severity,
                        "recommended_env": "PYTORCH_NPU_ALLOC_CONF=expandable_segments:True",
                        "guidance": (
                            f"NPU caching allocator holds {split_b / _BYTES_PER_MIB:.2f} MiB "
                            f"({frag_ratio:.1%} of reserved HBM) in inactive split blocks; set "
                            "PYTORCH_NPU_ALLOC_CONF=expandable_segments:True and pad dynamic shapes to fixed buckets."
                        ),
                    }
                )

    for label, collection, ref in (
        ("early_allocation", early_allocations, "early_allocation"),
        ("late_deallocation", late_deallocations, "late_deallocation"),
        ("temporary_buffer_spike", temp_spikes, "temporary_buffer_spike"),
        ("allocator_fragmentation", fragmentation_records, "allocator_fragmentation"),
    ):
        if not collection:
            continue
        first = collection[0]
        findings.append(
            {
                "finding_type": f"memory_{label}",
                "severity": "high" if label == "allocator_fragmentation" and first.get("severity") == "high" else "medium",
                "confidence": "high",
                "summary": (
                    f"Detected {len(collection)} {label} instance(s); "
                    + (
                        f"max fragmentation ratio {max(x['fragmentation_ratio'] for x in collection):.1%} "
                        f"(recommend {first['recommended_env']})."
                        if label == "allocator_fragmentation"
                        else f"top candidate {first['op_name']} ({first['size_bytes'] / _BYTES_PER_MIB:.2f} MiB)."
                    )
                ),
                "evidence_ref": ref,
                "evidence_scope": {"step": first.get("step"), "op_name": first.get("op_name")},
            }
        )

    max_frag = max((r["fragmentation_ratio"] for r in fragmentation_records), default=None)
    detected_any = bool(early_allocations or late_deallocations or temp_spikes or fragmentation_records)
    return {
        "status": "detected" if detected_any else ("clean" if (blocks or snapshots) else "not_applicable"),
        "early_allocation_count": len(early_allocations),
        "late_deallocation_count": len(late_deallocations),
        "temporary_buffer_spike_count": len(temp_spikes),
        "allocator_fragmentation_count": len(fragmentation_records),
        "max_fragmentation_ratio": max_frag,
        "expandable_segments_recommended": any(r["severity"] in {"high", "moderate"} for r in fragmentation_records),
        "early_allocations": early_allocations,
        "late_deallocations": late_deallocations,
        "temporary_buffer_spikes": temp_spikes,
        "allocator_fragmentation": fragmentation_records,
        "idle_reservation_count": len(idle_reservations),
        "idle_reservations": idle_reservations,
        "findings": findings,
    }


def detect_step_monotonic_leaks(
    step_snapshots: Sequence[Mapping[str, Any]] | None = None,
    *,
    memory_blocks: Sequence[Mapping[str, Any]] | None = None,
    warmup_steps: int = 1,
    min_post_warmup_steps: int = 3,
    min_leak_bytes: float = 1_048_576.0,
) -> dict[str, Any]:
    """Separate warmup/graph-bucket reservation growth from true post-warmup step_monotonic_leak."""
    raw_steps = step_snapshots or ()
    blocks = [_normalize_block(b, i) for i, b in enumerate(memory_blocks or [])]

    normalized_steps: list[dict[str, Any]] = []
    excluded = []
    seen_steps = set()
    for idx, row in enumerate(raw_steps):
        step_id = _opt_int(row.get("step")) if isinstance(row, Mapping) else None
        if step_id is None or step_id < 0 or step_id in seen_steps:
            excluded.append({"observation_index": idx, "reason": "invalid_or_duplicate_step"})
            continue
        seen_steps.add(step_id)
        alloc_b = _snapshot_bytes(row, "allocated_bytes", "used_bytes", "active_bytes", "allocated")
        res_b = _snapshot_bytes(row, "reserved_bytes", "reserved", "cached_bytes")
        phase = str(row.get("phase") or "").lower()
        is_warmup = bool(row.get("is_warmup", False)) or phase == "warmup"
        if alloc_b is None and res_b is None:
            continue
        normalized_steps.append(
            {
                "step": step_id,
                "allocated_bytes": alloc_b,
                "reserved_bytes": res_b,
                "is_warmup": is_warmup,
                "phase": phase or None,
            }
        )

    normalized_steps.sort(key=lambda r: r["step"])
    # Identify HAL / PTA unfreed or shadow-exit-freed candidate blocks
    leaked_candidates = [
        {
            "block_id": b["block_id"],
            "addr": b["addr"],
            "op_name": b["op_name"],
            "size_bytes": b["size_bytes"],
            "attr": b["attr"],
            "step": b["step"],
            "shadow_exit_free": b["shadow"],
            "leak_layer": "HAL" if b["attr"] == "HAL" else "PTA",
        }
        for b in blocks
        if b["unfreed"] or b["shadow"]
    ]

    explicit_warmup = [s for s in normalized_steps if s["is_warmup"]]
    if explicit_warmup:
        post_warmup = [s for s in normalized_steps if not s["is_warmup"]]
        warmup_slice = explicit_warmup
    else:
        warmup_slice = normalized_steps[: max(0, warmup_steps)]
        post_warmup = normalized_steps[max(0, warmup_steps) :]

    if len(post_warmup) < min_post_warmup_steps:
        return {
            "status": "insufficient_steps",
            "classification": "insufficient_steps",
            "leak_detected": False,
            "excluded_step_observations": excluded,
            "step_count": len(normalized_steps),
            "post_warmup_step_count": len(post_warmup),
            "warmup_growth_bytes": None,
            "total_post_warmup_growth_bytes": None,
            "leak_rate_bytes_per_step": None,
            "reserved_bucket_growth_bytes": None,
            "leaked_block_candidates": leaked_candidates,
            "findings": [],
        }

    alloc_series = [step["allocated_bytes"] for step in post_warmup]
    res_series = [step["reserved_bytes"] for step in post_warmup]
    complete_alloc = all(value is not None for value in alloc_series)
    warmup_values = [step["allocated_bytes"] for step in warmup_slice if step["allocated_bytes"] is not None]
    warmup_growth = round(alloc_series[0] - warmup_values[0], 2) if warmup_values and alloc_series[0] is not None else None
    deltas = [later - earlier for earlier, later in zip(alloc_series, alloc_series[1:])] if complete_alloc else []
    reserved_values = [value for value in res_series if value is not None]
    reserved_deltas = [later - earlier for earlier, later in zip(reserved_values, reserved_values[1:])]
    total_post_growth = round(alloc_series[-1] - alloc_series[0], 2) if complete_alloc else None
    reserved_post_growth = round(reserved_values[-1] - reserved_values[0], 2) if reserved_deltas else None
    positive_ratio = sum(delta > 0 for delta in deltas) / len(deltas) if deltas else None
    is_monotonic_leak = (
        positive_ratio is not None
        and positive_ratio >= 0.80
        and deltas[0] > 0
        and all(delta >= 0 for delta in deltas)
        and total_post_growth >= min_leak_bytes
    )

    findings: list[dict[str, Any]] = []
    if is_monotonic_leak:
        classification = "step_monotonic_leak"
        step_span = post_warmup[-1]["step"] - post_warmup[0]["step"]
        leak_rate = round(total_post_growth / step_span, 2)
        findings.append(
            {
                "finding_type": "memory_step_monotonic_leak",
                "severity": "high",
                "confidence": "high",
                "summary": (
                    f"Post-warmup step_monotonic_leak detected across steps "
                    f"{[s['step'] for s in post_warmup]}: allocated memory grew monotonically by "
                    f"{total_post_growth / _BYTES_PER_MIB:.2f} MiB ({leak_rate / _BYTES_PER_MIB:.3f} MiB/step)."
                ),
                "evidence_ref": "step_monotonic_leak",
                "evidence_scope": {
                    "post_warmup_steps": [s["step"] for s in post_warmup],
                    "leak_rate_bytes_per_step": leak_rate,
                    "total_post_warmup_growth_bytes": total_post_growth,
                },
            }
        )
    elif (warmup_growth or 0) > 0 or any(delta > 0 for delta in reserved_deltas):
        classification = "warmup_or_bucket_reservation_growth"
        leak_rate = 0.0 if complete_alloc else None
    elif not complete_alloc:
        classification = "insufficient_allocation_evidence"
        leak_rate = None
    else:
        classification = "stable"
        leak_rate = 0.0

    return {
        "status": "detected" if is_monotonic_leak else "clean" if complete_alloc else "insufficient_allocation_evidence",
        "classification": classification,
        "leak_detected": is_monotonic_leak,
        "excluded_step_observations": excluded,
        "step_count": len(normalized_steps),
        "warmup_steps": [s["step"] for s in warmup_slice],
        "post_warmup_steps": [s["step"] for s in post_warmup],
        "post_warmup_allocated_bytes": alloc_series,
        "post_warmup_reserved_bytes": res_series,
        "warmup_growth_bytes": warmup_growth,
        "total_post_warmup_growth_bytes": total_post_growth,
        "reserved_bucket_growth_bytes": reserved_post_growth,
        "leak_rate_bytes_per_step": leak_rate,
        "positive_step_transition_ratio": round(positive_ratio, 4) if positive_ratio is not None else None,
        "leaked_block_candidates": leaked_candidates,
        "guidance": (
            "Inspect Python history lists, KV/request metadata tables, or unfreed C++/PTA tensors "
            "accumulating per decode step; use msmemscope MSTX mark A/B/C diffing to isolate leaked blocks."
            if is_monotonic_leak
            else (
                "Observed memory increase is bounded warmup or caching-allocator bucket reservation growth, "
                "not a per-step monotonic leak."
                if classification == "warmup_or_bucket_reservation_growth"
                else None
            )
        ),
        "findings": findings,
    }


def run_memory_forensics(
    manifest: Mapping[str, Any] | str | Path | None = None,
    *,
    memory_blocks: Sequence[Mapping[str, Any]] | None = None,
    allocator_snapshots: Sequence[Mapping[str, Any]] | None = None,
    step_snapshots: Sequence[Mapping[str, Any]] | None = None,
    warmup_steps: int = 1,
    min_post_warmup_steps: int | None = None,
    min_leak_bytes: float | None = None,
    config: MemoryForensicsConfig = DEFAULT_MEMORY_FORENSICS_CONFIG,
) -> dict[str, Any]:
    """Run both memory inefficiency pattern scanning and step-monotonic leak detection."""
    resolved_min_steps = config.min_post_warmup_steps if min_post_warmup_steps is None else min_post_warmup_steps
    resolved_min_leak = float(config.min_leak_bytes) if min_leak_bytes is None else min_leak_bytes
    if isinstance(manifest, (str, Path)):
        from .memory_db import discover_memory_evidence

        manifest = discover_memory_evidence(manifest)
    if isinstance(manifest, Mapping):
        if memory_blocks is None:
            memory_blocks = manifest.get("memory_blocks") or manifest.get("block_events")
        if allocator_snapshots is None:
            allocator_snapshots = manifest.get("allocator_snapshots") or manifest.get("step_snapshots")
        if step_snapshots is None:
            step_snapshots = manifest.get("step_snapshots") or manifest.get("allocator_snapshots")
        if allocator_snapshots is None:
            allocator_snapshots = [
                {"device_id": device, "component": component, "timestamp_ns": stamp,
                 "allocated_bytes": allocated, "reserved_bytes": reserved}
                for device, record in (manifest.get("memory_record_by_device") or {}).items()
                for component, series in record["components"].items()
                for stamp, allocated, reserved in zip(
                    series["timestamps_ns"], series["total_allocated_bytes"], series["total_reserved_bytes"], strict=True
                )
            ]

    inefficiencies = analyze_memory_inefficiencies(
        memory_blocks,
        allocator_snapshots=allocator_snapshots,
        config=config,
    )
    leaks = detect_step_monotonic_leaks(
        step_snapshots,
        memory_blocks=memory_blocks,
        warmup_steps=warmup_steps,
        min_post_warmup_steps=resolved_min_steps,
        min_leak_bytes=resolved_min_leak,
    )
    return {
        "schema_version": MEMORY_FORENSICS_SCHEMA,
        "inefficiencies": inefficiencies,
        "memory_db_sources": manifest.get("memory_db_sources", {}) if isinstance(manifest, Mapping) else {},
        "step_leak_analysis": leaks,
        "findings": [*inefficiencies["findings"], *leaks["findings"]],
    }


__all__ = [
    "DEFAULT_MEMORY_FORENSICS_CONFIG",
    "MEMORY_FORENSICS_SCHEMA",
    "MemoryForensicsConfig",
    "analyze_memory_inefficiencies",
    "detect_step_monotonic_leaks",
    "run_memory_forensics",
]
