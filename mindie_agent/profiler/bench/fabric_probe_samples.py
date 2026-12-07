# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bounded JSON and JSONL fabric sample ingestion.

[Role]
  Preserve raw per-rank evidence while normalizing caller container carriers.
[Invariants]
  One bounded recursive snapshot precedes sample projection. Nested Mapping
  values and tuple arrays retain their metadata without caller mutation.
  Explicit terminal failure evidence dominates numeric measurement fields.
[Timeouts & Locks]
  Pure bounded container work; caller TimeoutError instances pass through.
[Side-Effect Policy]
  Read sample paths and their referenced campaign shards.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mindie_agent.contracts.wire import BENCH_OBSERVATION
from mindie_agent.profiler.sources.events import ProfilerUsageError
from mindie_agent.profiler.sources.values import (
    bounded_count,
    bounded_sequence,
    bounded_summary,
    decode_bounded_json,
    diagnostic_value,
)

_PRESETS_DOC = json.loads(
    (Path(__file__).resolve().parents[1] / "data" / "fabric_probe_presets.json").read_text(encoding="utf-8")
)
_SAMPLE_CFG = _PRESETS_DOC["sample_bounds"]
_US_PER_MS = float(_PRESETS_DOC["fit_bounds"]["ns_per_us"])
_MAX_REPEAT = int(_SAMPLE_CFG["max_repeat_index"])
_MAX_RANKS = int(_SAMPLE_CFG["max_ranks"])
_MAX_RANK_IDX = int(_SAMPLE_CFG["max_rank_index"])
_MAX_BYTES = 1 << int(_SAMPLE_CFG["max_bytes_shift"])

_RUN_FAILURE_STATUS = frozenset({"deadline_exceeded", "peer_aborted",
                                 "aborted", "abort", "cleanup_failed",
                                 "failed", "error", "partial"})
_CONTROL_KINDS = frozenset({"cleanup_failed", "abort", "deadline_exceeded",
                            "run_status", "error", "control", "failed"})

def _terminal_evidence(record: Mapping[str, Any]) -> bool:
    """Whole-run failure/control markers that override numeric fields.
    A terminal record may retain the previous measurement's ``bytes``,
    ``latency_us`` and even ``validated=True``.  The explicit failure/control
    evidence must be classified before any numeric sample projection.
    """
    kind = diagnostic_value(record.get("kind"))
    status = diagnostic_value(record.get("status"))
    return bool(
        (isinstance(kind, str) and kind in _CONTROL_KINDS)
        or record.get("cleanup_failed") is True
        or record.get("final_failure")
        or record.get("error")
        or record.get("aborted") is True
        or (isinstance(status, str) and status in _RUN_FAILURE_STATUS)
        or record.get("disqualified_reason"))

_CAMPAIGN_SCHEMA = "mindie-bench-campaign/1"
_OBS_V2_SCHEMA = "mindie-bench-observation/2"
_SKIP_OBS_RECORD_TYPES = frozenset({"case_complete", "case_outcome"})
_OK_OBS_STATUSES = frozenset({"ok", "completed", "passed", "success", "measured"})


def _read_samples(path: Path) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(BENCH_OBSERVATION.max_bytes + 1)
    if len(data) > BENCH_OBSERVATION.max_bytes:
        raise ProfilerUsageError(f"fabric probe sample file exceeds size limit: {path.name}")
    return data


def _campaign_items(document: Mapping[str, Any], root: Path | None) -> list[Any]:
    cases = document["cases"]
    if cases and root is None:
        raise ProfilerUsageError("campaign fabric samples require the manifest path to resolve run shards")
    descriptors = {row["path"]: row for row in document.get("run_shards") or ()}
    expected: dict[str, set[str]] = {}
    for entry in cases:
        expected.setdefault(entry["run_shard"], set()).update(entry["event_ids"])

    items: list[Any] = []
    for relative, sample_ids in expected.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or relative not in descriptors:
            raise ProfilerUsageError(f"invalid campaign fabric run shard: {relative}")
        data = _read_samples(path)
        if hashlib.sha256(data).hexdigest() != descriptors[relative]["observations_sha256"]:
            raise ProfilerUsageError(f"campaign fabric run shard digest mismatch: {relative}")
        matched = [row for row in _sample_documents(data) if row.get("schema") == _OBS_V2_SCHEMA
                   and row.get("sample_id") in sample_ids]
        if {row["sample_id"] for row in matched} != sample_ids:
            raise ProfilerUsageError(f"campaign fabric run shard missing observations: {relative}")
        items.extend(matched)
        bounded_count(len(items), "sample records", 0, 100_000)
    for fail_key in ("blocked_cases", "failed_cases", "worker_diagnostics"):
        for entry in document.get(fail_key) or ():
            status = str(entry.get("status") or "failed")
            items.append({**entry, "status": status, "validated": False,
                          "disqualified_reason": str(entry.get("reason") or status),
                          "_control_record": True})
    return items


def _device_timing_gap(record: Mapping[str, Any]) -> str | None:
    mode = record.get("timing_mode")
    if mode == "host_fallback":
        return "host_fallback"
    if mode not in ("eager", "stream_saturated"):
        return "device_timing_mode_unverified"
    source = record.get("timer_source")
    blocker = record.get("blocker")
    if source is None and isinstance(blocker, Mapping):
        source = blocker.get("mode")
    if source not in ("torch.npu.Event(enable_timing=True)", "device_event"):
        return "device_timer_source_unverified"
    completion = _num(record.get("device_completion_us"))
    if completion is None or completion <= 0:
        return "device_completion_absent"
    return None


def _normalize_v2_observation_item(item: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Fill fabric fields from ``mindie-bench-observation/2`` columns and expand rank maps."""
    if item.get("schema") != _OBS_V2_SCHEMA:
        return [item]
    out = dict(item)
    actual = out.get("actual_executed_shape") if isinstance(out.get("actual_executed_shape"), Mapping) else {}
    ident = out.get("identity") if isinstance(out.get("identity"), Mapping) else {}
    ident_shape = ident.get("shape") if isinstance(ident.get("shape"), Mapping) else {}
    if out.get("bytes") is None:
        candidate = out.get("work_bytes")
        if candidate is None:
            candidate = actual.get("bytes") if actual.get("bytes") is not None else ident_shape.get("bytes")
        if candidate is not None:
            out["bytes"] = candidate
    if out.get("latency_us") is None and out.get("duration_ms") is not None:
        dur_ms = _num(out.get("duration_ms"))
        if dur_ms is not None and dur_ms > 0:
            out["latency_us"] = dur_ms * _US_PER_MS
    if out.get("qualified") is False:
        out["device_completion_us"] = None
    if not out.get("tier") and out.get("route"):
        out["tier"] = out["route"]
    if not out.get("op"):
        out["op"] = out.get("bench_builder") or ident.get("implementation") or "unknown"
    rank_map = out.get("rank_latencies_us")
    if isinstance(rank_map, Mapping) and rank_map:
        expanded: list[Mapping[str, Any]] = []
        has_dev = _device_timing_gap(out) is None
        for rk_raw, lat_raw in rank_map.items():
            rank_text = str(rk_raw)
            rk = (
                int(rank_text) if len(rank_text) <= len(str(_MAX_RANK_IDX))
                and rank_text.isascii() and rank_text.isdecimal() else None
            )
            lat = _num(lat_raw)
            row_out = dict(out)
            for key in ("rank_latencies_us", "latency_us", "device_completion_us", "duration_ms"):
                row_out.pop(key, None)
            row_out["rank"] = rk if rk is not None else rank_text
            if rk != out.get("rank"):
                row_out.pop("realized_host_id", None)
            if rk is None or rk > _MAX_RANK_IDX or str(rk) != rank_text or lat is None or lat < 1e-6:
                row_out.update(
                    qualified=False, validated=False, disqualified_reason="rank_timing_invalid",
                    _control_record=True,
                )
            else:
                row_out["latency_us"] = lat
                if has_dev:
                    row_out["device_completion_us"] = lat
            expanded.append(row_out)
        return expanded
    return [out]


def _document_items(document: Any, root: Path | None = None) -> list[Any]:
    """Flatten one JSON document while preserving outer control evidence."""
    if isinstance(document, Mapping):
        if document.get("schema") == _CAMPAIGN_SCHEMA:
            return _campaign_items(document, root)
        if "samples" not in document:
            return [document]
        samples = document.get("samples")
        if isinstance(samples, (list, tuple)):
            items = list(bounded_sequence(samples, "samples", 100_000))
        elif isinstance(samples, Mapping):
            items = [samples]
        else:
            items = []
        outer = {key: value for key, value in document.items()
                 if key != "samples"}
        if outer and _terminal_evidence(outer):
            items.insert(0, {**outer, "_control_record": True,
                             "_wrapper_control": True})
        return items
    if isinstance(document, (list, tuple)):
        bounded_sequence(document, "sample document", 100_000)
        items: list[Any] = []
        for entry in document:
            items.extend(_document_items(entry, root))
            bounded_count(len(items), "sample document items", 0, 100_000)
        return items
    return []

def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not -1e12 <= value <= 1e12:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None

def _sample_documents(payload: Any, root: Path | None = None) -> list[Any]:
    if isinstance(payload, (Mapping, list, tuple)):
        return _document_items(payload, root)
    text = (payload.decode("utf-8") if isinstance(payload, bytes) else payload).strip()
    if not text:
        raise ProfilerUsageError("fabric probe output is empty")
    try:
        parsed = decode_bounded_json(text)
    except ValueError:
        raw = []
        for line in filter(str.strip, text.splitlines()):
            try:
                item = decode_bounded_json(line)
            except ValueError as exc:
                raise ProfilerUsageError("invalid fabric probe line: " + bounded_summary(str(exc))) from exc
            raw.extend(_document_items(item, root))
            bounded_count(len(raw), "sample records", 0, 100_000)
        return raw
    return _document_items(parsed, root)


def parse_fabric_probe_samples(
    payload: Path | str | bytes | Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Parse JSON/JSONL records or follow run shards from a manifest path."""
    if isinstance(payload, Path):
        raw = _sample_documents(_read_samples(payload), payload.resolve().parent)
    else:
        raw = _sample_documents(bounded_sequence([payload], "sample input")[0])
    bounded_count(len(raw), "sample records", 0, 100_000)
    expanded_raw: list[Mapping[str, Any]] = []
    for raw_item in raw:
        if not isinstance(raw_item, Mapping):
            continue
        rec_type = raw_item.get("record_type")
        if rec_type in _SKIP_OBS_RECORD_TYPES:
            status_val = str(raw_item.get("status") or "").strip().lower()
            if _terminal_evidence(raw_item) or (rec_type == "case_outcome" and status_val not in _OK_OBS_STATUSES):
                expanded_raw.append({
                    **dict(raw_item),
                    "validated": False,
                    "disqualified_reason": str(raw_item.get("reason") or status_val or "case_outcome_failed"),
                    "_control_record": True,
                })
            continue
        expanded_raw.extend(_normalize_v2_observation_item(raw_item))
    parsed_records: list[dict[str, Any]] = []
    for item in expanded_raw:
        if item.get("_control_record") is True:
            parsed_records.append({key: diagnostic_value(value) for key, value in item.items()})
            continue
        if _terminal_evidence(item):
            parsed_records.append({**{key: diagnostic_value(value) for key, value in item.items()}, "_control_record": True})
            continue
        for key, low, maximum in (("repeat_index", 0, _MAX_REPEAT), ("round_index", 0, _MAX_REPEAT),
                                  ("hops", 0, _MAX_RANKS),
                                  ("rails", 1, _MAX_RANKS),
                                  ("rank", 0, _MAX_RANK_IDX), ("group_size", 1, _MAX_RANKS),
                                  ("bytes", 0, _MAX_BYTES), ("world_size", 1, _MAX_RANKS),
                                  ("local_rank", 0, _MAX_RANK_IDX), ("iterations", 1, _MAX_REPEAT),
                                  ("warmup", 0, _MAX_REPEAT)):
            if item.get(key) is not None:
                bounded_count(item[key], key, low, maximum)
        if item.get("group_ranks") is not None:
            for rank in bounded_sequence(item["group_ranks"], "group_ranks", _MAX_RANKS):
                bounded_count(rank, "group rank", 0, _MAX_RANK_IDX)
        nbytes, latency = item.get("bytes"), _num(item.get("latency_us"))
        if "latency_us" in item and (latency is None or latency < 1e-6):
            raise ProfilerUsageError("latency_us must be a non-boolean number in [1e-6, 1e12]")
        for field in ("clock_mhz", "monotonic_s", "enqueue_us", "device_completion_us"):
            if item.get(field) is not None and _num(item[field]) is None:
                raise ProfilerUsageError(f"{field} must be a finite non-boolean number in [-1e12, 1e12]")
        for field in ("send_counts", "recv_counts"):
            counts = item.get(field)
            if counts is None:
                continue
            if isinstance(counts, (str, bytes)) or not isinstance(counts, (list, tuple)):
                raise ProfilerUsageError(f"{field} must be a list of element counts")
            for count in bounded_sequence(counts, field, _MAX_RANKS):
                bounded_count(count, f"{field} entry", 0, _MAX_BYTES)
        if nbytes is None or latency is None or latency <= 0:
            if item.get("validated") is False:
                parsed_records.append({**dict(item), "_control_record": True})
            continue
        prior_rank = item.get("_rank_invalid")
        prior_size = item.get("_group_size_invalid")
        prior_group = item.get("_group_ranks_invalid")
        raw_rank = item.get("rank")
        rank_invalid = prior_rank is not None or (raw_rank is not None and (
            isinstance(raw_rank, bool) or not isinstance(raw_rank, int)
            or raw_rank < 0))
        raw_group = item.get("group_ranks")
        group_invalid = prior_group is not None or (raw_group is not None and (
            isinstance(raw_group, (str, bytes))
            or not isinstance(raw_group, (list, tuple))
            or any(isinstance(entry, bool) or not isinstance(entry, int)
                   or entry < 0 for entry in raw_group)
            or len(set(raw_group)) != len(raw_group)))
        raw_size = item.get("group_size")
        size_invalid = prior_size is not None or (raw_size is not None and (
            isinstance(raw_size, bool) or not isinstance(raw_size, int)
            or raw_size <= 0))
        if (not size_invalid and raw_size is not None
                and isinstance(raw_group, (list, tuple)) and not group_invalid
                and int(raw_size) != len(raw_group)):
            size_invalid = True
        if size_invalid:
            group_size = None
        elif raw_size is not None:
            group_size = int(raw_size)
        elif isinstance(item.get("group_size"), int) \
                and not isinstance(item.get("group_size"), bool):
            group_size = int(item["group_size"])
        elif isinstance(raw_group, (list, tuple)):
            group_size = len(raw_group)
        else:
            group_size = None
        parsed_records.append({
            **dict(item), "bytes": int(nbytes), "latency_us": latency,
            "tier": str(item.get("tier") or "unidentified"),
            "op": str(item.get("op") or "unknown"),
            "group_size": group_size,
            "protocol": str(item.get("protocol") or "unspecified"),
            "regime": str(item.get("regime") or "isolated"),
            "rank": None if rank_invalid else (
                int(raw_rank) if raw_rank is not None
                else item.get("rank") if isinstance(item.get("rank"), int)
                and not isinstance(item.get("rank"), bool) else None),
            "_rank_invalid": (prior_rank if prior_rank is not None
                              else bounded_summary(raw_rank) if rank_invalid else None),
            "_group_size_invalid": (prior_size if prior_size is not None
                                    else bounded_summary(raw_size) if size_invalid else None),
            "_group_ranks_invalid": (prior_group if prior_group is not None
                                     else bounded_summary(raw_group) if group_invalid else None),
            "group_ranks": None if group_invalid else (
                list(raw_group) if isinstance(raw_group, (list, tuple))
                else None),
            "_parsed_fabric_sample": True,
        })
    if not parsed_records:
        raise ProfilerUsageError("fabric probe produced no usable samples")
    return parsed_records

# Injected verbatim into the standalone probe script (it owns ``PLAN``).
SPLIT_HELPERS = r"""_FABRIC_ABI_MAP = {
    "tensor_copy": "aclnnInplaceCopy",
    "all_reduce": "hcclAllReduce",
    "all_gather": "hcclAllGather",
    "reduce_scatter": "hcclReduceScatter",
    "all_to_all": "hcclAlltoAll",
    "all_to_all_v": "hcclAlltoAllV",
    "send_recv": "hcclSendRecv",
}
def _sample_id(tier, op, size, rank, repeat_index, split_style, timing_mode):
    payload = json.dumps([PLAN.get("plan_id"), _RUN_ID, tier, op, int(size), str(rank),
                          int(repeat_index), split_style, timing_mode], sort_keys=True)
    return "fp-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]
def _sample_identity(item, size, rank, timing_mode):
    sku = PLAN.get("sku") or PLAN.get("hardware") or (BENCH_PLAN_V2.get("sku") if isinstance(BENCH_PLAN_V2, dict) else None) or "declared"
    op_name = str(item.get("op") or "")
    impl = str(item.get("upstream_abi") or _FABRIC_ABI_MAP.get(op_name) or "hccl")
    return {"level": "operator", "boundary": "device_kernel",
            "hardware": str(sku),
            "implementation": impl, "phase": "fabric",
            "shape": {"bytes": int(size), "group_size": len(item.get("group_ranks") or ())},
            "dtype": "fp32", "layout": "ND",
            "execution": {"mode": timing_mode, "protocol": item.get("protocol")}}
def _all_to_all_v_send(rank, group_size, total_elements, style):
    quotient, remainder = divmod(int(total_elements), int(group_size))
    base = [quotient + (1 if index < remainder else 0) for index in range(int(group_size))]
    send = [base[(peer - rank) % int(group_size)] for peer in range(int(group_size))]
    if style == "skew_circulant" and int(group_size) >= 2:
        moved = send[(rank + 1) % int(group_size)] // 2
        if moved:
            send[(rank + 1) % int(group_size)] -= moved
            send[(rank + 2) % int(group_size)] += moved
    return send
def _round_pair(rounds, cursor, rank):
    if not rounds:
        return None, None
    pairs = rounds[int(cursor) % len(rounds)]
    for pair in pairs:
        if rank in pair:
            return pair, 1000 + int(pair[0]) * 4096 + int(pair[1])
    return None, None
def _all_to_all_v_counts(rank, group_size, total_elements, style):
    send = _all_to_all_v_send(rank, group_size, total_elements, style)
    recv = [_all_to_all_v_send(source, group_size, total_elements, style)[rank]
            for source in range(int(group_size))]
    if sum(send) != int(total_elements) or sum(recv) != int(total_elements):
        raise ProfilerUsageError("all_to_all_v split sizes do not conserve elements")
    return send, recv
"""

