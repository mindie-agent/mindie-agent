# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Observation capture ingestion, verification, schema validation and storage.

[Role] Load, validate, verify, and persist profiling observation captures
  and kernel API requirement manifests.
[Invariants] Rejects corrupt or mismatched capture metadata fail-closed.
[Timeouts & Locks] Local JSON/filesystem access only; no locks.
[Side-Effect Policy] Writes only to caller-supplied store directories."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import re
import sqlite3
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import partial
from hashlib import sha256
from itertools import groupby
from pathlib import Path, PurePosixPath
from statistics import median as sample_median
from typing import Any

from mindie_agent.sim.prediction.call_builders import (
    ACTIVATION_CALLS,
    ActivationCall,
    ActivationCallSpec,
    build_activation_call,
    call_costs,
)
from mindie_agent.sim.prediction.operators.grouped_moe.call_grouped import (
    API,
    NZ_LAYOUT,
    QuantizedGroupedCall,
    build_quantized_grouped_call,
)
from mindie_agent.sim.prediction.operators.grouped_moe.call_grouped import (
    PRODUCER_SHA256 as GROUPED_PRODUCER_SHA256,
)
from mindie_agent.sim.prediction.operators.linear_attention.call_gdn import make_call
from mindie_agent.sim.prediction.program.primitives import PrimitiveKey
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import DieIndex, GlobalRank, RankCoord

try:
    import ijson
except ImportError:  # pragma: no cover - stdlib fallback when ijson is absent
    ijson = None


PROFILER_API_REQUIREMENT = "Use a MindIE Agent installation that includes profiler capture support."

class _Moments:
    """Constant-memory exact moments; no invented quantiles from chunk stats."""

    def __init__(self):
        self.count = 0
        self.total = 0.0
        self.minimum = math.inf
        self.maximum = -math.inf

    def add(self, value):
        self.count += 1
        self.total += value
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)

    def summary(self):
        return {} if not self.count else {
            "count": self.count, "mean": self.total / self.count,
            "min": self.minimum, "max": self.maximum,
        }


def _stream_service_observation(stream, wanted):
    request_fields = {"ok", "completion_tokens", "decode_ms", "ttft_ms", "n_text_chunks"}
    record, request = {}, {}
    tpot, last_text_e2e = _Moments(), _Moments()
    observed_requests = successful = exact_usage = output_tokens = 0
    # Parse scalar leaves so token arrays and full response text are never
    # accumulated, even in captures hundreds of megabytes in size.
    for prefix, event, value in ijson.parse(stream, use_float=True):
        if prefix == "per_request.item" and event == "start_map":
            request = {}
        elif prefix == "per_request.item" and event == "end_map":
            observed_requests += 1
            if request.get("ok"):
                successful += 1
                tokens = request.get("completion_tokens")
                decode = request.get("decode_ms")
                first = request.get("ttft_ms")
                if tokens is not None:
                    exact_usage += 1
                    output_tokens += tokens
                    if tokens > 1 and decode is not None:
                        tpot.add(decode / (tokens - 1))
                if first is not None and decode is not None:
                    last_text_e2e.add(first + decode)
        elif prefix.startswith("per_request.item.") and event in {"number", "boolean", "null"}:
            key = prefix.removeprefix("per_request.item.")
            if key in request_fields:
                request[key] = value
        keys = prefix.split(".")
        if keys[0] not in wanted or len(keys) > 2 or event not in {"string", "number", "boolean", "null"}:
            continue
        if len(keys) == 1:
            record[keys[0]] = value
        else:
            record.setdefault(keys[0], {})[keys[1]] = value
    return (record, tpot, last_text_e2e, observed_requests, successful,
            exact_usage, output_tokens)


def _summarize_service_document(doc, wanted):
    record = {}
    tpot, last_text_e2e = _Moments(), _Moments()
    observed_requests = successful = exact_usage = output_tokens = 0
    if isinstance(doc, dict):
        for key in wanted:
            if key not in doc:
                continue
            val = doc[key]
            if not isinstance(val, (dict, list)):
                record[key] = val
            elif isinstance(val, dict):
                for subkey, subval in val.items():
                    if not isinstance(subval, (dict, list)):
                        record.setdefault(key, {})[subkey] = subval
        per_req = doc.get("per_request")
        if isinstance(per_req, list):
            for item in per_req:
                if not isinstance(item, dict):
                    continue
                observed_requests += 1
                if item.get("ok") is True:
                    successful += 1
                    tokens = item.get("completion_tokens")
                    decode = item.get("decode_ms")
                    first = item.get("ttft_ms")
                    if isinstance(tokens, (int, float)) and not isinstance(tokens, bool):
                        exact_usage += 1
                        output_tokens += tokens
                        if tokens > 1 and isinstance(decode, (int, float)) and not isinstance(decode, bool):
                            tpot.add(decode / (tokens - 1))
                    if (isinstance(first, (int, float)) and not isinstance(first, bool)
                            and isinstance(decode, (int, float)) and not isinstance(decode, bool)):
                        last_text_e2e.add(first + decode)
    return (record, tpot, last_text_e2e, observed_requests, successful,
            exact_usage, output_tokens)


def service_observation(path):
    wanted = {"label", "model", "input_len", "output_len", "concurrency", "num_prompts",
              "n_ok", "n_failed", "wall_s", "ttft_ms", "tpot_ms", "e2e_ms",
              "output_tokens_per_s", "total_output_tokens", "output_throughput",
              "output_throughput_tok_s", "token_exact"}
    if ijson is not None:
        with Path(path).open("rb") as stream:
            stats = _stream_service_observation(stream, wanted)
    else:
        with Path(path).open("rb") as stream:
            doc = json.load(stream)
        stats = _summarize_service_document(doc, wanted)
    (record, tpot, last_text_e2e, observed_requests, successful,
     exact_usage, output_tokens) = stats
    if "n_ok" not in record or "ttft_ms" not in record:
        raise ValueError("not_a_raw_service_measurement")
    # The historical bench_stream producer divides by nonempty SSE events,
    # which can carry multiple speculative tokens. Preserve that original
    # statistic, but normalize TPOT only from actual usage and elapsed decode.
    record["reported_metrics"] = {key: record.pop(key) for key in
                                  ("tpot_ms", "e2e_ms", "output_throughput_tok_s",
                                   "output_tokens_per_s", "output_throughput", "total_output_tokens")
                                  if key in record}
    record["tpot_ms"] = tpot.summary()
    record["e2e_ms"] = last_text_e2e.summary()
    complete_usage = successful == exact_usage == record["n_ok"] and successful > 0
    record["normalization"] = {
        "per_request_records": observed_requests,
        "successful_requests": successful, "requests_with_usage": exact_usage,
        "tpot": "per-request decode_ms / (usage.completion_tokens - 1)",
        "e2e": "first text latency + first-to-last text elapsed time",
        "quantiles": "not reconstructed from source chunk-interval quantiles",
    }
    wall = record.get("wall_s")
    record["output_tps"] = output_tokens / wall if complete_usage and wall and wall > 0 else None
    record["source"] = str(Path(path).resolve())
    record["boundary"] = "client_stream"
    return record


def compare(prediction, observed, *, boundary, statistics=("p50", "mean")):
    if observed.get("boundary") != boundary:
        raise ValueError("observation_boundary_conflicts_with_declared_source_boundary")
    rows = []
    for name in ("ttft_ms", "tpot_ms", "e2e_ms"):
        actual = observed.get(name, {})
        for statistic in statistics:
            measured = actual.get(statistic, actual.get("median") if statistic == "p50" else None)
            estimated = prediction["metrics"].get(name, {}).get(statistic)
            if measured is None or estimated is None:
                continue
            rows.append({"metric": name, "statistic": statistic, "predicted": estimated,
                         "observed": measured, "error": estimated - measured,
                         "relative_error": (estimated / measured - 1) if measured else None})
    measured, estimated = observed.get("output_tps"), prediction["metrics"].get("output_tps")
    if measured is not None and estimated is not None:
        rows.append({"metric": "output_tps", "statistic": "aggregate", "predicted": estimated,
                     "observed": measured, "error": estimated - measured,
                     "relative_error": estimated / measured - 1 if measured else None})
    matching = prediction.get("metric_boundary") == boundary
    return {"schema": "mindie-sim.validation/1", "source": observed.get("source"),
            "prediction_boundary": prediction.get("metric_boundary"), "observation_boundary": boundary,
            "comparable": matching, "rows": rows, "normalization": observed.get("normalization"),
            "boundary_difference": None if matching else
            "Client observations include transport and frontend work outside device token commitment."}






CAPTURE_URI_SCHEME = "capture://"
_JSON_SUFFIXES = frozenset({".json", ".jsonl", ".ndjson"})
_JSONL_SUFFIXES = frozenset({".jsonl", ".ndjson"})
_CAPTURE_EVENT_KEYS = frozenset({"events", "event_ids"})
_CAPTURE_CONTAINERS = frozenset({"boundary", "metadata", "payload"})
_NS_PER_US = 1000
_NS_PER_MS = 1000 * _NS_PER_US
_CSV_TIME_SCALE = {"ns": 1, "us": _NS_PER_US, "ms": _NS_PER_MS}
_CAPTURE_ROUNDING_NS = 1
_FIRST_SOURCE_ROW = 1
# msprof packs the device ID below the track type and host PID.
_ASCEND_DEVICE_ID_MASK = 0x1F
_ASCEND_TRACK_TYPE_MASK = 0x3E0
_ASCEND_HARDWARE_TRACK = 0x1C0
_TRACE_GLOBAL_RANK_LABEL = re.compile(r"rank(?: id)?[ _:-]+(?P<rank>[0-9]+)", re.IGNORECASE)
_TRACE_LOCAL_DEVICE_LABEL = re.compile(r"(?:device|npu)(?: id)?[ _:-]+(?P<device>[0-9]+)", re.IGNORECASE)
_TRACE_GLOBAL_RANK_KEYS = ("device_rank", "rank_id", "rank")
_TRACE_LOCAL_DEVICE_KEYS = ("device_id", "device", "Device_id", "Device Id", "Device ID")
_TRACE_RANK_KEYS = (*_TRACE_GLOBAL_RANK_KEYS, *_TRACE_LOCAL_DEVICE_KEYS)
_TRACE_HOST_CATEGORIES = frozenset({"cpu_op", "python_function", "cann_api", "host"})
_EVENT_ID_KEYS = ("event_id", "id", "name")
_TASK_ID_KEYS = ("Task Id", "Task ID", "task_id", "taskId")
_CONNECTION_ID_KEYS = ("Connection Id", "Connection ID", "connection_id", "connectionId")
_CALL_ID_KEYS = ("Call Id", "Call ID", "call_id", "callId", "Host Call Id", "host_call_id", "aclnn_call_id", "Api Id", "api_id")
_STREAM_ID_KEYS = ("Stream Id", "Stream ID", "Physic Stream Id", "stream_id", "streamId", "stream")
_JSON_ROW_KEYS = frozenset((*_EVENT_ID_KEYS, *_TRACE_RANK_KEYS, *_TASK_ID_KEYS, *_CONNECTION_ID_KEYS,
                            *_STREAM_ID_KEYS, *_CALL_ID_KEYS, "ph", "pid", "tid", "args"))
_HOST_API_PREFIXES = ("aclnn", "aclop", "hccl", "Hccl", "aten::", "npu_", "ops.")
_SELECTOR_PREFIXES = ("row:", "task:", "conn:", "stream:", "dev:")
_JSON_START_KEYS = ("start_time", "start_ts", "start", "timestamp", "ts")
_JSON_END_KEYS = ("end_time", "end_ts", "end")
_JSON_DURATION_KEYS = ("duration", "dur")
_JSON_TIME_KEYS = frozenset(
    field for names in (_JSON_START_KEYS, _JSON_END_KEYS, _JSON_DURATION_KEYS)
    for name in names for field in (name, *(f"{name}_{unit}" for unit in _CSV_TIME_SCALE))
) | {"unit", "time_unit"}
_CAPTURE_META_KEYS = frozenset({
    "device_ranks", "ranks", "profiled_ranks", "device_rank", "rank",
    "clock_domain", "clock_operator", "start_event", "end_event",
})
L1_COMPOSITE_BOUNDARY_KINDS = frozenset({"aclnn_call", "native_composite", "hccl_api", "single_operator",
                                        "collective_call", "npu_event_call"})
L3_BOUNDARY_KINDS = frozenset({"model_step", "service_step", "e2e_step", "device_only_step", "host_device_step"})

_KernelOccurrence = tuple[int, int]  # (device rank, one-based source row)
_RankWindows = Mapping[int, tuple[Decimal, Decimal]]
_HostThread = tuple[int | str, int | str]
_HostLaunch = tuple[_HostThread, Decimal, Decimal]


@dataclass(frozen=True, slots=True)
class CaptureVerificationReceipt:
    selected_kernels: frozenset[_KernelOccurrence]
    window_kernels: frozenset[_KernelOccurrence] | None = None


@dataclass(frozen=True, slots=True)
class _CaptureRow:
    rank: int
    record: int
    names: frozenset[str]
    start: Decimal | None
    end: Decimal
    stream: str | None = None
    call_id: str | None = None
    connection_id: str | None = None

    @property
    def occurrence(self) -> _KernelOccurrence:
        return self.rank, self.record


def resolve_capture_file(
    capture_uri: str, source_ref: tuple[tuple[str, str], ...], *,
    capture_root: Path | None, capture_files: Mapping[str, str | Path] | None,
    case_id: str, raw_sha256: str,
) -> Path | None:
    """Resolve an optional local capture file without storing host paths in manifests."""
    if capture_files:
        for key in (case_id, capture_uri, raw_sha256.lower()):
            if key and key in capture_files:
                resolved = Path(capture_files[key])
                if not resolved.is_file():
                    raise ModelingError(f"capture_file_missing:{case_id}")
                return resolved
    if capture_root is None:
        return None
    candidates = []
    if capture_uri and capture_uri.startswith(CAPTURE_URI_SCHEME):
        rel = capture_uri[len(CAPTURE_URI_SCHEME):].lstrip("/")
        rel_path = PurePosixPath(rel)
        if ".." in rel_path.parts or not rel_path.parts:
            raise ModelingError(f"capture_uri_path_unsafe:{case_id}")
        candidates = [
            capture_root / rel_path,
            *([capture_root / f"{rel}.json"] if not rel_path.suffix else []),
            capture_root / rel_path.name,
        ]
    if rel_ref := dict(source_ref).get("relative_path"):
        candidates.append(capture_root / PurePosixPath(rel_ref))
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _collect_event_names(raw_events: Any) -> set[str]:
    names: set[str] = set()
    if isinstance(raw_events, Sequence) and not isinstance(raw_events, (str, bytes)):
        for item in raw_events:
            if isinstance(item, str) and item.strip():
                names.add(item.strip())
            elif isinstance(item, Mapping):
                for field in ("event_id", "id", "name"):
                    if isinstance(val := item.get(field), str) and val.strip():
                        names.add(val.strip())
    return names


def _row_event_and_clock_info(
    row: Mapping[str, Any],
) -> tuple[set[str], list[Any], dict[str, list[Any]], bool]:
    ev_names: set[str] = set()
    row_clocks: list[Any] = []
    item_clocks: dict[str, list[Any]] = {}
    has_boundary = False
    for container in (row, row.get("boundary"), row.get("metadata")):
        if not isinstance(container, Mapping):
            continue
        if "clock_operator" in container:
            row_clocks.append(container["clock_operator"])
        for field in ("event_id", "id", "name", "start_event", "end_event"):
            if isinstance(val := container.get(field), str) and val.strip():
                ev_names.add(val.strip())
                if field in ("start_event", "end_event"):
                    has_boundary = True
        for key in ("event_ids", "events"):
            raw_ev = container.get(key)
            ev_names |= _collect_event_names(raw_ev)
            if isinstance(raw_ev, Sequence) and not isinstance(raw_ev, (str, bytes)):
                for item in raw_ev:
                    if isinstance(item, Mapping) and "clock_operator" in item:
                        for ev in _collect_event_names((item,)):
                            item_clocks.setdefault(ev, []).append(item["clock_operator"])
    return ev_names, row_clocks, item_clocks, has_boundary


def _iter_capture_rows(
    events: Iterator[tuple[str, Any]], first: tuple[str, Any], *,
    read_value: Callable[..., Any], skip_value: Callable[..., Any], trace: bool = False,
) -> Iterator[tuple[bool, Mapping[str, Any]]]:
    """Yield individual trace rows and compact headers from the streaming parser."""
    if first[0] == "start_array":
        while (item := next(events))[0] != "end_array":
            row = read_value(events, item)
            if isinstance(row, Mapping):
                yield trace or _is_trace_row(row), row
            elif trace:
                raise ModelingError("capture_trace_requires_object_rows")
            elif isinstance(row, str) and not trace:
                yield False, {"event_id": row}
        return
    if first[0] != "start_map":
        raise ModelingError("capture_json_requires_object_or_array")
    header = {}
    while (entry := next(events))[0] != "end_map":
        key, item = str(entry[1]), next(events)
        kind, _ = item
        if key in _CAPTURE_META_KEYS or key in _JSON_ROW_KEYS or key in _JSON_TIME_KEYS:
            header[key] = read_value(events, item)
        elif key == "traceEvents":
            if kind != "start_array":
                raise ModelingError("capture_trace_requires_array")
            yield from _iter_capture_rows(events, item, read_value=read_value, skip_value=skip_value, trace=True)
        elif key in _CAPTURE_EVENT_KEYS and kind == "start_array" or key in _CAPTURE_CONTAINERS and kind == "start_map":
            yield from _iter_capture_rows(events, item, read_value=read_value, skip_value=skip_value)
        else:
            skip_value(events, item)
    if header:
        yield _is_trace_row(header), header


def _is_trace_row(row: Mapping[str, Any]) -> bool:
    return "ph" in row and ("pid" in row or "ts" in row)


def _iter_jsonl_capture_rows(rows: Iterator[Mapping[str, Any]]) -> Iterator[tuple[bool, Mapping[str, Any]]]:
    for row in rows:
        yield _is_trace_row(row), row
        for key in ("events", "traceEvents"):
            if isinstance(nested := row.get(key), list):
                for item in nested:
                    if isinstance(item, Mapping):
                        yield key == "traceEvents" or _is_trace_row(item), item


def _trace_args(row: Mapping[str, Any]) -> Mapping[str, Any]:
    args = row.get("args")
    return args if isinstance(args, Mapping) else {}


def _trace_coords(row: Mapping[str, Any]) -> tuple[GlobalRank | None, DieIndex | None]:
    args = _trace_args(row)
    global_ranks = {
        int(value) for source in (row, args) for key in _TRACE_GLOBAL_RANK_KEYS
        if (value := source.get(key)) is not None and not isinstance(value, bool)
        and str(value).isascii() and str(value).isdecimal()
    }
    local_devices = {
        int(value) for source in (row, args) for key in _TRACE_LOCAL_DEVICE_KEYS
        if (value := source.get(key)) is not None and not isinstance(value, bool)
        and str(value).isascii() and str(value).isdecimal()
    }
    for source in (row, args):
        if isinstance(coord := source.get("rank_coord"), RankCoord):
            global_ranks.add(int(coord.global_rank))
            local_devices.add(int(coord.die_index))
    if len(global_ranks) > 1 or len(local_devices) > 1:
        raise ModelingError("capture_rank_mismatch:conflicting_trace_rank_fields")
    g_rank = GlobalRank(next(iter(global_ranks))) if global_ranks else None
    l_dev = DieIndex(next(iter(local_devices))) if local_devices else None
    return g_rank, l_dev


def _trace_rank(row: Mapping[str, Any]) -> int | None:
    g_rank, l_dev = _trace_coords(row)
    return int(g_rank) if g_rank is not None else (int(l_dev) if l_dev is not None else None)


def _trace_process_coords(row: Mapping[str, Any]) -> tuple[GlobalRank | None, DieIndex | None]:
    label = str(_trace_args(row).get("name", ""))
    row_rank, row_device = _trace_coords(row)
    pid = row.get("pid")
    track_rank = GlobalRank(int(m["rank"])) if (m := _TRACE_GLOBAL_RANK_LABEL.fullmatch(label)) else None
    track_device: DieIndex | None = None
    if device := _TRACE_LOCAL_DEVICE_LABEL.fullmatch(label):
        track_device = DieIndex(int(device["device"]))
    elif (label == "Ascend Hardware" and type(pid) is int and pid >= _ASCEND_HARDWARE_TRACK
          and pid & _ASCEND_TRACK_TYPE_MASK == _ASCEND_HARDWARE_TRACK):
        track_device = DieIndex(pid & _ASCEND_DEVICE_ID_MASK)
    if row_rank is not None and track_rank is not None and row_rank != track_rank:
        raise ModelingError("capture_rank_mismatch:conflicting_trace_process_rank_fields")
    if row_device is not None and track_device is not None and row_device != track_device:
        raise ModelingError("capture_rank_mismatch:conflicting_trace_process_rank_fields")
    return (row_rank if row_rank is not None else track_rank,
            row_device if row_device is not None else track_device)


def _record_trace_pid_rank(meta: dict[str, Any], pid: int | str, row: Mapping[str, Any]) -> None:
    args = _trace_args(row)
    g_ranks = {
        int(v) for src in (row, args) for k in _TRACE_GLOBAL_RANK_KEYS
        if (v := src.get(k)) is not None and not isinstance(v, bool)
        and str(v).isascii() and str(v).isdecimal()
    }
    for src in (row, args):
        if isinstance(coord := src.get("rank_coord"), RankCoord):
            g_ranks.add(int(coord.global_rank))
    if len(g_ranks) != 1:
        return
    r_val = next(iter(g_ranks))
    pid_ranks = meta.setdefault("_trace_pid_ranks", {})
    if pid not in pid_ranks:
        pid_ranks[pid] = r_val
    elif pid_ranks[pid] != r_val:
        pid_ranks[pid] = None


_TRACE_HOST_PROCESS_TOKENS = frozenset({"python", "python3", "pytorch", "cpu", "host", "cann", "ascendcl", "runtime"})


def _is_host_process_label(label: str) -> bool:
    low = label.strip().lower()
    if not low or low == "ascend hardware":
        return False
    first = low.split()[0]
    return low in _TRACE_HOST_PROCESS_TOKENS or first in _TRACE_HOST_PROCESS_TOKENS


def _capture_metadata(
    rows: Iterator[tuple[bool, Mapping[str, Any]]], target_events: frozenset[str] | None,
    expected_clock_operator: str | None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    found: set[str] = set()
    rank_columns: set[int] = set()
    for trace, row in rows:
        if trace:
            processes = meta.setdefault("_trace_processes", {})
            host_processes = meta.setdefault("_trace_host_processes", set())
            pid = row.get("pid")
            if row.get("ph") == "M" and row.get("name") == "process_name" and isinstance(pid, (int, str)):
                label = str(_trace_args(row).get("name", ""))
                if _is_host_process_label(label):
                    if pid in processes:
                        raise ModelingError("capture_rank_mismatch:conflicting_trace_process_ranks")
                    host_processes.add(pid)
                else:
                    coords = _trace_process_coords(row)
                    if coords[0] is not None or coords[1] is not None:
                        if pid in host_processes or processes.setdefault(pid, coords) != coords:
                            raise ModelingError("capture_rank_mismatch:conflicting_trace_process_ranks")
                    else:
                        if pid in processes:
                            raise ModelingError("capture_rank_mismatch:conflicting_trace_process_ranks")
                        host_processes.add(pid)
            elif row.get("ph") == "X" and isinstance(pid, (int, str)):
                _record_trace_pid_rank(meta, pid, row)
            continue
        if _json_kernel_start(row) is not None:
            meta["_timed_json_rows"] = True
            continue
        ev_names, row_clocks, item_clocks, has_boundary = _row_event_and_clock_info(row)
        matched = ev_names if target_events is None else ev_names & target_events
        is_header = has_boundary or not any(key in row for key in ("event_id", "id", "name"))
        if not (is_header or matched):
            continue
        found.update(matched)
        if expected_clock_operator is not None and any(
            clock != expected_clock_operator
            for clock in (*row_clocks, *(clock for ev in matched for clock in item_clocks.get(ev, ())))
        ):
            meta["_clock_mismatch"] = True
        if is_header:
            if (ranks := _capture_ranks(row)) is not None:
                meta["_header_ranks"] = ranks
            for key in _CAPTURE_META_KEYS & row.keys():
                if key in meta and meta[key] != row[key] and key != "clock_operator":
                    kind = {"start_event": "event", "end_event": "event", "clock_domain": "clock_domain"}.get(key, "rank")
                    raise ModelingError(f"capture_{kind}_mismatch:header_conflict:{key}")
                meta.setdefault(key, row[key])
            for key in ("boundary", "metadata"):
                if key in row:
                    meta.setdefault(key, row[key])
        elif (ranks := _capture_ranks(row)) is not None:
            rank_columns.update(ranks)
    if rank_columns and _capture_ranks(meta) is None:
        meta["device_ranks"] = sorted(rank_columns)
    meta["event_ids"] = sorted(found)
    return meta


def _extract_capture_meta(
    path: Path, *, ijson_mod: Any = None, stream_jsonl_fn: Callable[[Path], Any],
    iter_json_events_fn: Callable[..., Any], read_value_fn: Callable[..., Any], skip_value_fn: Callable[..., Any],
    target_events: frozenset[str] | None = None,
    expected_clock_operator: str | None = None,
) -> dict[str, Any]:
    def rows() -> Iterator[tuple[bool, Mapping[str, Any]]]:
        if path.suffix.lower() in _JSONL_SUFFIXES:
            yield from _iter_jsonl_capture_rows(stream_jsonl_fn(path))
        else:
            with path.open("rb") as handle:
                events = iter_json_events_fn(handle, ijson_mod=ijson_mod)
                yield from _iter_capture_rows(events, next(events), read_value=read_value_fn, skip_value=skip_value_fn)

    meta = _capture_metadata(rows(), target_events, expected_clock_operator)
    if "_trace_processes" in meta or meta.get("_timed_json_rows"):
        meta["_capture_rows"] = rows
    return meta


def _capture_ranks(meta: Mapping[str, Any]) -> set[int] | None:
    for container in (meta, meta.get("boundary"), meta.get("metadata")):
        if not isinstance(container, Mapping):
            continue
        for key in ("device_ranks", "ranks", "profiled_ranks"):
            raw = container.get(key)
            if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                ranks = {int(x) for x in raw if not isinstance(x, bool) and isinstance(x, int)}
                return ranks if len(ranks) == len(raw) else set()
        for key in ("device_rank", "rank"):
            raw = container.get(key)
            if isinstance(raw, int) and not isinstance(raw, bool):
                return {raw}
    return None


def _csv_time_field(fields: Mapping[str, str], kinds: tuple[str, ...]) -> tuple[str, int] | None:
    for kind in kinds:
        for unit, scale in _CSV_TIME_SCALE.items():
            for label in (f"{kind}({unit})", f"{kind}{unit}"):
                if label in fields:
                    return fields[label], scale
    return None


@dataclass(frozen=True, slots=True)
class KernelCaptureEvent:
    device_id: str
    input_shapes: str
    output_shapes: str
    input_dtypes: str
    output_dtypes: str
    input_formats: str
    output_formats: str


@dataclass(frozen=True, slots=True)
class KernelCaptureRow:
    source: str
    line: int
    name: str
    kind: str
    core: str
    stream: str
    start_ns: int
    duration_ns: int
    blocks: int | None
    input_shapes: tuple[tuple[int, ...], ...] | None
    counters_us: Mapping[str, float]
    event: KernelCaptureEvent
    wait_ns: int | None = None


def _kernel_shapes(text: str) -> tuple[tuple[int, ...], ...] | None:
    if text in {"", "N/A", "NULL"}:
        return None
    try:
        return tuple(tuple(map(int, shape.split(","))) if shape else () for shape in text.split(";"))
    except ValueError:
        return None


def _csv_columns(reader: csv.DictReader) -> dict[str, str]:
    return {"".join(c for c in label.lower() if c.isalnum() or c in "()"): label
            for label in reader.fieldnames or ()}


def _kernel_csv_text(row: Mapping[str, str], fields: Mapping[str, str], *keys: str) -> str:
    return next((row[fields[key]].strip().strip('"') for key in keys if key in fields), "")


def kernel_rows(
    path: str | Path, *, max_rows: int = 5_000_000, timeout_s: float = 30.0,
    include_zero_duration: bool = False,
) -> Iterator[KernelCaptureRow]:
    """Read kernel capture fields and integer nanoseconds directly from CSV evidence."""
    path = Path(path)
    open_csv = gzip.open if path.suffix.lower() == ".gz" else Path.open
    deadline = time.monotonic() + timeout_s
    with open_csv(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = _csv_columns(reader)
        start_field = _csv_time_field(fields, ("taskstarttime", "starttime", "taskstart"))
        stop_field = _csv_time_field(fields, ("taskendtime", "endtime", "taskstop"))
        duration_field = _csv_time_field(fields, ("duration", "taskduration", "tasktime"))
        name_field = next((fields[key] for key in ("name", "opname", "kernelname") if key in fields), None)
        if name_field is None or start_field is None or (stop_field is None and duration_field is None):
            raise ModelingError(f"capture_csv_schema_unsupported:{path.name}")
        wait_field = _csv_time_field(fields, ("waittime", "taskwaittime"))
        counters = tuple(label for label in fields.values() if label.endswith("_time(us)"))
        for index, row in enumerate(reader):
            if index >= max_rows:
                raise ModelingError(f"capture_csv_row_budget_exceeded:{path.name}:{max_rows}")
            if index % 1024 == 0 and time.monotonic() > deadline:
                raise TimeoutError(f"capture_csv_timeout:{path.name}")
            start = _capture_time_ns(row, start_field)
            duration = (_capture_time_ns(row, duration_field) if duration_field is not None
                        else _capture_time_ns(row, stop_field) - start)
            if duration < 0:
                raise ModelingError(f"capture_csv_negative_duration:{path.name}:{reader.line_num}")
            if duration == 0 and not include_zero_duration:
                continue

            text = partial(_kernel_csv_text, row, fields)

            blocks = text("blockdim", "blocknum")
            event = KernelCaptureEvent(
                text("deviceid", "device"), text("inputshapes"), text("outputshapes"),
                text("inputdatatypes", "inputdtypes"), text("outputdatatypes", "outputdtypes"),
                text("inputformats"), text("outputformats"),
            )
            yield KernelCaptureRow(
                str(path), reader.line_num, row[name_field].strip(), text("type", "optype", "kerneltype"),
                text("acceleratorcore", "coretype", "kerneltype"), text("streamid", "stream"),
                round(start), round(duration), int(blocks) if blocks.isdecimal() else None,
                _kernel_shapes(event.input_shapes),
                {label: float(row[label]) for label in counters if row[label] not in ("", "N/A", "NULL")},
                event,
                round(_capture_time_ns(row, wait_field)) if wait_field is not None
                and row[wait_field[0]].strip() not in {"", "N/A", "NULL"} else None,
            )


def _csv_capture_rows(
    path: Path, case_id: str, ranks: tuple[int, ...], seen_ranks: set[int],
    windows: _RankWindows | None, target_events: frozenset[str] | None,
) -> Iterator[_CaptureRow]:
    open_csv = gzip.open if path.suffix.lower() == ".gz" else Path.open
    with open_csv(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        fields = _csv_columns(reader)
        rank_col = next((fields[key] for key in ("rankid", "rank", "devicerank", "deviceid", "device")
                         if key in fields), None)
        event_cols = [fields[key] for key in ("eventid", "event", "eventname", "name", "opname", "kernelname", "taskid", "optype", "id")
                      if key in fields]
        stream_cols = [fields[key] for key in ("streamid", "physicstreamid", "logicstreamid", "stream") if key in fields]
        call_cols = [fields[key] for key in ("callid", "hostcallid", "aclnncallid", "apiid") if key in fields]
        connection_cols = [fields["connectionid"]] if "connectionid" in fields else []
        start_col = _csv_time_field(fields, ("starttime", "taskstarttime", "timestamp", "start"))
        end_col = _csv_time_field(fields, ("endtime", "taskendtime", "end"))
        duration_col = _csv_time_field(fields, ("duration", "durationtime", "taskduration"))
        total_col = _csv_time_field(fields, ("totaltime",))
        if not rank_col:
            raise ModelingError(f"capture_rank_mismatch:{case_id}:rank_column_absent")
        if not event_cols or not (
            start_col and (duration_col or end_col) or total_col and "count" in fields
        ):
            raise ModelingError(f"capture_csv_schema_unsupported:{case_id}")
        for record, row in enumerate(reader, start=_FIRST_SOURCE_ROW):
            rank = int(row[rank_col].strip())
            if rank not in ranks:
                continue
            seen_ranks.add(rank)
            names = frozenset()
            if target_events is not None:
                names = target_events.intersection((f"row={record}", *(row[col].strip() for col in event_cols)))
                if not names:
                    continue
            start = _capture_time_ns(row, start_col) if start_col else None
            window = windows[rank] if windows is not None else None
            if start is None:
                if int(row[fields["count"]]) != 1 or total_col is None:
                    raise ModelingError(f"capture_csv_aggregate_event:{case_id}")
                end = _capture_time_ns(row, total_col)
            else:
                if window and start >= window[1]:
                    continue
                end = _capture_time_ns(row, end_col) if end_col else start + _capture_time_ns(row, duration_col)
                if duration_col and abs(end - start - _capture_time_ns(row, duration_col)) > _CAPTURE_ROUNDING_NS:
                    raise ModelingError(f"capture_csv_interval_inconsistent:{case_id}")
                if end < start:
                    raise ModelingError(f"capture_csv_nonpositive_duration:{case_id}")
                if window and end <= window[0]:
                    continue
            yield _CaptureRow(rank, record, names, start, end, next(_event_field_ids((row,), stream_cols), None),
                              _unique_event_id((row,), call_cols), _unique_event_id((row,), connection_cols))


def _timed_rank_duration(
    case_id: str, format_name: str, clock_operator: str, left: Decimal, right: Decimal,
    intervals: Iterable[tuple[Decimal, Decimal]],
) -> Decimal:
    if clock_operator == "elapsed_span":
        return right - left
    if clock_operator != "busy_union":
        raise ModelingError(f"capture_{format_name}_clock_unsupported:{case_id}")
    busy, cursor = Decimal(0), left
    for start, end in sorted(intervals):
        start, end = max(start, left), min(end, right)
        busy += max(0, end - max(start, cursor))
        cursor = max(cursor, end)
    return busy


def _event_field_ids(sources: Iterable[Mapping[str, Any]], keys: Iterable[str]) -> Iterator[str]:
    return (str(value).strip() for source in sources for key in keys
            if type(value := source.get(key)) in (str, int) and str(value).strip())


def _unique_event_id(sources: Iterable[Mapping[str, Any]], keys: Iterable[str]) -> str | None:
    values = set(_event_field_ids(sources, keys))
    return values.pop() if len(values) == 1 else None


def _json_event_names(
    row: Mapping[str, Any], record: int, rank: int, target_events: frozenset[str],
    *, local_device: int | None = None,
) -> frozenset[str]:
    sources = (row, _trace_args(row))
    tasks = set(_event_field_ids(sources, _TASK_ID_KEYS))
    connections = set(_event_field_ids(sources, _CONNECTION_ID_KEYS))
    streams = set(_event_field_ids(sources, _STREAM_ID_KEYS)) or set(_event_field_ids((row,), ("tid",)))
    raw = set(_event_field_ids(sources, _EVENT_ID_KEYS)) | tasks | connections
    dev_ids = {local_device} if local_device is not None else {rank}
    qualified = {
        f"row:{record}", *(f"task:{task}" for task in tasks), *(f"conn:{conn}" for conn in connections),
        *(f"stream:{stream}:task:{task}" for stream in streams for task in tasks),
        *(f"dev:{dev}:stream:{stream}:task:{task}" for dev in dev_ids for stream in streams for task in tasks),
    }
    return target_events.intersection(qualified | {name for name in raw if not name.startswith(_SELECTOR_PREFIXES)})


def _json_time_field(row: Mapping[str, Any], keys: tuple[str, ...]) -> tuple[str, int] | None:
    for unit, scale in _CSV_TIME_SCALE.items():
        for key in keys:
            if (field := f"{key}_{unit}") in row:
                return field, scale
    for key in keys:
        if key in row:
            unit = row.get("time_unit", row.get("unit", "us" if "ts" in row and "dur" in row else "ns"))
            return key, _CSV_TIME_SCALE[str(unit).lower()]
    return None


def _json_kernel_start(row: Mapping[str, Any]) -> tuple[str, int] | None:
    if ("start_event" in row or "end_event" in row) and not any(key in row for key in _EVENT_ID_KEYS):
        return None
    return _json_time_field(row, _JSON_START_KEYS)


def _capture_time_ns(row: Mapping[str, Any], field: tuple[str, int] | None) -> Decimal:
    if field is None:
        raise ValueError("capture_time_field_absent")
    column, scale = field
    value = Decimal(str(row[column]).strip()) * scale
    if not value.is_finite():
        raise ValueError("non_finite_capture_time")
    return value


def _json_capture_rows(
    case_id: str, boundary: Any, meta: Mapping[str, Any], trace_format: bool, seen_ranks: set[int],
    windows: _RankWindows | None, target_events: frozenset[str] | None,
) -> Iterator[_CaptureRow]:
    processes = meta.get("_trace_processes", {})
    host_processes = meta.get("_trace_host_processes", ())
    pid_ranks = meta.get("_trace_pid_ranks", {})
    header_ranks = meta.get("_header_ranks", ())
    default_rank = next(iter(header_ranks)) if len(header_ranks) == 1 and not trace_format else None
    source = (row for trace, row in meta["_capture_rows"]() if trace == trace_format)
    for record, row in enumerate(source, start=_FIRST_SOURCE_ROW):
        if trace_format and row.get("ph") != "X":
            continue
        pid = row.get("pid")
        if trace_format and (pid in host_processes
                             or str(row.get("cat") or "").strip().lower() in _TRACE_HOST_CATEGORIES):
            continue
        start_field = ("ts", _NS_PER_US) if trace_format else _json_kernel_start(row)
        if start_field is None:
            continue
        proc_rank, proc_device = processes.get(pid, (default_rank, None))
        row_rank, row_device = _trace_coords(row)
        if trace_format:
            if proc_rank is not None and row_rank is not None and row_rank != proc_rank:
                raise ModelingError(f"capture_rank_mismatch:{case_id}:trace_process_conflict")
            if proc_device is not None and row_device is not None and row_device != proc_device:
                raise ModelingError(f"capture_rank_mismatch:{case_id}:trace_process_conflict")
        mapped_pid_rank = pid_ranks.get(pid) if trace_format and pid in processes else None
        resolved_rank = (
            row_rank if row_rank is not None
            else proc_rank if proc_rank is not None
            else mapped_pid_rank if mapped_pid_rank is not None
            else row_device if row_device is not None
            else proc_device
        )
        rank = int(resolved_rank) if resolved_rank is not None else None
        local_dev = (int(row_device) if row_device is not None
                     else int(proc_device) if proc_device is not None else None)
        if rank is None and not trace_format:
            raise ModelingError(f"capture_rank_mismatch:{case_id}:timed_json_event_rank_absent")
        if rank not in boundary.device_ranks:
            continue
        seen_ranks.add(rank)
        names = frozenset()
        if target_events is not None:
            names = _json_event_names(row, record, rank, target_events, local_device=local_dev)
            if not names:
                continue
            for key in ("clock_operator", "clock_domain"):
                expected = getattr(boundary, key)
                if row.get(key, expected) != expected:
                    raise ModelingError(f"capture_{key}_mismatch:{case_id}:expected={expected}")
        start = _capture_time_ns(row, start_field)
        window = windows[rank] if windows is not None else None
        if window and start >= window[1]:
            continue
        end_field = None if trace_format else _json_time_field(row, _JSON_END_KEYS)
        dur_field = ("dur", _NS_PER_US) if trace_format else _json_time_field(row, _JSON_DURATION_KEYS)
        end = _capture_time_ns(row, end_field) if end_field else start + _capture_time_ns(row, dur_field)
        if end_field and dur_field and abs(end - start - _capture_time_ns(row, dur_field)) > _CAPTURE_ROUNDING_NS:
            raise ModelingError(f"capture_json_interval_inconsistent:{case_id}")
        if end < start:
            reason = "invalid_interval" if trace_format and windows is None else "nonpositive_duration"
            raise ModelingError(f"capture_{'trace' if trace_format else 'json'}_{reason}:{case_id}")
        if window and end <= window[0]:
            continue
        sources = (row, _trace_args(row))
        stream = next(_event_field_ids(sources, _STREAM_ID_KEYS), None) or _unique_event_id((row,), ("tid",))
        yield _CaptureRow(rank, record, names, start, end, stream, _unique_event_id(sources, _CALL_ID_KEYS),
                          _unique_event_id(sources, _CONNECTION_ID_KEYS))


def _selected_rows(
    case_id: str, format_name: str, boundary: Any, target_events: frozenset[str],
    rows: Iterable[_CaptureRow], seen_ranks: set[int],
) -> dict[int, list[_CaptureRow]]:
    selected: dict[int, list[_CaptureRow]] = {rank: [] for rank in boundary.device_ranks}
    found: dict[int, set[str]] = {rank: set() for rank in selected}
    endpoints = {boundary.start_event.strip(), boundary.end_event.strip()}
    for row in rows:
        if row.end <= (row.start if row.start is not None else 0):
            reason = "invalid_interval" if format_name == "trace" else "nonpositive_duration"
            raise ModelingError(f"capture_{format_name}_{reason}:{case_id}")
        repeated = row.names & found[row.rank]
        if format_name == "csv":
            repeated &= endpoints
        if repeated:
            reason = "ambiguous_endpoint" if format_name == "csv" else "ambiguous_event"
            raise ModelingError(f"capture_{format_name}_{reason}:{case_id}:{','.join(sorted(repeated))}")
        selected[row.rank].append(row)
        found[row.rank].update(row.names)
    if missing_ranks := selected.keys() - seen_ranks:
        raise ModelingError(f"capture_rank_mismatch:{case_id}:missing={sorted(missing_ranks)}")
    for rank, names in found.items():
        if missing := target_events - names:
            raise ModelingError(f"capture_event_mismatch:{case_id}:rank={rank}:missing={','.join(sorted(missing))}")
    return selected


def _host_trace_rows(meta: Mapping[str, Any]) -> Iterator[tuple[_HostThread, Mapping[str, Any]]]:
    host_processes = meta.get("_trace_host_processes", ())
    for trace, row in meta["_capture_rows"]():
        if not trace or row.get("ph") not in ("X", "s"):
            continue
        pid, tid = row.get("pid"), row.get("tid")
        if (type(pid) in (int, str) and type(tid) in (int, str)
                and pid not in meta["_trace_processes"]
                and (pid in host_processes or _trace_rank(row) is None)):
            yield (pid, tid), row


def _host_trace_interval(row: Mapping[str, Any]) -> tuple[Decimal, Decimal]:
    start = _capture_time_ns(row, ("ts", _NS_PER_US))
    return start, start + _capture_time_ns(row, ("dur", _NS_PER_US)) if row["ph"] == "X" else start


def _is_host_api_name(raw_name: Any) -> bool:
    stem = str(raw_name or "").strip().rsplit("@", 1)[-1]
    return stem.startswith(_HOST_API_PREFIXES)


def _host_launch_id(row: Mapping[str, Any]) -> str | None:
    sources = row, _trace_args(row)
    conn = _unique_event_id(sources, _CONNECTION_ID_KEYS)
    return _unique_event_id(sources, ("id",)) if conn is None and row["ph"] == "s" else conn


def _trace_call_connections(meta: Mapping[str, Any], connections: set[str]) -> set[str] | None:
    candidates: dict[tuple[str, str], _HostLaunch | None] = {}
    has_launches = False
    for track, row in _host_trace_rows(meta):
        if (conn := _host_launch_id(row)) is not None:
            has_launches = True
            if conn in connections:
                key, launch = (row["ph"], conn), (track, *_host_trace_interval(row))
                if candidates.setdefault(key, launch) != launch:
                    candidates[key] = None
    single_connection = connections if len(connections) == 1 else None
    if not has_launches:
        return single_connection
    launches = [launch for conn in connections
                if (launch := candidates.get(("X", conn), candidates.get(("s", conn)))) is not None]
    if len(launches) != len(connections) or len(threads := {track for track, _, _ in launches}) != 1:
        return None
    if any(end < start for _, start, end in launches):
        return None
    thread = threads.pop()
    left, right = min(start for _, start, _ in launches), max(end for _, _, end in launches)
    owner = shortest = None
    for track, row in _host_trace_rows(meta):
        if track != thread or row["ph"] != "X" or not _is_host_api_name(row.get("name")) or _host_launch_id(row) in connections:
            continue
        start, end = _host_trace_interval(row)
        if start <= left and right <= end:
            duration = end - start
            if shortest is None or duration < shortest:
                owner, shortest = (start, end), duration
            elif duration == shortest:
                owner = None
        elif start < end and any(start <= begin <= finish <= end for _, begin, finish in launches):
            return None  # A proper subset belongs to another API span.
    if owner is None:
        return single_connection if shortest is None else None
    spans, flows = set(), set()
    left, right = owner
    for track, row in _host_trace_rows(meta):
        if track == thread and (conn := _host_launch_id(row)) is not None:
            start, end = _host_trace_interval(row)
            if left <= start <= end <= right:
                (spans if row["ph"] == "X" else flows).add(conn)
    flows -= spans
    if flows:  # A launch span takes precedence even when its flow starts inside the owner.
        for _, row in _host_trace_rows(meta):
            if row["ph"] == "X":
                flows.discard(_host_launch_id(row))
    return spans | flows


def _verify_l1_ownership(
    case_id: str, selected: Mapping[int, list[_CaptureRow]], occurrences: frozenset[_KernelOccurrence],
    all_rows: Iterable[_CaptureRow], trace_meta: Mapping[str, Any] | None,
) -> None:
    owners: dict[int, tuple[set[str], set[str]]] = {}
    for rank, rows in selected.items():
        if any(not (row.call_id or row.connection_id) for row in rows):
            raise ModelingError(f"capture_l1_call_ownership_unverified:{case_id}:rank={rank}")
        calls = {row.call_id for row in rows if row.call_id}
        connections = {row.connection_id for row in rows if row.connection_id}
        if len(calls) > 1:
            raise ModelingError(f"capture_l1_call_ownership_unverified:{case_id}:rank={rank}")
        if calls:
            call_conns = {row.connection_id for row in rows if row.call_id and row.connection_id}
            trace_conns = (_trace_call_connections(trace_meta, connections)
                           if trace_meta is not None and connections else None)
            owned_conns = (trace_conns | connections) if trace_conns is not None else connections
            reachable = (trace_conns | call_conns) if trace_conns is not None else call_conns
            if not all(row.call_id in calls or row.connection_id in reachable for row in rows):
                raise ModelingError(f"capture_l1_call_ownership_unverified:{case_id}:rank={rank}")
            owners[rank] = calls, owned_conns
        else:
            owned_conns = (_trace_call_connections(trace_meta, connections) if trace_meta is not None
                           else connections if len(connections) == 1 else None)
            if owned_conns is None or not (connections <= owned_conns):
                raise ModelingError(f"capture_l1_call_ownership_unverified:{case_id}:rank={rank}")
            owners[rank] = set(), owned_conns
    for row in all_rows:
        if row.rank in owners and row.occurrence not in occurrences and row.end > (row.start or 0):
            owned_calls, owned_conns = owners[row.rank]
            if (row.call_id and row.call_id in owned_calls) or (row.connection_id and row.connection_id in owned_conns):
                raise ModelingError(f"capture_l1_call_ownership_unverified:{case_id}:rank={row.rank}")


def _verify_paired_rung_capture(
    case_id: str, boundary: Any, format_name: str,
    selected: Mapping[int, list[_CaptureRow]], occurrences: frozenset[_KernelOccurrence],
    rows: Callable[[_RankWindows | None, frozenset[str] | None], Iterator[_CaptureRow]],
    *, arm_a_measured_ns: int | None, arm_b_measured_ns: int | None,
) -> tuple[int, CaptureVerificationReceipt]:
    start_name, end_name = boundary.start_event.strip(), boundary.end_event.strip()
    if start_name == end_name:
        raise ModelingError(f"capture_paired_rung_arms_ambiguous:{case_id}")
    arm_pairs: dict[int, tuple[_CaptureRow, _CaptureRow]] = {}
    for rank, local_rows in selected.items():
        row_a = next(row for row in local_rows if start_name in row.names)
        row_b = next(row for row in local_rows if end_name in row.names)
        if row_a.occurrence == row_b.occurrence:
            raise ModelingError(f"capture_paired_rung_arms_ambiguous:{case_id}:rank={rank}")
        arm_pairs[rank] = (row_a, row_b)
    operator = boundary.clock_operator
    if any(row.start is None for local_rows in selected.values() for row in local_rows):
        actual_a = round(max(row_a.end for row_a, _ in arm_pairs.values()))
        actual_b = round(max(row_b.end for _, row_b in arm_pairs.values()))
    else:
        win_a = {rank: (row_a.start, row_a.end) for rank, (row_a, _) in arm_pairs.items()}
        win_b = {rank: (row_b.start, row_b.end) for rank, (_, row_b) in arm_pairs.items()}
        spans_a: dict[int, list[tuple[Decimal, Decimal]]] = {r: [] for r in win_a}
        spans_b: dict[int, list[tuple[Decimal, Decimal]]] = {r: [] for r in win_b}
        if operator == "busy_union":
            for r_row in rows(win_a, None):
                if r_row.end > r_row.start:
                    spans_a[r_row.rank].append((r_row.start, r_row.end))
            for r_row in rows(win_b, None):
                if r_row.end > r_row.start:
                    spans_b[r_row.rank].append((r_row.start, r_row.end))
        actual_a = round(max(_timed_rank_duration(case_id, format_name, operator, left, right, spans_a[r])
                             for r, (left, right) in win_a.items()))
        actual_b = round(max(_timed_rank_duration(case_id, format_name, operator, left, right, spans_b[r])
                             for r, (left, right) in win_b.items()))
    if arm_a_measured_ns is not None and abs(actual_a - arm_a_measured_ns) > _CAPTURE_ROUNDING_NS:
        raise ModelingError(f"capture_duration_mismatch:{case_id}:arm_a:declared={arm_a_measured_ns}:actual={actual_a}")
    if arm_b_measured_ns is not None and abs(actual_b - arm_b_measured_ns) > _CAPTURE_ROUNDING_NS:
        raise ModelingError(f"capture_duration_mismatch:{case_id}:arm_b:declared={arm_b_measured_ns}:actual={actual_b}")
    return actual_b - actual_a, CaptureVerificationReceipt(occurrences)


def _verify_timed_capture(
    case_id: str, boundary: Any, format_name: str, target_events: frozenset[str],
    rows: Callable[[_RankWindows | None, frozenset[str] | None], Iterator[_CaptureRow]], seen_ranks: set[int],
    trace_meta: Mapping[str, Any] | None = None, *,
    arm_a_measured_ns: int | None = None, arm_b_measured_ns: int | None = None,
) -> tuple[int, CaptureVerificationReceipt]:
    if not boundary.device_ranks:
        raise ModelingError(f"capture_rank_mismatch:{case_id}:requested_ranks_absent")
    start_name, end_name = boundary.start_event.strip(), boundary.end_event.strip()
    kind = getattr(boundary, "boundary_kind", "")
    single_kernel, step = kind == "device_kernel", kind in L3_BOUNDARY_KINDS
    composite = kind in L1_COMPOSITE_BOUNDARY_KINDS
    selected = _selected_rows(case_id, format_name, boundary, target_events, rows(None, target_events), seen_ranks)
    occurrences = frozenset(row.occurrence for local_rows in selected.values() for row in local_rows)
    if kind == "paired_rung_delta":
        return _verify_paired_rung_capture(
            case_id, boundary, format_name, selected, occurrences, rows,
            arm_a_measured_ns=arm_a_measured_ns, arm_b_measured_ns=arm_b_measured_ns,
        )
    if single_kernel:
        for rank, local_rows in selected.items():
            if (count := len(local_rows)) != 1:
                raise ModelingError(f"capture_device_kernel_requires_one_occurrence:{case_id}:rank={rank}:count={count}")
        if start_name != end_name:
            raise ModelingError(f"capture_device_kernel_endpoint_mismatch:{case_id}")
    if composite:
        _verify_l1_ownership(case_id, selected, occurrences, rows(None, None), trace_meta)
    if any(row.start is None for local_rows in selected.values() for row in local_rows):
        if not single_kernel and (len(occurrences) != 1 or len(target_events) != 1):
            raise ModelingError(f"capture_csv_timestamps_absent:{case_id}")
        return round(max(row.end for local_rows in selected.values() for row in local_rows)), CaptureVerificationReceipt(occurrences)

    windows: dict[int, tuple[Decimal, Decimal]] = {}
    for rank, local_rows in selected.items():
        left = next(row.start for row in local_rows if start_name in row.names)
        right = next(row.end for row in local_rows if end_name in row.names)
        if right <= left or any(row.start < left or row.end > right for row in local_rows):
            raise ModelingError(f"capture_{format_name}_event_outside_boundary:{case_id}")
        windows[rank] = left, right

    operator = boundary.clock_operator
    scan_busy = operator == "busy_union" and not (single_kernel or composite)
    census: set[_KernelOccurrence] = set()
    spans: dict[int, list[tuple[Decimal, Decimal]]] = {rank: [] for rank in windows}
    if single_kernel or step or scan_busy:
        for row in rows(windows, None):
            if row.end == row.start:
                continue
            left, right = windows[row.rank]
            launched_inside = left <= row.start < right
            if single_kernel and row.occurrence not in occurrences:
                selected_stream = selected[row.rank][0].stream
                independent = selected_stream is not None and row.stream is not None and row.stream != selected_stream
                overlap = min(row.end, right) - max(row.start, left)
                if not independent and (launched_inside or overlap > _CAPTURE_ROUNDING_NS):
                    raise ModelingError(f"capture_device_kernel_multiple_occurrences:{case_id}:rank={row.rank}")
            if step and (launched_inside or operator == "busy_union" and row.end - left > _CAPTURE_ROUNDING_NS):
                census.add(row.occurrence)
            if scan_busy:
                spans[row.rank].append((row.start, row.end))
    if not scan_busy and operator == "busy_union":
        spans = {rank: [(row.start, row.end) for row in local_rows] for rank, local_rows in selected.items()}
    duration = round(max(_timed_rank_duration(case_id, format_name, operator, left, right, spans[rank])
                         for rank, (left, right) in windows.items()))
    return duration, CaptureVerificationReceipt(occurrences, frozenset(census) if step else None)


def verify_capture_file_consistency(
    case_id: str, boundary: Any, path: Path, *, ijson_mod: Any = None,
    digest_fn: Callable[[Path], str],
    stream_chunk_bytes: int,
    extract_meta_fn: Callable[..., dict[str, Any]],
    measured_ns: int | None = None,
    arm_a_measured_ns: int | None = None,
    arm_b_measured_ns: int | None = None,
) -> CaptureVerificationReceipt | None:
    """Bind one-based source rows and field-qualified events to a raw capture.

    For multiple ranks, the longest verified local window represents the capture duration.
    """
    try:
        actual_sha = digest_fn(path)
    except TimeoutError:
        raise
    except OSError as exc:
        raise ModelingError(f"capture_file_unreadable:{case_id}") from exc
    expected_sha = str(boundary.raw_sha256).strip().lower()
    if actual_sha != expected_sha:
        raise ModelingError(f"capture_digest_mismatch:{case_id}:expected={expected_sha}:actual={actual_sha}")
    start_name, end_name = str(boundary.start_event).strip(), str(boundary.end_event).strip()
    target_events = frozenset({start_name, end_name, *(ev.strip() for ev in boundary.event_ids if ev.strip())})
    read_errors = (OSError, EOFError, StopIteration, ValueError, InvalidOperation, csv.Error, AttributeError, KeyError)
    if json_error := getattr(ijson_mod, "JSONError", None):
        read_errors += (json_error,)
    receipt, rows, meta = None, None, {}
    format_name = "csv"
    seen_ranks: set[int] = set()
    try:
        if path.name.lower().endswith((".csv", ".csv.gz")):
            rows = partial(_csv_capture_rows, path, case_id, boundary.device_ranks, seen_ranks)
        else:
            if path.suffix.lower() not in _JSON_SUFFIXES:
                with path.open("rb") as handle:
                    if not handle.read(stream_chunk_bytes).lstrip().startswith((b"{", b"[")):
                        raise ModelingError(f"capture_format_unsupported:{case_id}")
            meta = extract_meta_fn(path, ijson_mod=ijson_mod, target_events=target_events,
                                   expected_clock_operator=boundary.clock_operator)
            trace_format = "_trace_processes" in meta
            format_name = "trace" if trace_format else "json"
            if "_capture_rows" in meta:
                rows = partial(_json_capture_rows, case_id, boundary, meta, trace_format, seen_ranks)
        if rows is not None:
            duration, receipt = _verify_timed_capture(
                case_id, boundary, format_name, target_events, rows, seen_ranks,
                trace_meta=meta if format_name == "trace" else None,
                arm_a_measured_ns=arm_a_measured_ns, arm_b_measured_ns=arm_b_measured_ns,
            )
            if measured_ns is None or abs(duration - measured_ns) > _CAPTURE_ROUNDING_NS:
                raise ModelingError(f"capture_duration_mismatch:{case_id}:declared={measured_ns}:actual={duration}")
            if format_name == "csv":
                return receipt
            meta["event_ids"] = sorted(target_events)
    except TimeoutError:
        raise
    except ModelingError:
        raise
    except read_errors as exc:
        raise ModelingError(f"capture_file_unreadable:{case_id}") from exc
    if meta.get("_clock_mismatch"):
        raise ModelingError(f"capture_clock_operator_mismatch:{case_id}:expected={boundary.clock_operator}")
    cap_ranks = _capture_ranks(meta)
    if cap_ranks is not None and cap_ranks != set(boundary.device_ranks):
        raise ModelingError(f"capture_rank_mismatch:{case_id}:expected={sorted(boundary.device_ranks)}:actual={sorted(cap_ranks)}")
    cap_events, matched = set(meta["event_ids"]), set()
    endpoints = {"start_event": start_name, "end_event": end_name}
    for container in (meta, meta.get("boundary"), meta.get("metadata")):
        if not isinstance(container, Mapping):
            continue
        if "clock_operator" in container and container["clock_operator"] != boundary.clock_operator:
            raise ModelingError(f"capture_clock_operator_mismatch:{case_id}:expected={boundary.clock_operator}")
        if (cap_clock := container.get("clock_domain")) is not None and str(cap_clock).strip() != str(boundary.clock_domain).strip():
            raise ModelingError(f"capture_clock_domain_mismatch:{case_id}:expected={boundary.clock_domain}:actual={cap_clock}")
        for key, expected in endpoints.items():
            if (declared := container.get(key)) is not None:
                if str(declared).strip() != expected:
                    raise ModelingError(f"capture_event_mismatch:{case_id}:{key}")
                matched.add(key)
    for key, expected in endpoints.items():
        if key not in matched and expected not in cap_events:
            raise ModelingError(f"capture_event_mismatch:{case_id}:{key}_absent:{expected}")
    known = cap_events | {endpoints[key] for key in matched}
    if missing := [ev for ev in boundary.event_ids if ev.strip() not in known]:
        raise ModelingError(f"capture_event_mismatch:{case_id}:missing={','.join(missing)}")
    if receipt is None:
        kind = getattr(boundary, "boundary_kind", "")
        if kind == "device_kernel":
            raise ModelingError(f"capture_device_kernel_occurrence_unavailable:{case_id}")
        if kind == "paired_rung_delta":
            raise ModelingError(f"capture_paired_rung_rows_unavailable:{case_id}")
        if kind in L1_COMPOSITE_BOUNDARY_KINDS:
            raise ModelingError(f"capture_l1_call_ownership_unverified:{case_id}:no_device_rows")
    return receipt



try:
    import ijson
except ImportError:  # pragma: no cover - stdlib fallback when ijson is absent
    ijson = None


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_prefix(value, parts):
    if not parts:
        yield value
        return
    head, *tail = parts
    if head == "item":
        if isinstance(value, list):
            for item in value:
                yield from _iter_prefix(item, tail)
    elif isinstance(value, dict) and head in value:
        yield from _iter_prefix(value[head], tail)


def json_items(path, prefix=""):
    if ijson is not None:
        with Path(path).open("rb") as stream:
            yield from ijson.items(stream, prefix, use_float=True)
        return
    with Path(path).open("rb") as stream:
        doc = json.load(stream)
    parts = [part for part in prefix.split(".") if part] if prefix else []
    yield from _iter_prefix(doc, parts)


def json_kvitems(path, prefix=""):
    if ijson is not None:
        with Path(path).open("rb") as stream:
            yield from ijson.kvitems(stream, prefix, use_float=True)
        return
    parts = [part for part in prefix.split(".") if part] if prefix else []
    for item in json_items(path, ".".join(parts)):
        if isinstance(item, dict):
            yield from item.items()


def json_top_fields(path, wanted):
    if ijson is not None:
        from ijson.common import ObjectBuilder

        result, builder, selected, depth = {}, None, None, 0
        with Path(path).open("rb") as stream:
            for prefix, event, value in ijson.parse(stream, use_float=True):
                if builder is None:
                    if prefix not in wanted:
                        continue
                    if event not in {"start_map", "start_array"}:
                        result[prefix] = value
                        continue
                    selected, builder, depth = prefix, ObjectBuilder(), 0
                builder.event(event, value)
                if event in {"start_map", "start_array"}:
                    depth += 1
                elif event in {"end_map", "end_array"}:
                    depth -= 1
                    if not depth:
                        result[selected], builder = builder.value, None
        return result
    with Path(path).open("rb") as stream:
        doc = json.load(stream)
    if not isinstance(doc, dict):
        return {}
    return {key: doc[key] for key in wanted if key in doc}


def profiler_rows(path):
    for row in kernel_rows(path):
        event = row.event
        yield {
            "line": row.line, "duration_ms": row.duration_ns / 1e6,
            "kernel": row.name, "operator": row.kind,
            "input_shapes": event.input_shapes.strip('"'),
            "input_dtypes": event.input_dtypes, "input_formats": event.input_formats,
            "output_shapes": event.output_shapes.strip('"'),
            "output_dtypes": event.output_dtypes, "device": event.device_id,
            "stream": row.stream, "core": row.core,
            "block_dim": "" if row.blocks is None else str(row.blocks),
            "boundary": "profiled_device_kernel",
        }


def source_kind(path):
    path = Path(path)
    # Source role is a discovery aid. Neither this classification nor a
    # filename ever authorizes applying a timing to an operator.
    if path.name.endswith(".heldout.json"):
        return "validation"
    if path.suffix == ".csv":
        with path.open("rb") as stream:
            header = stream.readline(16384)
        if b"Duration(us)" in header or b"Task Duration(us)" in header:
            return "profiler"
    if ("mindie-sim-data/sim/" in str(path) or "predict" in path.name
            or "true128k-results-full" in str(path)):
        return "prediction"
    if path.suffix in {".json", ".jsonl", ".ndjson"}:
        return "structured_source"
    if path.suffix in {".sqlite", ".db"}:
        return "database"
    return "supporting_source"


class ObservationIndex:
    def __init__(self, path):
        self.connection = sqlite3.connect(path, timeout=5)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA busy_timeout=5000")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS sources(
              path TEXT PRIMARY KEY, bytes INTEGER, mtime_ns INTEGER,
              sha256 TEXT, kind TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS catalogues(
              path TEXT PRIMARY KEY, kind TEXT NOT NULL, schema_json TEXT NOT NULL);
        """)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.connection.close()

    def register(self, path, kind=None):
        path = Path(path).resolve()
        stat = path.stat()
        previous = self.connection.execute(
            "SELECT bytes,mtime_ns,sha256,kind FROM sources WHERE path=?", (str(path),)).fetchone()
        role = kind or source_kind(path)
        if previous and previous[:2] == (stat.st_size, stat.st_mtime_ns) and previous[3] == role:
            return
        self.connection.execute("INSERT OR REPLACE INTO sources VALUES(?,?,?,?,?)",
                                (str(path), stat.st_size, stat.st_mtime_ns, digest_file(path), role))

    def scan(self, root):
        count = 0
        for directory, names, files in os.walk(root):
            names[:] = sorted(name for name in names if name not in {".git", ".venv", "__pycache__"})
            for name in sorted(files):
                path = Path(directory, name)
                if path.is_file() and path.suffix not in {".pyc", ".pid", ".cpid", ".stop"}:
                    self.register(path)
                    count += 1
                    if count % 200 == 0:
                        self.connection.commit()
        self.connection.commit()
        return self.inventory()

    def attach_profiler_catalogue(self, path):
        path = Path(path).resolve()
        with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
            names = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"sources", "variants", "events", "costs"} <= names:
                raise ValueError("external_profiler_schema_not_supported")
            schema = {row[0]: row[1] for row in db.execute(
                "SELECT name,sql FROM sqlite_master WHERE type='table'")}
        self.register(path, "profiler_catalogue")
        with self.connection:
            self.connection.execute("INSERT OR REPLACE INTO catalogues VALUES(?,?,?)",
                                    (str(path), "profiler_variants/1", json.dumps(schema, sort_keys=True)))

    def inventory(self):
        return {kind: {"files": count, "bytes": size}
                for kind, count, size in self.connection.execute(
                    "SELECT kind,COUNT(*),SUM(bytes) FROM sources GROUP BY kind")}

    def find_sources(self, pattern, limit=50):
        return [dict(zip(("path", "bytes", "sha256", "kind"), row, strict=False)) for row in
                self.connection.execute("SELECT path,bytes,sha256,kind FROM sources WHERE path LIKE ? LIMIT ?",
                                        ("%" + pattern + "%", min(limit, 1000)))]


class ProfilerCatalogue:
    """Read the retained 2026 capture database with no dependency on old code."""

    def __init__(self, path):
        self.connection = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
        self.connection.execute("PRAGMA busy_timeout=5000")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.connection.close()

    def variants(self, *, limit=50, after=None):
        sql = """SELECT v.id,v.signature,v.context,v.capture,c.calls,c.median_ns,c.min_ns,c.max_ns
                 FROM variants v JOIN costs c ON c.variant=v.id WHERE v.id>? ORDER BY v.id LIMIT ?"""
        cursor = self.connection.execute(sql, (bytes.fromhex(after) if after else b"", min(limit, 1000)))
        for key, signature, context, capture, calls, median, minimum, maximum in cursor:
            yield {"id": key.hex(), "signature": json.loads(signature), "context": json.loads(context),
                   "capture": capture, "calls": calls, "median_ms": median / 1e6,
                   "min_ms": minimum / 1e6, "max_ms": maximum / 1e6}

    def samples(self, variant, limit=1000, *, query_seconds=5):
        # Old events has no variant index. Read through a bounded cursor rather
        # than building an in-memory reverse index or modifying the raw store.
        deadline = time.monotonic() + query_seconds
        self.connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 10000)
        try:
            cursor = self.connection.execute(
                "SELECT e.duration_ns,s.path,s.member,e.row_number FROM events e "
                "JOIN sources s ON s.id=e.source WHERE e.variant=? LIMIT ?",
                (bytes.fromhex(variant), min(limit, 10000)))
            yield from ({"duration_ms": duration / 1e6, "source": path, "member": member, "row": row}
                        for duration, path, member, row in cursor)
        finally:
            self.connection.set_progress_handler(None, 0)




def _checked(root, reference):
    path = Path(root) / reference["path"]
    if digest_file(path) != reference["sha256"]:
        raise ValueError(f"capture_source_hash_mismatch:{path}")
    return path


def _fields(path, wanted):
    return json_top_fields(path, wanted)


def _identity(manifest, header, *, level, boundary, implementation, phase,
              shape, dtype, layout, execution):
    return {
        "level": level, "boundary": boundary,
        "hardware": {**manifest["hardware"], "device": header["device"]},
        "implementation": {
            "producer_sha256": manifest["producer"]["sha256"],
            "software": {key: header[key] for key in ("torch", "torch_npu", "cann") if key in header},
            **implementation,
        },
        "phase": phase, "shape": shape, "dtype": dtype, "layout": layout,
        "execution": execution,
    }


def _condition(capture, path, pointer, identity, metadata, durations, *,
               pointers=None, samples_per_trial=None, status="measured"):
    samples = []
    for index, duration in enumerate(durations):
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"capture_event_duration_invalid:{path}#{pointer}:{index}")
        location = pointers[index] if pointers else f"{pointer}/{index}"
        sample_metadata = {
            **metadata, "condition_id": f"{capture['sha256']}:{pointer}", "repeat": index,
        }
        if samples_per_trial:
            sample_metadata.update(trial=index // samples_per_trial,
                                   repeat=index % samples_per_trial)
        samples.append({
            "sample_id": f"{capture['sha256']}:{location}",
            "identity": identity, "duration_ms": duration,
            "run_id": capture["sha256"], "split": "unassigned",
            "source": f"{path}#{location}", "metadata": sample_metadata,
        })
    return {
        "condition_id": f"{capture['sha256']}:{pointer}",
        "source": f"{path}#{pointer}", "identity": identity, "status": status,
        "metadata": metadata, "samples": samples,
    }


def _activation(manifest, capture, path):
    header = _fields(path, {"schema", "device", "visible", "torch", "torch_npu", "canaries"})
    if header["schema"] != "a3-activation-measure/1":
        raise ValueError("activation_capture_schema_mismatch")
    for key, row in json_kvitems(path, "cells"):
        if True:
            variant = manifest["variants"][row["variant"]]
            prefix = "/cells/" + key.replace("~", "~0").replace("/", "~1")
            metadata = {
                "condition_label": key, "variant": row["variant"],
                "context": {name: row[name] for name in ("hidden", "batch", "seq", "scope")},
                "context_role": "producer_labels_not_additional_tensor_dimensions",
                "canary": header["canaries"].get(row["variant"]),
                "canary_drift_pct": row.get("canary_drift_pct"),
                "source_status": row["status"],
                "training_use": "not_assigned_for_current_prediction; historical_fit_reuse_not_excluded",
                "limitations": manifest["limitations"],
            }
            base = dict(
                level=variant["level"], implementation={"api": variant["api"], "variant": row["variant"]},
                phase="decode" if row["scope"] == "decode_step" else "prefill",
                shape={"tokens": row["tokens"], "intermediate": row["intermediate"]},
                dtype=row["dtype"], layout=variant["layout"],
            )
            execution = {
                "mode": "eager", "timer": "npu_events", "invocations": 1,
                "input_values": "zeros", "output_lifetime": "discard_after_call",
                "warmup_calls": 10, "timer_interleaving": "event_call_event",
            }
            identity = _identity(manifest, header, boundary="npu_event_call", execution=execution, **base)
            if row["status"] != "measured":
                yield _condition(capture, path, prefix, identity,
                                 {**metadata, "error": row.get("error")}, (), status=row["status"])
                continue
            passes = row["per_pass_ms"]
            samples = [value for values in passes for value in values]
            if samples != row["samples_ms"] or len(samples) != row["n"]:
                raise ValueError(f"activation_trial_samples_conflict:{key}")
            pointers = [f"{prefix}/per_pass_ms/{trial}/{repeat}"
                        for trial, values in enumerate(passes) for repeat in range(len(values))]
            yield _condition(capture, path, prefix + "/per_pass_ms", identity, metadata,
                             samples, pointers=pointers, samples_per_trial=len(passes[0]))
            count = row["burst_ops"]
            if len(row["burst_samples_ms"]) != row["burst_reps"]:
                raise ValueError(f"activation_burst_samples_conflict:{key}")
            burst_identity = _identity(
                manifest, header, boundary="npu_event_burst",
                execution={**execution, "invocations": count, "warmup_calls": 3,
                           "timer_interleaving": "event_calls_event"}, **{**base, "level": "subgraph"})
            yield _condition(
                capture, path, prefix + "/burst_samples_ms", burst_identity,
                {**metadata, "recorded_units": "batch_elapsed_ms_divided_by_invocations",
                 "duration_conversion": "recorded_per_call_ms_times_burst_ops",
                 "recorded_rounding_ms": 0.000001},
                [value * count for value in row["burst_samples_ms"]])


_GROUPED_PROBE_SCHEMA_RE = re.compile(r"^(?:[a-z0-9]+-)*grouped-graph-probe/1$")


def _grouped(manifest, capture, path):
    header = _fields(path, {"schema", "device", "torch", "torch_npu", "cann", "timing"})
    if not _GROUPED_PROBE_SCHEMA_RE.fullmatch(str(header.get("schema") or "")):
        raise ValueError("grouped_capture_schema_mismatch")
    for index, row in enumerate(json_items(path, "rows.item")):
        prefix = f"/rows/{index}"
        metadata = {
            "condition_label": row["label"], "projection_label": row.get("projection"),
            "canary": row.get("canary"), "source_status": row["status"],
            "training_use": "not_assigned_for_current_prediction",
            "limitations": manifest["limitations"],
        }
        if row["status"] != "measured":
            yield _condition(capture, path, prefix, {},
                             {**metadata, "error": row.get("error"), "shape": row.get("shape")},
                             (), status=row["status"])
            continue
        shape = row["shape"]
        counts = [shape["tokens_per_expert"]] * shape["groups"]
        counts += [0] * (shape["experts"] - shape["groups"])
        if sum(counts) != shape["tokens"]:
            raise ValueError("grouped_producer_histogram_conflict")
        contract = row["contract"]
        def _contract_dtype(key: str, default: str, fields: Mapping[str, Any] = contract) -> str:
            raw_val = str(fields.get(key) or "").strip()
            return raw_val.split()[0] if raw_val else default
        base = dict(
            implementation={"api": contract["api"], "contract": contract},
            phase="primitive",
            shape={"tokens": shape["tokens"], "k": shape["k"], "n": shape["n"],
                   "experts": shape["experts"], "expert_counts": counts},
            dtype={
                "input": _contract_dtype("x", "int8"),
                "weight": _contract_dtype("weight", "int8"),
                "scale": _contract_dtype("scale", "float32"),
                "per_token_scale": _contract_dtype("per_token_scale", "float32"),
                "output": _contract_dtype("out_dtype", "bfloat16"),
            },
            layout={"input": "ND", "weight": "FRACTAL_NZ", "output": "ND"},
        )
        for field, mode, invocations in (
            ("eager_per_call", "eager", 1), ("graph_replay_1call", "graph", 1),
            ("graph_replay_8calls", "graph", 8),
        ):
            execution = {
                "mode": mode, "timer": "npu_events", "invocations": invocations,
                "warmup_calls": header["timing"]["warmup"], "activation_quant": "outside_timed_region",
                "output_lifetime": "captured_static_buffers" if mode == "graph" else "discard_after_call",
                "capture_warmup_calls": 3 if mode == "graph" else 0,
                "dependency": "serial",
            }
            identity = _identity(
                manifest, header, level="subgraph" if mode == "graph" else "operator",
                boundary="npu_event_graph_replay" if mode == "graph" else "npu_event_call",
                execution=execution, **base)
            timing = row.get(field)
            if timing is None:
                yield _condition(capture, path, prefix + "/" + field, identity,
                                 {**metadata, "error": row.get("graph_error")},
                                 (), status="unavailable")
                continue
            if (len(timing["raw_samples_ms"]) != timing["sample_count"]
                    or timing["sample_count"] != header["timing"]["trials"] * header["timing"]["samples_per_trial"]):
                raise ValueError("grouped_trial_samples_conflict")
            yield _condition(capture, path, prefix + "/" + field + "/raw_samples_ms", identity,
                             metadata, timing["raw_samples_ms"],
                             samples_per_trial=header["timing"]["samples_per_trial"])


def _csv_rows(path):
    previous = None
    # A marker defines a boundary even when it carries no measured duration.
    for row in kernel_rows(path, include_zero_duration=True):
        if previous is not None and row.start_ns < previous:
            raise ValueError(f"capture_csv_start_times_not_monotone:{path}:{row.line}")
        previous = row.start_ns
        yield row


def _ledger():
    return {"duration_ns": 0, "calls": Counter(), "source_preview": [], "source_count": 0,
            "contaminated": False, "devices": set()}


def _timestamp_group(manifest, rows):
    ledger, markers = _ledger(), 0
    for row in rows:
        name = row.name
        if name == manifest["marker"]:
            markers += 1
            continue
        grouped = name in manifest["kernels"]
        if not grouped and name != manifest["attention_kernel"]:
            continue
        if not row.input_shapes or not row.input_shapes[0]:
            raise ValueError(f"capture_tensor_shape_missing:{row.source}:{row.line}")
        tokens = row.input_shapes[0][0]
        limit = manifest["max_grouped_tokens"] if grouped else manifest["max_attention_query_tokens"]
        if tokens > limit:
            ledger["contaminated"] = True
        if not grouped:
            continue
        event = row.event
        signature = {
            "kernel": name, "input_shapes": event.input_shapes.strip('"'),
            "input_dtypes": event.input_dtypes, "input_formats": event.input_formats,
            "output_shapes": event.output_shapes.strip('"'),
            "output_dtypes": event.output_dtypes, "output_formats": event.output_formats,
        }
        ledger["calls"][json.dumps(signature, sort_keys=True)] += 1
        ledger["duration_ns"] += row.duration_ns
        if len(ledger["source_preview"]) < 5:
            ledger["source_preview"].append(row.line)
        ledger["source_count"] += 1
        ledger["devices"].add(event.device_id)
    if markers > 1:
        raise ValueError("served_grouped_duplicate_step_marker_timestamp")
    return ledger, markers


def _served_condition(manifest, capture, path, ledger, index, begin, end):
    identity = {
        "level": "subgraph", "boundary": "profiled_kernel_sum",
        "hardware": {**manifest["hardware"], "profile_device_ids": sorted(ledger["devices"])},
        "implementation": {
            "kernels": manifest["kernels"], "runtime": manifest["runtime"],
            "producer_sha256": manifest["producer"]["sha256"],
        },
        "phase": "decode",
        "shape": {"calls": [dict(json.loads(signature), occurrences=count)
                           for signature, count in sorted(ledger["calls"].items())]},
        "dtype": "per_tensor_in_call_descriptors", "layout": "per_tensor_in_call_descriptors",
        "execution": {"mode": "FULL_DECODE_ONLY", "aggregation": "sum_of_selected_kernel_durations",
                      "step_marker": manifest["marker"]},
    }
    metadata = {
        "condition_label": capture["label"], "step": index, "start_ns": begin, "end_ns": end,
        "source_line_preview": ledger["source_preview"], "source_line_count": ledger["source_count"],
        "training_use": "not_assigned_for_current_prediction",
        "unresolved_semantics": ["group_list_tensor_values", "loaded_kernel_binary_hash"],
        "limitations": manifest["limitations"],
        "selection": "exclude_intervals_with_prefill_sized_grouped_or_attention_calls",
    }
    return _condition(
        capture, path, f"/intervals/{index}", identity, metadata,
        () if ledger["contaminated"] else (ledger["duration_ns"] / 1e6,),
        status="prefill_contaminated" if ledger["contaminated"] else "measured")


def _served_grouped(manifest, capture, path):
    """Keep one active interval; equal-start kernels belong after that marker."""
    current, begin, markers = _ledger(), None, 0
    for start, rows in groupby(_csv_rows(path), key=lambda row: row.start_ns):
        pending, marker = _timestamp_group(manifest, rows)
        if marker:
            if begin is not None and current["calls"]:
                yield _served_condition(manifest, capture, path, current, markers - 1, begin, start)
            begin, current, markers = start, _ledger(), markers + 1
        if begin is not None:
            current["calls"].update(pending["calls"])
            current["duration_ns"] += pending["duration_ns"]
            current["devices"].update(pending["devices"])
            current["contaminated"] |= pending["contaminated"]
            current["source_preview"].extend(pending["source_preview"][:5 - len(current["source_preview"])])
            current["source_count"] += pending["source_count"]
    if markers < 2:
        raise ValueError("served_grouped_step_markers_missing")


ADAPTERS = {
    "activation_calls": _activation,
    "grouped_calls": _grouped,
    "served_grouped_kernels": _served_grouped,
}


def iter_conditions(manifest, *, root="."):
    """Read original conditions under a source-pinned interpretation manifest."""
    if manifest["schema"] != "mindie-sim.capture-protocol/1":
        raise ValueError("capture_protocol_schema_unknown")
    _checked(root, manifest["producer"])
    for reference in manifest.get("supporting_sources", ()):
        _checked(root, reference)
    adapter = ADAPTERS[manifest["adapter"]]
    for capture in manifest["captures"]:
        yield from adapter(manifest, capture, _checked(root, capture))


def iter_observations(manifest, *, root="."):
    """Yield the existing accuracy sample contract, with unassigned original use."""
    for condition in iter_conditions(manifest, root=root):
        yield from condition["samples"]


def capture_inventory(manifest, *, root=".", preview_limit=5):
    conditions, samples, boundaries, statuses = 0, 0, Counter(), Counter()
    identities, runs, sources, previews = set(), set(), set(), []
    for condition in iter_conditions(manifest, root=root):
        conditions += 1
        statuses[condition["status"]] += 1
        identity = condition["identity"]
        boundaries[identity.get("boundary", "unknown")] += 1
        if identity:
            identities.add(json.dumps(identity, sort_keys=True))
        samples += len(condition["samples"])
        for sample in condition["samples"]:
            runs.add(sample["run_id"])
            sources.add(sample["source"].split("#")[0])
        if len(previews) < preview_limit:
            previews.append({key: value for key, value in condition.items() if key != "samples"})
    return {
        "schema": "mindie-sim.capture-inventory/1",
        "adapter": manifest["adapter"], "source_captures": len(manifest["captures"]),
        "timing_conditions": conditions, "distinct_identities": len(identities),
        "event_or_kernel_sum_samples": samples, "acquisition_runs": len(runs),
        "conditions_by_boundary": dict(boundaries), "condition_statuses": dict(statuses),
        "sample_splits": {"unassigned": samples}, "condition_preview": previews,
        "sources": sorted(sources), "limitations": manifest["limitations"],
    }

def _hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _statistics(samples):
    if not samples:
        return None
    values = [sample["duration_ms"] for sample in samples]
    trials = defaultdict(list)
    for sample in samples:
        trial = sample.get("trial", sample.get("metadata", {}).get("trial", 0))
        trials[sample.get("run_id"), trial].append(sample["duration_ms"])
    return {
        "sample_count": len(values), "trial_count": len(trials),
        "sample_median_ms": sample_median(values),
        "median_of_trial_medians_ms": sample_median(sample_median(v) for v in trials.values()),
        "minimum_ms": min(values), "maximum_ms": max(values),
    }


def _capture_record(condition):
    samples = condition["samples"]
    return {
        "condition_id": condition["condition_id"], "source": condition["source"],
        "identity": condition["identity"],
        "boundary": condition["identity"].get("boundary"),
        "capture_status": condition["status"], "metadata": condition["metadata"],
        "family": condition["metadata"].get("variant", "grouped_gemm"),
        "canary": condition["metadata"].get("canary"),
        "sample_roles": dict(Counter(s["split"] for s in samples)),
        "run_ids": sorted({s["run_id"] for s in samples}),
        "statistics": _statistics(samples),
    }


def _gdn_record(observation):
    return {
        "condition_id": observation["observation_id"], "source": observation["source"],
        "identity": observation["identity"], "boundary": observation["boundary"],
        "capture_status": observation["status"],
        "family": observation["identity"]["conditions"]["role"],
        "metadata": {key: observation[key] for key in
                     ("producer", "capture_environment", "model_geometry_label",
                      "reported_statistics", "failure") if key in observation},
        "canary": observation["canary"],
        "sample_roles": {observation["split"]: len(observation["samples"])},
        "run_ids": [observation["source_sha256"]],
        "statistics": observation["statistics"],
    }


def _activation(condition):
    binding = bind_activation_condition(condition)
    return (binding.call, binding.ledger,
            {"invocations": binding.invocations, "mode": binding.mode})


def _gdn(observation):
    binding = bind_observation(observation)
    if binding["status"] != "bound":
        raise ModelingError("; ".join(binding["mismatches"]))
    call = binding["call"]
    return call, {**call.ledger, "unresolved": list(call.limitations)}, {
        "invocations": 1, "mode": "eager"}


def _grouped(condition):
    binding = bind_grouped_condition(condition)
    return binding.call, binding.ledger, {
        "invocations": binding.invocations, "mode": binding.mode}


# Adapters preserve original schemas; builders remain independently callable.
ADAPTERS = {
    "activation_calls": (iter_conditions, _capture_record, _activation),
    "grouped_calls": (iter_conditions, _capture_record, _grouped),
    "historical-call-protocol/1": (None, _gdn_record, _gdn),
}


def _diagnostics(rows):
    groups = defaultdict(list)
    for row in rows:
        for comparison in row["comparisons"]:
            if "relative_difference" in comparison and comparison["relative_difference"] is not None:
                groups[row["family"], row["boundary"], comparison["scenario"]].append(comparison)
    return [{
        "family": family, "observation_boundary": boundary, "scenario": scenario,
        "conditions": len(values),
        "median_relative_difference": sample_median(v["relative_difference"] for v in values),
        "minimum_relative_difference": min(v["relative_difference"] for v in values),
        "maximum_relative_difference": max(v["relative_difference"] for v in values),
        "interpretation": "descriptive_condition_distribution_not_workload_accuracy",
    } for (family, boundary, scenario), values in sorted(groups.items())]


def _compare_prediction(case, call, schedule, with_submission, submission, key, scenario):
    try:
        result = call_costs(
            case, call.ops, recipes=call.recipes, **schedule,
            include_submission=with_submission, submission=submission,
        )
    except ValueError as exc:
        return {"status": "failed", "reason": str(exc)}
    return {"prediction_id": key, "scenario": scenario, "status": "modeled", **result}


def compare_calls(case, protocol, *, root=".", include_submission=False,
                  submission=None, max_predictions=512, max_conditions=4096,
                  historical_reader=None):
    """Report conditional event/graph differences without fitting either side.

    The optional submitted scenario uses declared host queue parameters. It is
    an alternative scenario, not a confidence bound on the original event.
    Unsupported callback semantics remain rows with their original observations.
    """
    case = parse_case(case)
    case_sha256 = _hash(case.to_dict())
    adapter = protocol.get("adapter", protocol.get("schema"))
    if adapter not in ADAPTERS:
        raise ModelingError(f"call_alignment_protocol_unsupported:{adapter}")
    if max_predictions < 1 or max_conditions < 1:
        raise ModelingError("call_alignment_requires_positive_budgets")
    reader, record, bind = ADAPTERS[adapter]
    if reader is None:
        if historical_reader is None:
            raise ModelingError("call_alignment_requires_historical_reader")
        reader = historical_reader
    rows, predictions, cache = [], [], {}
    scenarios = [("device", False)] + ([("submitted", True)] if include_submission else [])
    failures, evaluations = 0, 0
    for observation in reader(protocol, root=root):
        if len(rows) >= max_conditions:
            raise ModelingError("call_alignment_condition_budget_exceeded")
        row = record(observation)
        row.update(status="unsupported", comparisons=[])
        rows.append(row)
        # A failed capture does not prevent a declaration from being simulated.
        # Only missing/unimplemented arguments prevent this adapter binding.
        try:
            call, ledger, schedule = bind(observation)
        except ValueError as exc:
            row["reason"] = str(exc)
            continue
        row["alignment"] = ledger
        row["status"] = "predicted"
        for scenario, with_submission in scenarios:
            key = _hash({"case_sha256": case_sha256, "identity": row["identity"],
                         "ledger": ledger, "schedule": schedule, "scenario": scenario,
                         "submission": dict(submission or {})})
            if key not in cache:
                if evaluations < max_predictions:
                    evaluations += 1
                    cache[key] = _compare_prediction(
                        case, call, schedule, with_submission, submission, key, scenario,
                    )
                else:
                    cache[key] = {"status": "failed", "reason": "prediction_budget_exceeded"}
                if cache[key]["status"] == "modeled":
                    predictions.append(cache[key])
            prediction = cache[key]
            comparison = {
                "scenario": scenario, "status": prediction["status"],
                "strict_identity_equivalence": False,
                "observation_boundary": row["boundary"],
            }
            if prediction["status"] == "failed":
                comparison["reason"] = prediction["reason"]
                row["status"] = "prediction_failed"
                failures += 1
            else:
                comparison.update(
                    prediction_id=key, prediction_boundary=prediction["boundary"],
                    predicted_duration_ms=prediction["duration_ms"])
                statistics = row["statistics"]
                if statistics:
                    observed = statistics["sample_median_ms"]
                    delta = prediction["duration_ms"] - observed
                    comparison.update(
                        reference_statistic="sample_median_ms",
                        observed_duration_ms=observed, signed_difference_ms=delta,
                        absolute_difference_ms=abs(delta),
                        relative_difference=delta / observed if observed > 0 else None,
                        interpretation="conditional_boundary_difference",
                    )
                else:
                    comparison["interpretation"] = "prediction_without_timing_samples"
            row["comparisons"].append(comparison)
    statuses = Counter(row["status"] for row in rows)
    roles = Counter()
    for row in rows:
        roles.update(row["sample_roles"])
    return {
        "schema": "mindie-sim.call-alignment/1",
        "status": "completed" if statuses["predicted"] == len(rows) else "partial",
        "adapter": adapter, "case_sha256": case_sha256,
        "machine": case.machine.to_dict(),
        "protocol": protocol,
        "scenario_declarations": {
            "include_submission": include_submission, "submission": dict(submission or {}),
            "note": "Hardware launch service remains from the supplied case; no residual fitting.",
        },
        "summary": {
            "conditions": len(rows), "condition_statuses": dict(statuses),
            "samples": sum(roles.values()), "sample_roles": dict(roles),
            "unique_predictions": len(predictions), "prediction_evaluations": evaluations,
            "failed_condition_scenarios": failures,
        },
        "validation": {
            "status": "unassessed", "strict_pairs": 0,
            "reason": "Declared device/submitted graph spans retain a different boundary from raw events.",
        },
        "interpretation": [
            "Complete callback dataflow is aligned only within each binder's declared domain.",
            "Source references do not identify the historical loaded native binary.",
            "Host allocator, internal dispatch and event-enqueue gaps are not inferred from residuals.",
            "Device and submitted scenarios are declarations, not statistical lower/upper bounds.",
            "Original canaries, sample roles and event spans remain unchanged.",
            "Conditional differences diagnose mechanisms; no tolerance or accuracy pass is assigned.",
        ],
        "diagnostics": _diagnostics(rows),
        "predictions": predictions, "conditions": rows,
    }


ACTIVATION_PRODUCER_SHA256 = "ea76c64cd935e2d35c849f957f2179701d81d72c951a738a430260de4b251136"
ACTIVATION_PRODUCER_PATH = (
    "capture://calibration/scripts/bench_activation.py"
)


@dataclass(frozen=True)
class ActivationBinding:
    call: ActivationCall
    invocations: int
    mode: str
    target_identity: dict
    condition_id: str
    ledger: dict


def bind_activation_condition(condition) -> ActivationBinding:
    """Return a conditional boundary binding, not an accuracy prediction row."""
    identity = condition["identity"]
    implementation = identity["implementation"]
    if implementation.get("producer_sha256") != ACTIVATION_PRODUCER_SHA256:
        raise ModelingError("activation_binding_requires_audited_producer")
    variant = implementation["variant"]
    spec = ActivationCallSpec(
        variant, identity["shape"]["tokens"], identity["shape"]["intermediate"],
        dtype=identity["dtype"], phase=identity["phase"],
    )
    declaration = ACTIVATION_CALLS[variant]
    if (implementation.get("api") != list(declaration["api"])
            or identity["layout"] != declaration["layout"]):
        raise ModelingError("activation_binding_api_or_layout_differs_from_producer")
    execution = identity["execution"]
    invocations = execution["invocations"]
    if not isinstance(invocations, int) or isinstance(invocations, bool) or not 1 <= invocations <= 100:
        raise ModelingError("activation_binding_invocations_outside_producer_protocol")
    burst = identity["boundary"] == "npu_event_burst"
    if identity["boundary"] not in {"npu_event_call", "npu_event_burst"} or (
            not burst and invocations != 1):
        raise ModelingError("activation_binding_unknown_event_protocol")
    expected_level = "subgraph" if burst or len(declaration["api"]) > 1 else "operator"
    expected_execution = {
        "mode": "eager", "timer": "npu_events",
        "input_values": "zeros", "output_lifetime": "discard_after_call",
        "warmup_calls": 3 if burst else 10,
        "timer_interleaving": "event_calls_event" if burst else "event_call_event",
    }
    if (identity["level"] != expected_level or any(
            execution.get(name) != value for name, value in expected_execution.items())):
        raise ModelingError("activation_binding_execution_differs_from_producer")
    call = build_activation_call(spec)
    ledger = {
        "binding": "retained_activation_api_closure/1",
        "producer": {"path": ACTIVATION_PRODUCER_PATH, "sha256": ACTIVATION_PRODUCER_SHA256},
        "timed_region": {
            "starts": "event_record_before_first_api",
            "ends": "event_record_after_last_api",
            "input_allocation_and_zero_fill": "outside",
            "warmup": "outside",
            "output_allocation_and_destruction": "inside_api_closure",
            "invocations": invocations,
            "api_calls_per_invocation": call.coverage["api_calls"],
            "serial_same_device_stream": True,
        },
        "known_structure": call.coverage,
        "unresolved": call.coverage["unresolved"],
        "conditional_comparison_only": True,
        "strict_identity_equivalence": False,
        "observation_role": "unchanged",
        "measured_values_consumed": False,
        "duration_basis": "separately_supplied_hardware_resources_and_call_schedule",
    }
    return ActivationBinding(
        call, invocations, "eager", deepcopy(identity), condition["condition_id"], ledger,
    )


_PRODUCER_SHA256 = "1662a58957250fed9043593b62a9c5b558783850c1016f66367cb5737cb43063"
_IMPLEMENTATIONS = {
    "gating": "vllm_ascend.ops.triton.fused_gdn_gating.fused_gdn_gating_patch",
    "conv_prefill": "fla_npu.ops.ascendc.causal_conv1d_fn",
    "scan_prefill": "fla_npu.ops.ascendc.chunk_gated_delta_rule_fwd",
}
_CONTRACTS = {
    "gating": {"a_dtype": "fp32", "b_dtype": "fp32", "a_log_dtype": "fp32",
               "dt_bias_dtype": "fp32"},
    "conv_prefill": {"activation": "silu", "bias": True, "initial_state": False,
                     "input_dtype": "bf16", "sequence_lengths": "batch equal-length sequences, tokens per sequence",
                     "state_cache_rows": "batch+1", "weight_layout": "[kernel,width]"},
    "scan_prefill": {"chunk_size": 64, "input_dtype": "bf16", "gate_dtype": "fp32",
                     "beta_dtype": "bf16", "state_dtype": "fp32",
                     "state_v_first": True, "output_final_state": True,
                     "use_qk_l2norm_in_kernel": True, "layout": "BSND",
                     "use_exp2": True, "disable_recompute": True,
                     "allow_neg_eigval": False},
}
_UNSUPPORTED = {
    "conv_update": [
        "native causal convolution runMode=1 with max_query_len=1 and caller-provided out is not implemented",
        "the prefill FN planner cannot substitute for update state movement",
    ],
    "scan_decode": [
        "complete callback includes q and k l2norm calls",
        "actual_seq_lengths is constructed and copied to the device inside every timed callback",
        "the native recurrence and its stable wrapper are not represented by the analytical serving recurrence alone",
    ],
}


def bind_observation(observation):
    """Return a call spec for compatible arguments, never a timing prediction."""
    identity = observation["identity"]
    condition, contract = identity["conditions"], identity["call_contract"]
    role = condition["role"]
    mismatches = list(_UNSUPPORTED.get(role, ()))
    if identity.get("producer_sha256") != _PRODUCER_SHA256:
        mismatches.append("producer source differs from the reviewed callback argument semantics")
    if role not in _IMPLEMENTATIONS and not mismatches:
        mismatches.append(f"unrecognized historical role:{role}")
    if role in _IMPLEMENTATIONS:
        if identity["implementation"] != _IMPLEMENTATIONS[role]:
            mismatches.append("implementation does not select the reviewed public callable")
        if condition.get("impl") not in (None, _IMPLEMENTATIONS[role]):
            mismatches.append("recorded condition names a different public callable")
        for field, expected in _CONTRACTS[role].items():
            if contract.get(field) != expected:
                mismatches.append(f"call_argument:{field}:expected={expected!r}:actual={contract.get(field)!r}")
        if role in ("gating", "conv_prefill"):
            dtype = "a fp32 / b fp32" if role == "gating" else "bf16"
            if condition.get("dtype") != dtype:
                mismatches.append(f"recorded_dtype:{condition.get('dtype')!r}:expected={dtype!r}")
        if role == "conv_prefill" and condition.get("layout") != "x[T_total,width] varlen":
            mismatches.append("recorded convolution layout is not the producer's contiguous varlen input")
        if role == "scan_prefill":
            batch, tokens = condition.get("batch"), condition.get("tokens")
            heads, keys = condition.get("v_heads"), condition.get("k_heads")
            dk, dv = condition.get("k_dim"), condition.get("v_dim")
            chunk = contract["chunk_size"]
            if condition.get("chunk") != chunk:
                mismatches.append(f"call_argument:chunk:expected={chunk!r}:actual={condition.get('chunk')!r}")
            if condition.get("phase") != "prefill":
                mismatches.append(f"recorded_phase:{condition.get('phase')!r}:expected='prefill'")
            if condition.get("dtype") not in (None, contract["input_dtype"]):
                mismatches.append(f"recorded_dtype:{condition.get('dtype')!r}:expected={contract['input_dtype']!r}")
            if condition.get("layout") not in (None, contract["layout"]):
                mismatches.append(f"recorded_layout:{condition.get('layout')!r}:expected={contract['layout']!r}")
            for name, value in (("batch", batch), ("tokens", tokens), ("k_heads", keys),
                                ("v_heads", heads), ("k_dim", dk), ("v_dim", dv)):
                if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                    mismatches.append(f"recorded_geometry:{name}:{value!r}")
            if not mismatches:
                total = batch * tokens
                chunks = (total + chunk - 1) // chunk
                state_bytes = batch * heads * dv * dk * 4
                if condition.get("chunks") != chunks:
                    mismatches.append(f"derived_chunks:{condition.get('chunks')!r}:expected={chunks}")
                if condition.get("state_bytes") != state_bytes:
                    mismatches.append(f"derived_state_bytes:{condition.get('state_bytes')!r}:expected={state_bytes}")
    result = {
        "status": "semantic_mismatch" if mismatches else "bound",
        "role": role, "observation_id": observation["observation_id"],
        "observation_boundary": observation["boundary"], "mismatches": mismatches,
        "call": None,
        "comparison_limit": "Device work is not relabeled as an NPU-event interval; host/event gaps remain separate.",
    }
    if mismatches:
        return result
    params = {"batch": condition["batch"], "tokens": condition["tokens"],
              "phase": condition["phase"]}
    if role == "gating":
        params.update(rows=params["batch"] * params["tokens"], heads=condition["heads"])
    elif role == "conv_prefill":
        params.update(conv_width=condition["conv_width"], kernel=condition["kernel"])
    else:
        contract = _CONTRACTS[role]
        params.update(k_heads=condition["k_heads"], v_heads=condition["v_heads"],
                      k_dim=condition["k_dim"], v_dim=condition["v_dim"],
                      chunk=contract["chunk_size"], input_dtype=contract["input_dtype"],
                      gate_dtype=contract["gate_dtype"], beta_dtype=contract["beta_dtype"],
                      state_dtype=contract["state_dtype"],
                      state_v_first=contract["state_v_first"],
                      output_final_state=contract["output_final_state"],
                      use_qk_l2norm_in_kernel=contract["use_qk_l2norm_in_kernel"],
                      layout=contract["layout"], use_exp2=contract["use_exp2"],
                      disable_recompute=contract["disable_recompute"],
                      allow_neg_eigval=contract["allow_neg_eigval"])
    result["call"] = make_call(role, {**params, **_CONTRACTS[role]})
    return result


@dataclass(frozen=True)
class GroupedBinding:
    call: QuantizedGroupedCall
    invocations: int
    mode: str
    target_identity: dict
    condition_id: str
    ledger: dict


def _expected_contract(experts):
    return {
        "api": API,
        "x": "int8 [tokens, k]",
        "weight": "int8 [E, k, n] FRACTAL_NZ",
        "scale": "float32 [E, n] per-channel",
        "per_token_scale": "float32 [tokens]",
        "split_item": 2,
        "group_type": 0,
        "group_list_type": 1,
        "group_list": f"int64 counts over E={experts} groups",
        "out_dtype": "bfloat16",
    }


def _expected_execution(mode, invocations):
    if mode == "eager" and invocations == 1:
        return {
            "mode": "eager", "timer": "npu_events", "invocations": 1,
            "warmup_calls": 10, "activation_quant": "outside_timed_region",
            "output_lifetime": "discard_after_call",
            "capture_warmup_calls": 0, "dependency": "serial",
        }
    if mode == "graph" and invocations in {1, 8}:
        return {
            "mode": "graph", "timer": "npu_events", "invocations": invocations,
            "warmup_calls": 10, "activation_quant": "outside_timed_region",
            "output_lifetime": "captured_static_buffers",
            "capture_warmup_calls": 3, "dependency": "serial",
        }
    raise ModelingError("grouped_binding_unknown_execution_protocol")


def _identity_contract(identity):
    """Return validated tensors/contract without reading observation samples."""
    implementation = identity.get("implementation")
    if not isinstance(implementation, dict):
        raise ModelingError("grouped_binding_requires_implementation_identity")
    if implementation.get("producer_sha256") != GROUPED_PRODUCER_SHA256:
        raise ModelingError("grouped_binding_requires_audited_producer")
    if implementation.get("api") != API:
        raise ModelingError("grouped_binding_api_differs_from_producer")
    contract = implementation.get("contract")
    if not isinstance(contract, dict):
        raise ModelingError("grouped_binding_requires_complete_api_contract")

    shape = identity.get("shape")
    if not isinstance(shape, dict) or set(shape) != {
            "tokens", "k", "n", "experts", "expert_counts"}:
        raise ModelingError("grouped_binding_requires_exact_shape_contract")
    counts = shape["expert_counts"]
    if (type(counts) not in (list, tuple) or len(counts) != shape["experts"]
            or any(type(value) is not int or value < 0 for value in counts)):
        raise ModelingError("grouped_binding_requires_explicit_integer_expert_counts")
    if sum(counts) != shape["tokens"]:
        raise ModelingError("grouped_binding_counts_must_sum_to_logical_rows")
    if contract != _expected_contract(shape["experts"]):
        raise ModelingError("grouped_binding_api_contract_differs_from_producer")

    expected_dtype = {
        "input": "int8", "weight": "int8", "scale": "float32",
        "per_token_scale": "float32", "output": "bfloat16",
    }
    expected_layout = {"input": "ND", "weight": NZ_LAYOUT, "output": "ND"}
    if identity.get("dtype") != expected_dtype:
        raise ModelingError("grouped_binding_dtype_contract_differs_from_producer")
    if identity.get("layout") != expected_layout:
        raise ModelingError("grouped_binding_layout_contract_differs_from_producer")
    if identity.get("phase") != "primitive":
        raise ModelingError("grouped_binding_phase_differs_from_producer")
    return shape, counts, contract


def bind_grouped_condition(condition):
    """Bind one retained condition; never consume timings, canary or split."""
    identity = condition.get("identity")
    if not isinstance(identity, dict):
        raise ModelingError("grouped_binding_requires_preserved_identity")
    shape, counts, contract = _identity_contract(identity)

    execution = identity.get("execution")
    if not isinstance(execution, dict):
        raise ModelingError("grouped_binding_requires_execution_protocol")
    mode = execution.get("mode")
    invocations = execution.get("invocations")
    expected = _expected_execution(mode, invocations)
    if execution != expected:
        raise ModelingError("grouped_binding_execution_differs_from_producer")

    level = "subgraph" if mode == "graph" else "operator"
    boundary = ("npu_event_graph_replay" if mode == "graph" else "npu_event_call")
    if identity.get("level") != level or identity.get("boundary") != boundary:
        raise ModelingError("grouped_binding_event_boundary_differs_from_producer")

    call = build_quantized_grouped_call({
        "expert_rows": tuple(counts),
        "k": shape["k"],
        "n": shape["n"],
        "phase": "primitive",
    })
    ledger = deepcopy(call.ledger)
    ledger.update({
        "binding": "retained_grouped_int8_fractal_nz_call/1",
        "target_identity": deepcopy(identity),
        "condition_id": condition.get("condition_id"),
        "timed_protocol": {
            "mode": mode,
            "invocations": invocations,
            "whole_replay_events": mode == "graph",
            "sample_division": False,
            "serial_calls": True,
        },
        "read_scope": {
            "geometry": True,
            "dtype": True,
            "layout": True,
            "api_contract": True,
            "execution": True,
            "provenance": True,
            "duration": False,
            "canary": False,
            "sample_split": False,
        },
        "modeled_api_arguments": dict(contract),
        "conditional_comparison_only": True,
        "strict_identity_equivalence": False,
        "observation_role": "unchanged",
        "duration_basis": "separately_supplied_engine_resources_and_call_schedule",
    })
    return GroupedBinding(
        call, invocations, mode, deepcopy(identity), condition.get("condition_id"), ledger,
    )





def import_profiler(catalogue, store, bindings, *, max_samples=1000):

    imported = 0
    with ProfilerCatalogue(catalogue) as source:
        for binding in bindings:
            key = PrimitiveKey.from_mapping(binding["key"])
            rows = list(source.samples(binding["variant"], limit=max_samples + 1))
            if len(rows) > max_samples:
                raise ValueError("profiler_binding_exceeds_sample_budget:select_a_capture_subset")
            if not rows:
                raise ValueError("profiler_binding_has_no_raw_events")
            for row in rows:
                identity = row["source"] + ("::" + row["member"] if row["member"] else "")
                store.record(
                    key, duration_ms=row["duration_ms"],
                    run_id=binding["run_id"] + ":" + identity, repeat_index=row["row"],
                    source=f"{identity}#row={row['row']}", split=binding["split"])
                imported += 1
    return {"imported_samples": imported, "inventory": store.inventory()}
