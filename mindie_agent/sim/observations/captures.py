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

import codecs
import csv
import gzip
import hashlib
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import closing, suppress
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import partial
from hashlib import sha256
from io import BytesIO
from itertools import groupby
from pathlib import Path, PurePosixPath
from statistics import median as sample_median
from types import TracebackType
from typing import (
    Literal,
    NotRequired,
    Protocol,
    Self,
    TextIO,
    TypeAlias,
    TypedDict,
    TypeGuard,
    TypeVar,
    overload,
)

from mindie_agent.contracts.abi_signatures import lookup_abi_signature
from mindie_agent.contracts.cann_op_taxonomy import is_cann_host_api_symbol
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.sim.ir.stack_protocol import stack_wire_codec
from mindie_agent.sim.prediction.call_builders import (
    ACTIVATION_CALLS,
    ActivationCall,
    ActivationCallSpec,
    CallDefinition,
    build_activation_call,
    call_costs,
)
from mindie_agent.sim.prediction.frontend.gdn_call_builders import GDNCall, make_call
from mindie_agent.sim.prediction.frontend.grouped_call_builders import (
    API,
    NZ_LAYOUT,
    QuantizedGroupedCall,
    build_quantized_grouped_call,
)
from mindie_agent.sim.prediction.frontend.grouped_call_builders import (
    PRODUCER_SHA256 as GROUPED_PRODUCER_SHA256,
)
from mindie_agent.sim.prediction.program.primitives import PrimitiveKey, PrimitiveStore
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.abi import CANN_PACKAGE_ABI_BACKENDS
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_codec import json_payload
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonTree,
    PlainJsonValue,
    normalize_json,
    parse_json,
    plain_json_object,
)
from mindie_agent.sim.schema.parallel import DieIndex, GlobalRank, RankCoord

JSON_CHUNK_BYTES = 64 * 1024
_JSON_TOKEN_LIMIT = 8 * 1024 * 1024
_JSON_RECORD_LIMIT = 50 * 1024 * 1024
_JSON_MAX_DEPTH = 128
_JSON_WS = re.compile(r"[ \t\r\n]*")
_JSON_ATOM = re.compile(r'[^ \t\r\n,{}\[\]:"]+')
_JSON_STRING_SPECIAL = re.compile(r'["\\\x00-\x1f]')
_JSON_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z")
_Float = TypeVar("_Float", bound=float | Decimal)
_JsonPath = tuple[str | None, ...]
_JsonEvent: TypeAlias = tuple[str, str | int | bool | _Float | None]
_JsonPathEvent: TypeAlias = tuple[_JsonPath, str, str | int | bool | _Float | None]
# The legacy readers yield Python None and also support the parity reader's Decimal callback.
_StreamValue: TypeAlias = (
    "str | int | bool | _Float | None | list[_StreamValue[_Float]] | dict[str, _StreamValue[_Float]]"
)
_PlainObject: TypeAlias = dict[str, PlainJsonValue]


class _BinaryReader(Protocol):
    def read(self, size: int, /) -> bytes: ...


_JSON_LITERALS: dict[str, tuple[str, bool | None]] = {"true": ("boolean", True), "false": ("boolean", False), "null": ("null", None)}
_JSON_CONTAINERS = {"start_map", "start_array"}
_JSON_END = {"end_map", "end_array"}


@overload
def _iter_json_tokens(handle: _BinaryReader) -> Iterator[_JsonEvent[float]]: ...
@overload
def _iter_json_tokens(handle: _BinaryReader, *, parse_float: Callable[[str], _Float]) -> Iterator[_JsonEvent[_Float]]: ...
def _iter_json_tokens(
    handle: _BinaryReader, *, parse_float: Callable[[str], float | Decimal] = float,
) -> Iterator[_JsonEvent[float | Decimal]]:
    decoder = codecs.getincrementaldecoder("utf-8")()
    buf, pos, eof = "", 0, False

    def refill() -> None:
        nonlocal buf, pos, eof
        chunk = handle.read(JSON_CHUNK_BYTES)
        buf = buf[pos:] + decoder.decode(chunk, final=not chunk)
        pos, eof = 0, not chunk

    while True:
        whitespace = _JSON_WS.match(buf, pos)
        assert whitespace is not None
        pos = whitespace.end()
        if pos == len(buf):
            if eof:
                return
            refill()
            continue
        char = buf[pos]
        if char in "{}[]: ,":
            pos += 1
            yield char, None
            continue
        if char == '"':
            scan = 1
            while True:
                match = _JSON_STRING_SPECIAL.search(buf, pos + scan)
                scan = match.end() - pos if match else len(buf) - pos
                if scan > _JSON_TOKEN_LIMIT:
                    raise ModelingError("json_stream_token_too_large")
                if match and match[0] == '"':
                    break
                if match and match[0] != "\\":
                    raise ModelingError("json_stream_invalid_string")
                if match:
                    scan += 1  # Skip the escaped character, even across a chunk boundary.
                if pos + scan >= len(buf):
                    if eof:
                        raise ModelingError("json_stream_truncated_string")
                    refill()
            try:
                value = parse_json(buf[pos:pos + scan])
            except json.JSONDecodeError as exc:
                raise ModelingError(f"json_stream_invalid_string:{exc.msg}") from exc
            assert isinstance(value, str)
            pos += scan
            yield "string", value
            continue
        atom = _JSON_ATOM.match(buf, pos)
        assert atom is not None
        end = atom.end()
        while end == len(buf) and not eof:
            consumed = end - pos
            if consumed > _JSON_TOKEN_LIMIT:
                raise ModelingError("json_stream_token_too_large")
            refill()
            more = _JSON_ATOM.match(buf, consumed)
            end = more.end() if more else consumed
        text, pos = buf[pos:end], end
        if len(text) > _JSON_TOKEN_LIMIT:
            raise ModelingError("json_stream_token_too_large")
        if text in _JSON_LITERALS:
            yield _JSON_LITERALS[text]
        elif _JSON_NUMBER.fullmatch(text):
            try:
                if any(marker in text for marker in ".eE"):
                    number: float | Decimal | int = parse_float(text)
                    if not math.isfinite(number):
                        raise ModelingError("json_stream_nonfinite_number")
                else:
                    number = int(text)
            except ValueError as exc:
                raise ModelingError("json_stream_invalid_number") from exc
            yield "number", number
        else:
            raise ModelingError("json_stream_invalid_token")


def _parse_json_value(
    token: _JsonEvent[_Float], tokens: Iterator[_JsonEvent[_Float]], path: _JsonPath,
) -> Iterator[_JsonPathEvent[_Float]]:
    if len(path) > _JSON_MAX_DEPTH:
        raise ModelingError("json_stream_nesting_too_deep")
    kind, value = token
    if kind == "{":
        yield path, "start_map", None
        item = next(tokens)
        keys: set[str] = set()
        key_chars = 0
        if item[0] != "}":
            while True:
                typ, key = item
                if typ != "string":
                    raise ModelingError("json_stream_key_not_string")
                assert isinstance(key, str)
                if key in keys:
                    raise ModelingError("json_stream_duplicate_key")
                keys.add(key)
                key_chars += len(key)
                if len(keys) > 65_536 or key_chars > _JSON_TOKEN_LIMIT:
                    raise ModelingError("json_stream_object_keys_too_large")
                yield path, "map_key", key
                if next(tokens)[0] != ":":
                    raise ModelingError("json_stream_expected_colon")
                yield from _parse_json_value(next(tokens), tokens, (*path, key))
                separator = next(tokens)[0]
                if separator == "}":
                    break
                if separator != ",":
                    raise ModelingError("json_stream_expected_comma_or_rbrace")
                item = next(tokens)
        yield path, "end_map", None
    elif kind == "[":
        yield path, "start_array", None
        item = next(tokens)
        if item[0] != "]":
            while True:
                yield from _parse_json_value(item, tokens, (*path, None))
                separator = next(tokens)[0]
                if separator == "]":
                    break
                if separator != ",":
                    raise ModelingError("json_stream_expected_comma_or_rbracket")
                item = next(tokens)
        yield path, "end_array", None
    elif kind in {"string", "number", "boolean", "null"}:
        yield path, kind, value
    else:
        raise ModelingError("json_stream_unexpected_token")


@overload
def _iter_json_paths(handle: _BinaryReader) -> Iterator[_JsonPathEvent[float]]: ...
@overload
def _iter_json_paths(handle: _BinaryReader, *, parse_float: Callable[[str], _Float]) -> Iterator[_JsonPathEvent[_Float]]: ...
def _iter_json_paths(
    handle: _BinaryReader, *, parse_float: Callable[[str], float | Decimal] = float,
) -> Iterator[_JsonPathEvent[float | Decimal]]:
    tokens = _iter_json_tokens(handle, parse_float=parse_float)
    try:
        first = next(tokens, None)
        if first is None:
            raise ModelingError("json_stream_empty")
        for path, event, value in _parse_json_value(first, tokens, ()):
            if not path and event not in _JSON_CONTAINERS and event != "map_key" and next(tokens, None) is not None:
                raise ModelingError("json_stream_parse_error:trailing_data")
            yield path, event, value
    except UnicodeDecodeError as exc:
        raise ModelingError("json_stream_invalid_utf8") from exc
    except RuntimeError as exc:
        # PEP 479 wraps a tokenizer exhausted inside the recursive event iterator.
        if isinstance(exc.__cause__, StopIteration):
            raise ModelingError("json_stream_truncated") from exc
        raise


@overload
def _iter_json_events(handle: _BinaryReader) -> Iterator[_JsonEvent[float]]: ...
@overload
def _iter_json_events(handle: _BinaryReader, *, parse_float: Callable[[str], _Float]) -> Iterator[_JsonEvent[_Float]]: ...
def _iter_json_events(
    handle: _BinaryReader, *, parse_float: Callable[[str], float | Decimal] = float,
) -> Iterator[_JsonEvent[float | Decimal]]:
    for _, event, value in _iter_json_paths(handle, parse_float=parse_float):
        yield event, value


def _skip_value(events: Iterator[_JsonEvent[_Float]], first: _JsonEvent[_Float] | None = None) -> None:
    if (first or next(events))[0] in _JSON_CONTAINERS:
        depth = 1
        while depth:
            event, _ = next(events)
            depth += (event in _JSON_CONTAINERS) - (event in _JSON_END)


def _read_value(
    events: Iterator[_JsonEvent[_Float]], first: _JsonEvent[_Float] | None = None, *,
    max_size: int = _JSON_RECORD_LIMIT,
) -> _StreamValue[_Float]:
    remaining = max_size

    def bounded(source: Iterable[_JsonEvent[_Float]]) -> Iterator[_JsonEvent[_Float]]:
        nonlocal remaining
        for event, value in source:
            remaining -= 1 + (len(value) if isinstance(value, str) else 0)
            if remaining < 0:
                raise ModelingError("json_stream_value_too_large")
            yield event, value

    return _build_value(bounded(events), first if first is None else next(bounded((first,))))


def _build_value(
    events: Iterator[_JsonEvent[_Float]], first: _JsonEvent[_Float] | None = None,
) -> _StreamValue[_Float]:
    event, value = first or next(events)
    if event == "start_map":
        fields: dict[str, _StreamValue[_Float]] = {}
        while (key := next(events))[0] != "end_map":
            name = key[1]
            assert isinstance(name, str)
            fields[name] = _build_value(events)
        return fields
    if event == "start_array":
        out: list[_StreamValue[_Float]] = []
        while (item := next(events))[0] != "end_array":
            out.append(_build_value(events, item))
        return out
    return value


def stream_jsonl(
    path: Path | str, *, on_line: Callable[[bytes], None] | None = None,
) -> Iterator[_PlainObject]:
    """Read one size-limited JSON object per nonempty line."""
    target = Path(path)
    with target.open("rb") as handle:
        for lineno, line in enumerate(iter(lambda: handle.readline(_JSON_RECORD_LIMIT + 1), b""), 1):
            if len(line) > _JSON_RECORD_LIMIT:
                raise ModelingError(f"jsonl_record_too_large:{target.name}:line={lineno}")
            if on_line is not None:
                on_line(line)
            if not line.strip(b" \t\r\n"):
                continue
            try:
                row = _read_value(_iter_json_events(BytesIO(line)))
            except ModelingError as exc:
                raise ModelingError(f"jsonl_parse_error:{target.name}:line={lineno}:{exc}") from exc
            if not isinstance(row, dict):
                raise ModelingError(f"jsonl_record_not_object:{target.name}:line={lineno}")
            yield row


def _json_prefix(prefix: str) -> _JsonPath:
    return tuple(None if part == "item" else part for part in prefix.split(".")) if prefix else ()


def json_items(path: Path | str, prefix: str = "") -> Iterator[PlainJsonValue]:
    """Stream values at a dotted path, where ``item`` selects array elements."""
    wanted = _json_prefix(prefix)
    with Path(path).open("rb") as stream:
        paths = _iter_json_paths(stream)
        for location, event, value in paths:
            if location == wanted and event not in _JSON_END and event != "map_key":
                yield _read_value(((e, v) for _, e, v in paths), (event, value))


def json_kvitems(path: Path | str, prefix: str = "") -> Iterator[tuple[str, PlainJsonValue]]:
    """Stream each member of maps selected by a dotted path."""
    wanted = _json_prefix(prefix)
    with Path(path).open("rb") as stream:
        paths = _iter_json_paths(stream)
        for location, event, value in paths:
            if location == wanted and event == "map_key":
                assert isinstance(value, str)
                yield value, _read_value(((e, v) for _, e, v in paths))


def json_top_fields(path: Path | str, wanted: Iterable[str]) -> _PlainObject:
    with Path(path).open("rb") as stream:
        paths = _iter_json_paths(stream)
        return {
            value: _read_value(((e, v) for _, e, v in paths))
            for location, event, value in paths
            if not location and event == "map_key" and isinstance(value, str) and value in wanted
        }


PROFILER_API_REQUIREMENT = "Use a MindIE Agent installation that includes profiler capture support."

class _Moments:
    """Constant-memory exact moments; no invented quantiles from chunk stats."""

    def __init__(self) -> None:
        self.count = 0
        self.total = 0.0
        self.minimum = math.inf
        self.maximum = -math.inf

    def add(self, value: float) -> None:
        self.count += 1
        self.total += value
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)

    def summary(self) -> dict[str, float]:
        return {} if not self.count else {
            "count": self.count, "mean": self.total / self.count,
            "min": self.minimum, "max": self.maximum,
        }


def _service_request_duration(value: PlainJsonValue) -> int | float | None:
    if isinstance(value, (int, float)) and type(value) is not bool:
        return value
    return None


def _stream_service_observation(
    stream: _BinaryReader, wanted: set[str],
) -> tuple[_PlainObject, _Moments, _Moments, int, int, int, int]:
    request_fields = {"ok", "completion_tokens", "decode_ms", "ttft_ms", "n_text_chunks"}
    record: _PlainObject = {}
    request: _PlainObject = {}
    tpot, last_text_e2e = _Moments(), _Moments()
    observed_requests = successful = exact_usage = output_tokens = 0
    # Parse scalar leaves so token arrays and full response text are never
    # accumulated, even in captures hundreds of megabytes in size.
    for prefix, event, value in _iter_json_paths(stream):
        if prefix == ("per_request", None) and event == "start_map":
            request = {}
        elif prefix == ("per_request", None) and event == "end_map":
            observed_requests += 1
            if request.get("ok") is True:
                successful += 1
                tokens = request.get("completion_tokens")
                decode = _service_request_duration(request.get("decode_ms"))
                first = _service_request_duration(request.get("ttft_ms"))
                if type(tokens) is int and tokens >= 0:
                    exact_usage += 1
                    output_tokens += tokens
                    if tokens > 1 and decode is not None:
                        tpot.add(decode / (tokens - 1))
                if first is not None and decode is not None:
                    last_text_e2e.add(first + decode)
        elif len(prefix) == 3 and prefix[0] == "per_request" and prefix[1] is None and event in {"number", "boolean", "null"}:
            key = prefix[2]
            if key is not None and key in request_fields:
                request[key] = value
        keys = prefix
        if not keys or keys[0] not in wanted or None in keys or len(keys) > 2 or event not in {"string", "number", "boolean", "null"}:
            continue
        name = keys[0]
        assert name is not None
        if len(keys) == 1:
            record[name] = value
        else:
            field, group = keys[1], record.setdefault(name, {})
            assert field is not None and isinstance(group, dict)
            group[field] = value
    return (record, tpot, last_text_e2e, observed_requests, successful,
            exact_usage, output_tokens)


def service_observation(path: Path | str) -> _PlainObject:
    wanted = {"label", "model", "input_len", "output_len", "concurrency", "num_prompts",
              "n_ok", "n_failed", "wall_s", "ttft_ms", "tpot_ms", "e2e_ms",
              "output_tokens_per_s", "total_output_tokens", "output_throughput",
              "output_throughput_tok_s", "token_exact"}
    with Path(path).open("rb") as stream:
        stats = _stream_service_observation(stream, wanted)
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
    record["tpot_ms"] = dict(tpot.summary())
    record["e2e_ms"] = dict(last_text_e2e.summary())
    complete_usage = successful == exact_usage == record["n_ok"] and successful > 0
    record["normalization"] = {
        "per_request_records": observed_requests,
        "successful_requests": successful, "requests_with_usage": exact_usage,
        "tpot": "per-request decode_ms / (usage.completion_tokens - 1)",
        "e2e": "first text latency + first-to-last text elapsed time",
        "quantiles": "not reconstructed from source chunk-interval quantiles",
    }
    wall = record.get("wall_s")
    if complete_usage and wall:
        wall_number = _number(wall)
        record["output_tps"] = output_tokens / wall_number if wall_number > 0 else None
    else:
        record["output_tps"] = None
    record["source"] = str(Path(path).resolve())
    record["boundary"] = "client_stream"
    return record


def compare(
    prediction: Mapping[str, object], observed: Mapping[str, object], *,
    boundary: str, statistics: Iterable[str] = ("p50", "mean"),
) -> dict[str, object]:
    if observed.get("boundary") != boundary:
        raise ValueError("observation_boundary_conflicts_with_declared_source_boundary")
    rows: list[_PlainObject] = []
    metrics = _required_object(prediction["metrics"])
    for name in ("ttft_ms", "tpot_ms", "e2e_ms"):
        actual = _required_object(observed.get(name, {}))
        for statistic in statistics:
            measured = actual.get(statistic, actual.get("median") if statistic == "p50" else None)
            estimated = _required_object(metrics.get(name, {})).get(statistic)
            if measured is None or estimated is None:
                continue
            measured, estimated = _number(measured), _number(estimated)
            rows.append({"metric": name, "statistic": statistic, "predicted": estimated,
                         "observed": measured, "error": estimated - measured,
                         "relative_error": (estimated / measured - 1) if measured else None})
    throughput, forecast = observed.get("output_tps"), metrics.get("output_tps")
    if throughput is not None and forecast is not None:
        measured, estimated = _number(throughput), _number(forecast)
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
_CALL_ID_KEYS = ("Call Id", "Call ID", "call_id", "callId", "Host Call Id", "host_call_id", "Api Id", "api_id")
_QUALIFIED_CALL_ID = re.compile(r"[a-z][a-z0-9]*_call_id", re.IGNORECASE)
_STREAM_ID_KEYS = ("Stream Id", "Stream ID", "Physic Stream Id", "stream_id", "streamId", "stream")
_JSON_ROW_KEYS = frozenset((*_EVENT_ID_KEYS, *_TRACE_RANK_KEYS, *_TASK_ID_KEYS, *_CONNECTION_ID_KEYS,
                            *_STREAM_ID_KEYS, *_CALL_ID_KEYS, "ph", "pid", "tid", "args"))
_HOST_API_PREFIXES = ("aten::", "npu_", "ops.")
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
L1_COMPOSITE_BOUNDARY_KINDS = frozenset({"host_api_call", "native_composite", "hccl_api", "single_operator",
                                        "collective_call", "npu_event_call"})
L3_BOUNDARY_KINDS = frozenset({"model_step", "service_step", "e2e_step", "device_only_step", "host_device_step"})

_KernelOccurrence = tuple[int, int]  # (device rank, one-based source row)
_RankWindows = Mapping[int, tuple[Decimal, Decimal]]
_HostThread = tuple[int | str, int | str]
_HostLaunch = tuple[_HostThread, Decimal, Decimal]
_TraceCoords = tuple[GlobalRank | None, DieIndex | None]
_CaptureRows = Iterator[tuple[bool, Mapping[str, PlainJsonValue]]]
_TraceProcesses = dict[object, _TraceCoords]
_TracePidRanks = dict[object, int | None]
# The capture header also carries transient trace indexes and a replayable row iterator.
_CaptureFields: TypeAlias = dict[
    str, PlainJsonValue | Sequence[int | str] | _TraceProcesses | _TracePidRanks
    | set[int] | set[int | str] | Callable[[], _CaptureRows]
]


class _CaptureBoundary(Protocol):
    @property
    def raw_sha256(self) -> str: ...
    @property
    def start_event(self) -> str: ...
    @property
    def end_event(self) -> str: ...
    @property
    def event_ids(self) -> tuple[str, ...]: ...
    @property
    def device_ranks(self) -> tuple[int, ...]: ...
    @property
    def clock_domain(self) -> str: ...
    @property
    def clock_operator(self) -> str: ...
    @property
    def boundary_kind(self) -> str: ...


class _ExtractCaptureFields(Protocol):
    def __call__(
        self, path: Path, /, *, target_events: frozenset[str] | None = None,
        expected_clock_operator: str | None = None,
    ) -> _CaptureFields: ...


class _ReadCaptureValue(Protocol):
    def __call__(
        self, events: Iterator[_JsonEvent[float]], first: _JsonEvent[float], /,
    ) -> PlainJsonValue: ...


def _capture_boundary_kind(boundary: _CaptureBoundary) -> str:
    with suppress(AttributeError):
        return boundary.boundary_kind
    return ""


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
    refs = {key: value for key, value in source_ref}
    if rel_ref := refs.get("relative_path"):
        candidates.append(capture_root / PurePosixPath(rel_ref))
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _collect_event_names(raw_events: PlainJsonValue | Sequence[PlainJsonValue]) -> set[str]:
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
    row: Mapping[str, PlainJsonValue],
) -> tuple[set[str], list[PlainJsonValue], dict[str, list[PlainJsonValue]], bool]:
    ev_names: set[str] = set()
    row_clocks: list[PlainJsonValue] = []
    item_clocks: dict[str, list[PlainJsonValue]] = {}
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
    events: Iterator[_JsonEvent[float]], first: _JsonEvent[float], *,
    read_value: _ReadCaptureValue,
    skip_value: Callable[[Iterator[_JsonEvent[float]], _JsonEvent[float]], None], trace: bool = False,
) -> _CaptureRows:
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
        if key in _CAPTURE_META_KEYS or key in _JSON_ROW_KEYS or key in _JSON_TIME_KEYS or _QUALIFIED_CALL_ID.fullmatch(key):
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


def _is_trace_row(row: Mapping[str, PlainJsonValue]) -> bool:
    return "ph" in row and ("pid" in row or "ts" in row)


def _iter_jsonl_capture_rows(rows: Iterator[Mapping[str, PlainJsonValue]]) -> _CaptureRows:
    for row in rows:
        yield _is_trace_row(row), row
        for key in ("events", "traceEvents"):
            if isinstance(nested := row.get(key), list):
                for item in nested:
                    if isinstance(item, Mapping):
                        yield key == "traceEvents" or _is_trace_row(item), item


def _trace_args(row: Mapping[str, object]) -> Mapping[str, object]:
    return _object_fields(row.get("args"))


def _trace_coords(row: Mapping[str, object]) -> tuple[GlobalRank | None, DieIndex | None]:
    args = _trace_args(row)
    global_ranks = {
        int(str(value)) for source in (row, args) for key in _TRACE_GLOBAL_RANK_KEYS
        if (value := source.get(key)) is not None and not isinstance(value, bool)
        and str(value).isascii() and str(value).isdecimal()
    }
    local_devices = {
        int(str(value)) for source in (row, args) for key in _TRACE_LOCAL_DEVICE_KEYS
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


def _trace_rank(row: Mapping[str, PlainJsonValue]) -> int | None:
    g_rank, l_dev = _trace_coords(row)
    return int(g_rank) if g_rank is not None else (int(l_dev) if l_dev is not None else None)


def _trace_process_coords(row: Mapping[str, PlainJsonValue]) -> tuple[GlobalRank | None, DieIndex | None]:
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


def _is_trace_processes(value: object) -> TypeGuard[_TraceProcesses]:
    return isinstance(value, dict)


def _is_trace_pid_ranks(value: object) -> TypeGuard[_TracePidRanks]:
    return isinstance(value, dict)


def _trace_pid_ranks(capture_fields: _CaptureFields, *, create: bool = False) -> _TracePidRanks:
    empty: _TracePidRanks = {}
    value = (capture_fields.setdefault("_trace_pid_ranks", empty) if create
             else capture_fields.get("_trace_pid_ranks", empty))
    assert _is_trace_pid_ranks(value)
    return value


def _is_capture_row_source(value: object) -> TypeGuard[Callable[[], _CaptureRows]]:
    return callable(value)


def _capture_row_source(capture_fields: _CaptureFields) -> _CaptureRows:
    source = capture_fields["_capture_rows"]
    assert _is_capture_row_source(source)
    return source()


def _record_trace_pid_rank(capture_fields: _CaptureFields, pid: int | str, row: Mapping[str, object]) -> None:
    args = _trace_args(row)
    g_ranks = {
        int(str(v)) for src in (row, args) for k in _TRACE_GLOBAL_RANK_KEYS
        if (v := src.get(k)) is not None and not isinstance(v, bool)
        and str(v).isascii() and str(v).isdecimal()
    }
    for src in (row, args):
        if isinstance(coord := src.get("rank_coord"), RankCoord):
            g_ranks.add(int(coord.global_rank))
    if len(g_ranks) != 1:
        return
    r_val = next(iter(g_ranks))
    pid_ranks = _trace_pid_ranks(capture_fields, create=True)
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
    rows: _CaptureRows, target_events: frozenset[str] | None,
    expected_clock_operator: str | None,
) -> _CaptureFields:
    capture_fields: _CaptureFields = {}
    processes: _TraceProcesses = {}
    host_processes: set[int | str] = set()
    found: set[str] = set()
    rank_columns: set[int] = set()
    for trace, row in rows:
        if trace:
            capture_fields.setdefault("_trace_processes", processes)
            capture_fields.setdefault("_trace_host_processes", host_processes)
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
                _record_trace_pid_rank(capture_fields, pid, row)
            continue
        if _json_kernel_start(row) is not None:
            capture_fields["_timed_json_rows"] = True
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
            capture_fields["_clock_mismatch"] = True
        if is_header:
            if (ranks := _capture_ranks(row)) is not None:
                capture_fields["_header_ranks"] = ranks
            for key in _CAPTURE_META_KEYS & row.keys():
                if key in capture_fields and capture_fields[key] != row[key] and key != "clock_operator":
                    kind = {"start_event": "event", "end_event": "event", "clock_domain": "clock_domain"}.get(key, "rank")
                    raise ModelingError(f"capture_{kind}_mismatch:header_conflict:{key}")
                capture_fields.setdefault(key, row[key])
            for key in ("boundary", "metadata"):
                if key in row:
                    capture_fields.setdefault(key, row[key])
        elif (ranks := _capture_ranks(row)) is not None:
            rank_columns.update(ranks)
    if rank_columns and _capture_ranks(capture_fields) is None:
        capture_fields["device_ranks"] = sorted(rank_columns)
    capture_fields["event_ids"] = sorted(found)
    return capture_fields


def _extract_capture_meta(
    path: Path, *,
    target_events: frozenset[str] | None = None,
    expected_clock_operator: str | None = None,
) -> _CaptureFields:
    def rows() -> _CaptureRows:
        if path.suffix.lower() in _JSONL_SUFFIXES:
            yield from _iter_jsonl_capture_rows(stream_jsonl(path))
        else:
            with path.open("rb") as handle:
                events = _iter_json_events(handle)
                yield from _iter_capture_rows(events, next(events), read_value=_read_value, skip_value=_skip_value)

    capture_fields = _capture_metadata(rows(), target_events, expected_clock_operator)
    if "_trace_processes" in capture_fields or capture_fields.get("_timed_json_rows"):
        capture_fields["_capture_rows"] = rows
    return capture_fields


def _capture_ranks(meta: Mapping[str, object]) -> set[int] | None:
    for container in (meta, _mapping_field(meta, "boundary"), _mapping_field(meta, "metadata")):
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
    mix_blocks: int | None = None
    task: str = ""
    capture_window: str = ""
    event_generation: str = ""
    parent_edge: str = ""
    pmu: tuple[tuple[str, str], ...] = ()
    source_row_index: int | None = None
    graph_model_id: str | None = None


def _kernel_shapes(text: str, *, filename: str, line: int) -> tuple[tuple[int, ...], ...] | None:
    if text in {"", "N/A", "NULL"}:
        return None
    try:
        return tuple(tuple(map(int, shape.split(","))) if shape else () for shape in text.split(";"))
    except ValueError as exc:
        raise ModelingError(f"capture_csv_input_shapes_invalid:{filename}:line={line}:{text!r}") from exc


def _open_capture_csv(path: Path) -> TextIO:
    return (gzip.open(path, "rt", encoding="utf-8-sig", newline="")
            if path.suffix.lower() == ".gz" else path.open("rt", encoding="utf-8-sig", newline=""))


def _csv_columns(reader: csv.DictReader[str]) -> dict[str, str]:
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
    deadline = time.monotonic() + timeout_s
    with _open_capture_csv(path) as stream:
        reader: csv.DictReader[str] = csv.DictReader(stream, strict=True)
        fields = _csv_columns(reader)
        start_field = _csv_time_field(fields, ("taskstarttime", "starttime", "taskstart"))
        stop_field = _csv_time_field(fields, ("taskendtime", "endtime", "taskstop"))
        duration_field = _csv_time_field(fields, ("duration", "taskduration", "tasktime"))
        name_field = next((fields[key] for key in ("name", "opname", "kernelname") if key in fields), None)
        if name_field is None or start_field is None or (stop_field is None and duration_field is None):
            raise ModelingError(f"capture_csv_schema_unsupported:{path.name}")
        wait_field = _csv_time_field(fields, ("waittime", "taskwaittime"))
        counters = tuple(label for label in fields.values() if label.endswith("_time(us)"))
        pmu_columns = tuple(label for label in fields.values()
                            if label.casefold().startswith(("aic_", "aiv_", "aicore_", "cube_utilization")))
        rows: Iterable[Mapping[str, str]] = reader
        for index, row in enumerate(rows):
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
            mix_blocks = text("mixblocknum")
            event = KernelCaptureEvent(
                text("deviceid", "device"), text("inputshapes"), text("outputshapes"),
                text("inputdatatypes", "inputdtypes"), text("outputdatatypes", "outputdtypes"),
                text("inputformats"), text("outputformats"),
            )
            yield KernelCaptureRow(
                str(path), reader.line_num, row[name_field].strip(), text("type", "optype", "kerneltype"),
                text("acceleratorcore", "coretype", "kerneltype"), text("streamid", "stream"),
                round(start), round(duration), int(blocks) if blocks.isdecimal() else None,
                _kernel_shapes(event.input_shapes, filename=path.name, line=reader.line_num),
                {label: float(row[label]) for label in counters if row[label] not in ("", "N/A", "NULL")},
                event,
                round(_capture_time_ns(row, wait_field)) if wait_field is not None
                and row[wait_field[0]].strip() not in {"", "N/A", "NULL"} else None,
                mix_blocks=int(mix_blocks) if mix_blocks.isdecimal() else None,
                task=text("taskid"), capture_window=text("capturewindowid", "windowid"),
                event_generation=text("eventgen", "eventgeneration"), parent_edge=text("parentedgeid"),
                pmu=tuple((label, row[label] or "") for label in pmu_columns), source_row_index=index,
                graph_model_id=text("modelid") or None,
            )


def _csv_capture_rows(
    path: Path, case_id: str, ranks: tuple[int, ...], seen_ranks: set[int],
    windows: _RankWindows | None, target_events: frozenset[str] | None,
) -> Iterator[_CaptureRow]:
    with _open_capture_csv(path) as handle:
        reader: csv.DictReader[str] = csv.DictReader(handle, strict=True)
        fields = _csv_columns(reader)
        rank_col = next((fields[key] for key in ("rankid", "rank", "devicerank", "deviceid", "device")
                         if key in fields), None)
        event_cols = [fields[key] for key in ("eventid", "event", "eventname", "name", "opname", "kernelname", "taskid", "optype", "id")
                      if key in fields]
        stream_cols = [fields[key] for key in ("streamid", "physicstreamid", "logicstreamid", "stream") if key in fields]
        call_cols = [column for key, column in fields.items() if key.endswith("callid") or key == "apiid"]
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
        rows: Iterable[Mapping[str, str]] = reader
        for record, row in enumerate(rows, start=_FIRST_SOURCE_ROW):
            rank = int(row[rank_col].strip())
            if rank not in ranks:
                continue
            seen_ranks.add(rank)
            names: frozenset[str] = frozenset()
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
        busy += max(Decimal(0), end - max(start, cursor))
        cursor = max(cursor, end)
    return busy


def _event_field_ids(sources: Iterable[Mapping[str, object]], keys: Iterable[str]) -> Iterator[str]:
    return (str(value).strip() for source in sources for key in keys
            if type(value := source.get(key)) in (str, int) and str(value).strip())


def _unique_event_id(sources: Iterable[Mapping[str, object]], keys: Iterable[str]) -> str | None:
    values = set(_event_field_ids(sources, keys))
    return values.pop() if len(values) == 1 else None


def _json_event_names(
    row: Mapping[str, PlainJsonValue], record: int, rank: int, target_events: frozenset[str],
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


def _json_time_field(row: Mapping[str, PlainJsonValue], keys: tuple[str, ...]) -> tuple[str, int] | None:
    for unit, scale in _CSV_TIME_SCALE.items():
        for key in keys:
            if (field := f"{key}_{unit}") in row:
                return field, scale
    for key in keys:
        if key in row:
            time_unit = row.get("time_unit", row.get("unit", "us" if "ts" in row and "dur" in row else "ns"))
            return key, _CSV_TIME_SCALE[str(time_unit).lower()]
    return None


def _json_kernel_start(row: Mapping[str, PlainJsonValue]) -> tuple[str, int] | None:
    if ("start_event" in row or "end_event" in row) and not any(key in row for key in _EVENT_ID_KEYS):
        return None
    return _json_time_field(row, _JSON_START_KEYS)


def _capture_time_ns(row: Mapping[str, object], field: tuple[str, int] | None) -> Decimal:
    if field is None:
        raise ValueError("capture_time_field_absent")
    column, scale = field
    value = Decimal(str(row[column]).strip()) * scale
    if not value.is_finite():
        raise ValueError("non_finite_capture_time")
    return value


def _json_capture_rows(
    case_id: str, boundary: _CaptureBoundary, capture_fields: _CaptureFields, trace_format: bool, seen_ranks: set[int],
    windows: _RankWindows | None, target_events: frozenset[str] | None,
) -> Iterator[_CaptureRow]:
    processes = capture_fields.get("_trace_processes", {})
    assert _is_trace_processes(processes)
    host_processes = capture_fields.get("_trace_host_processes", ())
    pid_ranks = _trace_pid_ranks(capture_fields)
    header_ranks = capture_fields.get("_header_ranks", ())
    assert isinstance(header_ranks, (set, tuple))
    assert isinstance(host_processes, (set, tuple))
    default_rank = next(iter(header_ranks)) if len(header_ranks) == 1 and not trace_format else None
    source = (row for trace, row in _capture_row_source(capture_fields) if trace == trace_format)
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
        assert rank is not None
        seen_ranks.add(rank)
        names: frozenset[str] = frozenset()
        if target_events is not None:
            names = _json_event_names(row, record, rank, target_events, local_device=local_dev)
            if not names:
                continue
            for key in ("clock_operator", "clock_domain"):
                expected = boundary.clock_operator if key == "clock_operator" else boundary.clock_domain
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
        call_keys = {*_CALL_ID_KEYS, *(key for source in sources for key in source if _QUALIFIED_CALL_ID.fullmatch(key))}
        yield _CaptureRow(rank, record, names, start, end, stream, _unique_event_id(sources, call_keys),
                          _unique_event_id(sources, _CONNECTION_ID_KEYS))


def _selected_rows(
    case_id: str, format_name: str, boundary: _CaptureBoundary, target_events: frozenset[str],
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


def _host_trace_rows(capture_fields: _CaptureFields) -> Iterator[tuple[_HostThread, Mapping[str, PlainJsonValue]]]:
    host_processes = capture_fields.get("_trace_host_processes", ())
    assert isinstance(host_processes, (set, tuple))
    for trace, row in _capture_row_source(capture_fields):
        if not trace or row.get("ph") not in ("X", "s"):
            continue
        pid, tid = row.get("pid"), row.get("tid")
        if not ((type(pid) is int or type(pid) is str) and (type(tid) is int or type(tid) is str)):
            continue
        processes = capture_fields["_trace_processes"]
        assert _is_trace_processes(processes)
        if pid not in processes and (pid in host_processes or _trace_rank(row) is None):
            yield (pid, tid), row


def _host_trace_interval(row: Mapping[str, PlainJsonValue]) -> tuple[Decimal, Decimal]:
    start = _capture_time_ns(row, ("ts", _NS_PER_US))
    return start, start + _capture_time_ns(row, ("dur", _NS_PER_US)) if row["ph"] == "X" else start


def is_registered_host_api(symbol: str) -> bool:
    if is_cann_host_api_symbol(symbol) or symbol.startswith(("aclop", "hccl", "Hccl")):
        return True
    signature = lookup_abi_signature(name=symbol)
    return (signature is not None and signature.ecosystem in CANN_PACKAGE_ABI_BACKENDS
            and symbol.casefold() == signature.abi_id.casefold())


def _is_host_api_name(row: Mapping[str, PlainJsonValue]) -> bool:
    stem = str(row.get("name") or "").strip().rsplit("@", 1)[-1]
    return row.get("cat") == "cann_api" or stem.startswith(_HOST_API_PREFIXES) or is_registered_host_api(stem)


def _host_launch_id(row: Mapping[str, PlainJsonValue]) -> str | None:
    sources = row, _trace_args(row)
    conn = _unique_event_id(sources, _CONNECTION_ID_KEYS)
    return _unique_event_id(sources, ("id",)) if conn is None and row["ph"] == "s" else conn


def _trace_call_connections(capture_fields: _CaptureFields, connections: set[str]) -> set[str] | None:
    candidates: dict[tuple[str, str], _HostLaunch | None] = {}
    has_launches = False
    for track, row in _host_trace_rows(capture_fields):
        if (conn := _host_launch_id(row)) is not None:
            has_launches = True
            if conn in connections:
                phase = row["ph"]
                assert isinstance(phase, str)
                key, launch = (phase, conn), (track, *_host_trace_interval(row))
                if candidates.setdefault(key, launch) != launch:
                    candidates[key] = None
    single_connection = connections if len(connections) == 1 else None
    if not has_launches:
        return single_connection
    launches = [found_launch for conn in connections
                if (found_launch := candidates.get(("X", conn), candidates.get(("s", conn)))) is not None]
    if len(launches) != len(connections) or len(threads := {track for track, _, _ in launches}) != 1:
        return None
    if any(end < start for _, start, end in launches):
        return None
    thread = threads.pop()
    left, right = min(start for _, start, _ in launches), max(end for _, _, end in launches)
    owner = shortest = None
    for track, row in _host_trace_rows(capture_fields):
        if track != thread or row["ph"] != "X" or not _is_host_api_name(row) or _host_launch_id(row) in connections:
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
    spans: set[str] = set()
    flows: set[str] = set()
    left, right = owner
    for track, row in _host_trace_rows(capture_fields):
        if track == thread and (conn := _host_launch_id(row)) is not None:
            start, end = _host_trace_interval(row)
            if left <= start <= end <= right:
                (spans if row["ph"] == "X" else flows).add(conn)
    flows -= spans
    if flows:  # A launch span takes precedence even when its flow starts inside the owner.
        for _, row in _host_trace_rows(capture_fields):
            if row["ph"] == "X" and (conn := _host_launch_id(row)) is not None:
                flows.discard(conn)
    return spans | flows


def _verify_l1_ownership(
    case_id: str, selected: Mapping[int, list[_CaptureRow]], occurrences: frozenset[_KernelOccurrence],
    all_rows: Iterable[_CaptureRow], trace_meta: _CaptureFields | None,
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
            verified_conns = (_trace_call_connections(trace_meta, connections) if trace_meta is not None
                              else connections if len(connections) == 1 else None)
            if verified_conns is None or not (connections <= verified_conns):
                raise ModelingError(f"capture_l1_call_ownership_unverified:{case_id}:rank={rank}")
            owners[rank] = set(), verified_conns
    for row in all_rows:
        if row.rank in owners and row.occurrence not in occurrences and row.end > (row.start or 0):
            owned_calls, owned_conns = owners[row.rank]
            if (row.call_id and row.call_id in owned_calls) or (row.connection_id and row.connection_id in owned_conns):
                raise ModelingError(f"capture_l1_call_ownership_unverified:{case_id}:rank={row.rank}")


def _timed_start(row: _CaptureRow) -> Decimal:
    start = row.start
    assert start is not None
    return start


def _verify_paired_rung_capture(
    case_id: str, boundary: _CaptureBoundary, format_name: str,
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
        win_a = {rank: (_timed_start(row_a), row_a.end) for rank, (row_a, _) in arm_pairs.items()}
        win_b = {rank: (_timed_start(row_b), row_b.end) for rank, (_, row_b) in arm_pairs.items()}
        spans_a: dict[int, list[tuple[Decimal, Decimal]]] = {r: [] for r in win_a}
        spans_b: dict[int, list[tuple[Decimal, Decimal]]] = {r: [] for r in win_b}
        if operator == "busy_union":
            for r_row in rows(win_a, None):
                if r_row.end > _timed_start(r_row):
                    spans_a[r_row.rank].append((_timed_start(r_row), r_row.end))
            for r_row in rows(win_b, None):
                if r_row.end > _timed_start(r_row):
                    spans_b[r_row.rank].append((_timed_start(r_row), r_row.end))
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
    case_id: str, boundary: _CaptureBoundary, format_name: str, target_events: frozenset[str],
    rows: Callable[[_RankWindows | None, frozenset[str] | None], Iterator[_CaptureRow]], seen_ranks: set[int],
    trace_meta: _CaptureFields | None = None, *,
    arm_a_measured_ns: int | None = None, arm_b_measured_ns: int | None = None,
) -> tuple[int, CaptureVerificationReceipt]:
    if not boundary.device_ranks:
        raise ModelingError(f"capture_rank_mismatch:{case_id}:requested_ranks_absent")
    start_name, end_name = boundary.start_event.strip(), boundary.end_event.strip()
    kind = _capture_boundary_kind(boundary)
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
        left = next(_timed_start(row) for row in local_rows if start_name in row.names)
        right = next(row.end for row in local_rows if end_name in row.names)
        if right <= left or any(_timed_start(row) < left or row.end > right for row in local_rows):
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
            start = _timed_start(row)
            launched_inside = left <= start < right
            if single_kernel and row.occurrence not in occurrences:
                selected_stream = selected[row.rank][0].stream
                independent = selected_stream is not None and row.stream is not None and row.stream != selected_stream
                overlap = min(row.end, right) - max(start, left)
                if not independent and (launched_inside or overlap > _CAPTURE_ROUNDING_NS):
                    raise ModelingError(f"capture_device_kernel_multiple_occurrences:{case_id}:rank={row.rank}")
            if step and (launched_inside or operator == "busy_union" and row.end - left > _CAPTURE_ROUNDING_NS):
                census.add(row.occurrence)
            if scan_busy:
                spans[row.rank].append((start, row.end))
    if not scan_busy and operator == "busy_union":
        spans = {rank: [(_timed_start(row), row.end) for row in local_rows] for rank, local_rows in selected.items()}
    duration = round(max(_timed_rank_duration(case_id, format_name, operator, left, right, spans[rank])
                         for rank, (left, right) in windows.items()))
    return duration, CaptureVerificationReceipt(occurrences, frozenset(census) if step else None)


@dataclass(frozen=True, slots=True)
class _CaptureReadErrors:
    case_id: str

    def __enter__(self) -> None:
        return None

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None,
    ) -> None:
        if isinstance(exc, (TimeoutError, ModelingError)):
            return
        if isinstance(exc, (OSError, EOFError, StopIteration, ValueError, InvalidOperation,
                            csv.Error, AttributeError, KeyError)):
            raise ModelingError(f"capture_file_unreadable:{self.case_id}") from exc


def verify_capture_file_consistency(
    case_id: str, boundary: _CaptureBoundary, path: Path, *,
    digest_fn: Callable[[Path], str],
    stream_chunk_bytes: int,
    extract_meta_fn: _ExtractCaptureFields,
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
    receipt: CaptureVerificationReceipt | None = None
    rows: Callable[[_RankWindows | None, frozenset[str] | None], Iterator[_CaptureRow]] | None = None
    capture_fields: _CaptureFields = {}
    format_name = "csv"
    seen_ranks: set[int] = set()
    with _CaptureReadErrors(case_id):
        if path.name.lower().endswith((".csv", ".csv.gz")):
            rows = partial(_csv_capture_rows, path, case_id, boundary.device_ranks, seen_ranks)
        else:
            if path.suffix.lower() not in _JSON_SUFFIXES:
                with path.open("rb") as handle:
                    if not handle.read(stream_chunk_bytes).lstrip().startswith((b"{", b"[")):
                        raise ModelingError(f"capture_format_unsupported:{case_id}")
            capture_fields = extract_meta_fn(
                path, target_events=target_events, expected_clock_operator=boundary.clock_operator,
            )
            trace_format = "_trace_processes" in capture_fields
            format_name = "trace" if trace_format else "json"
            if "_capture_rows" in capture_fields:
                rows = partial(_json_capture_rows, case_id, boundary, capture_fields, trace_format, seen_ranks)
        if rows is not None:
            duration, receipt = _verify_timed_capture(
                case_id, boundary, format_name, target_events, rows, seen_ranks,
                trace_meta=capture_fields if format_name == "trace" else None,
                arm_a_measured_ns=arm_a_measured_ns, arm_b_measured_ns=arm_b_measured_ns,
            )
            if measured_ns is None or abs(duration - measured_ns) > _CAPTURE_ROUNDING_NS:
                raise ModelingError(f"capture_duration_mismatch:{case_id}:declared={measured_ns}:actual={duration}")
            if format_name == "csv":
                return receipt
            capture_fields["event_ids"] = sorted(target_events)
    if capture_fields.get("_clock_mismatch"):
        raise ModelingError(f"capture_clock_operator_mismatch:{case_id}:expected={boundary.clock_operator}")
    cap_ranks = _capture_ranks(capture_fields)
    if cap_ranks is not None and cap_ranks != set(boundary.device_ranks):
        raise ModelingError(f"capture_rank_mismatch:{case_id}:expected={sorted(boundary.device_ranks)}:actual={sorted(cap_ranks)}")
    event_ids = capture_fields["event_ids"]
    if not _is_iterable(event_ids):
        raise TypeError("capture_event_ids_must_be_iterable")
    cap_events, matched = set(event_ids), set[str]()
    endpoints = {"start_event": start_name, "end_event": end_name}
    for container in (capture_fields, capture_fields.get("boundary"), capture_fields.get("metadata")):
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
        kind = _capture_boundary_kind(boundary)
        if kind == "device_kernel":
            raise ModelingError(f"capture_device_kernel_occurrence_unavailable:{case_id}")
        if kind == "paired_rung_delta":
            raise ModelingError(f"capture_paired_rung_rows_unavailable:{case_id}")
        if kind in L1_COMPOSITE_BOUNDARY_KINDS:
            raise ModelingError(f"capture_l1_call_ownership_unverified:{case_id}:no_device_rows")
    return receipt



def digest_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def profiler_rows(path: Path | str) -> Iterator[_PlainObject]:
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


def source_kind(path: Path | str) -> str:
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
    def __init__(self, path: Path | str) -> None:
        connection = open_database(path)
        if connection is None:
            raise FileNotFoundError(path)
        self.connection = connection
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS sources(
              path TEXT PRIMARY KEY, bytes INTEGER, mtime_ns INTEGER,
              sha256 TEXT, kind TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS catalogues(
              path TEXT PRIMARY KEY, kind TEXT NOT NULL, schema_json TEXT NOT NULL);
        """)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.connection.close()

    def register(self, path: Path | str, kind: str | None = None) -> None:
        path = Path(path).resolve()
        stat = path.stat()
        previous: tuple[int, int, str, str] | None = self.connection.execute(
            "SELECT bytes,mtime_ns,sha256,kind FROM sources WHERE path=?", (str(path),)).fetchone()
        role = kind or source_kind(path)
        if previous and previous[0] == stat.st_size and previous[1] == stat.st_mtime_ns and previous[3] == role:
            return
        self.connection.execute("INSERT OR REPLACE INTO sources VALUES(?,?,?,?,?)",
                                (str(path), stat.st_size, stat.st_mtime_ns, digest_file(path), role))

    def scan(self, root: Path | str) -> dict[str, dict[str, int]]:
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

    def attach_profiler_catalogue(self, path: Path | str) -> None:
        path = Path(path).resolve()
        connection = open_database(path, policy=SqlitePolicy(readonly=True))
        if connection is None:
            raise FileNotFoundError(path)
        with closing(connection) as db:
            tables: Iterable[tuple[str]] = db.execute("SELECT name FROM sqlite_master WHERE type='table'")
            names = {row[0] for row in tables}
            if not {"sources", "variants", "events", "costs"} <= names:
                raise ValueError("external_profiler_schema_not_supported")
            definitions: Iterable[tuple[str, str | None]] = db.execute(
                "SELECT name,sql FROM sqlite_master WHERE type='table'")
            schema = {row[0]: row[1] for row in definitions}
        self.register(path, "profiler_catalogue")
        with self.connection:
            self.connection.execute("INSERT OR REPLACE INTO catalogues VALUES(?,?,?)",
                                    (str(path), "profiler_variants/1", json.dumps(schema, sort_keys=True)))

    def inventory(self) -> dict[str, dict[str, int]]:
        rows: Iterable[tuple[str, int, int]] = self.connection.execute(
            "SELECT kind,COUNT(*),SUM(bytes) FROM sources GROUP BY kind")
        return {kind: {"files": count, "bytes": size} for kind, count, size in rows}

    def find_sources(self, pattern: str, limit: int = 50) -> list[_PlainObject]:
        rows: Iterable[tuple[str, int, str, str]] = self.connection.execute(
            "SELECT path,bytes,sha256,kind FROM sources WHERE path LIKE ? LIMIT ?",
            ("%" + pattern + "%", min(limit, 1000)))
        return [dict(zip(("path", "bytes", "sha256", "kind"), row, strict=True)) for row in rows]


class _ProfilerSample(TypedDict):
    duration_ms: float
    source: str
    member: str | None
    row: int


class ProfilerCatalogue:
    """Read the retained 2026 capture database with no dependency on old code."""

    def __init__(self, path: Path | str) -> None:
        connection = open_database(path, policy=SqlitePolicy(readonly=True))
        if connection is None:
            raise FileNotFoundError(path)
        self.connection = connection

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.connection.close()

    def variants(self, *, limit: int = 50, after: str | None = None) -> Iterator[_PlainObject]:
        sql = """SELECT v.id,v.signature,v.context,v.capture,c.calls,c.median_ns,c.min_ns,c.max_ns
                 FROM variants v JOIN costs c ON c.variant=v.id WHERE v.id>? ORDER BY v.id LIMIT ?"""
        cursor: Iterable[tuple[bytes, str, str, str, int, float, float, float]] = self.connection.execute(
            sql, (bytes.fromhex(after) if after else b"", min(limit, 1000)))
        for key, signature, context, capture, calls, median, minimum, maximum in cursor:
            signature_value: PlainJsonValue = json.loads(signature)
            context_value: PlainJsonValue = json.loads(context)
            yield {"id": key.hex(), "signature": signature_value, "context": context_value,
                   "capture": capture, "calls": calls, "median_ms": median / 1e6,
                   "min_ms": minimum / 1e6, "max_ms": maximum / 1e6}

    def samples(self, variant: str, limit: int = 1000, *, query_seconds: float = 5) -> Iterator[_ProfilerSample]:
        # Old events has no variant index. Read through a bounded cursor rather
        # than building an in-memory reverse index or modifying the raw store.
        deadline = time.monotonic() + query_seconds
        self.connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 10000)
        try:
            cursor: Iterable[tuple[float, str, str | None, int]] = self.connection.execute(
                "SELECT e.duration_ns,s.path,s.member,e.row_number FROM events e "
                "JOIN sources s ON s.id=e.source WHERE e.variant=? LIMIT ?",
                (bytes.fromhex(variant), min(limit, 10000)))
            for duration, path, member, row in cursor:
                yield {"duration_ms": duration / 1e6, "source": path, "member": member, "row": row}
        finally:
            self.connection.set_progress_handler(None, 0)




def _checked(root: Path | str, reference: Mapping[str, object]) -> Path:
    relative_path = reference["path"]
    if not isinstance(relative_path, (str, os.PathLike)):
        raise TypeError("capture_source_path_requires_text_or_path")
    path = Path(root) / relative_path
    if digest_file(path) != reference["sha256"]:
        raise ValueError(f"capture_source_hash_mismatch:{path}")
    return path


def _fields(path: Path | str, wanted: Iterable[str]) -> _PlainObject:
    return json_top_fields(path, wanted)


class _IdentityFields(TypedDict):
    implementation: Mapping[str, object]
    phase: object
    shape: Mapping[str, object]
    dtype: object
    layout: object


def _identity(
    manifest: Mapping[str, object], header: _PlainObject, *, level: object, boundary: str,
    implementation: Mapping[str, object], phase: object, shape: Mapping[str, object],
    dtype: object, layout: object, execution: Mapping[str, object],
) -> dict[str, object]:
    return {
        "level": level, "boundary": boundary,
        "hardware": {**_required_object(manifest["hardware"]), "device": header["device"]},
        "implementation": {
            "producer_sha256": _required_object(manifest["producer"])["sha256"],
            "software": {key: header[key] for key in ("torch", "torch_npu", "cann") if key in header},
            **implementation,
        },
        "phase": phase, "shape": shape, "dtype": dtype, "layout": layout,
        "execution": execution,
    }


class _CaptureSample(TypedDict):
    sample_id: str
    identity: Mapping[str, object]
    duration_ms: float
    run_id: str
    split: str
    source: str
    metadata: object


class _Condition(TypedDict):
    condition_id: str
    source: str
    identity: Mapping[str, object]
    status: str
    metadata: object
    samples: list[_CaptureSample]


def _condition(
    capture: Mapping[str, object], path: Path, pointer: str, identity: Mapping[str, object],
    metadata: Mapping[str, object], durations: Iterable[float], *,
    pointers: Sequence[str] | None = None, samples_per_trial: int | None = None, status: str = "measured",
) -> _Condition:
    samples: list[_CaptureSample] = []
    for index, duration in enumerate(durations):
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"capture_event_duration_invalid:{path}#{pointer}:{index}")
        location = pointers[index] if pointers else f"{pointer}/{index}"
        sample_metadata = {**_object_fields(metadata), "condition_id": f"{capture['sha256']}:{pointer}", "repeat": index}
        if samples_per_trial:
            sample_metadata.update(trial=index // samples_per_trial,
                                   repeat=index % samples_per_trial)
        samples.append({
            "sample_id": f"{capture['sha256']}:{location}",
            "identity": identity, "duration_ms": duration,
            "run_id": _text(capture["sha256"]), "split": "unassigned",
            "source": f"{path}#{location}", "metadata": sample_metadata,
        })
    return {
        "condition_id": f"{capture['sha256']}:{pointer}",
        "source": f"{path}#{pointer}", "identity": identity, "status": status,
        "metadata": metadata, "samples": samples,
    }


def _activation(
    manifest: Mapping[str, object], capture: Mapping[str, object], path: Path,
) -> Iterator[_Condition]:
    header = _fields(path, {"schema", "device", "visible", "torch", "torch_npu", "canaries"})
    if header["schema"] != "a3-activation-measure/1":
        raise ValueError("activation_capture_schema_mismatch")
    for key, raw_row in json_kvitems(path, "cells"):
        if True:
            row = _required_object(raw_row)
            variant_name = _text(row["variant"])
            variant = _required_object(_required_object(manifest["variants"])[variant_name])
            prefix = "/cells/" + key.replace("~", "~0").replace("/", "~1")
            context: dict[str, object] = {
                "condition_label": key, "variant": row["variant"],
                "context": {name: row[name] for name in ("hidden", "batch", "seq", "scope")},
                "context_role": "producer_labels_not_additional_tensor_dimensions",
                "canary": _required_object(header["canaries"]).get(variant_name),
                "canary_drift_pct": row.get("canary_drift_pct"),
                "source_status": row["status"],
                "training_use": "not_assigned_for_current_prediction; historical_fit_reuse_not_excluded",
                "limitations": manifest["limitations"],
            }
            base: _IdentityFields = dict( implementation={"api": variant["api"], "variant": row["variant"]},
                phase="decode" if row["scope"] == "decode_step" else "prefill",
                shape={"tokens": row["tokens"], "intermediate": row["intermediate"]},
                dtype=row["dtype"], layout=variant["layout"],
            )
            execution = {
                "mode": "eager", "timer": "npu_events", "invocations": 1,
                "input_values": "zeros", "output_lifetime": "discard_after_call",
                "warmup_calls": 10, "timer_interleaving": "event_call_event",
            }
            identity = _identity(manifest, header, level=variant["level"], boundary="npu_event_call", execution=execution, **base)
            if row["status"] != "measured":
                yield _condition(capture, path, prefix, identity,
                                 {**context, "error": row.get("error")}, (), status=_text(row["status"]))
                continue
            passes = [_sequence(values) for values in _sequence(row["per_pass_ms"])]
            samples = [_number(value) for values in passes for value in values]
            if samples != row["samples_ms"] or len(samples) != row["n"]:
                raise ValueError(f"activation_trial_samples_conflict:{key}")
            pointers = [f"{prefix}/per_pass_ms/{trial}/{repeat}"
                        for trial, values in enumerate(passes) for repeat in range(len(values))]
            yield _condition(capture, path, prefix + "/per_pass_ms", identity, context,
                             samples, pointers=pointers, samples_per_trial=len(passes[0]))
            count = _number(row["burst_ops"])
            burst_samples = _sequence(row["burst_samples_ms"])
            if len(burst_samples) != row["burst_reps"]:
                raise ValueError(f"activation_burst_samples_conflict:{key}")
            burst_identity = _identity(
                manifest, header, level="subgraph", boundary="npu_event_burst",
                execution={**execution, "invocations": count, "warmup_calls": 3,
                           "timer_interleaving": "event_calls_event"}, **base)
            yield _condition(
                capture, path, prefix + "/burst_samples_ms", burst_identity,
                {**context, "recorded_units": "batch_elapsed_ms_divided_by_invocations",
                 "duration_conversion": "recorded_per_call_ms_times_burst_ops",
                 "recorded_rounding_ms": 0.000001},
                [_number(value) * count for value in burst_samples])


_GROUPED_PROBE_SCHEMA_RE = re.compile(r"^(?:[a-z0-9]+-)*grouped-graph-probe/1$")


def _grouped(
    manifest: Mapping[str, object], capture: Mapping[str, object], path: Path,
) -> Iterator[_Condition]:
    header = _fields(path, {"schema", "device", "torch", "torch_npu", "cann", "timing"})
    if not _GROUPED_PROBE_SCHEMA_RE.fullmatch(str(header.get("schema") or "")):
        raise ValueError("grouped_capture_schema_mismatch")
    for index, raw_row in enumerate(json_items(path, "rows.item")):
        row = _required_object(raw_row)
        prefix = f"/rows/{index}"
        context: dict[str, object] = {
            "condition_label": row["label"], "projection_label": row.get("projection"),
            "canary": row.get("canary"), "source_status": row["status"],
            "training_use": "not_assigned_for_current_prediction",
            "limitations": manifest["limitations"],
        }
        if row["status"] != "measured":
            yield _condition(capture, path, prefix, {},
                             {**context, "error": row.get("error"), "shape": row.get("shape")},
                             (), status=_text(row["status"]))
            continue
        shape = _required_object(row["shape"])
        groups = _integer(shape["groups"])
        counts = [_number(shape["tokens_per_expert"])] * groups
        counts += [0] * (_integer(shape["experts"]) - groups)
        if sum(counts) != shape["tokens"]:
            raise ValueError("grouped_producer_histogram_conflict")
        contract = _required_object(row["contract"])
        def _contract_dtype(key: str, default: str, fields: Mapping[str, PlainJsonValue] = contract) -> str:
            raw_val = str(fields.get(key) or "").strip()
            return raw_val.split()[0] if raw_val else default
        base: _IdentityFields = dict(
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
        timing_header = _required_object(header["timing"])
        for field, mode, invocations in (
            ("eager_per_call", "eager", 1), ("graph_replay_1call", "graph", 1),
            ("graph_replay_8calls", "graph", 8),
        ):
            execution = {
                "mode": mode, "timer": "npu_events", "invocations": invocations,
                "warmup_calls": timing_header["warmup"], "activation_quant": "outside_timed_region",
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
                                 {**context, "error": row.get("graph_error")},
                                 (), status="unavailable")
                continue
            timing_fields = _required_object(timing)
            raw_samples = _sequence(timing_fields["raw_samples_ms"])
            samples_per_trial = _integer(timing_header["samples_per_trial"])
            if (len(raw_samples) != timing_fields["sample_count"]
                    or timing_fields["sample_count"] != _number(timing_header["trials"]) * samples_per_trial):
                raise ValueError("grouped_trial_samples_conflict")
            yield _condition(capture, path, prefix + "/" + field + "/raw_samples_ms", identity,
                             context, (_number(value) for value in raw_samples),
                             samples_per_trial=samples_per_trial)


def _csv_rows(path: Path | str) -> Iterator[KernelCaptureRow]:
    previous = None
    # A marker defines a boundary even when it carries no measured duration.
    for row in kernel_rows(path, include_zero_duration=True):
        if previous is not None and row.start_ns < previous:
            raise ValueError(f"capture_csv_start_times_not_monotone:{path}:{row.line}")
        previous = row.start_ns
        yield row


class _Ledger(TypedDict):
    duration_ns: int
    calls: Counter[str]
    source_preview: list[int]
    source_count: int
    contaminated: bool
    devices: set[str]


def _ledger() -> _Ledger:
    return {"duration_ns": 0, "calls": Counter(), "source_preview": [], "source_count": 0,
            "contaminated": False, "devices": set()}


def _timestamp_group(manifest: Mapping[str, object], rows: Iterable[KernelCaptureRow]) -> tuple[_Ledger, int]:
    ledger, markers = _ledger(), 0
    for row in rows:
        name = row.name
        if name == manifest["marker"]:
            markers += 1
            continue
        kernels = manifest["kernels"]
        grouped = name in (kernels if _is_object(kernels) else _sequence(kernels))
        if not grouped and name != manifest["attention_kernel"]:
            continue
        if not row.input_shapes or not row.input_shapes[0]:
            raise ValueError(f"capture_tensor_shape_missing:{row.source}:{row.line}")
        tokens = row.input_shapes[0][0]
        limit = manifest["max_grouped_tokens"] if grouped else manifest["max_attention_query_tokens"]
        if tokens > _number(limit):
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


def _signature_occurrences(signature: str, count: int) -> _PlainObject:
    fields: _PlainObject = json.loads(signature)
    return dict(fields, occurrences=count)


def _served_condition(
    manifest: Mapping[str, object], capture: Mapping[str, object], path: Path, ledger: _Ledger,
    index: int, begin: int, end: int,
) -> _Condition:
    identity = {
        "level": "subgraph", "boundary": "profiled_kernel_sum",
        "hardware": {**_required_object(manifest["hardware"]), "profile_device_ids": sorted(ledger["devices"])},
        "implementation": {
            "kernels": manifest["kernels"], "runtime": manifest["runtime"],
            "producer_sha256": _required_object(manifest["producer"])["sha256"],
        },
        "phase": "decode",
        "shape": {"calls": [_signature_occurrences(signature, count)
                           for signature, count in sorted(ledger["calls"].items())]},
        "dtype": "per_tensor_in_call_descriptors", "layout": "per_tensor_in_call_descriptors",
        "execution": {"mode": "aclgraph_full", "aggregation": "sum_of_selected_kernel_durations",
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


def _served_grouped(
    manifest: Mapping[str, object], capture: Mapping[str, object], path: Path,
) -> Iterator[_Condition]:
    """Keep one active interval; equal-start kernels belong after that marker."""
    def start_time(row: KernelCaptureRow) -> int:
        return row.start_ns

    current, begin, markers = _ledger(), None, 0
    groups: Iterable[tuple[int, Iterator[KernelCaptureRow]]] = groupby(_csv_rows(path), key=start_time)
    for start, rows in groups:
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


CAPTURE_ADAPTERS = {
    "activation_calls": _activation,
    "grouped_calls": _grouped,
    "served_grouped_kernels": _served_grouped,
}


def iter_conditions(manifest: Mapping[str, object], *, root: Path | str = ".") -> Iterator[_Condition]:
    """Read original conditions under a source-pinned interpretation manifest."""
    if manifest["schema"] != "mindie-sim.capture-protocol/1":
        raise ValueError("capture_protocol_schema_unknown")
    _checked(root, _required_object(manifest["producer"]))
    for reference in _sequence(manifest.get("supporting_sources", ())):
        _checked(root, _required_object(reference))
    adapter = CAPTURE_ADAPTERS[_text(manifest["adapter"])]
    for raw_capture in _sequence(manifest["captures"]):
        capture = _required_object(raw_capture)
        yield from adapter(manifest, capture, _checked(root, capture))


def iter_observations(manifest: Mapping[str, object], *, root: Path | str = ".") -> Iterator[_CaptureSample]:
    """Yield the existing accuracy sample contract, with unassigned original use."""
    for condition in iter_conditions(manifest, root=root):
        yield from condition["samples"]


def capture_inventory(
    manifest: Mapping[str, object], *, root: Path | str = ".", preview_limit: int = 5,
) -> dict[str, object]:
    conditions, samples = 0, 0
    boundaries: Counter[object] = Counter()
    statuses: Counter[str] = Counter()
    identities, runs, sources = set[str](), set[str](), set[str]()
    previews: list[dict[str, object]] = []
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
        "adapter": manifest["adapter"], "source_captures": len(_sequence(manifest["captures"])),
        "timing_conditions": conditions, "distinct_identities": len(identities),
        "event_or_kernel_sum_samples": samples, "acquisition_runs": len(runs),
        "conditions_by_boundary": dict(boundaries), "condition_statuses": dict(statuses),
        "sample_splits": {"unassigned": samples}, "condition_preview": previews,
        "sources": sorted(sources), "limitations": manifest["limitations"],
    }

def _hash(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


class _SampleStatistics(TypedDict):
    sample_count: int
    trial_count: int
    sample_median_ms: float
    median_of_trial_medians_ms: float
    minimum_ms: float
    maximum_ms: float


class _AlignmentComparison(TypedDict):
    scenario: str
    status: str
    strict_identity_equivalence: bool
    observation_boundary: object
    reason: NotRequired[object]
    prediction_id: NotRequired[str]
    prediction_boundary: NotRequired[object]
    predicted_duration_ms: NotRequired[float]
    reference_statistic: NotRequired[str]
    observed_duration_ms: NotRequired[float]
    signed_difference_ms: NotRequired[float]
    absolute_difference_ms: NotRequired[float]
    relative_difference: NotRequired[float | None]
    interpretation: NotRequired[str]


class _AlignmentRecord(TypedDict):
    condition_id: object
    source: object
    identity: Mapping[str, object]
    boundary: str | None
    capture_status: object
    metadata: object
    family: str | None
    canary: object
    sample_roles: dict[str, int]
    run_ids: Sequence[object]
    statistics: Mapping[str, object] | None
    status: NotRequired[str]
    comparisons: NotRequired[list[_AlignmentComparison]]
    reason: NotRequired[str]
    alignment: NotRequired[Mapping[str, object]]


def _statistics(samples: Sequence[Mapping[str, object]]) -> _SampleStatistics | None:
    if not samples:
        return None
    values = [_number(sample["duration_ms"]) for sample in samples]
    trials: defaultdict[tuple[object, object], list[float]] = defaultdict(list)
    for sample in samples:
        trial = sample.get("trial", _required_object(sample.get("metadata", {})).get("trial", 0))
        trials[sample.get("run_id"), trial].append(_number(sample["duration_ms"]))
    return {
        "sample_count": len(values), "trial_count": len(trials),
        "sample_median_ms": sample_median(values),
        "median_of_trial_medians_ms": sample_median(sample_median(v) for v in trials.values()),
        "minimum_ms": min(values), "maximum_ms": max(values),
    }


def _capture_record(condition: Mapping[str, object]) -> _AlignmentRecord:
    samples = [_required_object(sample) for sample in _sequence(condition["samples"])]
    identity = _required_object(condition["identity"])
    context = _required_object(condition["metadata"])
    boundary = identity.get("boundary")
    family = _mapping_field(context, "variant") if "variant" in context else "grouped_gemm"
    assert boundary is None or isinstance(boundary, str)
    assert family is None or isinstance(family, str)
    return {
        "condition_id": condition["condition_id"], "source": condition["source"],
        "identity": identity, "boundary": boundary,
        "capture_status": condition["status"], "metadata": context,
        "family": family, "canary": _mapping_field(context, "canary"),
        "sample_roles": dict(Counter(_text(s["split"]) for s in samples)),
        "run_ids": sorted({_text(s["run_id"]) for s in samples}),
        "statistics": _statistics(samples),
    }


def _gdn_record(observation: Mapping[str, object]) -> _AlignmentRecord:
    identity = _required_object(observation["identity"])
    family = _required_object(identity["conditions"])["role"]
    boundary = observation["boundary"]
    statistics = observation["statistics"]
    assert family is None or isinstance(family, str)
    assert boundary is None or isinstance(boundary, str)
    return {
        "condition_id": observation["observation_id"], "source": observation["source"],
        "identity": identity, "boundary": boundary,
        "capture_status": observation["status"], "family": family,
        "metadata": {key: observation[key] for key in
                     ("producer", "capture_environment", "model_geometry_label",
                      "reported_statistics", "failure") if key in observation},
        "canary": observation["canary"],
        "sample_roles": {_text(observation["split"]): len(_sequence(observation["samples"]))},
        "run_ids": [observation["source_sha256"]],
        "statistics": _required_object(statistics) if statistics is not None else None,
    }


class _CallSchedule(TypedDict):
    invocations: float
    mode: str


_BoundCall: TypeAlias = ActivationCall | CallDefinition | QuantizedGroupedCall
_CallBinding: TypeAlias = tuple[_BoundCall, Mapping[str, object], _CallSchedule]


def _activation_call(condition: Mapping[str, object]) -> _CallBinding:
    binding = bind_activation_condition(condition)
    return (binding.call, binding.ledger,
            {"invocations": binding.invocations, "mode": binding.mode})


def _gdn(observation: Mapping[str, object]) -> _CallBinding:
    binding = bind_observation(observation)
    if binding["status"] != "bound":
        raise ModelingError("; ".join(binding["mismatches"]))
    call = binding["call"]
    assert call is not None
    ledger = dict(call.ledger.items())
    definition = CallDefinition(call.ops, {}, dict(ledger), call.limitations, nodes=call.ops)
    return definition, {**ledger, "unresolved": list(call.limitations)}, {
        "invocations": 1, "mode": "eager"}


def _grouped_call(condition: Mapping[str, object]) -> _CallBinding:
    binding = bind_grouped_condition(condition)
    return binding.call, binding.ledger, {
        "invocations": binding.invocations, "mode": binding.mode}


class _ConditionReader(Protocol):
    def __call__(
        self, manifest: Mapping[str, object], /, *, root: Path | str,
    ) -> Iterable[Mapping[str, object]]: ...


# Adapters preserve original schemas; builders remain independently callable.
ADAPTERS: dict[str, tuple[
    _ConditionReader | None, Callable[[Mapping[str, object]], _AlignmentRecord],
    Callable[[Mapping[str, object]], _CallBinding],
]] = {
    "activation_calls": (iter_conditions, _capture_record, _activation_call),
    "grouped_calls": (iter_conditions, _capture_record, _grouped_call),
    "historical-call-protocol/1": (None, _gdn_record, _gdn),
}


def _diagnostics(rows: Iterable[_AlignmentRecord]) -> list[dict[str, object]]:
    groups: defaultdict[tuple[str | None, str | None, str], list[float]] = defaultdict(list)
    for row in rows:
        for comparison in row["comparisons"]:
            if (difference := comparison.get("relative_difference")) is not None:
                groups[row["family"], row["boundary"], comparison["scenario"]].append(difference)
    return [{
        "family": family, "observation_boundary": boundary, "scenario": scenario,
        "conditions": len(values),
        "median_relative_difference": sample_median(values),
        "minimum_relative_difference": min(values),
        "maximum_relative_difference": max(values),
        "interpretation": "descriptive_condition_distribution_not_workload_accuracy",
    } for (family, boundary, scenario), values in sorted(groups.items())]


def _compare_prediction(
    case: Case, call: _BoundCall, schedule: _CallSchedule, with_submission: bool,
    submission: Mapping[str, JsonTree] | None, key: str, scenario: str,
) -> dict[str, object]:
    ops = call.nodes if isinstance(call, (ActivationCall, CallDefinition)) and call.nodes else call.ops
    try:
        result = call_costs(
            case, ops, recipes=call.recipes, **schedule,
            include_submission=with_submission, submission=submission,
        )
    except ValueError as exc:
        return {"status": "failed", "reason": str(exc)}
    return {"prediction_id": key, "scenario": scenario, "status": "modeled", **result}


def compare_calls(
    case: Case | Mapping[str, object], protocol: Mapping[str, object], *, root: Path | str = ".",
    include_submission: bool = False, submission: Mapping[str, JsonTree] | None = None,
    max_predictions: int = 512, max_conditions: int = 4096,
    historical_reader: _ConditionReader | None = None,
) -> dict[str, object]:
    """Report conditional event/graph differences without fitting either side.

    The optional submitted scenario uses declared host queue parameters. It is
    an alternative scenario, not a confidence bound on the original event.
    Unsupported callback semantics remain rows with their original observations.
    """
    case = parse_case(case)
    case_sha256 = _hash(plain_json_object(case.to_dict()))
    adapter = protocol.get("adapter", protocol.get("schema"))
    if not isinstance(adapter, str) or adapter not in ADAPTERS:
        raise ModelingError(f"call_alignment_protocol_unsupported:{adapter}")
    if max_predictions < 1 or max_conditions < 1:
        raise ModelingError("call_alignment_requires_positive_budgets")
    reader, record, bind = ADAPTERS[adapter]
    if reader is None:
        if historical_reader is None:
            raise ModelingError("call_alignment_requires_historical_reader")
        reader = historical_reader
    rows: list[_AlignmentRecord] = []
    predictions: list[dict[str, object]] = []
    cache: dict[str, dict[str, object]] = {}
    scenarios = [("device", False)] + ([("submitted", True)] if include_submission else [])
    failures, evaluations = 0, 0
    for observation in reader(protocol, root=root):
        if len(rows) >= max_conditions:
            raise ModelingError("call_alignment_condition_budget_exceeded")
        row = record(observation)
        row["status"] = "unsupported"
        row["comparisons"] = []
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
            comparison: _AlignmentComparison = {
                "scenario": scenario, "status": _text(prediction["status"]),
                "strict_identity_equivalence": False,
                "observation_boundary": row["boundary"],
            }
            if prediction["status"] == "failed":
                comparison["reason"] = prediction["reason"]
                row["status"] = "prediction_failed"
                failures += 1
            else:
                predicted = _number(prediction["duration_ms"])
                comparison["prediction_id"] = key
                comparison["prediction_boundary"] = prediction["boundary"]
                comparison["predicted_duration_ms"] = predicted
                statistics = row["statistics"]
                if statistics:
                    observed = _number(statistics["sample_median_ms"])
                    delta = predicted - observed
                    comparison["reference_statistic"] = "sample_median_ms"
                    comparison["observed_duration_ms"] = observed
                    comparison["signed_difference_ms"] = delta
                    comparison["absolute_difference_ms"] = abs(delta)
                    comparison["relative_difference"] = delta / observed if observed > 0 else None
                    comparison["interpretation"] = "conditional_boundary_difference"
                else:
                    comparison["interpretation"] = "prediction_without_timing_samples"
            row["comparisons"].append(comparison)
    statuses = Counter(row["status"] for row in rows)
    roles: Counter[str] = Counter()
    for row in rows:
        roles.update(row["sample_roles"])
    return {
        "schema": "mindie-sim.call-alignment/1",
        "status": "completed" if statuses["predicted"] == len(rows) else "partial",
        "adapter": adapter, "case_sha256": case_sha256,
        "machine": json_payload(case.machine.to_dict()),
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
    target_identity: Mapping[str, object]
    condition_id: str
    ledger: dict[str, object]


def bind_activation_condition(condition: Mapping[str, object]) -> ActivationBinding:
    """Return a conditional boundary binding, not an accuracy prediction row."""
    identity = _required_object(condition["identity"])
    implementation = _required_object(identity["implementation"])
    if implementation.get("producer_sha256") != ACTIVATION_PRODUCER_SHA256:
        raise ModelingError("activation_binding_requires_audited_producer")
    variant = _text(implementation["variant"])
    shape = _required_object(identity["shape"])
    spec = ActivationCallSpec(
        variant, _integer(shape["tokens"]), _integer(shape["intermediate"]),
        dtype=_text(identity["dtype"]), phase=_text(identity["phase"]),
    )
    declaration = _required_object(ACTIVATION_CALLS[variant])
    apis = _sequence(declaration["api"])
    if (implementation.get("api") != list(apis)
            or identity["layout"] != declaration["layout"]):
        raise ModelingError("activation_binding_api_or_layout_differs_from_producer")
    execution = _required_object(identity["execution"])
    invocations = execution["invocations"]
    if not isinstance(invocations, int) or isinstance(invocations, bool) or not 1 <= invocations <= 100:
        raise ModelingError("activation_binding_invocations_outside_producer_protocol")
    burst = identity["boundary"] == "npu_event_burst"
    if identity["boundary"] not in {"npu_event_call", "npu_event_burst"} or (
            not burst and invocations != 1):
        raise ModelingError("activation_binding_unknown_event_protocol")
    expected_level = "subgraph" if burst or len(apis) > 1 else "operator"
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
    coverage: Mapping[str, object] = call.coverage
    ledger: dict[str, object] = {
        "binding": "retained_activation_api_closure/1",
        "producer": {"path": ACTIVATION_PRODUCER_PATH, "sha256": ACTIVATION_PRODUCER_SHA256},
        "timed_region": {
            "starts": "event_record_before_first_api",
            "ends": "event_record_after_last_api",
            "input_allocation_and_zero_fill": "outside",
            "warmup": "outside",
            "output_allocation_and_destruction": "inside_api_closure",
            "invocations": invocations,
            "api_calls_per_invocation": coverage["api_calls"],
            "serial_same_device_stream": True,
        },
        "known_structure": coverage,
        "unresolved": coverage["unresolved"],
        "conditional_comparison_only": True,
        "strict_identity_equivalence": False,
        "observation_role": "unchanged",
        "measured_values_consumed": False,
        "duration_basis": "separately_supplied_hardware_resources_and_call_schedule",
    }
    return ActivationBinding(
        call, invocations, "eager", deepcopy(identity), _text(condition["condition_id"]), ledger,
    )


_PRODUCER_SHA256 = "1662a58957250fed9043593b62a9c5b558783850c1016f66367cb5737cb43063"
_IMPLEMENTATIONS = {
    "conv_prefill": "fla_npu.ops.ascendc.causal_conv1d_fn",
    "scan_prefill": "fla_npu.ops.ascendc.chunk_gated_delta_rule_fwd",
}
_CONTRACTS: dict[str, dict[str, str | int | bool]] = {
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


class _ObservationBinding(TypedDict):
    status: str
    role: str
    observation_id: object
    observation_boundary: object
    mismatches: list[str]
    call: GDNCall | None
    comparison_limit: str


def bind_observation(observation: Mapping[str, object]) -> _ObservationBinding:
    """Return a call spec for compatible arguments, never a timing prediction."""
    identity = _required_object(observation["identity"])
    condition = _required_object(identity["conditions"])
    contract = _required_object(identity["call_contract"])
    role = _text(condition["role"])
    mismatches = list(_UNSUPPORTED.get(role, ()))
    if identity.get("producer_sha256") != _PRODUCER_SHA256:
        mismatches.append("producer source differs from the reviewed callback argument semantics")
    if role not in _CONTRACTS and not mismatches:
        mismatches.append(f"unrecognized historical role:{role}")
    if role in _IMPLEMENTATIONS:
        if identity["implementation"] != _IMPLEMENTATIONS[role]:
            mismatches.append("implementation does not select the reviewed public callable")
        if condition.get("impl") not in (None, _IMPLEMENTATIONS[role]):
            mismatches.append("recorded condition names a different public callable")
    if role in _CONTRACTS:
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
                total = _integer(batch) * _integer(tokens)
                chunk_size = _integer(chunk)
                chunks = (total + chunk_size - 1) // chunk_size
                state_bytes = _integer(batch) * _integer(heads) * _integer(dv) * _integer(dk) * 4
                if condition.get("chunks") != chunks:
                    mismatches.append(f"derived_chunks:{condition.get('chunks')!r}:expected={chunks}")
                if condition.get("state_bytes") != state_bytes:
                    mismatches.append(f"derived_state_bytes:{condition.get('state_bytes')!r}:expected={state_bytes}")
    result: _ObservationBinding = {
        "status": "semantic_mismatch" if mismatches else "bound",
        "role": role, "observation_id": observation["observation_id"],
        "observation_boundary": observation["boundary"], "mismatches": mismatches,
        "call": None,
        "comparison_limit": "Device work is not relabeled as an NPU-event interval; host/event gaps remain separate.",
    }
    if mismatches:
        return result
    params: dict[str, PlainJsonValue] = {
        "batch": condition["batch"], "tokens": condition["tokens"], "phase": condition["phase"],
    }
    if role == "gating":
        params.update(rows=_number(params["batch"]) * _number(params["tokens"]), heads=condition["heads"])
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
    arguments = {**params, **_CONTRACTS[role]}
    call = make_call(role, {name: normalize_json(value) for name, value in arguments.items()})
    if role == "gating":
        call_ledger: Mapping[str, object] = call.ledger
        implementation = call_ledger["call"]
        if identity["implementation"] != implementation:
            mismatches.append("implementation does not select the reviewed public callable")
        if condition.get("impl") not in (None, implementation):
            mismatches.append("recorded condition names a different public callable")
        if mismatches:
            return {**result, "status": "semantic_mismatch"}
    result["call"] = call
    return result


@dataclass(frozen=True)
class GroupedBinding:
    call: QuantizedGroupedCall
    invocations: int | float
    mode: str
    target_identity: Mapping[str, object]
    condition_id: object
    ledger: dict[str, object]


def _expected_contract(experts: object) -> _PlainObject:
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


def _expected_execution(mode: object, invocations: PlainJsonValue) -> _PlainObject:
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


def _valid_expert_counts(value: PlainJsonValue) -> TypeGuard[Sequence[int]]:
    return _is_sequence(value) and (type(value) is list or type(value) is tuple) and all(
        type(count) is int and count >= 0 for count in value
    )


def _identity_contract(identity: Mapping[str, object]) -> tuple[Mapping[str, PlainJsonValue], Sequence[int], Mapping[str, PlainJsonValue]]:
    """Return validated tensors/contract without reading observation samples."""
    implementation = identity.get("implementation")
    if not isinstance(implementation, dict) or not _is_object(implementation):
        raise ModelingError("grouped_binding_requires_implementation_identity")
    if implementation.get("producer_sha256") != GROUPED_PRODUCER_SHA256:
        raise ModelingError("grouped_binding_requires_audited_producer")
    if implementation.get("api") != API:
        raise ModelingError("grouped_binding_api_differs_from_producer")
    contract = implementation.get("contract")
    if not isinstance(contract, dict) or not _is_object(contract):
        raise ModelingError("grouped_binding_requires_complete_api_contract")

    shape = identity.get("shape")
    if not isinstance(shape, dict) or not _is_object(shape) or set(shape) != {
            "tokens", "k", "n", "experts", "expert_counts"}:
        raise ModelingError("grouped_binding_requires_exact_shape_contract")
    counts = shape["expert_counts"]
    if (not _valid_expert_counts(counts) or len(counts) != shape["experts"]):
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


def bind_grouped_condition(condition: Mapping[str, object]) -> GroupedBinding:
    """Bind one retained condition; never consume timings, canary or split."""
    identity = condition.get("identity")
    if not isinstance(identity, dict) or not _is_object(identity):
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
    ledger: dict[str, object] = deepcopy(dict[str, object](call.ledger))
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
        call, _number(invocations), _text(mode), deepcopy(identity), condition.get("condition_id"), ledger,
    )





def import_profiler(
    catalogue: Path | str, store: PrimitiveStore, bindings: Iterable[object], *, max_samples: int = 1000,
) -> dict[str, object]:

    imported = 0
    with ProfilerCatalogue(catalogue) as source:
        for raw_binding in bindings:
            binding = _required_object(raw_binding)
            key = PrimitiveKey.from_mapping(_required_object(binding["key"]))
            rows = list(source.samples(_text(binding["variant"]), limit=max_samples + 1))
            if len(rows) > max_samples:
                raise ValueError("profiler_binding_exceeds_sample_budget:select_a_capture_subset")
            if not rows:
                raise ValueError("profiler_binding_has_no_raw_events")
            for row in rows:
                identity = row["source"] + ("::" + row["member"] if row["member"] else "")
                store.record(
                    key, duration_ms=row["duration_ms"],
                    run_id=_text(binding["run_id"]) + ":" + identity, repeat_index=row["row"],
                    source=f"{identity}#row={row['row']}", split=_text(binding["split"]))
                imported += 1
    inventory: Mapping[str, object] = store.inventory()
    return {"imported_samples": imported, "inventory": inventory}

TimingBasis = Literal["steady_device_window", "unprofiled_http_tpot", "msprof_http_tpot"]
ExecutionSlice = Literal["aclgraph_full_decode", "aclgraph_piecewise", "eager"]
_FULL_CAPTURE_MODES = frozenset({"FULL", "DECODE_ONLY_GRAPH_CAPTURE", "FULL_AND_PIECEWISE"})
_MODE_ALIASES = {"FULL_DECODE": "DECODE_ONLY_GRAPH_CAPTURE", "NONE": "EAGER"}
_CHECKPOINT_ALIASES = {
    "dsv32": "deepseek-v3.2", "dsv41": "deepseek-v4.1-flash",
    "deepseek-v3-2": "deepseek-v3.2", "deepseek-v4-1": "deepseek-v4.1-flash",
    "glm51": "glm-5.1", "glm52": "glm-5.2", "glm53-flash": "glm-5.3-flash", "glm53": "glm-5.3",
    "glm-5-1": "glm-5.1", "glm-5-2": "glm-5.2", "glm-5-3-flash": "glm-5.3-flash", "glm-5-3": "glm-5.3",
    "qwen30": "qwen3-30b-a3b", "qwen32": "qwen3-32b",
    "qwen35-27b": "qwen3.5-27b", "qwen3-5-27b": "qwen3.5-27b", "qwen35": "qwen3.5-35b-a3b",
    "qwen36": "qwen3.6-27b", "qwen38": "qwen3.8-27b", "qwen3-5-35b": "qwen3.5-35b-a3b",
    "qwen3-6-27b": "qwen3.6-27b", "qwen3-8-27b": "qwen3.8-27b", "qwen3-0-6b": "qwen3-0.6b",
    "llama31-8b": "llama-3.1-8b", "kimi-k2-5": "kimi-k2.5", "kimi-k2-6": "kimi-k2.6",
}
_PRUNED_CHECKPOINTS = (("deepseek-v3-2-w8a8-pruning", "deepseek-v3.2", 3),)


@dataclass(frozen=True, slots=True)
class CaptureCaseMetadata:
    case_id: str
    csv_path: Path | None = None
    rank: int | None = None
    model_key: str | None = None
    num_layers: int | None = None
    quant: str | None = None
    kv_cache_dtype: str | None = None
    spec_method: str | None = None
    spec_k: int = 0
    observed_acceptance_length: float | None = None
    dp: int = 1
    tp: int = 1
    ep: int | None = None
    pp: int = 1
    sp: bool = False
    pcp: int = 1
    dcp: int = 1
    concurrency: int | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    execution_slice: ExecutionSlice | None = None
    timing_basis: TimingBasis = "steady_device_window"
    obs_tpot_ms: float | None = None
    obs_ttft_ms: float | None = None
    quarantine_reason: str | None = None
    capture_overflow_to_eager: bool = False
    hardware: str | None = None
    corpus: Literal["pass1", "wave14"] | None = None


def _case_document(path: Path) -> Mapping[str, PlainJsonValue]:
    with path.open("rb") as stream:
        raw = stream.read(_JSON_RECORD_LIMIT + 1)
    if len(raw) > _JSON_RECORD_LIMIT:
        raise ModelingError("capture_case_metadata_budget_exceeded")
    # Legacy case documents retain stdlib decoding and Python nulls.
    result: PlainJsonValue = json.loads(raw)
    if path.name.endswith("manifest.json") and isinstance(result, list) and all(
        isinstance(name, str) for name in result
    ):
        return {"kernel_csvs": result}
    if not isinstance(result, dict):
        raise ModelingError("capture_case_metadata_not_an_object")
    return result


def _is_object(value: object) -> TypeGuard[Mapping[str, PlainJsonValue]]:
    return isinstance(value, Mapping)


def _is_object_fields(value: object) -> TypeGuard[Mapping[str, object]]:
    return isinstance(value, Mapping)


def _object_fields(value: object) -> Mapping[str, object]:
    return value if _is_object_fields(value) else {}


def _mapping_field(record: Mapping[str, object], key: str) -> object:
    return record.get(key)


def _mapping_value(value: object) -> Mapping[str, PlainJsonValue]:
    return value if _is_object(value) else {}


def _required_object(value: object) -> Mapping[str, PlainJsonValue]:
    if not _is_object(value):
        raise TypeError("capture_expected_object")
    return value


def _is_iterable(value: object) -> TypeGuard[Iterable[object]]:
    return isinstance(value, Iterable)


def _is_sequence(value: object) -> TypeGuard[Sequence[PlainJsonValue]]:
    return isinstance(value, Sequence)


def _sequence(value: object) -> Sequence[PlainJsonValue]:
    if not _is_sequence(value):
        raise TypeError("capture_expected_sequence")
    return value


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("capture_expected_string")
    return value


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError("capture_expected_number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("capture_expected_finite_number")
    return number


def _partition_entry(value: PlainJsonValue) -> int:
    if not isinstance(value, (int, float, str)):
        raise TypeError("capture_expected_integer_input")
    return int(value)


def _integer(value: object) -> int:
    if not isinstance(value, int):
        raise TypeError("capture_expected_integer")
    return value


def _object_flag(value: object) -> Mapping[str, PlainJsonValue]:
    if not isinstance(value, str):
        return _mapping_value(value)
    if not value.lstrip().startswith("{"):
        return {}
    decoded: PlainJsonValue = json.loads(value)
    return _mapping_value(decoded)


def _launch_flags(argv: Sequence[str]) -> dict[str, str | bool]:
    flags = {}
    for index, argument in enumerate(argv):
        if argument.startswith("--"):
            flag, separator, value = argument[2:].partition("=")
            following = argv[index + 1] if index + 1 < len(argv) else ""
            flags[flag] = value if separator else following if following and not following.startswith("--") else True
    return flags


def _int_metadata(value: object) -> int | None:
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    return None


def _slug(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(value or "").casefold()).strip("-")


def _basename(value: object) -> str:
    return str(value or "").replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def _served_model(sources: Sequence[object]) -> tuple[str | None, int | None]:
    from mindie_agent.sim.catalog.loading import has_builtin_model, resolve_catalog_alias
    from mindie_agent.sim.catalog.npu_checkpoints import lookup_eco_tech_repo

    for value in sources:
        basename = _basename(value).split("+", 1)[0]
        slug = _slug(basename)
        if not slug:
            continue
        depth = re.search(r"(?:^|-)(\d+)(?:l|layers?)(?:-|$)", slug)
        layers = int(depth[1]) if depth else None
        if re.search(r"w\d+a\d+c\d+", slug):
            checkpoint = lookup_eco_tech_repo(slug)
            if checkpoint.present and checkpoint.value:
                return checkpoint.value, layers
        for label, key, pruned_layers in _PRUNED_CHECKPOINTS:
            if slug == label:
                return key, layers or pruned_layers
        if str(value).startswith("Eco-Tech/"):
            checkpoint = lookup_eco_tech_repo(basename)
            if checkpoint.present and checkpoint.value:
                return checkpoint.value, layers
        exact = resolve_catalog_alias(basename)
        if has_builtin_model(exact):
            return exact.casefold(), layers
        for alias, key in _CHECKPOINT_ALIASES.items():
            if slug == alias or slug.startswith(alias + "-"):
                return key, layers
        # Strip checkpoint recipe and pruning annotations at token boundaries.
        for end in range(len(slug), 0, -1):
            if end != len(slug) and slug[end] != "-":
                continue
            candidate = resolve_catalog_alias(slug[:end])
            if has_builtin_model(candidate):
                return candidate.casefold(), layers
    return None, None


def _execution_slice(
    flags: Mapping[str, str | bool], features: Mapping[str, PlainJsonValue], sub_id: str,
) -> ExecutionSlice | None:
    compilation = _object_flag(flags.get("compilation-config"))
    raw: PlainJsonValue
    if flags.get("enforce-eager") in {True, "true", "1"}:
        raw = "EAGER"
    elif raw_mode := compilation.get("cudagraph_mode", compilation.get("aclgraph_mode")):
        raw = raw_mode
    elif feature_mode := features.get("aclgraph_mode"):
        raw = feature_mode
    else:
        spelling = _slug(sub_id)
        raw = next((mode for token, mode in (
            ("full-and-piecewise", "FULL_AND_PIECEWISE"), ("full-decode", "DECODE_ONLY_GRAPH_CAPTURE"),
            ("piecewise", "PIECEWISE"), ("eager", "EAGER"),
        ) if f"-{token}-" in f"-{spelling}-"), None)
    declared = str(raw).upper() if raw is not None else None
    mode = _MODE_ALIASES.get(declared, declared) if declared is not None else None
    normalized = stack_wire_codec().normalize_wire(
        {"graph_capture_mode": mode if mode is not None else JsonNull.NULL}
    )["graph_capture_mode"]
    if normalized in _FULL_CAPTURE_MODES:
        return "aclgraph_full_decode"
    if normalized == "PIECEWISE":
        return "aclgraph_piecewise"
    return "eager" if normalized == "EAGER" else None


def _observed_acceptance(before: object, after: object) -> float | None:
    metrics = {
        "vllm:spec_decode_num_drafts_total": "rounds",
        "vllm:spec_decode_drafts_total": "rounds",
        "vllm:spec_decode_num_draft_tokens_total": "proposed",
        "vllm:spec_decode_num_accepted_tokens_total": "accepted",
    }

    def series(data: object) -> defaultdict[str, dict[tuple[tuple[str, str], ...], Decimal]] | None:
        output: defaultdict[str, dict[tuple[tuple[str, str], ...], Decimal]] = defaultdict(dict)
        for key, value in _mapping_value(data).items():
            label, _, tags = key.partition("{")
            if label in metrics:
                engine = tuple(sorted((match[1], match[2]) for match in re.finditer(r'(\w+)="((?:[^"\\]|\\.)*)"', tags)))
                raw = str(value)
                if not re.fullmatch(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d{1,3})?", raw):
                    return None
                output[metrics[label]][engine] = Decimal(raw)
        return output

    start, stop = series(before), series(after)
    if start is None or stop is None:
        return None
    engines = start["rounds"].keys()
    if not engines or any(snapshot[kind].keys() != engines for snapshot in (start, stop)
                          for kind in ("rounds", "accepted")):
        return None
    totals = {}
    for kind in ("rounds", "proposed", "accepted"):
        if start[kind].keys() != engines or stop[kind].keys() != engines:
            continue
        diffs = tuple(stop[kind][engine] - start[kind][engine] for engine in engines)
        if any(not value.is_finite() or value < 0 or value != value.to_integral_value() for value in diffs):
            return None
        totals[kind] = sum(map(int, diffs))
    proposed = totals.get("proposed")
    if not totals["rounds"] or proposed is not None and totals["accepted"] > proposed:
        return None
    return 1 + totals["accepted"] / totals["rounds"]


def _http_timing(
    requests: Iterable[PlainJsonValue], *, concurrency: int | None = None,
) -> tuple[int | None, int | None, int | None, float | None, float | None]:
    prompts, outputs = list[int](), list[int]()
    tpot, ttft = list[float](), list[float]()
    for request in requests:
        row = _required_object(request)
        usage = _mapping_value(row.get("usage"))
        prompt = _int_metadata(usage.get("prompt_tokens", row.get("prompt_tokens")))
        output = _int_metadata(usage.get("completion_tokens", row.get("completion_tokens")))
        if prompt is not None:
            prompts.append(prompt)
        if output is not None:
            outputs.append(output)
        per_token = row.get("tpot_ms")
        first, last = row.get("first_token_time_ms"), row.get("last_token_time_ms")
        if per_token is None and output and output > 1 and first is not None and last is not None:
            per_token = (_number(last) - _number(first)) / (output - 1)
        if per_token is not None and math.isfinite(token_time := _number(per_token)):
            tpot.append(token_time)
        first_token = row.get("ttft_ms")
        if first_token is not None and math.isfinite(first_token_time := _number(first_token)):
            ttft.append(first_token_time)
    return (
        max(prompts, default=None), max(outputs, default=None), concurrency,
        sample_median(tpot) if tpot else None, sample_median(ttft) if ttft else None,
    )


def _profile_requests(
    result: Mapping[str, PlainJsonValue], profile_id: PlainJsonValue,
) -> tuple[Sequence[PlainJsonValue], int | None]:
    benchmark = next((item for item in _sequence(result.get("profiled") or ())
                      if _is_object(item) and item.get("label") == profile_id), None)
    if benchmark is not None:
        return _sequence(benchmark.get("results") or ()), _int_metadata(benchmark.get("concurrency"))
    requests = _sequence(result.get("profiled_requests") or ())
    batch = _mapping_value(result.get("batch_profile")).get("prompt_lengths")
    return requests, len(_sequence(batch) if batch else requests) or None


def _csv_name(record: object) -> str:
    if isinstance(record, str):
        return _basename(record)
    row = _mapping_value(record)
    return _basename(row.get("file") or row.get("csv_file"))


def _rank_records(
    manifest: Mapping[str, PlainJsonValue], result: Mapping[str, PlainJsonValue],
) -> dict[str, _PlainObject]:
    records: dict[str, _PlainObject] = {}
    for items in (result.get("kernel_csvs"), result.get("kernel_summaries"),
                  manifest.get("exported_rank_coordinates")):
        for raw in _sequence(items or ()):
            name = _csv_name(raw)
            records[name] = {**records.get(name, {}), **_mapping_value(raw)}
    return records


def _rank_record(records: Mapping[str, _PlainObject], path: Path) -> tuple[_PlainObject, int | None]:
    suffix = re.search(r"_rank(\d+)\.csv$", path.name)
    row = records.get(path.name)
    if row is None:
        row = records.get("kernel_details" + suffix[0], {}) if suffix else {}
    return row, int(suffix[1]) if suffix else None


def _capture_source(
    folder: Path, manifest: Mapping[str, PlainJsonValue], result: Mapping[str, PlainJsonValue],
    paths: Sequence[Path], profile_id: str | None, ranks: int, dp: int,
) -> tuple[Path | None, int | None]:
    records = _rank_records(manifest, result)
    sources: list[tuple[bool, int, Path]] = []
    for path in paths:
        if path.parent != folder or not path.is_file():
            continue
        row, named_rank = _rank_record(records, path)
        if row.get("profile_id") not in {None, profile_id}:
            continue
        coord = _mapping_value(row.get("coordinates"))
        rank = _int_metadata(row.get("worker_rank", row.get("rank", coord.get("rank"))))
        if rank is None:
            rank = named_rank if named_rank is not None else 0 if len(paths) == 1 else None
        active = _int_metadata(row.get("active_batch_size"))
        if rank is not None and rank < ranks and active != 0:
            sources.append((active is not None, rank, path))
    if not sources:
        return None, None
    def source_priority(item: tuple[bool, int, Path]) -> tuple[bool, int]:
        return not item[0], item[1]

    sources.sort(key=source_priority)
    known_active, rank, path = sources[0]
    if dp > 1 and len(sources) > 1 and not known_active:
        for _, candidate_rank, candidate_path in sources:
            with candidate_path.open("rb") as handle:
                if any(b"_prepare_pos_seq_lens_kernel," in line for line in handle):
                    return candidate_path, candidate_rank
    return path, rank


def _arm_manifest(folder: Path, arm: str) -> Path:
    if arm and Path(arm).name == arm:
        for name in (f"sub_{arm}_manifest.json", f"{arm}_capture_manifest.json"):
            if (path := folder / name).is_file():
                return path
        suffix = arm.split("_", 2)[-1]
        if (path := folder / f"{suffix}_capture_manifest.json").is_file():
            return path
    return folder / "capture_manifest.json"


_EMPTY_LAYER_PARTITION: tuple[()] = ()


@dataclass(frozen=True, slots=True)
class CaptureProfile:
    """Archived device bindings used at score time."""

    prompt_tokens: int | None
    output_tokens: int | None
    phase: Literal["decode", "prefill"] = "decode"
    interval_ns: tuple[int, int] | None = None
    source_sha256: str | None = None
    active_batch_size: int | None = None
    force_eplb: bool | None = None
    pp_layer_partition: tuple[int, ...] = _EMPTY_LAYER_PARTITION
    max_num_batched_tokens: int | None = None
    enable_chunked_prefill: bool | None = None
    prefill_context_tokens: int | None = None
    observed_local_experts: int | None = None
    enable_fused_mc2: int | None = None
    has_ragged_row_geometry_decl: bool = False
    has_explicit_active_batch_size: bool = False
    first_k_dense_replace: int | None = None
    scaled_experts: int | None = None
    orig_experts: int | None = None
    scaled_layers: int | None = None


def _capture_scaling_value(
    scaling: Sequence[Mapping[str, PlainJsonValue]], field: str, *hf_fields: str,
) -> int | None:
    for entry in scaling:
        hf_value = entry.get("hf_overrides")
        hf = _required_object(hf_value) if hf_value is not None else {}
        for raw in (entry.get(field), *(hf.get(key) for key in hf_fields)):
            if raw is not None:
                value = _int_metadata(raw)
                if value is None:
                    raise ModelingError(f"capture_scaling_value_invalid:{field}:{raw!r}")
                return value
    return None


def _capture_fused_mc2(
    result: Mapping[str, PlainJsonValue], configs: Sequence[Mapping[str, PlainJsonValue]], *labels: str,
) -> int | None:
    from mindie_agent.sim.catalog.expert_slots import (
        FUSED_MC2_DISABLED,
        FUSED_MC2_DISPATCH_FFN_COMBINE,
    )

    features = _mapping_value(result.get("features"))
    for value in (
        result.get("enable_fused_mc2"), *(config.get("enable_fused_mc2") for config in configs),
        result.get("fused_mc2"), features.get("fused_mc2"),
    ):
        if type(value) is bool:
            return FUSED_MC2_DISPATCH_FFN_COMBINE if value else FUSED_MC2_DISABLED
        if (level := _int_metadata(value)) is not None:
            return level
    # The archive uses fused_mc2 for level 1; the plain mc2 arm is unfused.
    for value in (features.get("mc2_variant"), result.get("capture_id"), *labels):
        if not isinstance(value, str):
            continue
        match = re.search(r"(?:^|-)(?:(no|non)-)?fused-mc2(?:-(off|disabled|false|0))?(?:-|$)", _slug(value))
        if match:
            return None if match[1] or match[2] else FUSED_MC2_DISPATCH_FFN_COMBINE
    return None


def _observed_local_experts(path: Path, interval: tuple[int, int] | None = None) -> int | None:
    """Require agreement among grouped weights with a matching group-list extent."""
    observed = None
    with _open_capture_csv(path) as stream:
        reader: csv.DictReader[str] = csv.DictReader(stream, strict=True)
        fields = _csv_columns(reader)
        start = _csv_time_field(fields, ("taskstarttime", "starttime", "taskstart")) if interval is not None else None
        if "inputshapes" not in fields or (interval is not None and start is None):
            return None
        rows: Iterable[Mapping[str, str]] = reader
        for row in rows:
            name = _kernel_csv_text(row, fields, "name", "opname", "kernelname")
            kind = _kernel_csv_text(row, fields, "type", "optype", "kerneltype")
            if "GroupedMatmul" not in name and not kind.startswith("GroupedMatmul"):
                continue
            if interval is not None and start is not None and not interval[0] <= _capture_time_ns(row, start) < interval[1]:
                continue
            shapes = _kernel_shapes(_kernel_csv_text(row, fields, "inputshapes"),
                                    filename=path.name, line=reader.line_num)
            fused = "GroupedMatmulSwigluQuant" in name or kind.startswith("GroupedMatmulSwigluQuant")
            v2 = fused and ("V2" in name.upper() or kind.upper().endswith("V2"))
            weight_index = 3 if v2 else 1
            if not shapes or len(shapes) <= weight_index:
                continue
            weight = shapes[weight_index]
            if len(weight) not in (3, 5) or weight[0] <= 1 or min(weight) <= 0:
                continue
            dtypes = _kernel_csv_text(row, fields, "inputdatatypes", "inputdtypes").split(";")
            has_dtypes = any(dtype.strip() for dtype in dtypes)
            if not any(shape == (weight[0],) and (
                not has_dtypes or (
                    index < len(dtypes) and dtypes[index].strip().upper().removeprefix("DT_") in {"INT32", "INT64"}
                )
            ) for index, shape in enumerate(shapes) if index > 0):
                continue
            if observed is not None and observed != weight[0]:
                return None
            observed = weight[0]
    return observed


def read_capture_profile(
    metadata: CaptureCaseMetadata, path: Path, *, archived_options: object = None,
) -> CaptureProfile:
    """Read launch metadata and observed expert geometry for the selected CSV."""
    metadata_config = _object_flag(archived_options)
    if metadata.corpus == "pass1":
        _, _, tail = metadata.case_id.partition("::")
        manifest_path = _arm_manifest(path.parent, tail.partition("::")[0])
    else:
        manifest_path = path.with_name("capture_meta.json")
    if not manifest_path.is_file():
        return CaptureProfile(
            metadata.prompt_tokens, metadata.output_tokens if metadata.timing_basis == "msprof_http_tpot" else None,
            observed_local_experts=_observed_local_experts(path),
            enable_fused_mc2=_capture_fused_mc2({}, (metadata_config,), metadata.case_id, path.parent.name, path.stem),
        )
    manifest = _case_document(manifest_path)
    result = _mapping_value(manifest.get("result", manifest))
    scaling = tuple(
        _required_object(raw)
        for key in ("scaling_receipt", "scaling")
        if (raw := result.get(key, manifest.get(key))) is not None
    )
    row, _ = _rank_record(_rank_records(manifest, result), path)
    csv_record, _ = _rank_record(_rank_records({}, {"kernel_csvs": result.get("kernel_csvs")}), path)
    groups = _sequence(result.get("profiled") or ())
    profile_id = row.get("profile_id") or result.get("profile_id") or (_required_object(groups[0]).get("label") if len(groups) == 1 else None)
    requests, _ = _profile_requests(result, profile_id)
    prompt, output, _, _, _ = _http_timing(requests)
    features = _mapping_value(result.get("features"))
    prefill = result.get("profiled_phase") == "prefill" or features.get("prefill_scaling")
    raw_interval = row.get("profile_interval_ns", result.get("profile_interval_ns"))
    interval: tuple[int, int] | None = None
    if raw_interval is not None:
        start, end = _sequence(raw_interval)
        if type(start) is not int or type(end) is not int or start >= end:
            raise ModelingError("capture_profile_interval_invalid")
        interval = (start, end)
    flags = _launch_flags(tuple(_text(arg) for arg in _sequence(result.get("serve_argv") or result.get("argv") or ())))
    additional = _object_flag(flags.get("additional-config"))
    environment = _mapping_value(result.get("env"))
    partition = result.get("pp_layer_partition") or next(
        (value for key, value in environment.items() if key.endswith("_PP_LAYER_PARTITION")), (),
    )
    runtime = _mapping_value(result.get("runtime"))
    max_batched = next((value for raw in (flags.get("max-num-batched-tokens"),
                                         runtime.get("max_num_batched_tokens"),
                                         result.get("max_num_batched_tokens"))
                        if (value := _int_metadata(raw)) is not None), None)
    chunked = next((value for value in (
        runtime.get("enable_chunked_prefill"), result.get("enable_chunked_prefill"),
        features.get("chunked_prefill"),
    ) if type(value) is bool), None)
    if "enable-chunked-prefill" in flags or "no-enable-chunked-prefill" in flags:
        chunked = "enable-chunked-prefill" in flags
    if max_batched is None:
        for line in (*_sequence(result.get("binding_log_excerpt", ())),
                     *_sequence(result.get("server_log_highlights", ()))):
            if match := re.search(r"Chunked prefill is enabled with max_num_batched_tokens=(\d+)", str(line)):
                max_batched, chunked = int(match[1]), True
                break
    digest = row.get("sha256") or row.get("source_sha256")
    force_eplb = next((declared for config in (
        additional, metadata_config, result, manifest,
    ) if (declared := config.get("enable_force_eplb")) is not None), None)
    assert digest is None or isinstance(digest, str)
    if force_eplb is not None and type(force_eplb) is not bool:
        raise ModelingError(f"capture_enable_force_eplb_invalid:{force_eplb!r}")
    return CaptureProfile(
        prompt if prompt is not None else metadata.prompt_tokens,
        output,
        "prefill" if prefill else "decode", interval, digest,
        _int_metadata(row.get("active_batch_size")), force_eplb,
        tuple(map(_partition_entry, partition.split(",") if isinstance(partition, str) else _sequence(partition))),
        max_batched, chunked,
        _int_metadata(row.get("context_tokens", result.get("prefill_context_tokens"))),
        _observed_local_experts(path, interval),
        enable_fused_mc2=_capture_fused_mc2(
            result, (metadata_config, additional), metadata.case_id, path.parent.name, path.stem,
        ),
        has_ragged_row_geometry_decl=manifest_path.name == "capture_meta.json" and "ragged_row_geometry" in manifest,
        has_explicit_active_batch_size="active_batch_size" in csv_record,
        first_k_dense_replace=_capture_scaling_value(scaling, "scaled_first_k_dense_replace", "first_k_dense_replace"),
        scaled_experts=_capture_scaling_value(scaling, "scaled_experts", "num_experts", "n_routed_experts"),
        orig_experts=_capture_scaling_value(scaling, "orig_experts"),
        scaled_layers=_capture_scaling_value(scaling, "scaled_layers", "num_hidden_layers"),
    )


_ROUTING_ARM = re.compile(
    r"(?:^|-)([^-]+)(?:-(?:full-decode(?:-only)?|piecewise|eager))?-(forced|natural)(?:-|$)",
)


def _arm_mismatch(
    arm: str, paths: Sequence[Path], flags: Mapping[str, str | bool], cell: Mapping[str, PlainJsonValue],
) -> str | None:
    requested = _ROUTING_ARM.search(_slug(arm))
    if requested is None:
        return None
    for path in paths:
        source = _ROUTING_ARM.search(_slug(path.stem))
        if source is None:
            continue
        requested_checkpoint: str = requested[1]
        source_checkpoint: str = source[1]
        requested_arm: str = requested[2]
        source_arm: str = source[2]
        if requested_checkpoint != source_checkpoint:
            return "wrong_checkpoint"
        if requested_arm != source_arm:
            return "wrong_arm"
    configured = _object_flag(flags.get("additional-config")).get("enable_force_eplb")
    if configured is not None and cell.get("force_eplb") is not None and configured != cell["force_eplb"]:
        return "wrong_arm"
    return None


def _case_quantization(
    flags: Mapping[str, str | bool], result: Mapping[str, PlainJsonValue], cell: Mapping[str, PlainJsonValue],
    config: Mapping[str, PlainJsonValue], model_sources: Sequence[object],
) -> tuple[str | None, str | None]:
    qconfig = _mapping_value(config.get("quantization_config"))
    raw = flags.get("quantization") or result.get("quant") or cell.get("quant_raw")
    dtype = flags.get("kv-cache-dtype") or qconfig.get("kv_cache_dtype") or cell.get("kv_cache_dtype")
    options = [_slug(qconfig.get("quant_method")), _slug(raw),
               *(_slug(_basename(value)) for value in model_sources)]
    accepted = ("w8a8c8", "mxfp8", "mxfp4", "w8a8-dynamic", "w8a8", "w4a16", "w4a8", "fp8", "bf16")
    recipe = next((name for option in options for name in accepted if name in option), None)
    cache = _mapping_value(qconfig.get("kv_cache_scheme"))
    c8 = (recipe == "w8a8c8" or _slug(dtype) == "int8"
          or _int_metadata(cache.get("num_bits")) == 8 and cache.get("type") == "int")
    quant = "w8a8" if recipe == "w8a8c8" else recipe
    kv_dtype = "int8" if c8 else str(dtype).lower() if dtype and str(dtype).lower() != "auto" else None
    return quant, kv_dtype


def _refine_cache_checkpoint(model: str, sources: Sequence[object]) -> str | None:
    """Choose the curated cache checkpoint when it agrees with the resolved target."""
    from mindie_agent.sim.catalog.npu_checkpoints import lookup_eco_tech_repo, normalize_model_key

    parent = normalize_model_key(model)
    for value in sources:
        slug = _slug(_basename(value))
        if re.search(r"w\d+a\d+c\d+", slug):
            checkpoint = lookup_eco_tech_repo(slug)
            if checkpoint.present and checkpoint.value and normalize_model_key(checkpoint.value) == parent:
                return checkpoint.value
    return None


def _capture_spec_method(
    spec: Mapping[str, PlainJsonValue], result: Mapping[str, PlainJsonValue],
    cell: Mapping[str, PlainJsonValue], features: Mapping[str, PlainJsonValue],
) -> str | None:
    method = spec.get("method") or result.get("spec_method") or cell.get("spec_method")
    aliases: dict[object, str] = {"deepseek_mtp": "mtp", "qwen3_5_mtp": "mtp"}
    method = aliases.get(method, method)
    companion = _slug(_basename(spec.get("model")))
    hints = tuple(name for name in ("dflash2", "dflash", "dspark", "eagle3", "mtp")
                  if name in companion or features.get(name) or cell.get("spec_method") == name)
    if method in {None, "draft_model", "eagle"} and hints:
        return hints[0]
    if method == "dflash" and "dflash2" in hints:
        return "dflash2"
    return _text(method) if method is not None else None


def _decode_exceeds_capture_bucket(path: Path, limit: int, spec_k: int) -> bool:
    """Read the runner's rank-local batch and query-width axes from the export."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader: csv.DictReader[str] = csv.DictReader(stream)
        fields = _csv_columns(reader)
        previous = ""
        rows: Iterable[Mapping[str, str]] = reader
        for row in rows:
            name = _kernel_csv_text(row, fields, "name", "opname")
            if name == "_prepare_pos_seq_lens_kernel" and previous == "_expand_idx_mapping_kernel":
                shape = _kernel_csv_text(row, fields, "inputshapes")
                axes = shape.strip(' "').split(";", 2)
                batch, width = (_int_metadata(value) for value in axes[:2]) if len(axes) >= 2 else (None, None)
                if batch and width == spec_k + 1 and batch * width > limit:
                    return True
            previous = name
    return False


def _parse_capture_case(
    folder: Path, manifest: Mapping[str, PlainJsonValue], configs: Mapping[Path | str, Mapping[str, PlainJsonValue]], *,
    cell: Mapping[str, PlainJsonValue] | None = None,
) -> CaptureCaseMetadata:
    raw = cell or {}
    result = _mapping_value(manifest.get("result", manifest))
    arm = str(raw.get("sub_id") or manifest.get("sub_id") or "")
    case_id = str(raw.get("cell_id") or manifest.get("capture_id") or folder.name)
    argv = tuple(_text(arg) for arg in _sequence(result.get("serve_argv") or result.get("argv") or ()))
    flags = _launch_flags(argv)
    features = _mapping_value(result.get("features"))
    config_digest = result.get("model_config_sha256") or manifest.get("model_config_sha256")
    config = configs.get(_text(config_digest), {}) if config_digest else configs.get(folder / "config.json", {})
    text_config = _mapping_value(config.get("text_config")) or config
    overrides = _object_flag(flags.get("hf-overrides"))
    override_text = _mapping_value(overrides.get("text_config"))
    argv_model = argv[argv.index("serve") + 1] if "serve" in argv[:-1] else None
    served = (text_config.get("_name_or_path"), argv_model, result.get("model_path") or raw.get("model_path"),
              raw.get("model_raw") or result.get("model") or manifest.get("model"))
    model, tagged_layers = _served_model((*served, arm))
    layers = next((n for value in (
        override_text.get("num_hidden_layers"), overrides.get("num_hidden_layers"), result.get("num_hidden_layers"),
        manifest.get("num_hidden_layers"), raw.get("layers"), text_config.get("num_hidden_layers"), tagged_layers,
    ) if (n := _int_metadata(value))), None)
    slice_ = _execution_slice(flags, features, arm)
    quant, dtype = _case_quantization(flags, result, raw, text_config, served)
    if model and dtype == "int8":
        model = _refine_cache_checkpoint(model, served) or model
    spec = _object_flag(flags.get("speculative-config"))
    method = _capture_spec_method(spec, result, raw, features)
    spec_k = _int_metadata(spec.get("num_speculative_tokens", result.get("spec_k", raw.get("spec_k")))) or 0
    before = result.get("metrics_before_prof", result.get("metrics_before"))
    after = result.get("metrics_after_prof", result.get("metrics_after"))
    acceptance = _observed_acceptance(before, after) if spec_k else None
    axes = {**_mapping_value(manifest.get("parallel_meta")), **_mapping_value(result.get("parallel_meta")),
            **_mapping_value(result.get("parallel_strategy"))}
    tp, dp, pp, pcp, dcp = (
        _int_metadata(flags.get(flag)) or _int_metadata(axes.get(axis)) or _int_metadata(raw.get(axis)) or 1
        for axis, flag in (("tp", "tensor-parallel-size"), ("dp", "data-parallel-size"),
                           ("pp", "pipeline-parallel-size"), ("pcp", "prefill-context-parallel-size"),
                           ("dcp", "decode-context-parallel-size"))
    )
    ep = _int_metadata(axes.get("ep")) or _int_metadata(raw.get("ep"))
    if ep is None:
        ep = tp * dp * pcp if flags.get("enable-expert-parallel") is True or axes.get("ep") is True else 1
    profile_groups = tuple(_sequence(result.get("profiled") or ()))
    requested_profile = (raw.get("profile_id") or result.get("profile_id")
                         or (_mapping_value(profile_groups[0]).get("label") if len(profile_groups) == 1 else None))
    profiles = {str(label) for item in profile_groups if (label := _required_object(item).get("label"))}
    profile_id = str(requested_profile) if requested_profile else ("profile" if not profile_groups else None)
    requests, profile_concurrency = _profile_requests(result, profile_id)
    if cell is not None:
        benchmarks = (_required_object(item) for item in _sequence(result.get("unprofiled", ())))
        benchmark = next((row for row in benchmarks if row.get("label") == raw.get("label")), None)
        http = _sequence(benchmark.get("results") or ()) if benchmark else ()
        _, _, _, tpot, ttft = _http_timing(http)
        prompt, completion, concurrency = (_int_metadata(raw.get(field))
                                           for field in ("prompt_tokens", "output_tokens", "concurrency"))
        raw_tpot, raw_ttft = raw.get("obs_tpot_ms"), raw.get("obs_ttft_ms")
        tpot = tpot if tpot is not None else _number(raw_tpot) if raw_tpot is not None else None
        ttft = ttft if ttft is not None else _number(raw_ttft) if raw_ttft is not None else None
        basis: TimingBasis = "unprofiled_http_tpot"
    else:
        prompt, completion, concurrency, tpot, ttft = _http_timing(requests, concurrency=profile_concurrency)
        basis = "msprof_http_tpot" if requests else "steady_device_window"
    declared_csvs = tuple(_csv_name(item) for item in _sequence(result.get("kernel_csvs")
                                                       or manifest.get("copied_csvs") or ()))
    provided = _sequence(raw.get("csv_files") or ())
    paths = tuple(folder / _basename(value) for value in provided
                  if PurePosixPath(str(value)).parent.name in {"", folder.name})
    reason = _arm_mismatch(arm, paths, flags, raw)
    if paths and not reason and manifest.get("sub_id") not in {None, "", arm}:
        reason = "wrong_arm"
    if not reason and ((paths and not profile_id) or (requested_profile and profiles and profile_id not in profiles)):
        reason = "unbound_profile"
    sibling_names = tuple(name for name in declared_csvs if name and (folder / name).is_file())
    if paths and sibling_names and not reason and any(path.name not in sibling_names for path in paths):
        reason = "wrong_arm"
    if not paths or not reason:
        paths = tuple({path: None for path in (*paths, *(folder / name for name in sibling_names))})
    failed = result.get("status") not in {None, "ok", "success"}
    path, rank = (None, None) if reason or failed else _capture_source(
        folder, manifest, result, paths, profile_id, tp * dp * pp * pcp, dp,
    )
    compilation = _object_flag(flags.get("compilation-config"))
    sizes = (features.get("graph_capture_sizes") or result.get("graph_capture_sizes")
             or raw.get("graph_capture_sizes") or compilation.get("cudagraph_capture_sizes") or ())
    captured_sizes = tuple(size for value in _sequence(sizes) if (size := _int_metadata(value)))
    active_tokens = next((value for source in (features, result, raw)
                          if (value := _int_metadata(source.get("active_step_tokens"))) is not None), None)
    if active_tokens is None and path is not None:
        rank_row, _ = _rank_record(_rank_records(manifest, result), path)
        active_tokens = _int_metadata(rank_row.get("active_step_tokens"))
        active_batch = _int_metadata(rank_row.get("active_batch_size"))
        if active_tokens is None and active_batch is not None:
            active_tokens = active_batch * (1 + spec_k)
    overflow = features.get("capture_overflow_to_eager") is True
    if not overflow and captured_sizes:
        limit = max(captured_sizes)
        if active_tokens is not None:
            overflow = active_tokens > limit
        elif path is not None and spec_k:
            overflow = _decode_exceeds_capture_bucket(path, limit, spec_k)
    hardware = result.get("hardware_sku") or manifest.get("sku") or raw.get("sku")
    assert hardware is None or isinstance(hardware, str)
    return CaptureCaseMetadata(
        case_id=case_id, csv_path=path, rank=rank, model_key=model, num_layers=layers, quant=quant, kv_cache_dtype=dtype,
        spec_method=method, spec_k=spec_k, observed_acceptance_length=acceptance,
        dp=dp, tp=tp, ep=ep, pp=pp, sp=bool(axes.get("sp", raw.get("sp", False))), pcp=pcp, dcp=dcp,
        concurrency=concurrency, prompt_tokens=prompt, output_tokens=completion,
        execution_slice="eager" if overflow else slice_, timing_basis=basis, obs_tpot_ms=tpot, obs_ttft_ms=ttft,
        quarantine_reason=reason or ("capture_failed" if failed else "missing_csv" if path is None else None),
        capture_overflow_to_eager=overflow,
        hardware=hardware,
        corpus="wave14" if cell is None else "pass1",
    )


def load_capture_cases(
    corpus_root: Path | str, *, cell_manifest: Path | str | None = None, status_root: Path | str | None = None,
) -> tuple[CaptureCaseMetadata, ...]:
    """Load all benchmark cells and per-capture statuses, retaining quarantines and HTTP cohorts."""
    root = Path(corpus_root)
    inventory = Path(cell_manifest) if cell_manifest is not None else root / "anchors" / "full_silicon_corpus.json"
    statuses = (Path(status_root).glob("*/capture_meta.json") if status_root is not None
                else root.glob("*/*/capture_meta.json"))
    status_paths = tuple(sorted(statuses))
    cells = _case_document(inventory) if inventory.is_file() else {}
    cell_rows = tuple(_required_object(row) for row in _sequence(cells.get("e2e_cells", ())))
    if not cell_rows and not status_paths:
        raise ModelingError("capture_case_inventory_missing")
    configs: dict[Path | str, Mapping[str, PlainJsonValue]] = {}
    csv_root = root / "csvs"
    folders = {csv_root / _basename(cell.get("capture_id")) for cell in cell_rows}
    for folder in folders | {path.parent for path in status_paths}:
        path = folder / "config.json"
        if path.is_file():
            config = _case_document(path)
            configs[path] = configs[digest_file(path)] = config
    cases = []
    manifests = {}
    for cell in cell_rows:
        folder = csv_root / _basename(cell.get("capture_id"))
        path = _arm_manifest(folder, str(cell.get("sub_id") or ""))
        if path not in manifests:
            manifests[path] = _case_document(path) if path.is_file() else {}
        cases.append(_parse_capture_case(folder, manifests[path], configs, cell=cell))
    for path in status_paths:
        cases.append(_parse_capture_case(path.parent, _case_document(path), configs))
    return tuple(cases)
