# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Record one streaming wave on the trace host and bound its shared token interval."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Protocol

from mindie_agent.core.io import atomic_write_text, safe_read_bounded
from mindie_agent.core.outcome import PreconditionError

from .errors import ProfilerUsageError

_MAX_TIMING_BYTES = 8 * 1024 * 1024
_MAX_TIMESTAMP = (1 << 63) - 1
_REQUESTS = "profile-requests.json"
_CLOCKS = "clock-pairs.json"
_NS_PER_SECOND = 1_000_000_000
_NS_PER_MS = 1_000_000
_P95 = 0.95
_CLIENT_BASIS = "client_chunks_(latest_first_ns,earliest_last_ns]"


@dataclass(frozen=True, slots=True)
class _ClientWindow:
    """A client interval on one monotonic clock, before alignment with device events."""

    overlap_ns: int
    delivered_tokens: int | None
    delivered_chunks: int | None

    @property
    def tokens_per_s(self) -> float | None:
        if self.delivered_tokens is None:
            return None
        return self.delivered_tokens * _NS_PER_SECOND / self.overlap_ns

    def diagnostic(self) -> dict[str, str | int | float | None]:
        return {
            "basis": _CLIENT_BASIS, "use": "profiled_diagnostic_only", "overlap_ns": self.overlap_ns,
            "delivered_tokens": self.delivered_tokens, "delivered_chunks": self.delivered_chunks,
            "tokens_per_s": self.tokens_per_s,
        }


@dataclass(frozen=True, slots=True)
class RequestOverlap:
    start_ns: int
    end_ns: int
    requests: int
    wave_output_tokens: int | None
    requests_sha256: str
    clocks_sha256: str
    client: _ClientWindow


def timing_directory(value: str | None, output: str | None) -> Path | None:
    """Resolve the fixed-name pair on the trace host. Never search neighboring runs."""
    if value is None:
        return None
    root = Path(value).expanduser()
    if root.is_file():
        if root.name not in {_REQUESTS, _CLOCKS}:
            raise ProfilerUsageError(
                f"--decode-requests needs the directory containing {_REQUESTS} and {_CLOCKS}, "
                "or either of those files. For a client JSONL use inventory --root FILE --request-kind KIND."
            )
        root = root.parent
    if output and Path(output).expanduser().resolve() in {(root / name).resolve() for name in (_REQUESTS, _CLOCKS)}:
        raise ProfilerUsageError("Use an --output distinct from profile-requests.json and clock-pairs.json")
    return root


def client_log_path(value: str) -> Path:
    """Use only the conventional requests.jsonl when given a run directory."""
    path = Path(value).expanduser()
    if path.is_dir():
        path /= "requests.jsonl"
        if not path.is_file():
            raise ProfilerUsageError(f"--request-kind needs a client JSONL file. Missing {path}. "
                                     "Supply the exact JSONL path if the filename differs.")
    return path


def _records(root: Path, filename: str) -> tuple[list[dict[str, object]], str]:
    try:
        content = safe_read_bounded(root / filename, root=root, max_bytes=_MAX_TIMING_BYTES)
        if content.truncated:
            raise ProfilerUsageError(f"{filename} exceeds {_MAX_TIMING_BYTES} bytes. Export only timing fields.")
        rows = json.loads(content.data)
    except TimeoutError:
        raise
    except (OSError, PreconditionError, ValueError, RecursionError) as exc:
        raise ProfilerUsageError(f"Cannot read --decode-requests {root / filename}: {exc}") from exc
    if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
        raise ProfilerUsageError(f"{filename} must be a nonempty JSON array of records")
    return rows, hashlib.sha256(content.data).hexdigest()


def _timestamp(row: Mapping[str, object], name: str) -> int:
    value = row.get(name)
    if type(value) is not int or not 0 <= value <= _MAX_TIMESTAMP:
        raise ProfilerUsageError(f"Request timing requires integer nanoseconds for {name}")
    return value


def _check_stream(row: Mapping[str, object], first: int, last: int) -> int | None:
    """Check additional observations when a client records counts, IDs or individual arrivals."""
    counts = set()
    if "chunks" in row:
        chunks = row["chunks"]
        if not isinstance(chunks, list) or not chunks:
            raise ProfilerUsageError("Expected nonempty [arrival_ns, token_count] chunks")
        previous, total = first, 0
        for chunk in chunks:
            if (not isinstance(chunk, list) or len(chunk) != 2 or type(chunk[0]) is not int
                    or type(chunk[1]) is not int or chunk[1] <= 0 or not previous <= chunk[0] <= last):
                raise ProfilerUsageError("Expected ordered [arrival_ns, token_count] chunks")
            previous = chunk[0]
            total += chunk[1]
        if chunks[0][0] != first or previous != last:
            raise ProfilerUsageError(
                "Chunk bounds disagree with first_ns or last_ns. Use the first and last token-bearing "
                "arrivals. record_decode_requests writes both timing files. For DB phases only, "
                "run inventory --phases without --decode-requests."
            )
        counts.add(total)
    if "usage_tokens" in row:
        usage = row["usage_tokens"]
        if type(usage) is not int or usage <= 0:
            raise ProfilerUsageError("Expected positive usage_tokens")
        counts.add(usage)
    if "token_ids" in row:
        tokens = row["token_ids"]
        if not isinstance(tokens, list) or not tokens:
            raise ProfilerUsageError("Expected nonempty token_ids")
        counts.add(len(tokens))
    if len(counts) > 1:
        raise ProfilerUsageError("Output token counts disagree between chunks, usage_tokens or token_ids")
    return next(iter(counts), None)


def _validate_wave(requests: list[dict[str, object]]) -> tuple[list[int], list[int], int | None]:
    seen: set[str] = set()
    starts, ends = [], []
    token_counts = []
    for row in requests:
        key = row.get("response_id")
        if not isinstance(key, str) or not key.strip() or key in seen or row.get("error"):
            raise ProfilerUsageError("Expected successful streams with unique nonempty response_id values")
        seen.add(key)
        first, last = _timestamp(row, "first_ns"), _timestamp(row, "last_ns")
        if first >= last:
            raise ProfilerUsageError("Each stream requires first_ns < last_ns")
        tokens = _check_stream(row, first, last)
        if tokens is not None:
            token_counts.append(tokens)
        starts.append(first)
        ends.append(last)
    wave_tokens = sum(token_counts) if len(token_counts) == len(requests) else None
    return starts, ends, wave_tokens


def _client_window(requests: list[dict[str, object]], lo: int, hi: int) -> _ClientWindow:
    """Count actual arrivals in (lo, hi] after validating every stream. Never prorate the wave."""
    delivered = deliveries = 0
    for row in requests:
        chunks = row.get("chunks")
        if not isinstance(chunks, list):
            return _ClientWindow(hi - lo, None, None)
        for arrival, count in chunks:
            if lo < arrival <= hi:
                delivered += count
                deliveries += 1
    return _ClientWindow(hi - lo, delivered, deliveries)


@dataclass(frozen=True, slots=True)
class ClientLog:
    """Selected requests and fingerprint from one bounded read on the data host."""

    sha256: str
    groups: dict[int, list[dict[str, object]]]
    guards: list[dict[str, object]]


def read_client_rows(path: Path) -> tuple[str, Iterator[tuple[int, dict[str, object]]]]:
    """Read one bounded JSONL snapshot. Do not retain records outside the selected workload."""
    try:
        data = safe_read_bounded(path, root=path.parent, max_bytes=_MAX_TIMING_BYTES)
    except TimeoutError:
        raise
    except (OSError, PreconditionError) as exc:
        raise ProfilerUsageError(f"Cannot read request JSONL file: {exc}") from exc
    if data.truncated:
        raise ProfilerUsageError(f"Request log exceeds {_MAX_TIMING_BYTES} bytes. Export only the selected workloads.")
    return hashlib.sha256(data.data).hexdigest(), _client_rows(data.data)


def _client_rows(data: bytes) -> Iterator[tuple[int, dict[str, object]]]:
    for number, line in enumerate(data.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, RecursionError) as exc:
            raise ProfilerUsageError(f"Invalid request JSONL at line {number}") from exc
        if not isinstance(row, dict):
            raise ProfilerUsageError(f"Expected a JSON object at line {number}")
        yield number, row


def read_client_log(path: Path, kind: str, guard_kind: str | None = None) -> ClientLog:
    if not kind.strip():
        raise ProfilerUsageError("--request-kind must name a workload in the JSONL file")
    if guard_kind is not None and (not guard_kind.strip() or guard_kind == kind):
        raise ProfilerUsageError("--guard-kind must name a separate workload")
    digest, rows = read_client_rows(path)
    groups: dict[int, list[dict[str, object]]] = {}
    guards = []
    for number, row in rows:
        if not isinstance(row.get("kind"), str):
            raise ProfilerUsageError(f"Request line {number} requires a kind")
        if row["kind"] == guard_kind:
            guards.append(row)
            continue
        if row["kind"] != kind:
            continue
        group = row.get("group")
        if type(group) is not int or group < 0:
            raise ProfilerUsageError(f"Request line {number} requires a nonnegative integer group")
        groups.setdefault(group, []).append(row)
    if not groups:
        raise ProfilerUsageError("No requests match --request-kind")
    if guard_kind is not None and not guards:
        raise ProfilerUsageError("No requests match --guard-kind")
    return ClientLog(digest, groups, guards)


def summarize_client_waves(path: Path, kind: str) -> dict[str, object]:
    """Count delivered tokens on one client clock, independent of device profiling."""
    log = read_client_log(path, kind)
    summary = client_wave_summary(log)
    rate = summary["median_tokens_per_s"]
    try:
        summary["service_metrics"] = client_service_metrics(log, rate if isinstance(rate, (int, float)) else None)
    except ProfilerUsageError as exc:
        # The validated chunk clock is independent of optional start/end timestamps.
        summary["service_metrics_error"] = str(exc)
    required = {"key", "prompt_sha256", "finish_reason", "token_ids"}
    missing = {field for wave in log.groups.values() for row in wave for field in required if field not in row}
    summary["compare_hint"] = {
        "command": "profiler compare --request-kind",
        "missing_fields": sorted(missing),
    }
    return summary


def client_wave_summary(log: ClientLog) -> dict[str, object]:
    waves = []
    loads = set()
    rates = []
    for group, requests in sorted(log.groups.items()):
        starts, ends, _ = _validate_wave(requests)
        lo, hi = max(starts), min(ends)
        if hi <= lo:
            raise ProfilerUsageError(f"Group {group} has no common streaming interval")
        window = _client_window(requests, lo, hi)
        rate = window.tokens_per_s
        delivered, deliveries = window.delivered_tokens, window.delivered_chunks
        if rate is None or delivered is None or not deliveries:
            raise ProfilerUsageError(f"Group {group} requires prompt_tokens and [arrival_ns, token_count] chunks")
        load: Counter[tuple[int, int]] = Counter()
        for stream in requests:
            prompt, chunks = stream.get("prompt_tokens"), stream.get("chunks")
            if type(prompt) is not int or prompt < 0 or not isinstance(chunks, list):
                raise ProfilerUsageError(f"Group {group} requires prompt_tokens and [arrival_ns, token_count] chunks")
            total = sum(count for _, count in chunks)
            load[prompt, total] += 1
        loads.add(tuple(sorted(load.items())))
        rates.append(rate)
        waves.append({
            "group": group, "requests": len(requests), "overlap_ns": hi - lo,
            "delivered_tokens": delivered, "tokens_per_s": rate,
            # The earliest last chunk is included. A client chunk can combine several tokens.
            "delivered_chunks": deliveries, "tokens_per_chunk": delivered / deliveries,
            "chunks_per_s": deliveries * _NS_PER_SECOND / (hi - lo),
            "lengths": [{"input": i, "output": o, "requests": n} for (i, o), n in sorted(load.items())],
        })
    return {
        "mode": "client_waves", "requests_sha256": log.sha256,
        "basis": _CLIENT_BASIS, "wave_count": len(waves),
        "matched_load": len(loads) == 1, "median_tokens_per_s": median(rates) if len(loads) == 1 else None,
        "waves": waves,
    }


def client_service_metrics(log: ClientLog, common_rate: float | None) -> dict[str, float | None]:
    """Use validated timed requests only. A partial clock never supplies a whole-arm percentile."""
    ttft, tpot, durations = [], [], []
    tokens = requests = 0
    for wave in log.groups.values():
        starts, ends = [], []
        for row in wave:
            first, last = _timestamp(row, "first_ns"), _timestamp(row, "last_ns")
            if row.get("start_ns") is not None:
                start = _timestamp(row, "start_ns")
                if start >= first:
                    raise ProfilerUsageError("Client clock requires start_ns < first_ns")
                starts.append(start)
                ttft.append((first - start) / _NS_PER_MS)
            if row.get("end_ns") is not None:
                end = _timestamp(row, "end_ns")
                if end < last:
                    raise ProfilerUsageError("Client clock requires last_ns <= end_ns")
                ends.append(end)
            chunks = row.get("chunks")
            if not isinstance(chunks, list):
                raise ProfilerUsageError("Service timing requires timed chunks")
            # _validate_wave checks agreement with any token_ids and usage_tokens.
            output_tokens = sum(count for _, count in chunks)
            if output_tokens > 1:
                tpot.append((last - first) / (output_tokens - 1) / _NS_PER_MS)
            tokens += output_tokens
            requests += 1
        if len(starts) == len(ends) == len(wave):
            durations.append(max(ends) - min(starts))
    # Do not pool mixed client loads or silently omit requests with incomplete clocks.
    complete = common_rate is not None
    rank = math.ceil(_P95 * requests) - 1
    return {
        "common_tok_s": common_rate,
        "e2e_tok_s": tokens * _NS_PER_SECOND / sum(durations) if complete and len(durations) == len(log.groups) else None,
        "p95_ttft_ms": sorted(ttft)[rank] if complete and len(ttft) == requests else None,
        "p95_tpot_ms": sorted(tpot)[rank] if complete and len(tpot) == requests else None,
    }


def read_request_overlap(root: Path) -> RequestOverlap:
    requests, request_hash = _records(root, _REQUESTS)
    starts, ends, wave_tokens = _validate_wave(requests)

    clocks, clock_hash = _records(root, _CLOCKS)
    offsets = []
    previous_hi = previous_real = -1
    for row in clocks:
        lo, real, hi = (_timestamp(row, name) for name in ("lo_mono_ns", "realtime_ns", "hi_mono_ns"))
        if not previous_hi <= lo <= hi or real <= previous_real:
            raise ProfilerUsageError("clock-pairs.json requires ordered monotonic brackets and increasing realtime_ns")
        offsets.append((real - hi, real - lo))
        previous_hi, previous_real = hi, real
    if _timestamp(clocks[0], "hi_mono_ns") > min(starts) or _timestamp(clocks[-1], "lo_mono_ns") < max(ends):
        raise ProfilerUsageError("Record clock pairs on the streaming host before and after the requests")
    # Use the envelope of all measured offsets, rounding both edges inward.
    start = max(starts) + max(upper for _, upper in offsets)
    end = min(ends) + min(lower for lower, _ in offsets)
    if not 0 <= start < end <= _MAX_TIMESTAMP:
        raise ProfilerUsageError("No common streaming interval after clock uncertainty. Select one concurrent wave.")
    client = _client_window(requests, max(starts), min(ends))
    return RequestOverlap(start, end, len(requests), wave_tokens, request_hash, clock_hash, client)


def _clock_pair() -> dict[str, int]:
    lo = time.monotonic_ns()
    real = time.time_ns()
    return {"lo_mono_ns": lo, "realtime_ns": real, "hi_mono_ns": time.monotonic_ns()}


class ChunkRecorder(Protocol):
    """Record a token-bearing arrival with an optional exact count, never its contents."""

    def __call__(self, response_id: str, token_count: int | None = None) -> None: ...


@contextmanager
def record_decode_requests(
    directory: str | Path, *, expected_requests: int, ready: threading.Event | None = None,
) -> Iterator[ChunkRecorder]:
    """Call the yielded callback with a stable stream ID on each token-bearing chunk.

    Wrap one concurrent wave on the trace host. Join every client before leaving
    the context. By default only stream ordinals and first/last arrival times are exported.
    Supply the exact incremental token_count on every call to also record timed counts.
    An optional fresh event wakes a separate capture controller once each
    stream has delivered a chunk after the last client started streaming.
    """
    if type(expected_requests) is not int or expected_requests <= 0:
        raise ProfilerUsageError("expected_requests must be a positive integer")
    if ready is not None and ready.is_set():
        raise ProfilerUsageError("Provide a fresh unset event for each wave")
    root = Path(directory).expanduser()
    root.mkdir(parents=True, exist_ok=False)
    times: dict[str, tuple[int, int]] = {}
    chunks: dict[str, list[tuple[int, int]]] = {}
    chunk_bytes = 0
    streaming = 0
    all_started_ns = 0
    lock = threading.Lock()

    def on_chunk(response_id: str, token_count: int | None = None) -> None:
        nonlocal streaming, all_started_ns, chunk_bytes
        if not isinstance(response_id, str) or not response_id.strip():
            raise ProfilerUsageError("Provide a nonempty stream ID for each token-bearing chunk")
        if token_count is not None and (type(token_count) is not int or token_count <= 0):
            raise ProfilerUsageError("token_count must be the positive number of new tokens in this chunk")
        with lock:
            now = time.monotonic_ns()
            if response_id not in times and len(times) >= expected_requests:
                raise ProfilerUsageError("More streams than expected_requests")
            if times and bool(chunks) != (token_count is not None):
                raise ProfilerUsageError("Provide token_count for all chunks or omit it for the entire wave")
            if token_count is not None:
                chunk_bytes += len(str(now)) + len(str(token_count)) + 6
                if chunk_bytes > _MAX_TIMING_BYTES:
                    raise ProfilerUsageError("Timing records exceed the analysis budget. Record a smaller wave.")
                chunks.setdefault(response_id, []).append((now, token_count))
            first, previous = times.setdefault(response_id, (now, now))
            times[response_id] = (first, now)
            if ready is not None and len(times) == expected_requests and not ready.is_set():
                if not all_started_ns:
                    all_started_ns = now
                elif previous <= all_started_ns < now:
                    streaming += 1
                    if streaming == expected_requests:
                        ready.set()

    before = _clock_pair()
    yield on_chunk
    after = _clock_pair()
    if len(times) != expected_requests or any(first == last for first, last in times.values()):
        raise ProfilerUsageError("Each expected stream needs at least two distinct token arrival times")
    requests = [{"response_id": str(index), "first_ns": first, "last_ns": last,
                 **({"chunks": chunks[key]} if chunks else {})}
                for index, (key, (first, last)) in enumerate(times.items())]
    content = json.dumps(requests)
    if len(content) > _MAX_TIMING_BYTES:
        raise ProfilerUsageError("Timing records exceed the analysis budget. Record a smaller wave.")
    atomic_write_text(root / _CLOCKS, json.dumps([before, after]))
    atomic_write_text(root / _REQUESTS, content)
