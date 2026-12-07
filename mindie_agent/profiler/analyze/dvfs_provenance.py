# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve observed AICore clocks and graph modes from capture artifacts."""

from __future__ import annotations

import csv
import gzip
import json
import math
import re
import sqlite3
import statistics
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from mindie_agent.contracts.capture_evidence import (
    CaptureEvidence,
    CaptureModeProvenance,
    ClockSource,
    DvfsEvidence,
    ObservedClockSample,
    positive_clock_mhz,
)
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.profiler.sources._dfx_trace import record_degraded
from mindie_agent.profiler.sources.capture_bundle import (
    canonicalize_capture_mode as canonicalize_capture_mode,
)
from mindie_agent.profiler.sources.capture_bundle import (
    capture_meta_dvfs,
    capture_mode_from_metadata,
    open_capture_csv,
    read_capture_metadata,
)
from mindie_agent.profiler.sources.errors import ProfilerSchemaError

_TRACE_FILENAMES = frozenset({"trace_view.json", "trace_view.json.gz"})
_TRACE_CHUNK_BYTES = 1024 * 1024
_MAX_COUNTER_BYTES = 64 * 1024
_INPUT_TIMEOUT_S = 15.0
_MAX_REPORTED_SAMPLES = 64
_NS_PER_US = 1000
_JSON_DECODER = json.JSONDecoder()
_TRACE_COUNTER_NAME = re.compile(rb'"name"\s*:\s*"(?:AICORE_FREQ|AI Core Freq(?:\s+Die\s+[0-9]+)?)"')
_AI_CORE_FREQ = re.compile(r"AI Core Freq(?:\s+Die\s+([0-9]+))?")

_DB_READ_POLICY = SqlitePolicy(create=False, readonly=True)
_OTHER_CLOCK_TABLE = re.compile(r"(?:^|_)(?:cpu|aiv|hbm|ddr)_(?:freq|clock)", re.IGNORECASE)
_DB_TIMESTAMP_COLUMNS = ("timestampns", "startns", "tsns", "timestamp", "ts")
_DB_FREQ_COLUMNS = (
    "aicorefreqmhz", "aicorefrequencymhz", "aicoremhz", "aicorefreq", "aicorefrequency",
    "currentfreqmhz", "curfreqmhz", "frequencymhz", "freqmhz", "mhz", "cfreq",
    "currentfreq", "curfreq", "frequency", "freq",
)
_DB_DIE_COLUMNS = ("dieid", "die")

_AICORE_TIME = "aicore_time(us)"
_TOTAL_CYCLES = "aic_total_cycles"
_PIPE_COUNTERS = frozenset({_TOTAL_CYCLES, "aic_mac_time(us)", "aic_mte2_time(us)", "aiv_vec_time(us)"})
_TRACE_PREFILTER_TOKENS = (b"Freq", b"AICORE_FREQ")
_MAX_FREQ_SIDECAR_BYTES = 16 * 1024 * 1024


def _timestamp_ns(value: object, *, scale: int) -> int | None:
    if scale == 1 and type(value) is int:
        return max(0, value)
    if type(value) is not str and type(value) is not int and type(value) is not float:
        return None
    try:
        ns = float(value) * scale
    except (ValueError, OverflowError):
        record_degraded("dvfs_timestamp_invalid")
        return None
    return max(0, round(ns)) if math.isfinite(ns) else None


def _sample_from_event(event: object) -> ObservedClockSample | None:
    if not isinstance(event, dict):
        return None
    name = event.get("name")
    args = event.get("args")
    if not isinstance(name, str) or not isinstance(args, dict):
        return None
    match = _AI_CORE_FREQ.fullmatch(name)
    if match is None and name != "AICORE_FREQ":
        return None
    timestamp = _timestamp_ns(event.get("ts"), scale=_NS_PER_US)
    if timestamp is None:
        return None
    die = match[1] if match is not None else None
    try:
        die_id = int(die) if die is not None else None
    except ValueError:
        record_degraded("dvfs_trace_die_id_invalid")
        return None
    for key in ("MHz", "frequency_mhz", "AICORE_FREQ"):
        mhz = positive_clock_mhz(args.get(key))
        if mhz is not None:
            return ObservedClockSample(timestamp, mhz, die_id, "trace_aicore_freq")
    return None


def _decode_enclosing_event(window: bytes, match_start: int, match_end: int) -> tuple[int, dict[str, object]] | None:
    left_limit = max(0, match_start - _MAX_COUNTER_BYTES)
    right_limit = min(len(window), match_end + _MAX_COUNTER_BYTES)
    search_end = match_start
    while True:
        open_idx = window.rfind(b"{", left_limit, search_end)
        if open_idx < 0:
            return None
        candidate = window[open_idx:right_limit]
        text = candidate.decode("utf-8", errors="ignore")
        try:
            event, end_char = _JSON_DECODER.raw_decode(text)
        except (ValueError, RecursionError):
            search_end = open_idx
            continue
        if isinstance(event, dict) and open_idx + len(text[:end_char].encode("utf-8")) >= match_end:
            return open_idx, event
        search_end = open_idx


def _trace_samples(path: Path, max_bytes: int | None = None) -> Iterator[ObservedClockSample]:
    """Stream counter objects across the full trace (or bounded prefix when max_bytes is set)."""
    with (gzip.open(path, "rb") if path.suffix.lower() == ".gz" else path.open("rb")) as stream:
        deadline = Deadline.from_timeout(_INPUT_TIMEOUT_S)
        offset = 0
        tail = b""
        seen_starts: set[int] = set()
        while max_bytes is None or offset < max_bytes:
            if deadline.is_expired():
                raise TimeoutError(f"{path.name}: AICore frequency trace scan deadline exceeded")
            read_size = _TRACE_CHUNK_BYTES if max_bytes is None else min(_TRACE_CHUNK_BYTES, max_bytes - offset)
            chunk = stream.read(read_size)
            if not chunk:
                break
            window = tail + chunk
            window_offset = offset - len(tail)
            if any(token in window for token in _TRACE_PREFILTER_TOKENS):
                for hit in _TRACE_COUNTER_NAME.finditer(window):
                    decoded = _decode_enclosing_event(window, hit.start(), hit.end())
                    if decoded is None:
                        continue
                    open_idx, event = decoded
                    abs_start = window_offset + open_idx
                    if abs_start in seen_starts:
                        continue
                    seen_starts.add(abs_start)
                    sample = _sample_from_event(event)
                    if sample is not None:
                        yield sample
            offset += len(chunk)
            tail = window[-_MAX_COUNTER_BYTES:]


def _sql_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _find_column(columns: Mapping[str, str], aliases: Sequence[str]) -> str | None:
    return next((columns[name] for name in aliases if name in columns), None)


def _db_table_samples(conn: sqlite3.Connection, table: str) -> Iterator[ObservedClockSample]:
    columns = {
        re.sub(r"[^a-z0-9]", "", name.lower()): name
        for (name,) in conn.execute("SELECT name FROM pragma_table_info(?) ORDER BY cid", (table,))
    }
    timestamp = _find_column(columns, _DB_TIMESTAMP_COLUMNS)
    frequency = _find_column(columns, _DB_FREQ_COLUMNS)
    if frequency is None and table.casefold() == "aicore_freq":
        frequency = columns.get("value")
    if timestamp is None or frequency is None:
        return
    die = _find_column(columns, _DB_DIE_COLUMNS)
    die_expr = "NULL" if die is None else _sql_identifier(die)
    sql = (
        f"SELECT {_sql_identifier(timestamp)}, {_sql_identifier(frequency)}, {die_expr} "
        f"FROM {_sql_identifier(table)}"
    )
    for raw_ns, raw_mhz, raw_die in conn.execute(sql):
        ns = _timestamp_ns(raw_ns, scale=1)
        mhz = positive_clock_mhz(raw_mhz)
        die_id = raw_die if type(raw_die) is int and raw_die >= 0 else None
        if ns is not None and mhz is not None:
            yield ObservedClockSample(ns, mhz, die_id, "db_aicore_freq")


def _db_samples(path: Path) -> Iterator[ObservedClockSample]:
    conn = open_database(path, policy=_DB_READ_POLICY, deadline=Deadline.from_timeout(_INPUT_TIMEOUT_S))
    if conn is None:
        return
    with closing(conn):
        for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"):
            if not table.startswith("sqlite_") and _OTHER_CLOCK_TABLE.search(table) is None:
                yield from _db_table_samples(conn, table)


def _median_evidence(samples: list[ObservedClockSample], source: ClockSource) -> DvfsEvidence:
    median = statistics.median(sample.freq_mhz for sample in samples)
    if not math.isfinite(median):
        median = statistics.median(sample.freq_mhz / 2 for sample in samples) * 2
    rounded = round(median, 3)
    mhz = rounded if rounded > 0 else median
    samples.sort(key=lambda row: (row.timestamp_ns, -1 if row.die_id is None else row.die_id, row.freq_mhz))
    if len(samples) > _MAX_REPORTED_SAMPLES:
        samples = [
            samples[index * (len(samples) - 1) // (_MAX_REPORTED_SAMPLES - 1)]
            for index in range(_MAX_REPORTED_SAMPLES)
        ]
    return DvfsEvidence("observed", mhz, source, tuple(samples))


def _is_aicore_freq_sidecar(path: Path) -> bool:
    name = path.name.lower()
    return name.startswith("aicore_freq") and name.endswith((".json", ".json.gz"))


def _sidecar_record_sample(record: object) -> ObservedClockSample | None:
    if not isinstance(record, Mapping):
        return None
    if (event_sample := _sample_from_event(record)) is not None:
        return event_sample
    for freq_key in ("freq_mhz", "observed_aicore_freq_mhz", "MHz", "frequency_mhz", "freq", "AICORE_FREQ"):
        mhz = positive_clock_mhz(record.get(freq_key))
        if mhz is None:
            continue
        ts_ns = _timestamp_ns(record.get("timestamp_ns"), scale=1)
        if ts_ns is None:
            ts_ns = _timestamp_ns(record.get("timestampNs"), scale=1)
        if ts_ns is None:
            ts_ns = _timestamp_ns(record.get("ts"), scale=_NS_PER_US)
        if ts_ns is None:
            ts_ns = 0
        raw_die = record.get("die_id", record.get("dieId"))
        die_id = raw_die if type(raw_die) is int and raw_die >= 0 else None
        return ObservedClockSample(ts_ns, mhz, die_id, "trace_aicore_freq")
    return None


def _freq_sidecar_samples(path: Path, max_bytes: int | None = None) -> Iterator[ObservedClockSample]:
    """Read direct msprof ``aicore_freq*.json[.gz]`` sidecars without PMU inference."""
    if path.stat().st_size > _MAX_FREQ_SIDECAR_BYTES:
        yield from _trace_samples(path, max_bytes)
        return
    with (
        gzip.open(path, "rt", encoding="utf-8")
        if path.suffix.lower() == ".gz"
        else path.open("r", encoding="utf-8")
    ) as stream:
        payload = json.load(stream)
    records: Sequence[object]
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, Mapping):
        nested = next(
            (value for key in ("traceEvents", "samples", "data") if isinstance((value := payload.get(key)), list)),
            None,
        )
        records = nested if nested is not None else (payload,)
    else:
        return
    for record in records:
        sample = _sidecar_record_sample(record)
        if sample is not None:
            yield sample


def _discover_trace_and_freq_paths(root: Path) -> list[Path]:
    sidecars = sorted(path for path in root.rglob("aicore_freq*.json*") if _is_aicore_freq_sidecar(path))
    traces = sorted(path for path in root.rglob("trace_view.json*") if path.name in _TRACE_FILENAMES)
    return [*sidecars, *traces]


def extract_dvfs_evidence(
    root: Path,
    *,
    evidence: CaptureEvidence | None = None,
    trace_paths: Sequence[Path] = (),
    db_paths: Sequence[Path] = (),
    max_trace_bytes: int | None = None,
) -> DvfsEvidence:
    """Resolve observed MHz strictly from runtime telemetry: freq sidecars/traces, DB, and capture metadata."""
    if max_trace_bytes is not None and max_trace_bytes < 0:
        raise ValueError("max_trace_bytes must be non-negative")
    if max_trace_bytes is None or max_trace_bytes > 0:
        discovered = list(trace_paths) if trace_paths else _discover_trace_and_freq_paths(root)
        sidecar_paths = [path for path in discovered if _is_aicore_freq_sidecar(path)]
        regular_trace_paths = [path for path in discovered if not _is_aicore_freq_sidecar(path)]
        sidecar_samples: list[ObservedClockSample] = []
        for path in sidecar_paths:
            if not path.is_file():
                continue
            try:
                sidecar_samples.extend(_freq_sidecar_samples(path, max_trace_bytes))
            except TimeoutError:
                raise
            except (OSError, ValueError) as exc:
                record_degraded("dvfs_trace_unreadable", f"{path.name}: {exc}")
        if sidecar_samples:
            return _median_evidence(sidecar_samples, "trace_aicore_freq")
        trace_samples: list[ObservedClockSample] = []
        for path in regular_trace_paths:
            if not path.is_file():
                continue
            try:
                trace_samples.extend(_trace_samples(path, max_trace_bytes))
            except TimeoutError:
                raise
            except (OSError, ValueError) as exc:
                record_degraded("dvfs_trace_unreadable", f"{path.name}: {exc}")
        if trace_samples:
            return _median_evidence(trace_samples, "trace_aicore_freq")

    db_samples: list[ObservedClockSample] = []
    for path in db_paths:
        if not path.is_file():
            continue
        try:
            db_samples.extend(_db_samples(path))
        except TimeoutError:
            raise
        except (OSError, sqlite3.Error, ValueError) as exc:
            record_degraded("dvfs_db_unreadable", f"{path.name}: {exc}")
    if db_samples:
        return _median_evidence(db_samples, "db_aicore_freq")

    if evidence is not None:
        if evidence.dvfs is not None and evidence.dvfs.status == "observed":
            return evidence.dvfs
        mhz = positive_clock_mhz(evidence.clock_mhz)
        if mhz is not None:
            return DvfsEvidence(
                "observed", mhz, "capture_meta", (ObservedClockSample(0, mhz, source="capture_meta"),),
            )
    try:
        if (metadata := capture_meta_dvfs(read_capture_metadata(root))) is not None:
            return metadata
    except TimeoutError:
        raise
    except (OSError, ProfilerSchemaError, ValueError) as exc:
        record_degraded("dvfs_capture_meta_unreadable", str(exc))

    return DvfsEvidence("unobserved", unobserved_reason="no_aicore_freq_evidence")


def extract_capture_mode_provenance(
    root: Path,
    *,
    evidence: CaptureEvidence | None = None,
    capture_meta: Mapping[str, object] | None = None,
) -> CaptureModeProvenance:
    """Resolve the canonical mode while retaining the saved spelling and source."""
    declared_mode = evidence.capture_mode if evidence is not None else None
    if declared_mode is not None and declared_mode.canonical_mode != "unobserved":
        return declared_mode
    mode = CaptureModeProvenance("unobserved")
    try:
        raw_meta = read_capture_metadata(root) if capture_meta is None else capture_meta
        mode = capture_mode_from_metadata(raw_meta)
    except TimeoutError:
        raise
    except (OSError, ProfilerSchemaError, ValueError) as exc:
        record_degraded("capture_mode_meta_unreadable", str(exc))
    if mode.canonical_mode != "unobserved" or mode.raw_mode is not None:
        return mode
    if declared_mode is not None:
        return declared_mode
    if evidence is not None and evidence.launch is not None:
        raw = evidence.launch.graph_mode
        canonical = canonicalize_capture_mode(raw)
        if canonical is not None:
            return CaptureModeProvenance(canonical, raw, "launch.graph_mode")
    return mode


def detect_pipe_utilization_present(csv_paths: Sequence[Path]) -> bool:
    """Check capture CSV headers for PipeUtilization PMU fields."""
    for path in csv_paths:
        if not path.is_file():
            continue
        try:
            with open_capture_csv(path) as stream:
                header = next(csv.reader(stream), ())
        except TimeoutError:
            raise
        except (OSError, ValueError, csv.Error) as exc:
            record_degraded("pipe_utilization_csv_unreadable", f"{path.name}: {exc}")
            continue
        if _AICORE_TIME in header and not _PIPE_COUNTERS.isdisjoint(header):
            return True
    return False


def dvfs_to_dict(dvfs: DvfsEvidence) -> dict[str, object]:
    return {
        "status": dvfs.status,
        "observed_aicore_freq_mhz": dvfs.observed_aicore_freq_mhz,
        "source": dvfs.source,
        "samples": [asdict(sample) for sample in dvfs.samples],
        "unobserved_reason": dvfs.unobserved_reason,
    }


def capture_mode_to_dict(mode: CaptureModeProvenance) -> dict[str, object]:
    return asdict(mode)
