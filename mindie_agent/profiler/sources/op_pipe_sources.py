# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read-only, bounded decoders for ``mindie profiler op-pipe`` input artifacts.

[Role] Decode BIU SQLite tables, ``msprof`` timelines, 24B/32B CycleRing records,
  ``.npu-rep`` directories, and versioned ``npu-compute`` provenance sidecars.
[Invariants] SQLite reads use ``core.sqlite.open_database`` read-only snapshots
  with bounded row caps; 24B and 32B CycleRing formats never cross-decode; ``NA``
  stays ``unobserved``/``not_applicable`` (never 0.0); ``except TimeoutError: raise``
  precedes every ``except OSError:``.
[Timeouts & Locks] Bounded file reads (<=64 KiB metadata / bounded CSVs) and
  read-only SQLite snapshot queries; zero persistent file locks.
[Side-Effect Policy] Read-only except explicit ``write_npu_compute_provenance``
  atomic sidecar writes requested by ``collect_npu_compute``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import closing
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from struct import Struct

from mindie_agent.contracts.codec import load_json
from mindie_agent.contracts.errors import CodecError
from mindie_agent.contracts.kernel import (
    CANONICAL_SKU_ALIASES,
    CANONICAL_SKU_PROFILES,
    BiuStart,
    Lane,
)
from mindie_agent.contracts.op_pipe import (
    CYCLE_TIMER_24B_META_SCHEMA,
    NPU_COMPUTE_PROVENANCE_SCHEMA,
    CycleTimer24BKind,
    CycleTimer24BMeta,
    CycleTimer24BRecord,
    MetricValue,
    NpuRepProvenance,
    NpuRepSubResult,
    metric_from_number,
    metric_not_applicable,
    metric_unobserved,
)
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.sqlite import open_database, readonly_snapshot_policy

from ._host_exec import which_native
from .errors import ProfilerQueryError, ProfilerSchemaError, ProfilerUsageError
from .sources_trace_stream import iter_trace_events

DEFAULT_MAX_BIU_ROWS = 1_000_000
DEFAULT_MAX_TRACE_ROWS = 5_000_000
DEFAULT_MAX_JSON_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_WIRE_BYTES = 128 * 1024 * 1024
DEFAULT_MAX_CSV_ROWS_PER_SECTION = 200_000
DEFAULT_UNPACK_TIMEOUT_S = 120.0
DEFAULT_TRACE_TIMEOUT_S = 60.0
NS_PER_US = 1000
PERCENT_DENOMINATOR = 100.0
UINT16_LIMIT = 1 << 16
UINT32_LIMIT = 1 << 32
UINT64_LIMIT = 1 << 64

CYCLE_TIMER_24B_STRUCT = Struct("<QQHHI")
CYCLE_TIMER_24B_RECORD_BYTES = CYCLE_TIMER_24B_STRUCT.size
MCR1_MAGIC = b"MCR1"
MAX_CYCLE_24B_RECORDS = 1_000_000

_CYCLE_24B_KINDS: tuple[CycleTimer24BKind, ...] = ("work", "wait", "async")
_CYCLE_24B_REQUIRED_KEYS = frozenset({"start_tick", "end_tick", "phase_id", "kind_id", "lane_id"})
_MCR1_ONLY_KEYS = frozenset({"token", "sequence", "lanes", "layout", "coverage_scope", "mode", "capacity"})
_PREFERRED_BIU_TABLES = ("BiuInstrStatus", "biu_instr_status", "BiuPerf", "biu_perf")
_STRICT_BIU_COLUMNS = ("group_id", "core_type", "block_id", "instruction", "timestamp", "duration", "checkpoint_info")
_BIU_THREAD_RE = re.compile(r"Group(\d+)-(aic|aiv0|aiv1)")
_NPU_COMPUTE_UNPACKED_RE = re.compile(r"npu-compute:\s*unpacked=\s*(\S+)")
_NA_TOKENS = frozenset({"", "na", "n/a", "nan", "none", "null", "-"})
_KNOWN_NPU_SECTIONS = frozenset(
    {
        "ArithmeticUtilization",
        "Communication",
        "L2Cache",
        "Memory",
        "MemoryL0",
        "MemoryUB",
        "Occupancy",
        "Pipeline",
        "PipeUtilization",
        "PmSampling",
        "ResourceConflictRatio",
        "Roofline",
        "SourceCounter",
        "OpBasicInfo",
    }
)
_SUBRESULT_ID_FIELDS = frozenset(
    {
        "block_id",
        "block id",
        "sub_block_id",
        "subblock_id",
        "sub block id",
        "core_type",
        "core type",
        "kernel_name",
        "kernel name",
        "op name",
        "device_id",
        "device id",
        "call_index",
        "call_id",
    }
)


class CycleFormatMismatchError(ProfilerSchemaError, ValueError):
    """Raised when 24B ``cycle_timer.hpp`` and 32B ``MCR1`` formats are confused or ambiguous."""


@dataclass(frozen=True, slots=True)
class BiuRawTable:
    """Bounded read-only extraction of a BIU SQLite table."""

    table_name: str
    columns: tuple[str, ...]
    pipe_col: str
    dur_col: str
    ts_col: str | None
    core_col: str | None
    group_col: str | None
    block_col: str | None
    checkpoint_col: str | None
    rows: tuple[tuple[object, ...], ...]


def _quote_ident(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _pick_column(columns_lower: Mapping[str, str], candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        if candidate in columns_lower:
            return columns_lower[candidate]
    return None


def read_bounded_bytes(path: Path, *, max_bytes: int = DEFAULT_MAX_WIRE_BYTES) -> bytes:
    """Read a bounded regular file without loading unbounded payloads into memory."""
    if not path.is_file():
        raise FileNotFoundError(f"artifact not found: {path}")
    try:
        with path.open("rb") as handle:
            data = handle.read(max_bytes + 1)
    except TimeoutError:
        raise
    except OSError as exc:
        raise ProfilerQueryError(f"failed reading {path}: {exc}") from exc
    if len(data) > max_bytes:
        raise ProfilerQueryError(f"artifact {path} exceeds bounded read limit of {max_bytes} bytes")
    return data


def read_biu_db_table(
    db_path: Path,
    *,
    max_rows: int = DEFAULT_MAX_BIU_ROWS,
    strict_schema: bool = False,
) -> BiuRawTable:
    """Read BIU rows from a SQLite snapshot with fail-closed row cap enforcement."""
    if max_rows <= 0:
        raise ProfilerUsageError(f"max_rows must be positive, got {max_rows}")
    if not db_path.is_file():
        raise FileNotFoundError(f"biu_perf.db not found: {db_path}")

    try:
        conn = open_database(db_path, policy=readonly_snapshot_policy(db_path))
        if conn is None:
            raise FileNotFoundError(f"biu_perf.db not found: {db_path}")
        with closing(conn):
            tables = [
                str(row[0])
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            ]
            target_table = ""
            if strict_schema:
                if "BiuInstrStatus" in tables:
                    target_table = "BiuInstrStatus"
            else:
                for preferred in _PREFERRED_BIU_TABLES:
                    for table in tables:
                        if table.lower() == preferred.lower():
                            target_table = table
                            break
                    if target_table:
                        break
            if not target_table:
                raise ProfilerSchemaError(
                    f"missing_table: BiuInstrStatus table not found in {db_path} (available tables: {tables})"
                )

            columns = tuple(str(row[1]) for row in conn.execute(f"PRAGMA table_info({_quote_ident(target_table)})"))
            if not columns:
                raise ProfilerSchemaError(f"unsupported_schema: table {target_table} has no columns")
            if strict_schema and columns != _STRICT_BIU_COLUMNS:
                raise ProfilerSchemaError(
                    f"unsupported_schema: strict BIU expects columns {_STRICT_BIU_COLUMNS}, got {columns}"
                )

            columns_lower = {col.lower(): col for col in columns}
            pipe_col = _pick_column(columns_lower, ("instruction", "pipe", "pipe_name", "instr_type", "unit"))
            dur_col = _pick_column(columns_lower, ("duration", "duration_ticks", "cycles", "active_cycles"))
            ts_col = _pick_column(columns_lower, ("timestamp", "start_time", "start_tick", "time_stamp"))
            core_col = _pick_column(columns_lower, ("core_type", "core"))
            group_col = _pick_column(columns_lower, ("group_id", "group"))
            block_col = _pick_column(columns_lower, ("block_id", "core_id", "lane_id", "subcore_id", "block"))
            checkpoint_col = _pick_column(columns_lower, ("checkpoint_info", "checkpoint"))

            if pipe_col is None or dur_col is None:
                raise ProfilerSchemaError(
                    f"unsupported_schema: table {target_table} lacks required pipe/duration columns: {columns}"
                )

            select_exprs = [
                _quote_ident(pipe_col),
                _quote_ident(dur_col),
                _quote_ident(ts_col) if ts_col is not None else "NULL",
                _quote_ident(core_col) if core_col is not None else "NULL",
                _quote_ident(group_col) if group_col is not None else "NULL",
                _quote_ident(block_col) if block_col is not None else "NULL",
                _quote_ident(checkpoint_col) if checkpoint_col is not None else "NULL",
            ]
            sql = f"SELECT {', '.join(select_exprs)} FROM {_quote_ident(target_table)} ORDER BY rowid LIMIT ?"
            fetched = conn.execute(sql, (max_rows + 1,)).fetchall()
    except TimeoutError:
        raise
    except (OSError, sqlite3.DatabaseError) as exc:
        raise ProfilerQueryError(f"db_error: failed to read SQLite database {db_path}: {exc}") from exc

    if len(fetched) > max_rows:
        raise ProfilerQueryError(
            f"row_limit_exceeded: table {target_table} in {db_path} exceeds max_rows={max_rows}; "
            "narrow window or increase --max-rows explicitly"
        )

    return BiuRawTable(
        table_name=target_table,
        columns=columns,
        pipe_col=pipe_col,
        dur_col=dur_col,
        ts_col=ts_col,
        core_col=core_col,
        group_col=group_col,
        block_col=block_col,
        checkpoint_col=checkpoint_col,
        rows=tuple(tuple(row) for row in fetched),
    )


def iter_biu_timeline_starts(
    trace_path: Path,
    device: int,
    *,
    max_rows: int = DEFAULT_MAX_TRACE_ROWS,
    timeout_s: float = DEFAULT_TRACE_TIMEOUT_S,
) -> Iterator[BiuStart]:
    """Stream the CANN Biu Perf process from ``msprof_*.json`` with exact Decimal nanosecond timestamps."""
    processes: set[int] = set()
    selected: set[int] = set()
    threads: dict[int, Lane] = {}
    for row in iter_trace_events(
        trace_path,
        max_rows=max_rows,
        max_value_bytes=DEFAULT_MAX_JSON_BYTES,
        timeout_s=timeout_s,
    ):
        if "pid" not in row or "ph" not in row or "name" not in row:
            continue
        pid, phase, name = row["pid"], row["ph"], row["name"]
        args = row.get("args")
        if not isinstance(args, Mapping):
            if pid in selected and phase == "X":
                raise ProfilerSchemaError("BIU event missing args mapping")
            continue
        if phase == "M" and name == "process_name" and args.get("name") == "Biu Perf":
            processes.add(pid)
        if pid not in processes:
            continue
        if phase == "M" and name == "process_labels":
            if args.get("labels") == f"NPU {device}":
                selected.add(pid)
                if len(selected) > 1:
                    raise ProfilerSchemaError("ambiguous Biu Perf processes for device")
            continue
        if pid not in selected:
            continue
        tid = row["tid"]
        if phase == "M" and name == "thread_name":
            if "name" not in args or not isinstance(args["name"], str):
                raise ProfilerSchemaError("BIU thread_name metadata missing string name")
            lane_match = _BIU_THREAD_RE.fullmatch(args["name"])
            if not lane_match or tid in threads:
                raise ProfilerSchemaError("unknown or ambiguous BIU thread")
            threads[tid] = Lane(int(lane_match.group(1)), lane_match.group(2))
        elif phase == "X":
            if tid not in threads:
                raise ProfilerSchemaError("BIU event references unregistered thread")
            channel = threads[tid]
            if args.get("Core Type") != channel.core or type(args.get("Block Id")) is not int:
                raise ProfilerSchemaError("BIU lane or block differs from thread declaration")
            try:
                timestamp = Decimal(str(row["ts"])) * NS_PER_US
            except (InvalidOperation, ValueError, KeyError) as exc:
                raise ProfilerSchemaError(f"invalid BIU timestamp: {exc}") from exc
            if (
                not timestamp.is_finite()
                or timestamp != timestamp.to_integral_value()
                or not 0 <= timestamp < UINT64_LIMIT
            ):
                raise ProfilerSchemaError("invalid BIU timestamp bounds or fractional nanoseconds")
            raw_ckpt = args.get("Checkpoint Info")
            checkpoint = int(raw_ckpt) if type(raw_ckpt) is int else None
            yield BiuStart(channel, int(args["Block Id"]), str(name), int(timestamp), checkpoint=checkpoint)


def _strict_uint(value: object, name: str, limit: int = UINT64_LIMIT) -> int:
    if type(value) is not int or not 0 <= value < limit:
        raise CycleFormatMismatchError(f"{name} must be an unsigned integer below {limit}, got {value!r}")
    return value


def decode_cycle_timer_24b_meta(source: Path | Mapping[str, object]) -> CycleTimer24BMeta:
    """Decode and validate ``mindie-cycle-timer-meta/1`` sidecar metadata for 24B cycle-timer buffers."""
    if isinstance(source, Path):
        raw = read_bounded_bytes(source, max_bytes=DEFAULT_MAX_JSON_BYTES)
        try:
            doc = load_json(raw, max_bytes=DEFAULT_MAX_JSON_BYTES)
        except CodecError as exc:
            raise CycleFormatMismatchError(f"invalid cycle-timer sidecar JSON: {exc.code}") from exc
    else:
        doc = source

    if not isinstance(doc, Mapping):
        raise CycleFormatMismatchError("cycle-timer sidecar metadata must be a JSON object")
    schema = doc.get("schema")
    if schema != CYCLE_TIMER_24B_META_SCHEMA:
        raise CycleFormatMismatchError(
            f"cycle-timer sidecar schema must be {CYCLE_TIMER_24B_META_SCHEMA!r}, got {schema!r}"
        )

    cycle_hz = _strict_uint(doc.get("cycle_hz"), "cycle_hz", UINT64_LIMIT)
    if cycle_hz <= 0:
        raise CycleFormatMismatchError("cycle_hz must be strictly positive")
    rank = _strict_uint(doc.get("rank"), "rank", UINT32_LIMIT)
    launch_id = _strict_uint(doc.get("launch_id"), "launch_id", UINT32_LIMIT)
    records_per_lane = _strict_uint(doc.get("records_per_lane"), "records_per_lane", UINT32_LIMIT)
    if records_per_lane <= 0:
        raise CycleFormatMismatchError("records_per_lane must be strictly positive")

    raw_lanes = doc.get("expected_lanes")
    if not isinstance(raw_lanes, list) or not raw_lanes:
        raise CycleFormatMismatchError("expected_lanes must be a non-empty list of lane IDs")
    expected_lanes = tuple(_strict_uint(item, "expected_lanes[]", UINT32_LIMIT) for item in raw_lanes)
    if len(set(expected_lanes)) != len(expected_lanes):
        raise CycleFormatMismatchError("expected_lanes contains duplicate lane IDs")

    def _parse_lane_counts(field: str) -> tuple[tuple[int, int], ...]:
        raw_map = doc.get(field)
        if raw_map is None:
            return ()
        if not isinstance(raw_map, Mapping):
            raise CycleFormatMismatchError(f"{field} must be a mapping of lane_id -> count")
        pairs: list[tuple[int, int]] = []
        for k, v in raw_map.items():
            try:
                lane = int(str(k))
            except ValueError as exc:
                raise CycleFormatMismatchError(f"{field} key {k!r} is not an integer lane ID") from exc
            _strict_uint(lane, f"{field}.lane", UINT32_LIMIT)
            cnt = _strict_uint(v, f"{field}[{lane}]", UINT32_LIMIT)
            pairs.append((lane, cnt))
        pairs.sort(key=lambda item: item[0])
        return tuple(pairs)

    valid_counts = _parse_lane_counts("valid_counts_by_lane")
    dropped_counts = _parse_lane_counts("dropped_counts_by_lane")

    phase_names: list[tuple[int, str]] = []
    raw_phase_names = doc.get("phase_names")
    if raw_phase_names is not None:
        if not isinstance(raw_phase_names, Mapping):
            raise CycleFormatMismatchError("phase_names must be a mapping of phase_id -> name")
        for k, v in raw_phase_names.items():
            try:
                pid = int(str(k))
            except ValueError as exc:
                raise CycleFormatMismatchError(f"phase_names key {k!r} is not an integer") from exc
            _strict_uint(pid, "phase_names.key", UINT16_LIMIT)
            if not isinstance(v, str) or not v.strip():
                raise CycleFormatMismatchError(f"phase_names[{pid}] must be a non-empty string")
            phase_names.append((pid, v.strip()))
        phase_names.sort(key=lambda item: item[0])

    return CycleTimer24BMeta(
        schema=CYCLE_TIMER_24B_META_SCHEMA,
        cycle_hz=cycle_hz,
        rank=rank,
        launch_id=launch_id,
        records_per_lane=records_per_lane,
        expected_lanes=expected_lanes,
        valid_counts_by_lane=valid_counts,
        dropped_counts_by_lane=dropped_counts,
        phase_names=tuple(phase_names),
    )


def decode_cycle_timer_24b_binary(
    raw: bytes,
    *,
    meta: CycleTimer24BMeta | None = None,
) -> tuple[CycleTimer24BRecord, ...]:
    """Strictly decode a 24-byte ``cycle_timer.hpp`` binary buffer (rejecting 32B MCR1)."""
    if not raw:
        raise CycleFormatMismatchError("empty 24B cycle_timer buffer")
    if len(raw) > DEFAULT_MAX_WIRE_BYTES:
        raise CycleFormatMismatchError("24B cycle_timer buffer exceeds bounded wire limit")
    if raw[: len(MCR1_MAGIC)] == MCR1_MAGIC:
        raise CycleFormatMismatchError(
            "format_mismatch: input starts with 32B 'MCR1' header; decode with --cycle-format mcr1_32b, not timer_24b"
        )
    if len(raw) % CYCLE_TIMER_24B_RECORD_BYTES != 0:
        raise CycleFormatMismatchError(
            f"format_mismatch: buffer size {len(raw)} is not a multiple of 24B CycleRingRecord "
            f"(32B MCR1 or truncated payload)"
        )

    slot_count = len(raw) // CYCLE_TIMER_24B_RECORD_BYTES
    if slot_count > MAX_CYCLE_24B_RECORDS:
        raise CycleFormatMismatchError(f"24B cycle_timer record budget exceeded ({slot_count} > {MAX_CYCLE_24B_RECORDS})")

    valid_counts_map = dict(meta.valid_counts_by_lane) if meta is not None else {}
    expected_lane_set = set(meta.expected_lanes) if meta is not None else None

    records: list[CycleTimer24BRecord] = []
    if meta is not None and valid_counts_map:
        max_lane_index = max(max(meta.expected_lanes), max(valid_counts_map))
        required_slots = (max_lane_index + 1) * meta.records_per_lane
        if slot_count < required_slots:
            raise CycleFormatMismatchError(
                f"24B cycle_timer buffer has {slot_count} slots but sidecar requires at least {required_slots}"
            )
        for lane in sorted(valid_counts_map):
            valid_count = valid_counts_map[lane]
            if valid_count > meta.records_per_lane:
                raise CycleFormatMismatchError(
                    f"lane {lane} valid_count={valid_count} exceeds records_per_lane={meta.records_per_lane}"
                )
            base_slot = lane * meta.records_per_lane
            for idx in range(valid_count):
                offset = (base_slot + idx) * CYCLE_TIMER_24B_RECORD_BYTES
                start_tick, end_tick, phase_id, kind_id, rec_lane = CYCLE_TIMER_24B_STRUCT.unpack_from(raw, offset)
                if kind_id >= len(_CYCLE_24B_KINDS):
                    raise CycleFormatMismatchError(
                        f"format_mismatch: invalid 24B kind_id={kind_id} at lane {lane} slot {idx} "
                        "(expected 0=WORK, 1=WAIT, 2=ASYNC)"
                    )
                if end_tick < start_tick:
                    raise CycleFormatMismatchError(
                        f"format_mismatch: backwards ticks {start_tick} > {end_tick} at lane {lane} slot {idx}"
                    )
                if rec_lane != lane:
                    raise CycleFormatMismatchError(
                        f"format_mismatch: record lane_id={rec_lane} disagrees with lane region {lane} at slot {idx}"
                    )
                records.append(
                    CycleTimer24BRecord(
                        start_tick=start_tick,
                        end_tick=end_tick,
                        phase_id=phase_id,
                        kind=_CYCLE_24B_KINDS[kind_id],
                        lane_id=rec_lane,
                    )
                )
        return tuple(records)

    for idx in range(slot_count):
        offset = idx * CYCLE_TIMER_24B_RECORD_BYTES
        start_tick, end_tick, phase_id, kind_id, rec_lane = CYCLE_TIMER_24B_STRUCT.unpack_from(raw, offset)
        if start_tick == 0 and end_tick == 0 and phase_id == 0 and kind_id == 0 and rec_lane == 0:
            # Unused zero-initialized slot in a fixed-stride ring.
            continue
        if kind_id >= len(_CYCLE_24B_KINDS):
            raise CycleFormatMismatchError(
                f"format_mismatch: invalid 24B kind_id={kind_id} at record {idx} "
                "(expected 0=WORK, 1=WAIT, 2=ASYNC; possible 32B record misinterpretation)"
            )
        if end_tick < start_tick:
            raise CycleFormatMismatchError(
                f"format_mismatch: backwards ticks {start_tick} > {end_tick} at record {idx} "
                "(possible 32B record misinterpretation)"
            )
        if expected_lane_set is not None and rec_lane not in expected_lane_set:
            raise CycleFormatMismatchError(
                f"format_mismatch: record lane_id={rec_lane} outside declared expected_lanes"
            )
        records.append(
            CycleTimer24BRecord(
                start_tick=start_tick,
                end_tick=end_tick,
                phase_id=phase_id,
                kind=_CYCLE_24B_KINDS[kind_id],
                lane_id=rec_lane,
            )
        )
    if not records:
        raise CycleFormatMismatchError("24B cycle_timer buffer contains zero non-empty records")
    return tuple(records)


def decode_cycle_timer_24b_json(doc: object) -> tuple[tuple[CycleTimer24BRecord, ...], CycleTimer24BMeta | None]:
    """Strictly decode a 24B ``cycle_timer.hpp`` JSON payload, rejecting 32B MCR1 schemas."""
    meta: CycleTimer24BMeta | None = None
    if isinstance(doc, Mapping):
        if doc.get("schema") == "mindie-cycle-ring/1" or _MCR1_ONLY_KEYS.intersection(doc.keys()):
            raise CycleFormatMismatchError(
                "format_mismatch: JSON payload has 32B mindie-cycle-ring/1 schema/keys; "
                "decode with --cycle-format mcr1_32b, not timer_24b"
            )
        fmt = doc.get("format")
        if fmt is not None and fmt != "timer_24b":
            raise CycleFormatMismatchError(f"format_mismatch: expected format='timer_24b', got {fmt!r}")
        if "meta" in doc and doc["meta"] is not None:
            if not isinstance(doc["meta"], Mapping):
                raise CycleFormatMismatchError("timer_24b JSON 'meta' must be a JSON object")
            meta = decode_cycle_timer_24b_meta(doc["meta"])
        raw_records = doc.get("records")
        if not isinstance(raw_records, list):
            raise CycleFormatMismatchError("timer_24b JSON object must contain a 'records' list")
    elif isinstance(doc, list):
        raw_records = doc
    else:
        raise CycleFormatMismatchError("timer_24b JSON payload must be a list of records or object with 'records'")

    if not raw_records:
        raise CycleFormatMismatchError("timer_24b JSON contains zero records")
    if len(raw_records) > MAX_CYCLE_24B_RECORDS:
        raise CycleFormatMismatchError("timer_24b JSON record budget exceeded")

    records: list[CycleTimer24BRecord] = []
    for idx, row in enumerate(raw_records):
        if not isinstance(row, Mapping):
            raise CycleFormatMismatchError(f"timer_24b record[{idx}] must be a JSON object")
        row_keys = set(row.keys())
        if row_keys & {"token", "sequence", "kind"}:
            raise CycleFormatMismatchError(
                f"format_mismatch: record[{idx}] contains 32B MCR1 fields ({sorted(row_keys & {'token', 'sequence', 'kind'})})"
            )
        if row_keys != _CYCLE_24B_REQUIRED_KEYS:
            raise CycleFormatMismatchError(
                f"format_mismatch: record[{idx}] keys {sorted(row_keys)} != expected {sorted(_CYCLE_24B_REQUIRED_KEYS)}"
            )
        start_tick = _strict_uint(row["start_tick"], f"records[{idx}].start_tick", UINT64_LIMIT)
        end_tick = _strict_uint(row["end_tick"], f"records[{idx}].end_tick", UINT64_LIMIT)
        if end_tick < start_tick:
            raise CycleFormatMismatchError(f"records[{idx}] has backwards ticks: {start_tick} > {end_tick}")
        phase_id = _strict_uint(row["phase_id"], f"records[{idx}].phase_id", UINT16_LIMIT)
        kind_id = _strict_uint(row["kind_id"], f"records[{idx}].kind_id", len(_CYCLE_24B_KINDS))
        rec_lane = _strict_uint(row["lane_id"], f"records[{idx}].lane_id", UINT32_LIMIT)
        records.append(
            CycleTimer24BRecord(
                start_tick=start_tick,
                end_tick=end_tick,
                phase_id=phase_id,
                kind=_CYCLE_24B_KINDS[kind_id],
                lane_id=rec_lane,
            )
        )
    return tuple(records), meta


_CANN_DIR_VERSION_RE = re.compile(r"(?:^|/)cann-([0-9][A-Za-z0-9._-]+)(?:/|$)")
_INSTALL_INFO_VERSION_RE = re.compile(r"^\s*version\s*=\s*([0-9][A-Za-z0-9._-]+)\s*$", re.MULTILINE)
_CHIP_SKU_TOKEN_RE = re.compile(r"\b(Ascend(?:950DT_9582|910_9362|910_9382|910B\d*|950[A-Za-z0-9_]*))\b")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _version_from_cann_root(root: Path) -> str | None:
    for rel in (
        "aarch64-linux/ascend_toolkit_install.info",
        "x86_64-linux/ascend_toolkit_install.info",
        "ascend_toolkit_install.info",
        "version.cfg",
        "runtime/version.info",
    ):
        cand = root / rel
        if not cand.is_file():
            continue
        try:
            text = read_bounded_bytes(cand, max_bytes=64 * 1024).decode("utf-8", errors="replace")
        except TimeoutError:
            raise
        except (OSError, ProfilerQueryError) as exc:
            record_degraded("npu_compute_version_probe_failed", f"{cand.name}: {type(exc).__name__}")
            continue
        match = _INSTALL_INFO_VERSION_RE.search(text)
        if match:
            return match.group(1).strip()
    dir_match = _CANN_DIR_VERSION_RE.search(root.as_posix())
    if dir_match:
        return dir_match.group(1).strip()
    return None


def detect_npu_compute_version(binary_path: Path | None = None) -> str:
    """Resolve CANN-backed ``npu-compute`` version from install metadata without unsupported ``--version``."""
    candidates: list[Path] = []
    if binary_path is not None:
        resolved = binary_path.resolve()
        candidates.extend(tuple(resolved.parents)[:4])
        candidates.extend(tuple(binary_path.parents)[:4])
    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        if env_key in os.environ and os.environ[env_key].strip():
            candidates.append(Path(os.environ[env_key].strip()).resolve())
    seen: set[Path] = set()
    for root in candidates:
        if root in seen or root == root.parent:
            continue
        seen.add(root)
        ver = _version_from_cann_root(root)
        if ver:
            return f"npu-compute/cann-{ver}"
    return "npu-compute/unknown"


def extract_hardware_product_and_sku(
    hw_info: tuple[tuple[str, str], ...],
) -> tuple[str | None, str | None]:
    """Extract raw hardware product label and canonical SKU (when recognized) from ``HardwareInfo.jsonl``."""
    raw_product: str | None = None
    arch_info: str | None = None
    for key, val in hw_info:
        k_low = key.strip().lower()
        cleaned = val.strip()
        if not cleaned:
            continue
        if k_low in {"chip info", "chip_info", "product", "soc_name", "soc name", "device_name", "chip"}:
            raw_product = cleaned
            break
        if k_low in {"arch info", "arch_info", "arch"} and arch_info is None:
            arch_info = cleaned

    if raw_product is None and arch_info is not None:
        raw_product = f"arch-{arch_info}"

    detected_sku: str | None = None
    if raw_product is not None:
        sku_match = _CHIP_SKU_TOKEN_RE.search(raw_product)
        candidate = sku_match.group(1) if sku_match is not None else raw_product.split()[0]
        if candidate in CANONICAL_SKU_PROFILES:
            detected_sku = candidate
        else:
            alias_hit = CANONICAL_SKU_ALIASES.get(candidate.lower())
            if alias_hit in CANONICAL_SKU_PROFILES:
                detected_sku = alias_hit
    return raw_product, detected_sku


def compute_file_sha256(path: Path, *, max_bytes: int = DEFAULT_MAX_WIRE_BYTES) -> str:
    """Compute SHA-256 digest of a bounded regular file."""
    return hashlib.sha256(read_bounded_bytes(path, max_bytes=max_bytes)).hexdigest()


def provenance_sidecar_path(artifact_path: Path) -> Path:
    """Canonical anti-stale sidecar path for a ``.npu-rep`` file or unpacked directory."""
    if artifact_path.is_dir():
        return artifact_path / "provenance.json"
    return Path(f"{artifact_path}.provenance.json")


def write_npu_compute_provenance(path: Path, prov: NpuRepProvenance) -> None:
    """Atomically write ``mindie-npu-compute-provenance/1`` sidecar metadata."""
    payload = asdict(prov)
    payload["command"] = list(prov.command)
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def read_npu_compute_provenance(path: Path) -> NpuRepProvenance:
    """Strictly read and validate a ``mindie-npu-compute-provenance/1`` sidecar file."""
    raw = read_bounded_bytes(path, max_bytes=DEFAULT_MAX_JSON_BYTES)
    try:
        doc = load_json(raw, max_bytes=DEFAULT_MAX_JSON_BYTES)
    except CodecError as exc:
        raise ProfilerSchemaError(f"invalid npu-compute provenance JSON in {path}: {exc.code}") from exc
    if not isinstance(doc, Mapping):
        raise ProfilerSchemaError(f"npu-compute provenance must be a JSON object: {path}")
    schema = doc.get("schema")
    if schema != NPU_COMPUTE_PROVENANCE_SCHEMA:
        raise ProfilerSchemaError(
            f"unsupported provenance schema {schema!r} in {path}; expected {NPU_COMPUTE_PROVENANCE_SCHEMA!r}"
        )

    def _opt_str(field: str, *, require_sha: bool = False) -> str | None:
        val = doc.get(field)
        if val is None:
            return None
        if not isinstance(val, str) or not val.strip():
            raise ProfilerSchemaError(f"provenance field {field!r} must be null or non-empty string")
        cleaned = val.strip()
        if require_sha and _SHA256_HEX_RE.fullmatch(cleaned.lower()) is None:
            raise ProfilerSchemaError(f"provenance field {field!r} must be 64-hex sha256, got {cleaned!r}")
        return cleaned.lower() if require_sha else cleaned

    tool_version = _opt_str("tool_version")
    if tool_version is None:
        raise ProfilerSchemaError("provenance missing required non-empty 'tool_version'")
    raw_cmd = doc.get("command")
    cmd: tuple[str, ...] = ()
    if raw_cmd is not None:
        if not isinstance(raw_cmd, list) or any(not isinstance(item, str) for item in raw_cmd):
            raise ProfilerSchemaError("provenance field 'command' must be a list of strings")
        cmd = tuple(raw_cmd)
    collected_at_ns = doc.get("collected_at_ns")
    if collected_at_ns is not None and (type(collected_at_ns) is not int or collected_at_ns < 0):
        raise ProfilerSchemaError("provenance field 'collected_at_ns' must be a non-negative integer")

    return NpuRepProvenance(
        schema=NPU_COMPUTE_PROVENANCE_SCHEMA,
        tool_version=tool_version,
        run_id=_opt_str("run_id"),
        sku=_opt_str("sku"),
        product=_opt_str("product"),
        artifact_sha256=_opt_str("artifact_sha256", require_sha=True),
        binary_sha256=_opt_str("binary_sha256", require_sha=True),
        binary_path=_opt_str("binary_path"),
        report_sha256=_opt_str("report_sha256", require_sha=True),
        command=cmd,
        collected_at_ns=collected_at_ns,
    )


def unpack_npu_rep_archive(
    rep_path: Path,
    export_dir: Path,
    *,
    timeout_s: float = DEFAULT_UNPACK_TIMEOUT_S,
) -> tuple[Path, str]:
    """Invoke ``npu-compute --import <rep> --export <dir>`` and verify unpack success gate."""
    binary = which_native("npu-compute")
    if binary is None:
        raise ProfilerUsageError("tool_unavailable: npu-compute binary not found on PATH")
    if not rep_path.is_file():
        raise FileNotFoundError(f".npu-rep file not found: {rep_path}")

    detected_version = detect_npu_compute_version(Path(binary))
    spec = ProcessSpec(
        argv=(binary, "--import", str(rep_path), "--export", str(export_dir)),
        deadline=Deadline.from_timeout(timeout_s),
    )
    res = run_owned(spec)
    stdout_text = res.stdout.decode("utf-8", errors="replace")
    stderr_text = res.stderr.decode("utf-8", errors="replace")
    combined = f"{stdout_text}\n{stderr_text}"
    if res.timed_out:
        raise TimeoutError(f"npu-compute unpack timed out after {timeout_s}s")
    if res.exit_code != 0:
        raise ProfilerQueryError(
            f"npu-compute unpack failed (rc={res.exit_code}): {(stderr_text or stdout_text).strip()[:400]}"
        )
    match = _NPU_COMPUTE_UNPACKED_RE.search(combined)
    if match is None:
        raise ProfilerSchemaError(
            "npu-compute unpack gate failed: missing terminal marker 'npu-compute: unpacked= <dir>'"
        )
    unpacked_path = Path(match.group(1).strip())
    if not unpacked_path.is_dir():
        raise ProfilerSchemaError(f"npu-compute unpacked directory does not exist: {unpacked_path}")
    return unpacked_path, detected_version


def _read_jsonl_records(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        return []
    raw = read_bounded_bytes(path, max_bytes=DEFAULT_MAX_JSON_BYTES).decode("utf-8", errors="replace")
    records: list[dict[str, object]] = []
    for lineno, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ProfilerSchemaError(f"{path}:{lineno}: invalid JSONL record: {exc}") from exc
        if not isinstance(obj, dict):
            raise ProfilerSchemaError(f"{path}:{lineno}: expected JSON object in JSONL")
        records.append(obj)
    return records


def _infer_core_type_from_sub_block(sub_block_id: str | None) -> str | None:
    if not sub_block_id:
        return None
    low = sub_block_id.strip().lower()
    if low.startswith(("vector", "aiv")):
        return "AIV"
    if low.startswith(("cube", "aic")):
        return "AIC"
    if low.startswith("mix"):
        return "MIX"
    return None


def _normalize_csv_metric_value(
    section: str,
    col_name: str,
    raw_val: str,
    *,
    tool_version: str,
    sampling_scope: str,
    product: str | None = None,
    core_type: str | None = None,
) -> MetricValue:
    metric_name = f"{section}.{col_name.strip()}"
    cleaned = raw_val.strip()
    lower_col = col_name.strip().lower()
    base_col = lower_col.split("[row=", 1)[0]
    is_pct = "(%)" in col_name or base_col.endswith("_pct") or "percent" in base_col
    is_ratio = "ratio" in base_col or base_col.endswith("_rate")
    is_us = "(us)" in base_col or base_col.endswith("_us")
    is_gbps = "(gb/s)" in base_col
    is_kb = "(kb)" in base_col
    is_cycles = "cycles" in base_col
    is_instr = "instructions" in base_col or "instr_number" in base_col

    if is_pct:
        raw_unit, norm_unit = "percent", "ratio"
    elif is_ratio:
        raw_unit, norm_unit = "ratio", "ratio"
    elif is_us:
        raw_unit, norm_unit = "us", "us"
    elif is_gbps:
        raw_unit, norm_unit = "GB/s", "GB/s"
    elif is_kb:
        raw_unit, norm_unit = "KB", "KB"
    elif is_cycles:
        raw_unit, norm_unit = "cycles", "cycles"
    elif is_instr:
        raw_unit, norm_unit = "instructions", "instructions"
    else:
        raw_unit, norm_unit = "raw", "raw"

    if cleaned.lower() in _NA_TOKENS:
        if (core_type == "AIV" and base_col.startswith("aic_")) or (core_type == "AIC" and base_col.startswith("aiv_")):
            return metric_not_applicable(
                metric_name,
                source="npu-rep",
                tool_version=tool_version,
                raw_unit=raw_unit,
                normalized_unit=norm_unit,
                sampling_scope=sampling_scope,
                missing_reason="inapplicable_core_engine_counter",
                product=product,
                section=section,
            )
        return metric_unobserved(
            metric_name,
            source="npu-rep",
            tool_version=tool_version,
            raw_unit=raw_unit,
            normalized_unit=norm_unit,
            sampling_scope=sampling_scope,
            missing_reason="counter_na",
            product=product,
            section=section,
        )

    num_str = cleaned[:-1].strip() if cleaned.endswith("%") else cleaned
    try:
        parsed = float(num_str)
    except ValueError:
        return metric_unobserved(
            metric_name,
            source="npu-rep",
            tool_version=tool_version,
            raw_unit=raw_unit,
            normalized_unit=norm_unit,
            sampling_scope=sampling_scope,
            missing_reason=f"non_numeric_value:{cleaned[:32]}",
            product=product,
            section=section,
        )
    if not math.isfinite(parsed):
        return metric_unobserved(
            metric_name,
            source="npu-rep",
            tool_version=tool_version,
            raw_unit=raw_unit,
            normalized_unit=norm_unit,
            sampling_scope=sampling_scope,
            missing_reason="non_finite_counter",
            product=product,
            section=section,
        )

    if is_pct or cleaned.endswith("%"):
        normalized = parsed / PERCENT_DENOMINATOR
        return metric_from_number(
            metric_name,
            normalized,
            source="npu-rep",
            tool_version=tool_version,
            raw_unit="percent",
            normalized_unit="ratio",
            sampling_scope=sampling_scope,
            numerator=parsed,
            denominator=PERCENT_DENOMINATOR,
            product=product,
            section=section,
        )
    return metric_from_number(
        metric_name,
        parsed,
        source="npu-rep",
        tool_version=tool_version,
        raw_unit=raw_unit,
        normalized_unit=norm_unit,
        sampling_scope=sampling_scope,
        product=product,
        section=section,
    )


def _discover_subresult_dirs(root: Path) -> list[Path]:
    """Identify independent sub-result directories under an unpacked ``.npu-rep`` tree."""
    dirs: set[Path] = set()
    for candidate in sorted(root.rglob("*")):
        if not candidate.is_file():
            continue
        if candidate.name in {"PipeTrace.json", "summary.jsonl"} or candidate.suffix.lower() == ".csv":
            dirs.add(candidate.parent)
    return sorted(dirs)


def read_npu_rep_unpacked_dir(
    unpacked_dir: Path,
    *,
    tool_version: str = "npu-compute/unpacked",
) -> tuple[tuple[tuple[str, str], ...], tuple[NpuRepSubResult, ...], tuple[str, ...]]:
    """Read an unpacked ``.npu-rep`` directory keeping every sub-result strictly isolated."""
    if not unpacked_dir.is_dir():
        raise FileNotFoundError(f"unpacked .npu-rep directory not found: {unpacked_dir}")

    limitations: list[str] = []
    hw_info_pairs: list[tuple[str, str]] = []
    hw_path = unpacked_dir / "HardwareInfo.jsonl"
    if hw_path.is_file():
        hw_records = _read_jsonl_records(hw_path)
        for rec in hw_records:
            for k, v in sorted(rec.items()):
                hw_info_pairs.append((str(k), str(v)))
        detected_ver = next((v for k, v in hw_info_pairs if k.lower() in {"tool_version", "cann_version", "version"}), None)
        if detected_ver:
            tool_version = detected_ver
    else:
        limitations.append("HardwareInfo.jsonl not present in unpacked .npu-rep directory")

    hw_product, _hw_sku = extract_hardware_product_and_sku(tuple(hw_info_pairs))
    hw_device_id = next((v for k, v in hw_info_pairs if k.strip().lower() in {"device id", "device_id"}), None)

    top_summary_by_dir: dict[str, dict[str, object]] = {}
    root_summary = unpacked_dir / "summary.jsonl"
    if root_summary.is_file():
        for rec in _read_jsonl_records(root_summary):
            key = str(rec.get("sub_result_id") or rec.get("result_dir") or rec.get("dir") or ".")
            top_summary_by_dir[key] = rec

    sub_dirs = _discover_subresult_dirs(unpacked_dir)
    if not sub_dirs:
        raise ProfilerSchemaError(f"unpacked .npu-rep directory contains no section CSVs or PipeTrace.json: {unpacked_dir}")

    sub_results: list[NpuRepSubResult] = []
    for sub_idx, sub_dir in enumerate(sub_dirs):
        rel_id = sub_dir.relative_to(unpacked_dir).as_posix()
        sub_meta: dict[str, object] = dict(top_summary_by_dir[rel_id]) if rel_id in top_summary_by_dir else {}
        local_summary = sub_dir / "summary.jsonl"
        if local_summary.is_file() and local_summary != root_summary:
            local_rows = _read_jsonl_records(local_summary)
            if local_rows:
                sub_meta.update(local_rows[0])

        device_id = (
            str(sub_meta["device_id"])
            if sub_meta.get("device_id") is not None
            else hw_device_id
        )
        kernel_name = str(sub_meta["kernel_name"]) if sub_meta.get("kernel_name") is not None else None
        raw_call_idx = sub_meta.get("call_index")
        call_index = int(raw_call_idx) if type(raw_call_idx) is int else sub_idx
        block_id = str(sub_meta["block_id"]) if sub_meta.get("block_id") is not None else None
        sub_block_id = str(sub_meta["sub_block_id"]) if sub_meta.get("sub_block_id") is not None else None
        core_type = str(sub_meta["core_type"]) if sub_meta.get("core_type") is not None else None

        pipe_trace_events = 0
        pipe_trace_unit: str | None = None
        pipe_trace_path = sub_dir / "PipeTrace.json"
        if pipe_trace_path.is_file():
            raw_pt = read_bounded_bytes(pipe_trace_path, max_bytes=DEFAULT_MAX_JSON_BYTES)
            try:
                pt_doc = load_json(raw_pt, max_bytes=DEFAULT_MAX_JSON_BYTES)
            except CodecError as exc:
                raise ProfilerSchemaError(f"invalid PipeTrace.json in {sub_dir}: {exc.code}") from exc
            if isinstance(pt_doc, Mapping) and isinstance(pt_doc.get("traceEvents"), list):
                pipe_trace_events = len(pt_doc["traceEvents"])
                pipe_trace_unit = str(pt_doc.get("displayTimeUnit") or "us")
            elif isinstance(pt_doc, list):
                pipe_trace_events = len(pt_doc)
                pipe_trace_unit = "us"
            else:
                raise ProfilerSchemaError(f"unsupported PipeTrace.json structure in {sub_dir}")

        sections: list[str] = []
        metrics: list[MetricValue] = []
        sampling_scope = f"npu_rep_subresult:{rel_id}"
        for csv_path in sorted(sub_dir.glob("*.csv")):
            section = csv_path.stem
            sections.append(section)
            raw_csv = read_bounded_bytes(csv_path, max_bytes=DEFAULT_MAX_JSON_BYTES).decode("utf-8-sig", errors="replace")
            reader = csv.DictReader(raw_csv.splitlines())
            if not reader.fieldnames:
                continue
            for row_idx, row in enumerate(reader):
                if row_idx >= DEFAULT_MAX_CSV_ROWS_PER_SECTION:
                    raise ProfilerQueryError(
                        f"CSV {csv_path} exceeded bounded row cap {DEFAULT_MAX_CSV_ROWS_PER_SECTION}"
                    )
                if device_id is None:
                    for key in ("Device Id", "device_id"):
                        if row.get(key):
                            device_id = str(row[key]).strip()
                if kernel_name is None:
                    for key in ("Op Name", "Kernel Name", "kernel_name"):
                        if row.get(key):
                            kernel_name = str(row[key]).strip()
                if block_id is None:
                    for key in ("Block Id", "block_id"):
                        if row.get(key):
                            block_id = str(row[key]).strip()
                row_sub_block: str | None = None
                for key in ("Sub Block Id", "sub_block_id", "subblock_id"):
                    if row.get(key):
                        row_sub_block = str(row[key]).strip()
                        if sub_block_id is None:
                            sub_block_id = row_sub_block
                        break
                row_core_type: str | None = None
                for key in ("Core Type", "core_type"):
                    if row.get(key):
                        row_core_type = str(row[key]).strip()
                        if core_type is None:
                            core_type = row_core_type
                        break
                if row_core_type is None:
                    row_core_type = _infer_core_type_from_sub_block(row_sub_block or sub_block_id)
                if core_type is None and row_core_type is not None:
                    core_type = row_core_type

                row_suffix = f"[row={row_idx}]" if row_idx > 0 else ""
                for col, val in row.items():
                    if col is None or col.strip().lower() in _SUBRESULT_ID_FIELDS:
                        continue
                    metrics.append(
                        _normalize_csv_metric_value(
                            section,
                            f"{col.strip()}{row_suffix}",
                            "" if val is None else str(val),
                            tool_version=tool_version,
                            sampling_scope=sampling_scope,
                            product=hw_product,
                            core_type=row_core_type or core_type,
                        )
                    )

        if not sections and pipe_trace_events == 0:
            continue
        sub_results.append(
            NpuRepSubResult(
                sub_result_id=rel_id,
                device_id=device_id,
                kernel_name=kernel_name,
                call_index=call_index,
                block_id=block_id,
                sub_block_id=sub_block_id,
                core_type=core_type,
                sections=tuple(sections),
                pipe_trace_events=pipe_trace_events,
                pipe_trace_unit=pipe_trace_unit,
                metrics=tuple(metrics),
            )
        )

    if not sub_results:
        raise ProfilerSchemaError(f"unpacked .npu-rep directory produced zero readable sub-results: {unpacked_dir}")
    return tuple(hw_info_pairs), tuple(sub_results), tuple(limitations)
