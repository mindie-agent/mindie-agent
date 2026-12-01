# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Host/Runtime to device correlation for one explicit profiler window.
[Role]
  Drill into a device gap, hotspot kernel name, or explicit window by joining
  ``PYTORCH_API`` / ``MSTX_EVENTS`` (same ``globalTid`` nanosecond containment)
  through ``CONNECTION_IDS`` to ``CANN_API`` and ``TASK``.  Output a bounded
  host call stack, host dispatch duration/launch delay, unmatched ratio, and
  the ambiguous ``globalTaskId`` groups that must never be bound 1:1.

[Invariants]
  * Host parent/child edges require exact integer-nanosecond containment on the
    same ``globalTid``; they are never guessed from display names.
  * CANN_API.connectionId directly identifies TASK.connectionId; only
    PYTORCH_API.connectionId indexes CONNECTION_IDS. Missing mappings never
    become literal connection values. Interval fallbacks carry their basis.
  * ACLGraph protection: ``globalTaskId`` rows repeated anywhere in the full
    ``TASK`` table are marked ambiguous.  No wait/PMU value is summed, averaged,
    or attached to one replay.
  * Device gaps are device-uncovered intervals, not evidence of a slow host by
    themselves.  ``host_dispatch_gap_ms`` is emitted only for associated host
    calls and carries its measurement basis.
  * Missing optional tables produce limitations, never fabricated zero rows.
  * Host association uniqueness is explicit per edge and selected window;
    repeated connections or ambiguous ancestry remain display-only candidates.

[Timeouts & Locks]
  ``timeout_s`` (default 20s) is enforced through a sqlite progress handler.
  Window events and referenced connections have row caps; the connection closes
  in finally. STRING_IDS remains a shared capture dictionary.
[Side-Effect Policy]
  Read-only sqlite access to one DB.  No writes, index files, or network.
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Sequence

from .accounting import merge_intervals
from .correlate_index import HostCorrelationIndex
from mindie_agent.profiler.sources.events import ProfilerQueryError, ProfilerUsageError, Window
from .segment import _chrome_device, _chrome_span, iter_chrome_rows, discover_rank_sources, resolve_ranks
from mindie_agent.profiler.sources.sources_db import _StringResolver, _text
from mindie_agent.profiler.sources.profiler_configs import CorrelationConfig, DEFAULT_CORRELATION_CONFIG
from mindie_agent.profiler.sources.sql import open_readonly

CORRELATION_SCHEMA = "mindie-profiler-correlation/1"
_HOST_TABLES = ("PYTORCH_API", "MSTX_EVENTS")
_DEVICE_TABLE = "TASK"
_COMPUTE_TABLE = "COMPUTE_TASK_INFO"
_CONNECTION_TABLE = "CONNECTION_IDS"


def _columns(con: sqlite3.Connection, table: str) -> set[str]:
    try:
        return {str(row[1]) for row in con.execute(f"PRAGMA table_info({table})")}
    except sqlite3.Error as exc:
        raise ProfilerQueryError(f"cannot inspect {table} columns: {exc}") from exc


def _tables(con: sqlite3.Connection) -> set[str]:
    return {str(row[0]) for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _pick(columns: Iterable[str], aliases: Iterable[str]) -> str | None:
    available = set(columns)
    for alias in aliases:
        if alias in available:
            return alias
    return None


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _ms(value_ns: int | float | None) -> float | None:
    return None if value_ns is None else round(float(value_ns) / 1_000_000.0, 6)


def _strings(con: sqlite3.Connection) -> Mapping[int, str]:
    return _StringResolver(con, "STRING_IDS", {})


def _host_rows(
    con: sqlite3.Connection,
    table: str,
    strings: Mapping[int, str],
    *,
    start_ns: int,
    end_ns: int,
    limit: int,
    truncate: bool = False,
) -> list[dict[str, Any]]:
    columns = _columns(con, table)
    name_col = _pick(columns, ("name", "eventName", "message"))
    start_col = _pick(columns, ("startNs", "start_ns"))
    end_col = _pick(columns, ("endNs", "end_ns"))
    tid_col = _pick(columns, ("globalTid", "tid", "threadId"))
    if name_col is None or start_col is None or end_col is None:
        return []
    id_col = _pick(columns, ("id",))
    conn_col = _pick(columns, ("connectionId", "connection_id"))
    select = [name_col, start_col, end_col]
    select.append(tid_col or "NULL")
    select.append(id_col or "NULL")
    select.append(conn_col or "NULL")
    sql = (
        f"SELECT {', '.join(select)} FROM {table} "
        f"WHERE {end_col} > ? AND {start_col} < ? ORDER BY {start_col}, rowid LIMIT ?"
    )
    try:
        rows = con.execute(sql, (start_ns, end_ns, int(limit) + 1)).fetchall()
    except sqlite3.Error as exc:
        raise ProfilerQueryError(f"cannot read {table} rows: {exc}") from exc
    if len(rows) > limit and not truncate:
        raise ProfilerQueryError(f"{table} exceeds correlation row budget {limit}")
    out: list[dict[str, Any]] = []
    unresolved: list[int] = []
    for row in rows[:limit]:
        start, end = _int(row[1]), _int(row[2])
        if start is None or end is None or end <= start:
            continue
        out.append(
            {
                "table": table,
                "name": _text(strings, row[0], unresolved),
                "start_ns": start,
                "end_ns": end,
                "global_tid": None if row[3] is None else str(row[3]),
                "id": _int(row[4]),
                "connection_id": _int(row[5]),
            }
        )
    return out


def _task_rows(
    con: sqlite3.Connection,
    strings: Mapping[int, str],
    *,
    start_ns: int,
    end_ns: int,
    limit: int,
) -> list[dict[str, Any]]:
    columns = _columns(con, _DEVICE_TABLE)
    if not columns:
        return []
    start_col = _pick(columns, ("startNs", "start_ns"))
    end_col = _pick(columns, ("endNs", "end_ns"))
    global_col = _pick(columns, ("globalTaskId",))
    task_col = _pick(columns, ("taskId",))
    stream_col = _pick(columns, ("streamId",))
    device_col = _pick(columns, ("deviceId",))
    conn_col = _pick(columns, ("connectionId", "connection_id"))
    model_col = _pick(columns, ("modelId",))
    if start_col is None or end_col is None or global_col is None:
        return []
    select = [global_col, start_col, end_col, task_col or "NULL", stream_col or "NULL",
              device_col or "NULL", conn_col or "NULL", model_col or "NULL"]
    sql = (
        f"SELECT {', '.join(select)} FROM {_DEVICE_TABLE} "
        f"WHERE {end_col} > ? AND {start_col} < ? ORDER BY {start_col}, {global_col} LIMIT ?"
    )
    try:
        rows = con.execute(sql, (start_ns, end_ns, int(limit) + 1)).fetchall()
    except sqlite3.Error as exc:
        raise ProfilerQueryError(f"cannot read TASK rows: {exc}") from exc
    if len(rows) > limit:
        raise ProfilerQueryError(f"TASK exceeds correlation row budget {limit}")
    out: list[dict[str, Any]] = []
    for row in rows:
        start, end = _int(row[1]), _int(row[2])
        if start is None or end is None or end <= start:
            continue
        out.append(
            {
                "global_task_id": _int(row[0]),
                "start_ns": start,
                "end_ns": end,
                "task_id": None if row[3] is None else str(row[3]),
                "stream_id": None if row[4] is None else str(row[4]),
                "device_id": None if row[5] is None else str(row[5]),
                "connection_id": _int(row[6]),
                "model_id": _int(row[7]),
            }
        )
    return out


def _compute_names(
    con: sqlite3.Connection,
    strings: Mapping[int, str],
    global_ids: Sequence[int],
    *,
    limit: int = DEFAULT_CORRELATION_CONFIG.max_name_rows,
    batch_size: int = DEFAULT_CORRELATION_CONFIG.sql_batch_ids,
) -> dict[int, str]:
    if _COMPUTE_TABLE not in _tables(con) or not global_ids:
        return {}
    columns = _columns(con, _COMPUTE_TABLE)
    name_col = _pick(columns, ("name",))
    global_col = _pick(columns, ("globalTaskId",))
    if name_col is None or global_col is None:
        return {}
    out: dict[int, str] = {}
    unresolved: list[int] = []
    ids = list(dict.fromkeys(global_ids))[:limit]
    for offset in range(0, len(ids), batch_size):
        chunk = ids[offset: offset + batch_size]
        placeholders = ",".join("?" for _ in chunk)
        try:
            rows = con.execute(
                f"SELECT {global_col}, {name_col} FROM {_COMPUTE_TABLE} "
                f"WHERE {global_col} IN ({placeholders})",
                chunk,
            ).fetchall()
        except sqlite3.Error as exc:
            raise ProfilerQueryError(f"cannot read COMPUTE_TASK_INFO names: {exc}") from exc
        for global_id, name_id in rows:
            out[int(global_id)] = _text(strings, name_id, unresolved)
    return out


def _connections(
    con: sqlite3.Connection,
    references: Iterable[int],
    *,
    limit: int,
    batch_size: int = DEFAULT_CORRELATION_CONFIG.sql_batch_ids,
) -> dict[int, set[int]]:
    ids = sorted(set(references))
    if not ids or _CONNECTION_TABLE not in _tables(con):
        return {}
    columns = _columns(con, _CONNECTION_TABLE)
    id_col = _pick(columns, ("id",))
    conn_col = _pick(columns, ("connectionId", "connection_id"))
    if id_col is None or conn_col is None:
        return {}
    out: dict[int, set[int]] = {}
    selected = 0
    try:
        for offset in range(0, len(ids), batch_size):
            chunk = ids[offset:offset + batch_size]
            placeholders = ",".join("?" for _ in chunk)
            rows = con.execute(
                f"SELECT {id_col}, {conn_col} FROM {_CONNECTION_TABLE} "
                f"WHERE {id_col} IN ({placeholders}) LIMIT ?",
                (*chunk, limit - selected + 1),
            ).fetchall()
            selected += len(rows)
            if selected > limit:
                raise ProfilerQueryError(f"referenced CONNECTION_IDS exceeds correlation row budget {limit}")
            for left, right in rows:
                left_int, right_int = _int(left), _int(right)
                if left_int is not None and right_int is not None:
                    out.setdefault(left_int, set()).add(right_int)
    except sqlite3.Error as exc:
        raise ProfilerQueryError(f"cannot read CONNECTION_IDS: {exc}") from exc
    return out


def _task_occurrences(
    con: sqlite3.Connection,
    global_ids: Sequence[int],
    *,
    limit: int = DEFAULT_CORRELATION_CONFIG.max_task_occurrences,
    batch_size: int = DEFAULT_CORRELATION_CONFIG.sql_batch_ids,
) -> dict[int, int]:
    columns = _columns(con, _DEVICE_TABLE)
    global_col = _pick(columns, ("globalTaskId",))
    if global_col is None:
        return {}
    counts: dict[int, int] = {}
    ids = list(dict.fromkeys(global_ids))[:limit]
    for offset in range(0, len(ids), batch_size):
        chunk = ids[offset: offset + batch_size]
        placeholders = ",".join("?" for _ in chunk)
        try:
            rows = con.execute(
                f"SELECT {global_col}, COUNT(*) FROM {_DEVICE_TABLE} "
                f"WHERE {global_col} IN ({placeholders}) GROUP BY {global_col}",
                chunk,
            ).fetchall()
        except sqlite3.Error as exc:
            raise ProfilerQueryError(f"cannot count TASK occurrences: {exc}") from exc
        for global_id, count in rows:
            counts[int(global_id)] = int(count)
    return counts


_STEP_MARKER = re.compile(r"^ProfilerStep#", re.IGNORECASE)


def _is_step_marker(event: dict[str, Any]) -> bool:
    return bool(_STEP_MARKER.match(str(event.get("name") or "")))


def _attach_stacks(events: list[dict[str, Any]]) -> None:
    by_thread: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        if event.get("global_tid") is None or _is_step_marker(event):
            event["parent"], event["depth"] = None, 0
            continue
        by_thread.setdefault(str(event["global_tid"]), []).append(event)
    for thread_events in by_thread.values():
        thread_events.sort(key=lambda item: (item["start_ns"], -item["end_ns"]))
        stack: list[dict[str, Any]] = []
        for event in thread_events:
            while stack and not (
                stack[-1]["start_ns"] <= event["start_ns"] and stack[-1]["end_ns"] >= event["end_ns"]
            ):
                stack.pop()
            event["parent"] = stack[-1] if stack else None
            event["depth"] = len(stack)
            stack.append(event)


def _stack_path(event: dict[str, Any] | None, *, limit: int = DEFAULT_CORRELATION_CONFIG.max_stack_depth) -> list[dict[str, Any]]:
    path: list[dict[str, Any]] = []
    cursor = event
    while cursor is not None and len(path) < limit:
        path.append(
            {
                "table": cursor["table"],
                "name": cursor["name"],
                "start_ns": cursor["start_ns"],
                "end_ns": cursor["end_ns"],
                "duration_ms": _ms(cursor["end_ns"] - cursor["start_ns"]),
                "global_tid": cursor.get("global_tid"),
            }
        )
        cursor = cursor.get("parent")
    return list(reversed(path))


def _gap_intervals(intervals: Sequence[tuple[int, int]], start_ns: int, end_ns: int) -> list[tuple[int, int]]:
    merged = [(max(left, start_ns), min(right, end_ns)) for left, right in merge_intervals(intervals)]
    merged = [(left, right) for left, right in merged if right > left]
    if not merged:
        return [(start_ns, end_ns)]
    gaps: list[tuple[int, int]] = []
    if merged[0][0] > start_ns:
        gaps.append((start_ns, merged[0][0]))
    for left, right in zip(merged[:-1], merged[1:]):
        if right[0] > left[1]:
            gaps.append((left[1], right[0]))
    if merged[-1][1] < end_ns:
        gaps.append((merged[-1][1], end_ns))
    return gaps


def read_windowed_host_events(source, windows: Sequence[Window], *, timeout_s: float, limit: int):
    """Read a bounded host evidence preview in the selected rank-local windows."""
    if not windows or limit <= 0:
        return [], False
    trace_path = source.trace_path if source.kind == "trace" else None
    if source.kind == "csv" and len(source.trace_candidates) == 1:
        trace_path = source.trace_candidates[0]
    rows: list[dict[str, Any]] = []
    if trace_path:
        with closing(iter_chrome_rows(trace_path, timeout_s=timeout_s, max_rows=5_000_000)) as events:
            for index, event in events:
                if _chrome_device(event):
                    continue
                span = _chrome_span(event, path=trace_path, index=index, strict=False)
                if span is None:
                    continue
                for window in windows:
                    if span[0] < window.end_ns and span[1] > window.start_ns:
                        if len(rows) >= limit:
                            return rows, True
                        rows.append({"name": str(event.get("name") or "")[:512],
                                     "domain": str(event.get("cat") or "")[:64],
                                     "start_ns": span[0], "end_ns": span[1],
                                     "rank_id": source.rank_id, "step": window.step})
        return rows, False
    if source.kind != "db":
        return rows, False
    from ..sources import sql as _sql_mod

    with closing(open_readonly(source.db_path, timeout_s=timeout_s, allow_pragma=True)) as con:
        deadline = _sql_mod.time.monotonic() + max(0.05, float(timeout_s))
        con.set_progress_handler(lambda: 1 if _sql_mod.time.monotonic() > deadline else 0, 20_000)
        try:
            tables = _tables(con)
            strings = _strings(con) if "STRING_IDS" in tables else {}
            for window in windows:
                for table in ("CANN_API", "PYTORCH_API"):
                    if table not in tables:
                        continue
                    remaining = limit - len(rows)
                    batch = _host_rows(con, table, strings, start_ns=window.start_ns, end_ns=window.end_ns,
                                       limit=remaining + 1, truncate=True)
                    for event in batch[:remaining]:
                        rows.append({**event, "name": event["name"][:512], "domain": table,
                                     "rank_id": source.rank_id, "step": window.step})
                    if len(batch) > remaining:
                        return rows, True
        finally:
            con.set_progress_handler(None, 0)
    return rows, False


def correlate_profile(
    root: str | Path,
    *,
    window: Window | None = None,
    full_range: bool = False,
    auto_step: bool = False,
    ranks: Iterable[str] | None = None,
    kernel_name: str | None = None,
    min_gap_ms: float | None = None,
    max_rows: int | None = None,
    timeout_s: float | None = None,
    call_limit: int | None = None,
    config: CorrelationConfig = DEFAULT_CORRELATION_CONFIG,
) -> dict[str, Any]:
    """Correlate host stacks and device tasks for one rank/window."""

    if window is not None and full_range:
        raise ProfilerUsageError("--full-range cannot be combined with --window")
    resolved_max_rows = config.max_rows if max_rows is None else max_rows
    resolved_call_limit = config.max_calls if call_limit is None else call_limit
    resolved_timeout_s = (config.query_timeout_us / 1_000_000.0) if timeout_s is None else timeout_s
    min_timeout_s = config.min_query_timeout_us / 1_000_000.0
    if resolved_max_rows <= 0 or resolved_call_limit <= 0:
        raise ProfilerUsageError("max_rows and call_limit must be positive")
    max_rows = resolved_max_rows
    call_limit = resolved_call_limit
    timeout_s = resolved_timeout_s
    sources = resolve_ranks(discover_rank_sources(root, source="db"), ranks)
    if not sources:
        raise ProfilerUsageError("no rank selected")
    limitations: list[dict[str, Any]] = []
    rank_selection = None
    window_provenance = None
    if len(sources) > 1 and ranks is None:
        rank_selection = {
            "selected_rank": sources[0].rank_id,
            "available_ranks": [source.rank_id for source in sources],
            "skipped_ranks": [source.rank_id for source in sources[1:]],
            "basis": "default_first_rank",
        }
        limitations.append({
            "code": "multi_rank_defaulted_to_first_rank",
            "message": (f"Selected {sources[0].rank_id} out of {len(sources)} ranks; "
                        "pass --rank <id> to inspect another rank."),
            "severity": "medium",
        })
    item = sources[0]
    if window is None and not full_range:
        if not auto_step:
            from .analyze_windows import format_missing_window_error
            raise ProfilerUsageError(format_missing_window_error(root, ranks))
        from .analyze_windows import resolve_auto_step_windows
        windows_by_rank, window_provenance = resolve_auto_step_windows(root, [item], timeout_s=timeout_s)
        window = windows_by_rank[item.rank_id][0]
    if item.db_path is None:
        raise ProfilerUsageError(f"rank {item.rank_id!r} has no DB source")
    db_path = Path(item.db_path)
    source_stat = db_path.stat()
    source_identity = {
        "path": str(db_path.resolve()), "size_bytes": source_stat.st_size,
        "mtime_ns": source_stat.st_mtime_ns,
    }
    con = open_readonly(db_path, timeout_s=timeout_s, allow_pragma=True)
    started = time.perf_counter()
    deadline = started + max(min_timeout_s, timeout_s)
    con.set_progress_handler(
        lambda: 1 if time.perf_counter() > deadline else 0,
        config.progress_interval_opcodes,
    )
    try:
        tables = _tables(con)
        strings = _strings(con) if "STRING_IDS" in tables else {}
        if window is None:
            row = con.execute(
                f"SELECT MIN(startNs), MAX(endNs) FROM {_DEVICE_TABLE}"
            ).fetchone() if _DEVICE_TABLE in tables else None
            if not row or row[0] is None or row[1] is None or int(row[1]) <= int(row[0]):
                raise ProfilerUsageError(f"{db_path.name}: no TASK rows for --full-range")
            window = Window(int(row[0]), int(row[1]), label="full_range", source="full_range")
        host_events: list[dict[str, Any]] = []
        for table in _HOST_TABLES:
            if table not in tables:
                limitations.append({"code": "optional_table_missing", "detail": f"{table} is absent"})
                continue
            host_events.extend(
                _host_rows(con, table, strings, start_ns=window.start_ns, end_ns=window.end_ns, limit=max_rows)
            )
        pytorch_events = [event for event in host_events if event["table"] == "PYTORCH_API"]
        mstx_events = [event for event in host_events if event["table"] == "MSTX_EVENTS"]
        _attach_stacks(pytorch_events)
        _attach_stacks(mstx_events)
        cann_events = (
            _host_rows(con, "CANN_API", strings, start_ns=window.start_ns, end_ns=window.end_ns, limit=max_rows)
            if "CANN_API" in tables
            else []
        )
        _attach_stacks(cann_events)
        connection_refs = {
            event["connection_id"] for event in pytorch_events
        } - {None}
        links = _connections(con, connection_refs, limit=max_rows, batch_size=config.sql_batch_ids)
        tasks = _task_rows(con, strings, start_ns=window.start_ns, end_ns=window.end_ns, limit=max_rows)
        compute_names = _compute_names(
            con,
            strings,
            [task["global_task_id"] for task in tasks if task["global_task_id"] is not None],
            limit=config.max_name_rows,
            batch_size=config.sql_batch_ids,
        )
        occurrences = _task_occurrences(
            con, [task["global_task_id"] for task in tasks if task["global_task_id"] is not None],
            limit=max_rows,
            batch_size=config.sql_batch_ids,
        )
        if kernel_name:
            try:
                pattern = re.compile(kernel_name, re.IGNORECASE)
            except re.error as exc:
                raise ProfilerUsageError(f"invalid --kernel-name pattern: {exc}") from exc
        else:
            pattern = None
        index = HostCorrelationIndex(cann_events, pytorch_events, links)
        calls: list[dict[str, Any]] = []
        matched = 0
        selected = 0
        ambiguous: set[int] = set()
        dispatch_gaps: list[int] = []
        for task in tasks:
            name = compute_names.get(task["global_task_id"], "") if task["global_task_id"] is not None else ""
            task["kernel_name"] = name
            if pattern is not None and not pattern.search(name or ""):
                continue
            selected += 1
            cann, cann_basis, cann_unique, cann_candidates = index.find_cann(task)
            pytorch, pytorch_basis, pytorch_unique, pytorch_candidates = index.find_pytorch(
                cann, task)
            global_id = task["global_task_id"]
            count = occurrences.get(global_id, 0) if global_id is not None else 0
            task["global_task_id_occurrences"] = count
            task["ambiguous_global_task_id"] = count > 1
            if count > 1 and global_id is not None:
                ambiguous.add(global_id)
            if pytorch is not None or cann is not None:
                matched += 1
            # Runtime launch latency is measured from the CANN API end when it
            # exists; otherwise the enclosing PYTORCH_API end is the anchor.
            dispatch_host = cann or pytorch
            if dispatch_host is not None:
                gap_ns = max(0, task["start_ns"] - dispatch_host["end_ns"])
                dispatch_gaps.append(gap_ns)
            else:
                gap_ns = None
            if len(calls) < call_limit:
                calls.append(
                    {
                        "kernel_name": name or None,
                        "device_task": {key: value for key, value in task.items() if key != "kernel_name"},
                        "host_stack": _stack_path(pytorch),
                        "mstx_stack": _stack_path(
                            next(
                                (
                                    event
                                    for event in mstx_events
                                    if event["start_ns"] <= task["start_ns"] and event["end_ns"] >= task["end_ns"]
                                ),
                                None,
                            )
                        ),
                        "cann_api": None if cann is None else {
                            "name": cann["name"], "start_ns": cann["start_ns"], "end_ns": cann["end_ns"],
                            "duration_ms": _ms(cann["end_ns"] - cann["start_ns"]),
                        },
                        "association_basis": {
                            "cann": cann_basis,
                            "pytorch": pytorch_basis,
                        },
                        "association_unique": {"cann": cann_unique, "pytorch": pytorch_unique},
                        "association_candidate_counts": {
                            "cann": cann_candidates, "pytorch": pytorch_candidates,
                        },
                        "dispatch": {
                            "host_dispatch_gap_ms": _ms(gap_ns),
                            "basis": "max(0, task.startNs - associated_host.endNs)" if gap_ns is not None else None,
                            "host_duration_ms": (
                                None
                                if dispatch_host is None
                                else _ms(dispatch_host["end_ns"] - dispatch_host["start_ns"])
                            ),
                            "anchor_table": None if dispatch_host is None else dispatch_host["table"],
                        },
                        "global_task_id_unique": count == 1,
                        "ambiguous_global_task_id": count > 1,
                    }
                )
        task_intervals = [(task["start_ns"], task["end_ns"]) for task in tasks]
        gaps = _gap_intervals(task_intervals, window.start_ns, window.end_ns)
        if min_gap_ms is not None:
            threshold = max(0.0, float(min_gap_ms)) * 1_000_000.0
            gaps = [gap for gap in gaps if (gap[1] - gap[0]) >= threshold]
        gap_rows = [
            {
                "start_ns": left,
                "end_ns": right,
                "device_uncovered_ms": _ms(right - left),
                "host_evidence": [
                    {
                        "table": event["table"],
                        "name": event["name"],
                        "depth": event.get("depth"),
                        "start_ns": event["start_ns"],
                        "end_ns": event["end_ns"],
                    }
                    for event in host_events
                    if event["end_ns"] >= left and event["start_ns"] <= right
                ][:8],
            }
            for left, right in gaps
        ]
        total = len(tasks)
        return {
            "schema_version": CORRELATION_SCHEMA,
            "root": str(Path(root).expanduser().resolve()),
            "rank_id": item.rank_id,
            "db": str(db_path),
            "source_identity": source_identity,
            "window": {
                "start_ns": window.start_ns,
                "end_ns": window.end_ns,
                "window_duration_ms": _ms(window.span_ns),
                "label": window.label,
            },
            "filters": {"kernel_name": kernel_name, "min_gap_ms": min_gap_ms},
            "host": {
                "tables": {
                    "PYTORCH_API": len(pytorch_events),
                    "MSTX_EVENTS": len(mstx_events),
                    "CANN_API": len(cann_events),
                    "CONNECTION_IDS": len(links),
                    "TASK": total,
                },
                "host_event_count": len(host_events),
                "tasks_read": total,
                "selected_task_count": selected,
                "matched_task_count": matched,
                "unmatched_task_count": selected - matched,
                "unmatched_ratio": round((selected - matched) / selected, 6) if selected else None,
                "dispatch_gap_ms_p50": _ms(median(dispatch_gaps)) if dispatch_gaps else None,
                "dispatch_gap_ms_max": _ms(max(dispatch_gaps)) if dispatch_gaps else None,
                "dispatch_gap_basis": "associated host endNs to device TASK startNs; None when unmatched",
            },
            "correlated_calls": calls,
            "selected_task_count": selected,
            "calls_truncated": selected > len(calls),
            "device_gaps": gap_rows,
            "device_gap_scope": "explicit window edges included",
            "aclgraph": {
                "global_task_id_unique_required": True,
                "ambiguous_global_task_ids": sorted(ambiguous),
                "ambiguous_count": len(ambiguous),
                "policy": "globalTaskId is bound only when the full TASK table occurrence count is exactly 1",
            },
            "rank_selection": rank_selection,
            "window_provenance": window_provenance,
            "limitations": limitations,
            "query_elapsed_ms": round((time.perf_counter() - started) * 1000.0, 6),
        }
    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc).lower():
            raise ProfilerQueryError(f"correlate exceeded the {timeout_s:.1f}s deadline") from exc
        raise ProfilerQueryError(f"correlate query failed: {exc}") from exc
    finally:
        con.set_progress_handler(None, 0)
        con.close()


__all__ = ["CORRELATION_SCHEMA", "correlate_profile"]
