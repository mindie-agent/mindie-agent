# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Native step-window discovery, ``--auto-step`` selection and bounded rank fan-out.

[Role]
  Resolve per-rank explicit ``Window`` objects from native ``STEP_TIME`` /
  ``ProfilerStep#`` markers (or a single-clock ``step_trace_time.csv``), select
  post-warmup steady steps, format actionable missing-window errors, and run a
  bounded thread pool over already-discovered rank sources.
[Invariants]
  * Every selected rank carries the same original step IDs; no shared Rank-0
    timestamp is ever applied to another rank's local clock.
  * Step IDs and labels are preserved, never renumbered; matching IDs alone do
    not declare cross-rank clock alignment.
  * Selection only runs when the caller passed ``auto_step=True``; otherwise the
    explicit-window usage error is unchanged and contains ``explicit``.
  * Zero native markers raise a usage error with copy-pasteable commands; they
    never invent a window.
[Timeouts & Locks]
  Each rank probe is bounded by ``timeout_s`` (SQLite progress handler or CSV
  row budget); the fan-out pool is bounded by ``jobs`` and holds no locks.
[Side-Effect Policy]
  Read-only SQLite/CSV access; no filesystem writes or device context.
"""
from __future__ import annotations

import csv
import os
import re
import sqlite3
import stat
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from decimal import DecimalException
from itertools import islice, pairwise
from statistics import median
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from mindie_agent.profiler.sources.events import ProfilerError, ProfilerQueryError, ProfilerSchemaError, ProfilerUsageError, Window
from mindie_agent.profiler.sources.sources_csv import CsvSource, probe_csv
from mindie_agent.profiler.sources.sources_db_schema import _timing_span
from mindie_agent.profiler.sources.sql import open_readonly
from .inventory import _native_windows, inventory_profile
from .segment import RankSource, chrome_event, chrome_step_windows, iter_chrome_rows
from .scene_detector import STEADY, SteadyStateConfig, StepSample, detect_steady_window
from mindie_agent.profiler.sources.sources_trace_stream import _ns_from_us

MAX_AUTO_STEPS = 8
STEADY_TOLERANCE = 0.10
_AUTO_PROBE_TIMEOUT_S = 1.0
_STEP_COLUMNS = ("Step ID", "Step", "step_id", "step")
_STEP_START_COLUMNS = ("Step Start Time(us)", "Start Time(us)", "start_us")
_STAGE_COLUMNS = ("Stage(us)", "Stage", "Stage Time(us)")


def _resolve_jobs(jobs: int | None, count: int) -> int:
    if jobs is None:
        return 1 if count <= 1 else max(1, min(count, os.cpu_count() or 4, 8))
    if isinstance(jobs, bool) or not isinstance(jobs, int) or jobs < 1:
        raise ProfilerUsageError("jobs must be a positive integer")
    return jobs


class NoAutoStepWindows(ProfilerUsageError):
    """The source is readable but provides no common defensible step windows."""


def _cadence_windows(spans):
    ordered = sorted(spans)
    if len(ordered) < 9:
        return []
    cursor = ordered[0][1]
    gaps = []
    for index, (start, end) in enumerate(ordered[1:], 1):
        if start > cursor:
            gaps.append((index, start - cursor))
        cursor = max(cursor, end)
    typical = median(right - left for left, right in ordered)
    if gaps:
        typical = max(typical, median(gap for _, gap in gaps))
    def _segment(threshold_ns: float, *, trimmed: bool) -> list[dict[str, Any]]:
        cuts = [index for index, gap in gaps if gap >= threshold_ns]
        bounds = [0, *cuts, len(ordered)]
        counts = [right - left for left, right in pairwise(bounds)]
        if len(counts) < 3 or min(counts) < 2:
            return []
        if not trimmed and max(counts) > 1.25 * min(counts):
            return []
        if trimmed:
            sorted_c = sorted(counts)
            mid_c = sorted_c[len(sorted_c) // 6 : max(len(sorted_c) // 6 + 2, 5 * len(sorted_c) // 6)]
            if min(mid_c) < 2 or max(mid_c) > 1.35 * min(mid_c):
                return []
        spans_by_step = [(ordered[left][0], max(end for _, end in ordered[left:right]))
                         for left, right in pairwise(bounds)]
        period = [second[0] - first[0] for first, second in pairwise(spans_by_step)]
        if not trimmed and max(period) > 1.25 * min(period):
            return []
        if trimmed:
            sorted_p = sorted(period)
            mid_p = sorted_p[len(sorted_p) // 6 : max(len(sorted_p) // 6 + 2, 5 * len(sorted_p) // 6)]
            if min(mid_p) <= 0 or max(mid_p) > 1.45 * min(mid_p):
                return []
        return [{"source_table": "kernel_cadence_sync_gap", "step": index, "start_ns": start,
                 "end_ns": end, "duration_ms": (end - start) / 1_000_000}
                for index, (start, end) in enumerate(spans_by_step)]

    for threshold, trimmed in (
        (typical * 6, False),
        (max(typical * 3, 25_000), True),
        (max(typical * 25, 250_000), True),
        (max(typical * 100, 1_500_000), True),
        (max(typical * 300, 8_000_000), True),
    ):
        found = _segment(threshold, trimmed=trimmed)
        if found:
            return found
    return []



_MISSING_OP_TOKENS = frozenset({"", "n/a", "na", "none", "null", "unknown", "-"})


def _op_token(op_type: str | None, name: str | None) -> str:
    op_text = (op_type or "").strip()
    if op_text.lower() in _MISSING_OP_TOKENS:
        op_text = ""
    raw = (op_text or (name or "").strip()).lower()
    if not raw:
        return ""
    for prefix in ("aclnnop", "aclnn"):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
    return raw.split("_", 1)[0][:32]


def _op_period_windows(samples: Sequence[tuple[int, int, str]]) -> list[dict[str, Any]]:
    """Detect repeating step boundaries from ordered operator periodicity when gaps overlap."""
    ordered = sorted(samples, key=lambda item: (item[0], item[1]))
    n = len(ordered)
    if n < 32:
        return []
    tokens = [item[2] for item in ordered]
    from collections import Counter

    positions: dict[str, list[int]] = {}
    for idx, tok in enumerate(tokens):
        if tok:
            positions.setdefault(tok, []).append(idx)

    max_freq = max(4, n // 8)
    anchor_cands = [pos for pos in positions.values() if 5 <= len(pos) <= max_freq]
    anchor_cands.sort(key=len)

    best_windows: list[dict[str, Any]] = []
    best_score: tuple[bool, int, int] = (False, 0, 0)
    seen_strides: set[int] = set()

    for pos in anchor_cands[:16]:
        raw_deltas = [pos[i] - pos[i - 1] for i in range(1, len(pos)) if pos[i] - pos[i - 1] >= 8]
        if len(raw_deltas) < 4:
            continue
        stride = int(median(raw_deltas))
        if stride < 8 or stride > n // 4 or stride in seen_strides:
            continue
        seen_strides.add(stride)

        chain = [pos[0]]
        for idx in pos[1:]:
            gap_ops = idx - chain[-1]
            if 0.80 * stride <= gap_ops <= 1.25 * stride:
                chain.append(idx)
            elif gap_ops > 1.25 * stride:
                if len(chain) >= 5:
                    break
                chain = [idx]
        if len(chain) < 5:
            continue
        bounds = [(chain[i], chain[i + 1]) for i in range(len(chain) - 1)]
        if chain[0] >= int(0.85 * stride):
            bounds.insert(0, (max(0, chain[0] - stride), chain[0]))
        if n - chain[-1] >= int(0.85 * stride):
            bounds.append((chain[-1], min(n, chain[-1] + stride)))

        ref_left, ref_right = bounds[len(bounds) // 2]
        ref_counts = Counter(tokens[ref_left:ref_right])
        ref_total = max(1, ref_right - ref_left)
        kept: list[tuple[int, int]] = []
        for left, right in bounds:
            cur_counts = Counter(tokens[left:right])
            overlap = sum(min(ref_counts[k], cur_counts[k]) for k in ref_counts)
            if overlap >= 0.80 * ref_total:
                kept.append((left, right))
        if len(kept) < 4:
            continue
        durs = sorted(
            max(0, max(item[1] for item in ordered[left:right]) - ordered[left][0])
            for left, right in kept
        )
        mid_d = durs[len(durs) // 6 : max(len(durs) // 6 + 2, 5 * len(durs) // 6)]
        if not mid_d or min(mid_d) <= 0 or max(mid_d) > 1.50 * min(mid_d):
            continue
        coverage = sum(right - left for left, right in kept)
        if coverage < 0.35 * n:
            continue
        # Prefer the coarsest (outer step) period once coverage explains >=75% of the stream.
        score = (coverage >= 0.75 * n, stride, coverage)
        if score > best_score:
            best_score = score
            best_windows = [
                {
                    "source_table": "kernel_cadence_op_period",
                    "step": idx,
                    "start_ns": ordered[left][0],
                    "end_ns": max(item[1] for item in ordered[left:right]),
                    "duration_ms": (
                        max(item[1] for item in ordered[left:right]) - ordered[left][0]
                    ) / 1_000_000,
                }
                for idx, (left, right) in enumerate(kept)
            ]
    return best_windows


def _db_op_period_windows(
    con: sqlite3.Connection, tables: set[str], cap: int,
) -> list[dict[str, Any]]:
    if "TASK" not in tables or "COMPUTE_TASK_INFO" not in tables:
        return []
    task_cols = {str(row[1]) for row in con.execute("PRAGMA table_info(TASK)")}
    compute_cols = {str(row[1]) for row in con.execute("PRAGMA table_info(COMPUTE_TASK_INFO)")}
    if not {"startNs", "endNs", "globalTaskId"} <= task_cols or "globalTaskId" not in compute_cols:
        return []
    has_strings = "STRING_IDS" in tables
    joins = ["LEFT JOIN COMPUTE_TASK_INFO AS c ON c.globalTaskId = t.globalTaskId"]
    if has_strings and "opType" in compute_cols:
        joins.append("LEFT JOIN STRING_IDS AS so ON typeof(c.opType) = 'integer' AND so.id = c.opType")
        op_expr = "COALESCE(so.value, CAST(c.opType AS TEXT), '')"
    elif "opType" in compute_cols:
        op_expr = "COALESCE(CAST(c.opType AS TEXT), '')"
    else:
        op_expr = "''"
    if has_strings and "name" in compute_cols:
        joins.append("LEFT JOIN STRING_IDS AS sn ON typeof(c.name) = 'integer' AND sn.id = c.name")
        name_expr = "COALESCE(sn.value, CAST(c.name AS TEXT), '')"
    elif "name" in compute_cols:
        name_expr = "COALESCE(CAST(c.name AS TEXT), '')"
    else:
        name_expr = "''"
    sql = (
        f"SELECT t.startNs, t.endNs, {op_expr}, {name_expr} "
        f"FROM TASK AS t {' '.join(joins)} ORDER BY t.startNs LIMIT ?"
    )
    samples: list[tuple[int, int, str]] = []
    for start_raw, end_raw, op_type, name in con.execute(sql, (cap,)):
        span = _timing_span(start_raw, end_raw)
        if span is not None:
            samples.append((span[0], span[1], _op_token(str(op_type or ""), str(name or ""))))
    return _op_period_windows(samples)


def _native_windows_for_source(source: RankSource, *, timeout_s: float) -> tuple[list[dict[str, Any]], str]:
    deadline = time.perf_counter() + timeout_s
    cap = 32_768

    def _csv_cadence_windows() -> tuple[list[dict[str, Any]], str]:
        csv_path = getattr(source, "csv_path", None)
        if csv_path:
            csv_source = CsvSource(probe_csv(csv_path), rank_id=source.rank_id, rank_index=source.rank_index)
            with closing(csv_source.iter_events(timeout_s=timeout_s)) as events:
                raw_events = list(islice(events, cap))
            wins = _cadence_windows((event.start_ns, event.end_ns) for event in raw_events)
            if wins:
                return wins, "kernel_cadence_sync_gap"
            op_wins = _op_period_windows([
                (event.start_ns, event.end_ns, _op_token(event.op_type, event.name))
                for event in raw_events
            ])
            if op_wins:
                return op_wins, "kernel_cadence_op_period"
        return [], "step_trace_time.csv"

    if source.kind == "db" and source.db_path:
        with closing(open_readonly(source.db_path, timeout_s=timeout_s, allow_pragma=True)) as con:
            try:
                tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                windows, _ = _native_windows(con, tables)
                if not windows and "TASK" in tables:
                    spans = con.execute("SELECT startNs, endNs FROM TASK ORDER BY startNs LIMIT ?", (cap,))
                    windows = _cadence_windows(span for row in spans if (span := _timing_span(*row)))
                if not windows and "TASK" in tables:
                    windows = _db_op_period_windows(con, tables, cap)
            except ProfilerSchemaError as exc:
                raise ProfilerSchemaError(f"{source.db_path}: {exc}") from exc
            except sqlite3.Error as exc:
                error = ProfilerQueryError if "interrupt" in str(exc).lower() else ProfilerSchemaError
                raise error(f"{Path(source.db_path).name}: auto-step probe failed: {exc}") from exc
        if windows:
            tables_used = sorted({str(item.get("source_table")) for item in windows if item.get("source_table")})
            return windows, "+".join(tables_used) or "STEP_TIME"
        return [], "STEP_TIME"
    if source.kind == "trace":
        windows = list(chrome_step_windows(source.trace_path, timeout_s=timeout_s, max_rows=5_000_000))
        if windows:
            return windows, "ProfilerStep#"
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            raise ProfilerQueryError("auto-step Chrome trace probe exceeded its query budget")
        rows = iter_chrome_rows(source.trace_path, timeout_s=remaining, max_rows=5_000_000)
        with closing(rows):
            events = (chrome_event(source, index, row) for index, row in rows)
            raw_events = list(islice((event for event in events if event is not None), cap))
        wins = _cadence_windows((event.start_ns, event.end_ns) for event in raw_events)
        if wins:
            return wins, "kernel_cadence_sync_gap"
        op_wins = _op_period_windows([
            (event.start_ns, event.end_ns, _op_token(event.op_type, event.name))
            for event in raw_events
        ])
        if op_wins:
            return op_wins, "kernel_cadence_op_period"
        return [], "kernel_cadence_sync_gap"
    if source.kind != "csv":
        return [], "unavailable"
    rank_dir = Path(source.rank_dir)
    path = rank_dir / "step_trace_time.csv"
    try:
        try:
            path.lstat()
        except FileNotFoundError:
            candidates = sorted(rank_dir.glob("step_trace_time*.csv"))
            if not candidates:
                candidates = sorted((rank_dir / "mindstudio_profiler_output").glob("step_trace_time*.csv"))
            path = candidates[-1] if candidates else None
        if path is not None and not stat.S_ISREG(path.stat().st_mode):
            raise ProfilerSchemaError(f"{path}: row 1: step marker must be a regular file")
    except TimeoutError:
        raise
    except OSError as exc:
        raise ProfilerSchemaError(f"{path}: row 1: cannot inspect step marker: {exc}") from exc
    if path is None:
        return _csv_cadence_windows()
    rows: list[dict[str, Any]] = []
    reader = None
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            header = reader.fieldnames or []
            columns = (_STEP_COLUMNS, _STEP_START_COLUMNS, _STAGE_COLUMNS)
            if len(header) != len(set(header)) or any(not set(group).intersection(header) for group in columns):
                raise ProfilerSchemaError(f"{path}: row 1: invalid step marker header")
            for index, row in enumerate(reader):
                if index % 1024 == 0 and time.perf_counter() >= deadline:
                    raise ProfilerQueryError("step_trace_time.csv probe exceeded its query budget")
                if index >= 20_000:
                    raise ProfilerQueryError(f"{path}: step marker row budget 20000 exceeded")
                step_text = next((row[name].strip() for name in _STEP_COLUMNS
                                  if isinstance(row.get(name), str) and row[name].strip()), None)
                stage = next((row[name].strip() for name in _STAGE_COLUMNS
                              if isinstance(row.get(name), str) and row[name].strip()), None)
                start_text = next((row[name].strip() for name in _STEP_START_COLUMNS
                                   if isinstance(row.get(name), str) and row[name].strip()), None)
                if step_text is None or re.fullmatch(r"[0-9]+", step_text) is None:
                    raise ProfilerSchemaError(f"{path}: row {reader.line_num}: expected an integer step ID")
                try:
                    step = int(step_text)
                except ValueError as exc:
                    raise ProfilerSchemaError(f"{path}: row {reader.line_num}: invalid step ID") from exc
                try:
                    start_ns, span_ns = _ns_from_us(start_text), _ns_from_us(stage)
                except DecimalException as exc:
                    raise ProfilerSchemaError(f"{path}: row {reader.line_num}: invalid step timing") from exc
                if None in row or any(value is None for value in row.values()) or (
                    start_ns is None or span_ns is None or span_ns <= 0
                ):
                    raise ProfilerSchemaError(f"{path}: row {reader.line_num}: expected a start time and positive span")
                rows.append({"source_table": "step_trace_time.csv", "step": step,
                             "name": f"Step#{step}", "start_ns": start_ns,
                             "end_ns": start_ns + span_ns,
                             "duration_ms": span_ns / 1_000_000.0})
    except TimeoutError:
        raise
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ProfilerSchemaError(f"{path}: row {max(1, reader.line_num) if reader else 1}: {exc}") from exc
    if not rows:
        raise ProfilerSchemaError(f"{path}: row 1: step marker file contains no data rows")
    return rows, "step_trace_time.csv"


def _steps_by_id(windows: Iterable[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    selected: dict[int, dict[str, Any]] = {}
    for item in windows:
        step = item.get("step")
        if not isinstance(step, int) or isinstance(step, bool):
            continue
        start_ns, end_ns = item.get("start_ns"), item.get("end_ns")
        if not isinstance(start_ns, int) or not isinstance(end_ns, int) or end_ns <= start_ns:
            continue
        current = selected.get(step)
        if current is None or (current.get("source_table") != "STEP_TIME"
                               and item.get("source_table") == "STEP_TIME"):
            selected[step] = dict(item)
    return selected


def select_steps(
    steps: dict[int, dict[str, Any]], *, max_steps: int = MAX_AUTO_STEPS,
) -> tuple[list[int], str, list[int], list[dict[str, Any]]]:
    """Select post-warmup steady step IDs and explain the selection basis."""
    ordered = sorted(steps)
    if not ordered:
        return [], "", [], []
    limitations: list[dict[str, Any]] = []
    if len(ordered) >= 4:
        samples = [
            StepSample(step=step, wall_ms=float(
                (steps[step]["end_ns"] - steps[step]["start_ns"]) / 1_000_000.0))
            for step in ordered if step != ordered[0]
        ]
        steady = detect_steady_window(
            samples, config=SteadyStateConfig(
                relative_tolerance=STEADY_TOLERANCE, min_steady_steps=3))
        if steady.status == STEADY and steady.steady_steps:
            chosen = [step for step in ordered if step in set(steady.steady_steps)][:max_steps]
            if chosen:
                warmup = [step for step in ordered if step < min(chosen)]
                return chosen, "native_step_auto_steady", warmup, limitations
    if len(ordered) >= 2:
        chosen = ordered[1:1 + max_steps]
        return chosen, "native_step_auto_post_warmup", [ordered[0]], limitations
    limitations.append({
        "severity": "medium",
        "code": "single_native_step_warmup_unexcluded",
        "message": "Only one native step exists; warmup cannot be distinguished from steady state.",
    })
    return ordered[:1], "native_step_auto_single", [], limitations


def resolve_auto_step_windows(
    root: str | Path, sources: Sequence[RankSource], *,
    max_steps: int = MAX_AUTO_STEPS, timeout_s: float = 5.0,
) -> tuple[dict[str, list[Window]], dict[str, Any]]:
    """Resolve one local-clock window list per rank for common native step IDs."""
    if not sources:
        raise ProfilerUsageError("auto-step requires at least one discovered rank source")
    per_rank: dict[str, dict[int, dict[str, Any]]] = {}
    table_by_rank: dict[str, str] = {}
    deadline = time.perf_counter() + max(0.1, float(timeout_s)) * max(1, len(sources))
    for source in sources:
        if time.perf_counter() > deadline:
            raise ProfilerUsageError("auto-step native marker discovery exceeded the query budget")
        windows, table = _native_windows_for_source(
            source, timeout_s=max(0.1, float(timeout_s)))
        per_rank[source.rank_id] = _steps_by_id(windows)
        table_by_rank[source.rank_id] = table
    common = set.intersection(*(set(items) for items in per_rank.values())) if per_rank else set()
    cadence_tables = {table for table in table_by_rank.values() if table.startswith("kernel_cadence")}
    if cadence_tables and (len(cadence_tables) != 1 or len(set(table_by_rank.values())) != 1):
        common = set()
    if not common:
        missing = ", ".join(
            f"{rank}={sorted(items)}" for rank, items in sorted(per_rank.items()))
        raise NoAutoStepWindows(
            "auto-step found no common native STEP_TIME/ProfilerStep# or kernel-cadence step IDs across "
            f"selected ranks ({missing}). Pass --step-window STEP=START:END with local "
            "timestamps, or --full-range for the whole capture.")
    representative = per_rank[sources[0].rank_id]
    chosen, basis, warmup, limitations = select_steps(
        {step: representative[step] for step in common}, max_steps=max_steps)
    coverage_gap = {
        rank: sorted(common - set(items)) for rank, items in per_rank.items()
        if common - set(items)
    }
    if coverage_gap:
        raise ProfilerUsageError(
            "auto-step rank coverage is incomplete for the selected steps: "
            + ", ".join(f"{rank}=missing{steps}" for rank, steps in sorted(coverage_gap.items()))
            + "; pass explicit per-rank --step-window bounds instead.")
    windows_by_rank: dict[str, list[Window]] = {}
    for source in sources:
        rank_windows: list[Window] = []
        chosen_tables: set[str] = set()
        for step in chosen:
            item = per_rank[source.rank_id][step]
            src_table = str(item.get("source_table") or "STEP_TIME")
            chosen_tables.add(src_table)
            rank_windows.append(Window(
                start_ns=int(item["start_ns"]), end_ns=int(item["end_ns"]),
                step=int(step), label=f"step={int(step)}",
                source=src_table,
                clock=None,
            ))
        if chosen_tables:
            ordered_tables = sorted(chosen_tables)
            table_by_rank[source.rank_id] = (
                ordered_tables[0] if len(ordered_tables) == 1 else "+".join(ordered_tables)
            )
        windows_by_rank[source.rank_id] = rank_windows
    if cadence_tables:
        basis = next(iter(cadence_tables))
        msg = (
            "Step bounds and ordinal IDs were inferred from recurring operator-sequence periodicity."
            if basis == "kernel_cadence_op_period"
            else "Step bounds and ordinal IDs were inferred from recurring device-kernel gaps."
        )
        limitations.append({"code": "inferred_step_windows", "severity": "medium", "message": msg})
    provenance = {
        "mode": "auto_step",
        "selection_basis": basis,
        "source_table": table_by_rank.get(sources[0].rank_id),
        "source_tables": dict(sorted(table_by_rank.items())),
        "selected_steps": list(chosen),
        "warmup_excluded_steps": list(warmup),
        "native_step_count": len(common),
        "rank_count": len(sources),
        "window_scope": "per_rank_local_clock",
        "clock_alignment_declared": False,
        "limitations": limitations,
    }
    return windows_by_rank, provenance


def _discovered_steps(root: Path, ranks: Sequence[str] | None, timeout_s: float) -> tuple[list[int], dict[int, dict[str, Any]], str]:
    inventory = inventory_profile(root, timeout_s=timeout_s)
    rank_rows = list(inventory.get("ranks") or ())
    if ranks:
        wanted = {str(item) for item in ranks}
        rank_rows = [row for row in rank_rows if str(row.get("rank_id")) in wanted] or rank_rows
    merged: dict[int, dict[str, Any]] = {}
    for row in rank_rows:
        for step, item in _steps_by_id(row.get("native_step_windows") or ()).items():
            merged.setdefault(step, item)
    return sorted(merged), merged, str(inventory.get("root") or root)


def format_missing_window_error(
    root: str | Path, ranks: Sequence[str] | None = None, *, timeout_s: float = _AUTO_PROBE_TIMEOUT_S,
) -> str:
    """Actionable usage error: discovered steps plus exact copy-pasteable commands."""
    path = Path(root).expanduser()
    head = ("analyze requires an explicit window selection (--auto-step, "
            "--step-window STEP=START:END, --steps-file, --window START:END, "
            "or --full-range).")
    try:
        steps, by_id, resolved_root = _discovered_steps(
            path, ranks, max(0.1, float(timeout_s)))
    except TimeoutError:
        raise
    except ProfilerSchemaError:
        raise
    except (OSError, ProfilerError) as exc:
        detail = f"Could not discover native steps in {path}: {exc}"
    else:
        detail = f"No native STEP_TIME / ProfilerStep# markers were found in {path}."
        if steps:
            chosen, _, _, _ = select_steps(by_id)
            steady = chosen or steps[:1]
            span = by_id[steady[0]]
            return (
                f"{head}\nDiscovered {len(steps)} native steps ({steps[0]}..{steps[-1]}; "
                f"post-warmup steady candidates: {steady[0]}..{steady[-1]}) in {resolved_root}:\n"
                f"  Recommended steady-state: mindie profiler analyze --root {path} --auto-step\n"
                f"  Explicit step window:     mindie profiler analyze --root {path} "
                f"--step-window {steady[0]}={span['start_ns']}:{span['end_ns']} --unit ns\n"
                f"  Whole capture (w/ warmup): mindie profiler analyze --root {path} --full-range"
            )
    return (
        f"{head}\n{detail}\n"
        f"  Whole capture: mindie profiler analyze --root {path} --full-range\n"
        f"  Explicit span: mindie profiler analyze --root {path} --window START:END --unit us"
    )


def collect_rank_observations_parallel(
    sources: Sequence[Any],
    windows_by_rank: dict[str, list[Window]] | None,
    *,
    reader: Callable[[Any, list[Window] | None], Any],
    jobs: int | None = None,
) -> list[Any]:
    """Read each rank with its own local windows and deterministic ordering."""
    return parallel_map(
        sources,
        lambda item: reader(
            item, windows_by_rank.get(item.rank_id) if windows_by_rank else None),
        jobs=jobs,
    )


def parallel_map(items: Sequence[Any], worker: Callable[[Any], Any], *, jobs: int | None = None) -> list[Any]:
    """Run ``worker`` over items with deterministic ordering and bounded threads."""
    resolved = _resolve_jobs(jobs, len(items))
    if resolved <= 1 or len(items) <= 1:
        return [worker(item) for item in items]
    with ThreadPoolExecutor(max_workers=resolved) as pool:
        return list(pool.map(worker, items))


__all__ = [
    "MAX_AUTO_STEPS", "collect_rank_observations_parallel",
    "format_missing_window_error", "parallel_map",
    "resolve_auto_step_windows", "select_steps",
]
