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
  * Without native markers, use complete primary forwards from the same source.
    Never invent scheduler step IDs or borrow a companion export's timestamps.
[Timeouts & Locks]
  Each rank probe is bounded by ``timeout_s`` (SQLite progress handler or CSV
  row budget); the fan-out pool is bounded by ``jobs`` and holds no locks.
[Side-Effect Policy]
  Read-only SQLite/CSV access; no filesystem writes or device context.
"""
from __future__ import annotations

import csv
import math
import os
import re
import sqlite3
import stat
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from decimal import DecimalException
from pathlib import Path
from typing import Any, TypeVar

from mindie_agent.core.trace_structure import LayerTiming, StepMarker, detect_structure
from mindie_agent.profiler.sources.events import (
    ProfilerError,
    ProfilerQueryError,
    ProfilerSchemaError,
    ProfilerUsageError,
    QueryStats,
    StructureScan,
    Window,
    structure_event,
)
from mindie_agent.profiler.sources.request_timings import read_request_overlap
from mindie_agent.profiler.sources.sources_csv import CsvSource, probe_csv
from mindie_agent.profiler.sources.sources_trace_stream import _ns_from_us
from mindie_agent.profiler.sources.sql import open_readonly

from .classify import classify_ordered, model_block
from .decode import DecodeSelection, select_decode
from .inventory import _native_windows, inventory_profile
from .scene_detector import STEADY, SteadyStateConfig, StepSample, detect_steady_window
from .segment import RankSource, chrome_step_windows

MAX_AUTO_STEPS = 8
STEADY_TOLERANCE = 0.10
_AUTO_PROBE_TIMEOUT_S = 1.0
_STEP_COLUMNS = ("Step ID", "Step", "step_id", "step")
_STEP_START_COLUMNS = ("Step Start Time(us)", "Start Time(us)", "start_us")
_STAGE_COLUMNS = ("Stage(us)", "Stage", "Stage Time(us)")
_CANN_SUMMARY_METRICS = (
    "Computing", "Communication(Not Overlapped)", "Overlapped", "Communication",
    "Free", "Stage", "Bubble", "Communication(Not Overlapped and Exclude Receive)", "Preparing",
)
_NATIVE_MARKER_LIMIT = 20_000


_MAX_EXPLICIT_ANALYZE_JOBS = 64


def _resolve_jobs(jobs: int | None, count: int) -> int:
    if jobs is None:
        return 1 if count <= 1 else max(1, min(count, os.cpu_count() or 4, 8))
    if isinstance(jobs, bool) or not isinstance(jobs, int) or jobs < 1:
        raise ProfilerUsageError("jobs must be a positive integer")
    return max(1, min(jobs, max(1, count), _MAX_EXPLICIT_ANALYZE_JOBS))


class NoAutoStepWindows(ProfilerUsageError):
    """The source is readable but provides no common defensible step windows."""


def _native_windows_for_source(
    source: RankSource, *, timeout_s: float,
) -> tuple[list[dict[str, Any]], str]:
    if source.kind == "db" and source.db_path:
        with closing(open_readonly(source.db_path, timeout_s=timeout_s, allow_pragma=True)) as con:
            try:
                tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                windows, _ = _native_windows(con, tables, limit=_NATIVE_MARKER_LIMIT)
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
        with closing(chrome_step_windows(source.trace_path, timeout_s=timeout_s, max_rows=5_000_000)) as steps:
            windows = []
            for step in steps:
                if len(windows) == _NATIVE_MARKER_LIMIT:
                    raise ProfilerQueryError("Chrome step marker row budget exceeded")
                windows.append(step)
        return windows, "ProfilerStep#"
    if source.kind == "csv":
        rows, _ = _csv_step_markers(source, timeout_s=timeout_s)
        return rows, "step_trace_time.csv"
    return [], "unavailable"


def _cann_summary_row(row: dict, path: Path, line: int) -> dict[str, Any]:
    if None in row or any(value is None for value in row.values()):
        raise ProfilerSchemaError(f"{path}: row {line}: invalid CANN step summary row")
    metrics = {}
    for column in _CANN_SUMMARY_METRICS:
        raw = row.get(column, "").strip()
        if not raw:
            continue
        try:
            number = float(raw)
        except ValueError as exc:
            raise ProfilerSchemaError(f"{path}: row {line}: invalid {column} metric") from exc
        if not math.isfinite(number):
            raise ProfilerSchemaError(f"{path}: row {line}: non-finite {column} metric")
        metrics[column] = number
    return {"device_id": row["Device_id"].strip() or None, "step_label": row["Step"].strip() or None,
            "metrics_us": metrics}


def _csv_step_markers(source: RankSource, *, timeout_s: float) -> tuple[list[dict], list[dict]]:
    deadline = time.perf_counter() + timeout_s
    rank_dir = Path(source.rank_dir)
    csv_dir = Path(source.csv_path).parent if source.csv_path else rank_dir
    path = csv_dir / "step_trace_time.csv"
    try:
        try:
            path.lstat()
        except FileNotFoundError:
            candidates = sorted(csv_dir.glob("step_trace_time*.csv"))
            if not candidates and csv_dir != rank_dir:
                candidates = sorted(rank_dir.glob("step_trace_time*.csv"))
            if not candidates:
                candidates = sorted((rank_dir / "mindstudio_profiler_output").glob("step_trace_time*.csv"))
            if not candidates:
                return [], []
            path = candidates[-1]
        if not stat.S_ISREG(path.stat().st_mode):
            raise ProfilerSchemaError(f"{path}: row 1: step marker must be a regular file")
    except TimeoutError:
        raise
    except OSError as exc:
        raise ProfilerSchemaError(f"{path}: row 1: cannot inspect step marker: {exc}") from exc
    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    reader = None
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            header = reader.fieldnames or []
            columns = (_STEP_COLUMNS, _STEP_START_COLUMNS, _STAGE_COLUMNS)
            summary_only = (
                {"Device_id", "Step", "Computing", "Stage"} <= set(header)
                and not set(_STEP_START_COLUMNS).intersection(header)
            )
            if len(header) != len(set(header)) or (
                not summary_only and any(not set(group).intersection(header) for group in columns)
            ):
                raise ProfilerSchemaError(f"{path}: row 1: invalid step marker header")
            for index, row in enumerate(reader):
                if index % 1024 == 0 and time.perf_counter() >= deadline:
                    raise ProfilerQueryError("step_trace_time.csv probe exceeded its query budget")
                if index >= _NATIVE_MARKER_LIMIT:
                    raise ProfilerQueryError(f"{path}: step marker row budget 20000 exceeded")
                if summary_only:
                    summaries.append(_cann_summary_row(row, path, reader.line_num))
                    continue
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
    if not rows and not summaries:
        raise ProfilerSchemaError(f"{path}: row 1: step marker file contains no data rows")
    return rows, summaries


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



def _probe_csv_structure(
    source: RankSource, markers: Sequence[StepMarker], *, timeout_s: float, max_rows: int,
) -> StructureScan:
    schema = probe_csv(source.csv_path)
    scan = CsvSource(schema, rank_id=source.rank_id, rank_index=source.rank_index)
    stats = QueryStats(source.rank_id, "structure_probe", budget=max_rows)
    timings: list[LayerTiming] = []
    # Structure projection uses timing, operator identity and tensor geometry.
    with closing(scan.iter_events(
        max_rows=max_rows, timeout_s=timeout_s, stats=stats, _retain_evidence=lambda: False,
    )) as events:
        rows = (
            structure_event(event, index, block="FFN" if event.in_ffn_pattern else model_block(event.block))
            for index, event in enumerate(classify_ordered(events))
        )
        structure = detect_structure(rows, markers, layer_timings=timings)
    return StructureScan(structure, tuple(timings))


def _probe_db_structure(
    path: str, *, max_rows: int, remaining: Callable[[], float],
) -> StructureScan | None:
    """Probe only the selected DB, under the same rank deadline and event budget."""
    from ..sources.sources_db import DbSource, probe_db

    try:
        source = DbSource(probe_db(path, timeout_s=remaining()))
    except ProfilerSchemaError as exc:
        raise NoAutoStepWindows(
            f"No native steps and no usable task schema for detecting forwards: {exc}. "
            "Select a profiling DB or inspect the capture with --full-range."
        ) from exc
    span = source.capture_range_ns(timeout_s=remaining())
    if span is None:
        return None
    events, _ = source.iter_window(
        Window(*span, label="structure_probe"), max_rows=max_rows, timeout_s=remaining(), include_pmu=False,
    )
    timings: list[LayerTiming] = []
    rows = (
        structure_event(event, index, block="FFN" if event.in_ffn_pattern else model_block(event.block))
        for index, event in enumerate(classify_ordered(events))
        if event.duration_ns and not event.is_hccl_aicpu_shadow
    )
    result = detect_structure(rows, (), layer_timings=timings)
    return StructureScan(result, tuple(timings)) if result.complete_forward_count else None


def resolve_decode_windows(
    root: Path, sources: Sequence[RankSource], *, timeout_s: float, csv_timeout_s: float, max_rows: int,
) -> DecodeSelection:
    """Probe one local clock, then account only the selected cycles through the normal readers."""
    if len(sources) != 1 or sources[0].kind not in {"db", "csv"}:
        raise ProfilerUsageError("--decode-requests needs a single DB or CSV clock. Select one --rank.")
    overlap = read_request_overlap(root)
    source = sources[0]
    deadline = time.perf_counter() + (csv_timeout_s if source.kind == "csv" else timeout_s)

    def remaining() -> float:
        left = deadline - time.perf_counter()
        if left <= 0:
            raise ProfilerQueryError("Decode forward discovery exceeded its query budget")
        return left

    if source.kind == "db" and source.db_path:
        scan = _probe_db_structure(source.db_path, max_rows=max_rows, remaining=remaining)
    elif source.csv_path:
        scan = _probe_csv_structure(source, (), timeout_s=remaining(), max_rows=max_rows)
    else:
        raise ProfilerUsageError("Missing timing source for decode selection")
    remaining()
    if scan is None:
        raise ProfilerUsageError("No complete backbone found. Check --rank or supply a measured --window.")
    return select_decode(overlap, scan.structure)


def resolve_auto_step_windows(
    root: str | Path, sources: Sequence[RankSource], *,
    max_steps: int = MAX_AUTO_STEPS, timeout_s: float = 5.0,
    csv_timeout_s: float | None = None,
    max_rows: int = 1_000_000, capture_structure: dict[str, StructureScan] | None = None,
    jobs: int | None = None,
) -> tuple[dict[str, list[Window]], dict[str, Any]]:
    """Resolve local-clock windows from native steps or complete primary forwards."""
    if not sources:
        raise ProfilerUsageError("auto-step requires at least one discovered rank source")
    per_rank: dict[str, dict[int, dict[str, Any]]] = {}
    table_by_rank: dict[str, str] = {}
    summaries_by_rank: dict[str, list[dict]] = {}
    forward_windows: dict[str, list[Window]] = {}
    capture_steps: set[int] = set()
    csv_budget = timeout_s if csv_timeout_s is None else csv_timeout_s
    resolved_jobs = _resolve_jobs(jobs, len(sources))
    wave_budget = max(csv_budget if source.kind == "csv" else timeout_s for source in sources)
    deadline = time.perf_counter() + math.ceil(len(sources) / resolved_jobs) * wave_budget
    collect_structure = capture_structure is not None

    def _probe_source(source: RankSource) -> tuple[
        str, list[dict[str, Any]], str, list[dict], StructureScan | None, list[Window] | None,
    ]:
        rank_deadline = deadline
        if source.kind != "csv":
            rank_deadline = min(deadline, time.perf_counter() + timeout_s)

        def remaining() -> float:
            left = rank_deadline - time.perf_counter()
            if left <= 0:
                raise ProfilerQueryError("auto-step native marker discovery exceeded the query budget")
            return left

        summaries: list[dict] = []
        scan = None
        forward_win = None
        if source.kind == "csv":
            windows, summaries = _csv_step_markers(source, timeout_s=min(csv_budget, remaining()))
            table = "step_trace_time.csv"
            if source.csv_path and (not windows or collect_structure):
                scan = _probe_csv_structure(source, _step_markers(windows), max_rows=max_rows, timeout_s=remaining())
        else:
            windows, table = _native_windows_for_source(source, timeout_s=remaining())
            if not windows and source.kind == "db" and source.db_path:
                scan = _probe_db_structure(source.db_path, max_rows=max_rows, remaining=remaining)
        if not windows and scan is not None and scan.structure.complete_forward_count:
            primary = scan.structure.components[0]
            measured = [
                forward for forward in scan.structure.forwards
                if forward.complete and forward.component == primary.component
                and forward.layer_count == primary.layer_count
            ]
            if len(measured) > 1:
                measured = measured[1:]
            forward_win = [
                Window(item.start_ns, item.end_ns, label=f"forward={index}", source="measured_forward")
                for index, item in enumerate(measured[:max_steps], 1)
            ]
        elif not windows and summaries:
            forward_win = []
        remaining()
        return source.rank_id, windows, table, summaries, scan, forward_win

    for rank_id, windows, table, summaries, scan, forward_win in parallel_map(sources, _probe_source, jobs=jobs):
        if summaries:
            summaries_by_rank[rank_id] = summaries
        if capture_structure is not None and scan is not None:
            capture_structure[rank_id] = scan
        if forward_win is not None:
            forward_windows[rank_id] = forward_win
        per_rank[rank_id] = _steps_by_id(windows)
        capture_steps.update(per_rank[rank_id])
        table_by_rank[rank_id] = table
    common = set.intersection(*(set(items) for items in per_rank.values())) if per_rank else set()
    if not common and forward_windows:
        full_or_forward_windows: dict[str, list[Window]] = {}
        for source in sources:
            local = forward_windows.get(source.rank_id, [])
            full_or_forward_windows[source.rank_id] = local or [
                Window(-(2**63), 2**63 - 1, label="full_range", source="full_range")
            ]
        return full_or_forward_windows, {
            "mode": "auto_step", "selection_basis": (
                "measured_forward" if any(forward_windows.values()) else "full_range"
            ),
            "step_summaries": summaries_by_rank, "native_step_count": len(capture_steps) or None,
            "rank_count": len(sources), "window_scope": "per_rank_local_clock",
            "clock_alignment_declared": False,
            "missing_forward_ranks": [rank for rank, local in full_or_forward_windows.items()
                                      if local[0].source == "full_range"],
        }
    if not common:
        missing = ", ".join(
            f"{rank}={sorted(items)}" for rank, items in sorted(per_rank.items()))
        raise NoAutoStepWindows(
            "auto-step found no common native STEP_TIME/ProfilerStep# step IDs or measured forward windows across "
            f"selected ranks ({missing}). Pass --step-window STEP=START:END with local "
            "timestamps, or --full-range for the whole capture.")
    representative = per_rank[sources[0].rank_id]
    chosen, basis, warmup, limitations = select_steps(
        {step: representative[step] for step in common}, max_steps=max_steps)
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
    provenance = {
        "mode": "auto_step",
        "selection_basis": basis,
        "source_table": table_by_rank.get(sources[0].rank_id),
        "source_tables": dict(sorted(table_by_rank.items())),
        "selected_steps": list(chosen),
        "warmup_excluded_steps": list(warmup),
        "native_step_count": len(capture_steps) or None,
        "step_summaries": summaries_by_rank,
        "rank_count": len(sources),
        "window_scope": "per_rank_local_clock",
        "clock_alignment_declared": False,
        "limitations": limitations,
    }
    return windows_by_rank, provenance


def read_capture_markers(
    sources: Sequence[RankSource], *, timeout_s: float,
) -> tuple[dict[str, tuple[StepMarker, ...]], dict[str, list[dict]]]:
    markers = {}
    summaries_by_rank = {}
    for source in sources:
        if source.kind == "csv":
            windows, summaries = _csv_step_markers(source, timeout_s=timeout_s)
            if summaries:
                summaries_by_rank[source.rank_id] = summaries
        else:
            windows, _ = _native_windows_for_source(source, timeout_s=timeout_s)
        markers[source.rank_id] = _step_markers(windows)
    return markers, summaries_by_rank


def _step_markers(windows: Iterable[dict[str, Any]]) -> tuple[StepMarker, ...]:
    return tuple(StepMarker(step, row["start_ns"], row["end_ns"]) for step, row in _steps_by_id(windows).items())


def _discovered_steps(root: Path, ranks: Sequence[str] | None, timeout_s: float) -> tuple[list[int], dict[int, dict[str, Any]], str]:
    inventory = inventory_profile(root, timeout_s=timeout_s)
    rank_rows = list(inventory.get("ranks") or ())
    if ranks:
        wanted = {str(item) for item in ranks}
        rank_rows = [row for row in rank_rows if str(row.get("rank_id")) in wanted] or rank_rows
    merged: dict[int, dict[str, Any]] = {}
    for row in rank_rows:
        for db in (*row.get("dbs", ()), *row.get("files", ())):
            for limitation in db.get("limitations") or ():
                if limitation.get("code") in {"db_open_failed", "db_query_failed"}:
                    raise ProfilerSchemaError(str(limitation.get("detail") or "corrupt sqlite database"))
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


_Item = TypeVar("_Item")
_Result = TypeVar("_Result")


def parallel_map(
    items: Sequence[_Item], worker: Callable[[_Item], _Result], *, jobs: int | None = None,
) -> list[_Result]:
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
