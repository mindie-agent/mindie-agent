# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read scheduler annotations or project device forwards directly from an Ascend DB."""

from __future__ import annotations

import math
import re
import sqlite3
import time
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

from mindie_agent.contracts.trace_structure import TraceStructure
from mindie_agent.core.trace_structure import StructureDetector, structure_event

from ..sources.events import ProfilerQueryError, ProfilerSchemaError, ProfilerUsageError
from ..sources.request_timings import RequestOverlap, read_request_overlap
from ..sources.sql import open_readonly
from .analyze_windows import parallel_map
from .decode import _projection_rows
from .inventory import INVENTORY_SCHEMA, _pick, _string_ids, _table_columns
from .repeated import RepeatedCalls, RepeatedSequence
from .segment import RankSource, discover_rank_sources, resolve_ranks

_READ_BATCH = 4096
_PROGRESS_OPS = 20_000
_DEFAULT_ROWS = 1_000_000
_MAX_DISCOVERY_DIRS = 4096
# A phase scan decodes every device launch, unlike a metadata inventory.
DEFAULT_PHASE_TIMEOUT_S = 20.0
_VARIANT_PREVIEW = 8
_PREVIEW_FIELD_BYTES = 512
_NS_PER_MS = 1_000_000
_SHAPE_FIELDS = ("inputShapes", "inputDataTypes", "inputFormats", "outputShapes", "outputDataTypes", "outputFormats")
# vLLM emits either a compact or an extended execute annotation. Only paired
# counts for one scheduler invocation establish a scheduled mixed batch.
_COUNTS = r"(\d+)\((?:sq)?(\d+)(?:sk\d+sqsq\d+sqsk\d+)?\)"
_EXECUTE = re.compile(r"execute_(?:\d+_)?context_" + _COUNTS + "_generation_" + _COUNTS)
_Work = Literal["prefill", "decode", "mixed_pd", "unknown"]
_PREFILL = frozenset({"chunkgateddeltarulefwd", "chunkgateddeltarule", "promptflashattention"})
_DECODE = frozenset({"recurrentgateddeltarule", "recurrentgateddeltarulev2", "increflashattention"})


@dataclass(frozen=True, slots=True)
class _Batch:
    start_ns: int
    end_ns: int
    work: _Work
    size: int
    geometry: tuple[int, ...]
    evidence: tuple[str, ...]
    embedding_rows: int | None = None


class _RankPhases(TypedDict):
    rank_id: str
    source_table: str
    db: str
    basis: Literal["scheduled_batch", "inferred_primary_forward"]
    count: int
    intervals: list[dict[str, object]]


class _Variant(TypedDict):
    kernel_name: str
    input_shapes: str
    input_dtypes: str
    input_formats: str
    call_count: int
    total_ms: float


class _ReplayPreview(TypedDict):
    variant_window: dict[str, int | str]
    top_variants: list[_Variant]
    repeated_sequences: list[RepeatedSequence]


def _work(prefill: bool, decode: bool) -> _Work:
    if prefill and decode:
        return "mixed_pd"
    if prefill:
        return "prefill"
    return "decode" if decode else "unknown"


def _scheduled(
    con: sqlite3.Connection, tables: set[str], table: str, max_rows: int,
) -> list[_Batch]:
    columns = _table_columns(con, table)
    name = _pick(columns, ("name", "eventName", "message"))
    start = _pick(columns, ("startNs", "start_ns"))
    end = _pick(columns, ("endNs", "end_ns"))
    if not (start and end and name):
        return []
    label = f"a.{name}"
    join = ""
    if "STRING_IDS" in tables:
        join = f"LEFT JOIN STRING_IDS s ON typeof(a.{name})='integer' AND s.id=a.{name}"
        label = f"coalesce(s.value, a.{name})"
    sql = (
        f"SELECT a.{start}, a.{end}, {label} FROM {table} a {join} "
        f"WHERE a.{end} > a.{start} AND {label} GLOB 'execute_*context_*_generation_*' "
        f"ORDER BY a.{start} LIMIT ?"
    )
    batches: list[_Batch] = []
    for index, (lo, hi, value) in enumerate(con.execute(sql, (max_rows + 1,))):
        if index >= max_rows:
            raise ProfilerQueryError("Scheduler annotations exceeded --max-rows")
        match = _EXECUTE.fullmatch(str(value))
        if match is None:
            continue
        p, pt, d, dt = map(int, match.groups())
        if bool(p) != bool(pt) or bool(d) != bool(dt) or p + d == 0:
            continue
        if batches and batches[-1].end_ns > lo:
            raise ProfilerSchemaError(f"Overlapping {table} scheduler batches. Select one worker DB.")
        batches.append(_Batch(lo, hi, _work(p > 0, d > 0), p + d, (p, pt, d, dt), ("execute_context_generation",)))
    return batches


def _device_scan(
    con: sqlite3.Connection, tables: set[str], max_rows: int, deadline: float,
    calls: RepeatedCalls | None = None,
) -> tuple[TraceStructure, dict[int, str], dict[int, int]]:
    """Stream a narrow projection. No PMU join, event objects, CSV export or full string dictionary."""
    detector = StructureDetector()
    signals: dict[int, str] = {}
    embeddings: dict[int, int] = {}
    if not {"TASK", "COMPUTE_TASK_INFO"} <= tables:
        return detector.finish(), signals, embeddings
    tasks = _table_columns(con, "TASK")
    compute = _table_columns(con, "COMPUTE_TASK_INFO")
    if not {"globalTaskId", "startNs", "endNs"} <= tasks or not {"globalTaskId", "opType", "name"} <= compute:
        return detector.finish(), signals, embeddings
    attrs = [f"t.{key}" if key in tasks else "NULL" for key in ("deviceId", "streamId")]
    fields = [f"c.{key}" if key in compute else "NULL" for key in _SHAPE_FIELDS]
    rows = con.execute(
        f"SELECT t.rowid, t.startNs, t.endNs, {', '.join(attrs)}, c.name, c.opType, {', '.join(fields)} "
        "FROM TASK t JOIN COMPUTE_TASK_INFO c USING(globalTaskId) "
        "WHERE t.endNs > t.startNs ORDER BY t.startNs, t.rowid LIMIT ?", (max_rows + 1,),
    )
    previous = None
    device = None
    index = 0
    while chunk := rows.fetchmany(_READ_BATCH):
        if time.monotonic() > deadline:
            raise ProfilerQueryError("Phase projection exceeded --timeout-s")
        if index + len(chunk) > max_rows:
            raise ProfilerQueryError("Phase projection exceeded --max-rows. Select a smaller DB or raise the limit.")
        ids = {v for row in chunk for v in row[5:] if isinstance(v, int)}
        strings = _string_ids(con, ids) if ids and "STRING_IDS" in tables else {}
        if ids - strings.keys():
            raise ProfilerSchemaError("Unresolved STRING_IDS in phase projection. Check that the DB export finished.")
        for rowid, lo, hi, dev, stream, *refs in chunk:
            if rowid == previous:
                raise ProfilerSchemaError("Ambiguous compute descriptors for one TASK in phase projection")
            previous = rowid
            if device is not None and device != dev:
                raise ProfilerSchemaError("Phase projection requires a single device clock per rank DB")
            device = dev
            name, op, ins, dtype, fmt, outs, odtype, ofmt = (
                strings[v] if isinstance(v, int) else str(v or "") for v in refs
            )
            if calls is not None:
                calls.add(lo, hi, stream, name)
            event = structure_event(
                row_index=index, start_ns=lo, end_ns=hi, name=name, op_type=op,
                device_id=str(dev), stream_id=str(stream), descriptors=(ins, dtype, fmt, outs, odtype, ofmt),
            )
            native = event.native_type.casefold().removeprefix("aclnn")
            if native in _PREFILL or native in _DECODE:
                signals[index] = native
            if event.role == "embedding" and event.vocab_width and event.output_rows:
                embeddings[index] = event.output_rows
            detector.add(event)
            index += 1
    return detector.finish(), signals, embeddings


def _device_batches(trace: TraceStructure, signals: dict[int, str], embeddings: dict[int, int]) -> list[_Batch]:
    forwards = trace.forwards
    indices = [i for i, f in enumerate(forwards) if f.component == "backbone" and f.complete]
    batches: list[_Batch] = []
    for ordinal, left in enumerate(indices):
        right = indices[ordinal + 1] if ordinal + 1 < len(indices) else len(forwards)
        main = forwards[left]
        end = forwards[right].start_ns if right < len(forwards) else forwards[-1].end_ns
        geometry = _projection_rows(forwards[left:right], end)
        # Draft forwards routinely use decode kernels during a primary prefill.
        # Keep only executed kernels inside this primary, never preparation names.
        ops = {signals[i] for i in main.row_indices if i in signals}
        work = _work(bool(ops & _PREFILL), bool(ops & _DECODE))
        if geometry:
            # A long prompt and the next decode can project the same number of logits.
            # Only the primary opening matters. A draft can have its own embedding.
            entry_rows = embeddings.get(main.row_indices[0]) if main.row_indices else None
            batches.append(_Batch(main.start_ns, end, work, geometry[-1], geometry, tuple(sorted(ops)), entry_rows))
        elif end > main.start_ns:
            batches.append(_Batch(main.start_ns, end, "unknown", 0, (), ()))
    return batches


def _wave_intervals(
    batches: list[_Batch], overlap: RequestOverlap | None, *, scheduled: bool,
) -> list[dict[str, object]]:
    # Prefill projection rows may count tokens, not active sequences. They
    # cannot set the decode plateau for a subsequent generation batch.
    peak = max((b.size for b in batches if b.work == "decode"), default=0) or max(b.size for b in batches)
    peak_start = next(b.start_ns for b in batches if b.size == peak)
    peak_end = next(b.end_ns for b in reversed(batches) if b.size == peak)

    def key(batch: _Batch) -> tuple[str, str, tuple[int, ...], tuple[str, ...], int | None]:
        load = "unknown"
        work = batch.work
        if overlap is not None:
            if overlap.start_ns <= batch.start_ns < batch.end_ns <= overlap.end_ns:
                load = "overlap"
                if work == "unknown" and batch.geometry:
                    work = "decode"
            elif batch.end_ns <= overlap.start_ns:
                load = "ramp_up"
            elif batch.start_ns >= overlap.end_ns:
                load = "drain"
            else:
                load = "transition"
        elif batch.size:
            if batch.end_ns <= peak_start:
                load = "ramp_up"
            elif batch.start_ns >= peak_end:
                load = "drain"
            elif batch.size == peak:
                load = "peak"
            else:
                load = "transition"
        return work, load, batch.geometry, batch.evidence, batch.embedding_rows

    result: list[dict[str, object]] = []
    for (work, load, geometry, evidence, embedding_rows), group in groupby(batches, key):
        members = list(group)
        inside = load == "overlap"
        if load in {"peak", "overlap"}:
            load = "stable" if len(members) > 1 and geometry else "transition"
        row: dict[str, object] = {
            "start_ns": members[0].start_ns, "end_ns": members[-1].end_ns,
            "count": len(members), "workload": work, "load": load,
            "steady_decode_candidate": work == "decode" and load == "stable",
            "evidence": list(evidence),
        }
        if scheduled:
            row.update(zip(("prefill_requests", "prefill_tokens", "decode_requests", "decode_tokens"),
                           geometry, strict=True))
        else:
            row["lm_head_rows"] = list(geometry)
            if embedding_rows is not None:
                row["embedding_rows"] = embedding_rows
        if overlap is not None:
            row["inside_request_overlap"] = inside
        result.append(row)
    return result


def _timeline(
    batches: list[_Batch], overlap: RequestOverlap | None, *, scheduled: bool,
) -> list[dict[str, object]]:
    """A pure prefill after generation starts a new load trend. Mixed PD alone does not."""
    intervals = []
    start = 0
    seen_generation = False
    for index, batch in enumerate(batches):
        if overlap is None and batch.work == "prefill" and seen_generation:
            intervals.extend(_wave_intervals(batches[start:index], None, scheduled=scheduled))
            start = index
            seen_generation = False
        if batch.work in {"decode", "mixed_pd"}:
            seen_generation = True
    if batches:
        intervals.extend(_wave_intervals(batches[start:], overlap, scheduled=scheduled))
    return intervals


def phase_preview(report: dict[str, Any]) -> dict[str, object]:
    """Return one representative interval per workload and load, keeping rank clocks separate."""
    examples: dict[tuple[str, str], dict[str, Any]] = {}
    total = candidates = 0
    for rank in report["ranks"]:
        for row in rank["intervals"]:
            total += 1
            if row["steady_decode_candidate"]:
                candidates += 1
            key = (row["workload"], row["load"])
            if key not in examples or row["count"] > examples[key]["count"]:
                examples[key] = dict(row, rank_id=rank["rank_id"], basis=rank["basis"])
    return {
        "mode": "phases", "interval_count": total, "steady_decode_intervals": candidates,
        "phase_preview": list(examples.values()),
        **{key: report[key] for key in (
            "request_overlap", "decode_hint", "variant_window", "top_variants", "repeated_sequences",
        )
           if key in report},
    }


def _preview_variants(
    con: sqlite3.Connection, tables: set[str], rank_id: str, intervals: list[dict[str, object]],
    batches: list[_Batch], compute: RepeatedCalls,
) -> _ReplayPreview | None:
    """Offer immediate replay inputs for one device interval, without PMU or semantic attribution."""
    steady = [row for row in intervals if row["steady_decode_candidate"]]
    # Without timing or scheduler evidence, matching input/output rows allow
    # a shape preview only. Do not promote these intervals to decode.
    candidates = steady or [
        row for row in intervals
        if row["workload"] == "unknown" and row["load"] == "stable"
        and "inside_request_overlap" not in row and "embedding_rows" in row
        and row["embedding_rows"] == cast(list[int], row["lm_head_rows"])[0]
    ]
    if not candidates:
        return None
    target = max(candidates, key=lambda row: cast(int, row["count"]))
    columns = _table_columns(con, "COMPUTE_TASK_INFO")
    fields, joins = [], []
    for i, key in enumerate(("name", *_SHAPE_FIELDS[:3])):
        expr = f"c.{key}" if key in columns else "NULL"
        if key in columns and "STRING_IDS" in tables:
            # Different string IDs can name the same input. Resolve them before aggregation.
            joins.append(f"LEFT JOIN STRING_IDS s{i} ON typeof({expr})='integer' AND s{i}.id={expr}")
            expr = f"coalesce(s{i}.value, {expr})"
        fields.append(expr)
    # _device_scan already bounded rows and rejected duplicate descriptors.
    # Retain only whole tasks. Different callers can share an input signature.
    rows = con.execute(
        f"SELECT {', '.join(fields)}, count(*), sum(t.endNs-t.startNs) "
        f"FROM TASK t JOIN COMPUTE_TASK_INFO c USING(globalTaskId) {' '.join(joins)} "
        "WHERE t.startNs >= ? AND t.endNs <= ? AND t.endNs > t.startNs "
        "GROUP BY 1,2,3,4 ORDER BY 6 DESC,1,2,3,4 LIMIT ?",
        (target["start_ns"], target["end_ns"], _VARIANT_PREVIEW),
    ).fetchall()
    preview: list[_Variant] = []
    for *identity, calls, duration in rows:
        values = [str(v or "") for v in identity]
        if not values[0] or any(len(v.encode()) > _PREVIEW_FIELD_BYTES for v in values):
            continue
        preview.append({
            "kernel_name": values[0], "input_shapes": values[1], "input_dtypes": values[2],
            "input_formats": values[3], "call_count": calls, "total_ms": duration / _NS_PER_MS,
        })
    if not preview:
        return None
    lo, hi = cast(int, target["start_ns"]), cast(int, target["end_ns"])
    return {
        "variant_window": {
            "rank_id": rank_id, "start_ns": lo, "end_ns": hi,
            "workload": str(target["workload"]), "steady_decode_candidate": bool(steady),
        },
        "top_variants": preview,
        "repeated_sequences": compute.preview([
            (b.start_ns, b.end_ns) for b in batches if lo <= b.start_ns and b.end_ns <= hi
        ]),
    }


def _rank_phases(
    path: str, rank_id: str, *, timeout_s: float, max_rows: int, overlap: RequestOverlap | None,
    single_rank: bool,
) -> tuple[_RankPhases, _ReplayPreview | None]:
    deadline = time.monotonic() + timeout_s
    with closing(open_readonly(path, timeout_s=timeout_s, allow_pragma=True)) as con:
        con.set_progress_handler(lambda: time.monotonic() > deadline, _PROGRESS_OPS)
        tables = {str(r[0]) for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        calls = None
        for table in ("MSTX_EVENTS", "PYTORCH_API"):
            if table in tables and (batches := _scheduled(con, tables, table, max_rows)):
                break
        else:
            table = "TASK"
            calls = RepeatedCalls() if single_rank else None
            batches = _device_batches(*_device_scan(con, tables, max_rows, deadline, calls))
        scheduled = table != "TASK"
        intervals = _timeline(batches, overlap, scheduled=scheduled)
        preview = _preview_variants(con, tables, rank_id, intervals, batches, calls) if calls is not None else None
    if time.monotonic() > deadline:
        raise ProfilerQueryError("Phase projection exceeded --timeout-s")
    if overlap and batches and (batches[0].start_ns >= overlap.end_ns or batches[-1].end_ns <= overlap.start_ns):
        raise ProfilerUsageError("Request overlap is outside the DB clock. Use timings from this wave and host.")
    return {
        "rank_id": rank_id, "source_table": table, "db": path,
        "basis": "scheduled_batch" if scheduled else "inferred_primary_forward",
        "count": len(batches), "intervals": intervals,
    }, preview


def inventory_phases(
    root: str | Path, *, ranks: Sequence[str] | None = None, decode_requests: str | Path | None = None,
    max_dirs: int = _MAX_DISCOVERY_DIRS, max_rows: int = _DEFAULT_ROWS, timeout_s: float = DEFAULT_PHASE_TIMEOUT_S,
    jobs: int | None = None,
) -> dict[str, Any]:
    """Report compact, rank-local workload and load intervals without materializing a trace."""
    if max_rows <= 0 or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ProfilerUsageError("Use positive --max-rows and --timeout-s for phase discovery")
    sources = resolve_ranks(discover_rank_sources(root, source="db", max_dirs=max_dirs), ranks)
    if not sources:
        raise ProfilerUsageError("--phases requires an existing profiling DB")
    if decode_requests is not None and len(sources) != 1:
        raise ProfilerUsageError("Use one --rank with --decode-requests. Each DB has its own clock.")
    overlap = read_request_overlap(Path(decode_requests)) if decode_requests is not None else None

    def project(source: RankSource) -> tuple[_RankPhases, _ReplayPreview | None]:
        if not source.db_path:
            raise ProfilerUsageError("Select one existing profiling DB per rank for --phases")
        try:
            return _rank_phases(source.db_path, source.rank_id, timeout_s=timeout_s, max_rows=max_rows,
                                overlap=overlap, single_rank=len(sources) == 1)
        except sqlite3.Error as exc:
            if isinstance(exc, sqlite3.OperationalError) and exc.sqlite_errorcode == sqlite3.SQLITE_INTERRUPT:
                raise ProfilerQueryError(
                    f"Phase projection for {source.rank_id} exceeded --timeout-s {timeout_s:g}. "
                    "Increase the per-DB deadline or select a smaller capture."
                ) from exc
            raise ProfilerQueryError(f"DB phase projection failed for {source.rank_id}: {exc}") from exc

    projections = parallel_map(sources, project, jobs=jobs)
    rows = [rank for rank, _ in projections]
    limitations = [{"rank_id": row["rank_id"], "code": "no_scheduler_or_complete_primary"}
                   for row in rows if not row["count"]]
    result: dict[str, Any] = {
        "schema_version": INVENTORY_SCHEMA, "mode": "phases", "rank_count": len(rows),
        "ranks": rows, "limitations": limitations,
    }
    if overlap is not None:
        result["request_overlap"] = {
            "start_ns": overlap.start_ns, "end_ns": overlap.end_ns, "requests": overlap.requests,
            "client_overlap": overlap.client.diagnostic(),
        }
    if len(rows) == 1 and (preview := projections[0][1]):
        result.update(preview)
    if any(i["steady_decode_candidate"] for row in rows for i in row["intervals"]):
        result["decode_hint"] = (
            "Phase counts describe batches or forwards. For complete single-rank primary and draft "
            "intervals and their hotspots, run profiler analyze --decode-requests DIR --group-by kernel "
            "--hash --output FILE with the matching profile-requests.json and clock-pairs.json in DIR."
        )
    return result
