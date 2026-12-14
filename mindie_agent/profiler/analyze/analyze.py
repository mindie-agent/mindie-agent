# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Analysis orchestration for the compact MindIE profiler core.

[Role]
  Resolve explicit rank/window selection, probe and read one DB or CSV per
  rank, classify events, account each window, hand measured observations to
  the C7 report builder, then attach optional scene/steady/anomaly/modeling
  enrichment without changing the core accounting definitions.

[Invariants]
  * A request without an explicit window/full-range is rejected; step ids are
    never inferred.
  * DB schema errors are surfaced, not bypassed with a CSV fallback.
  * Every read is bounded by rows and wall time; schema/query timings are
    recorded.  Content SHA256 is opt-in (``hash_sources=False`` by default);
    the default identity is path+size_bytes+mtime_ns+schema_version.
  * Empty/incomplete windows produce limitations and ``None`` metrics, never
    fabricated zeros or conclusions.

[Timeouts & Locks]
  Per-window sqlite/CSV budgets default to 20s/30s and 1M/5M rows.  No lock is
  held while parsing or accounting.

[Side-Effect Policy]
  Reads parsed source artifacts. A raw-only capture is exported in place
  before analysis. The optional output JSON is written atomically by
  ``report.write_report``.
"""

from __future__ import annotations

import json
import math
import pickle
import re
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from copy import copy
from dataclasses import replace
from functools import wraps
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any

from mindie_agent.contracts.capture_evidence import CaptureModeProvenance, DvfsEvidence
from mindie_agent.core.ascend_communication import matching_intervals, read_communication
from mindie_agent.core.dfx_progress import ProgressTracker, progress_stderr
from mindie_agent.core.io import safe_read_bounded, sha256_file
from mindie_agent.core.outcome import PreconditionError
from mindie_agent.core.trace_structure import StepMarker, StructureDetector
from mindie_agent.profiler.capture.offline_export import DEFAULT_EXPORT_TIMEOUT_S
from mindie_agent.profiler.sources import _dfx_trace
from mindie_agent.profiler.sources.camodel import declares_simulated_trace
from mindie_agent.profiler.sources.capture_bundle import read_capture_evidence
from mindie_agent.profiler.sources.comm_normalize import (
    DEFAULT_HCCL_SHADOW_TOLERANCE_NS,
    match_hccl_wrapper_event_pairs,
    parse_hccl_wrapper_identity,
)
from mindie_agent.profiler.sources.events import (
    Event,
    Observation,
    ProfilerError,
    ProfilerQueryError,
    ProfilerSchemaError,
    ProfilerUsageError,
    QueryStats,
    SourceRef,
    StructureScan,
    Window,
    structure_event,
)
from mindie_agent.profiler.sources.sources_csv import CsvSource, probe_csv
from mindie_agent.profiler.sources.sources_db import DbSource, probe_db

from .accounting import Accounting, HotspotAccounting, WindowAccounting, account_window
from .classify import apply as classify_events
from .classify import classify_event, classify_ordered, model_block
from .dvfs_provenance import (
    detect_pipe_utilization_present,
    extract_capture_mode_provenance,
    extract_dvfs_evidence,
)
from .enrichment import enrich_report
from .measured_supply import deployment_source_identity, image_digest
from .report import build_report, write_report
from .report_sections import CLOCK_GAP_EVIDENCE_LIMIT, clock_coverage_collector
from .segment import (
    RankSource,
    _NoParsedRankSources,
    chrome_event,
    discover_rank_sources,
    iter_chrome_rows,
    resolve_ranks,
    validate_selection,
)


def _auto_resolve_scene(
    root: Path,
    scene: dict[str, Any] | None,
    sources: Sequence[SourceRef],
    schema_rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], bool]:
    resolved = dict(scene or {})
    mode_auto = str(resolved.get("mode") or "").strip().lower() == "auto"
    if not mode_auto and resolved:
        return resolved, True
    if mode_auto:
        scene_root = root if root.is_dir() else root.parent
        scene_candidates = [scene_root / "scene.json"]
        if root.is_dir():
            scene_candidates.extend(sorted(root.glob("gen_*/scene.json"))[:2])
        for cand in scene_candidates:
            try:
                cand.lstat()
            except FileNotFoundError:
                continue
            except TimeoutError:
                raise
            except OSError as exc:
                raise ProfilerSchemaError(f"{cand}: cannot inspect scene document: {exc}") from exc
            try:
                read = safe_read_bounded(cand, root=scene_root,
                                         max_bytes=_MAX_STATUS_JSON_BYTES)
                if read.truncated:
                    raise ValueError(f"scene document exceeds {_MAX_STATUS_JSON_BYTES} bytes")
                loaded = json.loads(read.data.decode("utf-8-sig"))
                if not isinstance(loaded, dict):
                    raise ValueError("expected a JSON object")
            except TimeoutError:
                raise
            except (OSError, ValueError, PreconditionError, RecursionError) as exc:
                raise ProfilerSchemaError(f"{cand}: invalid scene document: {exc}") from exc
            for key, value in loaded.items():
                if value is not None and not resolved.get(key):
                    resolved[key] = value
            resolved["scene_source"] = cand.relative_to(scene_root).as_posix()
            return resolved, False
        resolved.setdefault("scene_source", "auto_inferred")
        if not resolved.get("framework"):
            names = " ".join(Path(src.path).name.lower() for src in sources)
            tables = " ".join(str(row) for row in schema_rows)
            if "pytorch" in names or "PYTORCH_API" in tables:
                resolved["framework"] = "torch_npu"
            elif "worker_pid" in names:
                resolved["framework"] = "cann9_native"
            elif "msprof" in names or "op_summary" in names:
                resolved["framework"] = "msprof"
            elif sources:
                resolved["framework"] = f"ascend_{sources[0].kind}"
        return resolved, False
    return resolved, bool(scene)


def _add(limitations: list[dict], code: str, scope: str, detail: str, severity: str = "medium") -> None:
    for item in limitations:
        if item.get("code") == code and item.get("scope") == scope:
            return
    limitations.append({"code": code, "scope": scope, "detail": detail, "severity": severity})


def _record_empty_source(limitations: list[dict], rank_id: str) -> None:
    _add(limitations, "empty_source", rank_id,
         "Full-range source yielded no positive-length device events. Window bounds are unavailable.",
         "high")


def _normalize_windows(windows: Iterable[Window] | None) -> list[Window]:
    rows = list(windows or [])
    for index, window in enumerate(rows):
        if not isinstance(window, Window):
            raise ProfilerUsageError(f"window #{index} must be a Window, got {type(window).__name__}")
    return rows


def _mtime_ns(path: str) -> int:
    try:
        return int(Path(path).stat().st_mtime_ns)
    except TimeoutError:
        raise
    except OSError as exc:
        raise ProfilerQueryError(f"{path}: cannot read source modification time: {exc}") from exc


def _source_ref(
    item: RankSource,
    *,
    schema_version: str,
    schema_variant: str,
    sha256: str | None,
    size_bytes: int,
    header_sha256: str | None = None,
    optional_missing: Sequence[str] = (),
) -> SourceRef:
    path = item.path
    if not path:
        raise ProfilerUsageError(f"rank {item.rank_id!r} has no {item.kind} source path")
    return SourceRef(
        rank_id=item.rank_id,
        rank_index=item.rank_index,
        kind=str(item.kind),
        path=path,
        basename=Path(path).name,
        sha256=sha256,
        size_bytes=size_bytes,
        schema_version=schema_version,
        schema_variant=schema_variant,
        header_sha256=header_sha256,
        optional_missing=tuple(optional_missing),
        notes=item.notes,
        mtime_ns=_mtime_ns(path),
    )


def _merge_hccl_events(wrapper: Event, child: Event) -> Event:
    """Keep the AIV occurrence and retain the original bindings of both rows."""
    group, seq = parse_hccl_wrapper_identity(wrapper.name)
    locator = {
        **child.locator,
        "hccl_wrapper": {"event_id": wrapper.event_id, "name": wrapper.name, "locator": wrapper.locator},
        "hccl_aiv_child": {"event_id": child.event_id, "locator": child.locator},
    }
    for field in ("group_name", "rank_size", "count", "algorithm", "data_type", "transport", "op_id"):
        value = wrapper.locator.get(field)
        if locator.get(field) in (None, "") and value not in (None, ""):
            locator[field] = value
    if not locator.get("hccl_group_name") and group:
        locator["hccl_group_name"] = group
    if locator.get("hccl_op_seq") is None and seq is not None:
        locator["hccl_op_seq"] = seq
    wait = wrapper if child.wait_ns in (None, 0) and wrapper.wait_ns is not None else child
    return replace(
        child, locator=locator,
        op_type=child.op_type or wrapper.op_type,
        abi_invocation=child.abi_invocation or wrapper.abi_invocation,
        wait_ns=wait.wait_ns, wait_status=wait.wait_status, wait_source=wait.wait_source,
        wait_provenance=wait.wait_provenance,
    )


def _hccl_replacements(events: Sequence[Event]) -> dict[int, Event | None]:
    pairs, _ = match_hccl_wrapper_event_pairs(events)
    replacements: dict[int, Event | None] = {}
    for wrapper, child in pairs.items():
        first, second = sorted((wrapper, child))
        replacements[first] = _merge_hccl_events(events[wrapper], events[child])
        replacements[second] = None
    return replacements


def _hccl_candidate_role(name: str, op_type: str) -> str | None:
    name = name.casefold()
    if name == "aivkernel" and op_type.casefold().startswith(("hcom", "hccl")):
        return "child"
    if name.startswith("hcom") and "_aicpukernel" not in name:
        return "wrapper"
    return None


def _replaced_hccl_events(
    events: Sequence[Event], replacements: Mapping[int, Event | None],
) -> Iterator[Event | None]:
    for index, event in enumerate(events):
        if index in replacements:
            yield replacements[index]
        else:
            yield event


def _normalize_hccl_stream(events: Iterable[Event]) -> Iterator[Event]:
    """Match across exporter order while keeping unrelated rows out of memory."""
    stream = iter(events)
    for event in stream:
        if _hccl_candidate_role(event.name, event.op_type):
            break
        yield event
    else:
        return
    # CSV and Chrome rows can arrive out of timestamp order. Replay the suffix
    # from a private spool once candidate uniqueness is known.
    with TemporaryFile() as spool:
        candidates = [event]
        for event in stream:
            candidate = _hccl_candidate_role(event.name, event.op_type)
            pickle.dump(None if candidate else event, spool, protocol=pickle.HIGHEST_PROTOCOL)
            if candidate:
                candidates.append(event)
        replacements = _hccl_replacements(candidates)
        spool_end = spool.tell()
        spool.seek(0)
        for normalized in _replaced_hccl_events(candidates, replacements):
            if normalized is not None:
                yield normalized
            while spool.tell() < spool_end:
                saved = pickle.load(spool)
                if saved is None:
                    break
                yield saved


def _hccl_fetch_window(window: Window) -> Window:
    if window.end_ns <= 0:
        return window
    # A competing wrapper can be one tolerance beyond the child of an in-window wrapper.
    margin = 2 * DEFAULT_HCCL_SHADOW_TOLERANCE_NS
    return replace(
        window,
        start_ns=max(0, window.start_ns - margin),
        end_ns=min(2**63 - 1, window.end_ns + margin),
    )


def _observations_for_rank(
    item: RankSource,
    windows: list[Window],
    *,
    full_range: bool,
    hash_sources: bool,
    max_rows: int,
    query_timeout_s: float,
    csv_timeout_s: float,
    sample_limit: int,
    group_limit: int,
    request_wall_ns: int | None,
    limitations: list[dict],
    query_timings: list[dict],
    schema_rows: list[dict],
    skip_db_pmu: bool = False,
    capture_structure: StructureScan | None = None,
    markers: Sequence[StepMarker] = (),
    comm_facts: Any = None,
    comm_windows: Sequence[tuple[int, int]] = (),
) -> tuple[SourceRef, list[Observation]]:
    rank_id = item.rank_id
    source_path = item.path
    if not source_path:
        raise ProfilerUsageError(f"rank {rank_id!r} has no {item.kind} source")
    started = time.perf_counter()
    digest = sha256_file(source_path) if hash_sources else None
    hash_ms = round((time.perf_counter() - started) * 1000.0, 6)
    query_timings.append(
        {"rank_id": rank_id, "phase": "sha256", "elapsed_ms": hash_ms, "enabled": bool(hash_sources)}
    )
    if not hash_sources:
        _add(
            limitations,
            "sha256_disabled",
            rank_id,
            "content sha256 was not requested; identity uses path+size_bytes+mtime_ns+schema_version",
            "low",
        )

    def make_detector(window: Window) -> StructureDetector:
        selected = [
            marker for marker in markers
            if window.start_ns <= marker.start_ns and marker.end_ns <= window.end_ns
        ]
        if not selected and window.step is not None and window.source in {
            "STEP_TIME", "MSTX_EVENTS", "PYTORCH_API", "ProfilerStep#",
        }:
            selected = [StepMarker(window.step, window.start_ns, window.end_ns)]
        return StructureDetector(selected)

    if item.kind == "db":
        probe_started = time.perf_counter()
        db_schema = probe_db(source_path, timeout_s=query_timeout_s)
        probe_ms = round((time.perf_counter() - probe_started) * 1000.0, 6)
        query_timings.append(
            {"rank_id": rank_id, "phase": "schema_probe", "elapsed_ms": probe_ms, "schema_version": db_schema.schema_version}
        )
        source = _source_ref(
            item,
            schema_version=db_schema.exporter_schema_version,
            schema_variant=db_schema.schema_variant,
            sha256=digest,
            size_bytes=db_schema.size_bytes,
            optional_missing=db_schema.optional_missing,
        )
        db_source = DbSource(db_schema)
        if skip_db_pmu:
            _add(
                limitations, "db_pmu_skipped", rank_id,
                "TASK_PMU_INFO skipped by request. This rank cannot support PMU-based conclusions.",
            )
        if full_range:
            span = db_source.capture_range_ns(timeout_s=query_timeout_s)
            if span is None or span[1] <= span[0]:
                query_windows = []
            else:
                query_windows = [Window(span[0], span[1], label="full_range", source="full_range")]
        else:
            query_windows = list(windows)
        observations: list[Observation] = []
        for window in query_windows:
            events, stats = db_source.iter_window(
                window if full_range else _hccl_fetch_window(window), max_rows=max_rows,
                timeout_s=query_timeout_s, include_pmu=not skip_db_pmu,
            )
            for event in events:
                event.rank_id = rank_id
                event.rank_index = item.rank_index
            replacements = _hccl_replacements(events)
            if replacements or not full_range:
                events = [
                    row for row in _replaced_hccl_events(events, replacements)
                    if row is not None and row.clipped(window.start_ns, window.end_ns) is not None
                ]
            if replacements:
                events.sort(key=lambda event: (event.start_ns, event.end_ns, event.table, event.task_id))
            stats.rows_selected = len(events)
            classify_events(events)
            scan = capture_structure
            if scan is None:
                detector = make_detector(window)
                for index, event in enumerate(events):
                    if not event.is_hccl_aicpu_shadow and event.complete_in(window.start_ns, window.end_ns) and event.duration_ns:
                        detector.add(structure_event(
                            event, index,
                            block="FFN" if event.in_ffn_pattern else model_block(event.block),
                        ))
                scan = StructureScan(detector.finish(), detector.layer_timings)
            window_accounting = account_window(events, window, request_wall_ns=request_wall_ns)
            stats.rank_id = rank_id
            stats.window_label = window.label or str(window.step)
            observations.append(
                Observation(
                    rank_id=rank_id,
                    rank_index=item.rank_index,
                    window=window,
                    accounting=window_accounting,
                    events=events,
                    source=source,
                    stats=stats,
                    structure=scan,
                )
            )
            query_timings.append(
                {
                    "rank_id": rank_id,
                    "phase": "read",
                    "window": stats.window_label,
                    "rows_read": stats.rows_read,
                    "rows_selected": stats.rows_selected,
                    "elapsed_ms": stats.elapsed_ms,
                    "bad_rows": stats.bad_rows,
                    "unresolved_string_ids": stats.unresolved_string_ids,
                }
            )
        if full_range and not any(obs.accounting.available for obs in observations):
            observations.clear()
            _record_empty_source(limitations, rank_id)
        schema_rows.append(
            {
                "rank_id": rank_id,
                "kind": "db",
                "basename": source.basename,
                "schema_version": db_schema.schema_version,
                "schema_variant": db_schema.schema_variant,
                "tables": list(db_schema.tables),
                "optional_missing": list(db_schema.optional_missing),
                "block_column": db_schema.block_column,
                "mix_block_column": db_schema.mix_block_column,
                "shape_columns": list(db_schema.shape_columns),
                "has_wait_ns": db_schema.has_wait_ns,
                "size_bytes": db_schema.size_bytes,
            }
        )
        if db_schema.schema_version == "unversioned":
            _add(limitations, "schema_unversioned", rank_id, "META_DATA.SCHEMA_VERSION missing; verified columns were matched instead", "medium")
        if len(db_schema.shape_columns) < 3:
            _add(
                limitations,
                "shape_columns_absent",
                rank_id,
                "DB lacks some Input Shapes/Data Types/Formats columns; hotspot alignment reports an explicit unmodeled_reason.",
                "medium",
            )
        if db_schema.optional_missing:
            _add(
                limitations,
                "optional_table_absent",
                rank_id,
                "DB lacks optional tables: " + ", ".join(db_schema.optional_missing) + "; accounting uses the available COMPUTE_TASK_INFO/COMMUNICATION_OP rows",
                "low",
            )
        if any(obs.stats.unresolved_string_ids for obs in observations):
            _add(limitations, "unresolved_string_ids", rank_id, "STRING_IDS lacked ids used by selected rows; names are marked <unresolved:id>", "high")
        bad_db_rows = sum(obs.stats.bad_rows for obs in observations)
        if bad_db_rows:
            _add(limitations, "bad_db_rows", rank_id, f"{bad_db_rows} DB rows had null/non-positive timing and were skipped", "high")
        return source, observations

    if item.kind == "aggregate":
        return _aggregate_observation(item, digest, limitations)
    probe_started = time.perf_counter()
    schema = probe_csv(source_path) if item.kind == "csv" else None
    schema_version = schema.schema_version if schema else "chrome-trace/1"
    probe_ms = round((time.perf_counter() - probe_started) * 1000.0, 6)
    query_timings.append(
        {"rank_id": rank_id, "phase": "schema_probe", "elapsed_ms": probe_ms, "schema_version": schema_version}
    )
    source = _source_ref(
        item, schema_version=schema_version,
        schema_variant=schema.schema_variant if schema else "traceEvents",
        sha256=digest, size_bytes=schema.size_bytes if schema else Path(source_path).stat().st_size,
        header_sha256=schema.header_sha256 if schema else None,
        optional_missing=schema.optional_missing if schema else (),
    )
    csv_source = CsvSource(schema, rank_id=rank_id, rank_index=item.rank_index) if schema else None
    query_windows = [Window(-(2**63), 2**63 - 1, label="full_range", source="full_range")] if full_range else windows
    sample_limit = sample_limit // max(1, len(query_windows))
    group_limit = group_limit // max(1, len(query_windows))
    samples: list[list[Event]] = [[] for _ in query_windows]
    detectors = [make_detector(window) for window in query_windows] if capture_structure is None else []
    structure_rows = [0 for _ in query_windows]
    shadow_bounds: list[tuple[int, int] | None] = [None for _ in query_windows]
    hotspots = [HotspotAccounting(window, group_limit=group_limit) for window in query_windows]
    with ExitStack() as resources:
        accounting = [WindowAccounting(window, resources) for window in query_windows]
        csv_unaligned = schema is not None and not schema.clock.comparable
        coverage = [
            resources.enter_context(_closing_clock_collector(window, accumulator if csv_unaligned else None))
            for window, accumulator in zip(query_windows, accounting, strict=True)
        ]

        def consume(index, event):
            occurrence = accounting[index].add(event)
            if occurrence is None:
                return
            duration, complete = occurrence
            if event.is_hccl_aicpu_shadow and accounting[index].window.source == "full_range":
                previous = shadow_bounds[index]
                shadow_bounds[index] = (
                    (event.start_ns, event.end_ns) if previous is None else
                    (min(previous[0], event.start_ns), max(previous[1], event.end_ns))
                )
            if detectors and csv_source is None and complete and not event.is_hccl_aicpu_shadow:
                detectors[index].add(structure_event(
                    event, structure_rows[index],
                    block="FFN" if event.in_ffn_pattern else model_block(event.block),
                ))
                structure_rows[index] += 1
            hotspots[index].add_occurrence(event, duration, complete)
            if not csv_unaligned or accounting[index].event_count <= CLOCK_GAP_EVIDENCE_LIMIT:
                coverage[index].send(event)
            if len(samples[index]) < sample_limit and _retainable_event(event):
                samples[index].append(event)

        if csv_source is not None:
            from .collective_readiness import collect_csv_comm_event

            source_basename = Path(source_path).name

            def scan_structure(raw_events: Iterable[Event]) -> Iterator[Event]:
                # Forward membership uses the source rows before physical HCCL normalization.
                for event in classify_ordered(raw_events):
                    for window, detector in zip(query_windows, detectors, strict=True):
                        if event.complete_in(window.start_ns, window.end_ns):
                            detector.add(structure_event(
                                event, 0, block="FFN" if event.in_ffn_pattern else model_block(event.block),
                            ))
                    yield copy(event)

            def transform(raw_events: Iterable[Event]) -> Iterator[Event]:
                if detectors:
                    raw_events = scan_structure(raw_events)
                for ev in classify_ordered(_normalize_hccl_stream(raw_events)):
                    if comm_facts is not None and not comm_facts.invalid:
                        try:
                            collect_csv_comm_event(
                                comm_facts,
                                ev,
                                physical_device=item.physical_device,
                                source_name=source_basename,
                                windows=comm_windows,
                            )
                        except ProfilerSchemaError:
                            comm_facts.invalid = True
                    yield ev

            stats_rows = csv_source.scan_windows(
                query_windows, consume, max_rows=max_rows, timeout_s=csv_timeout_s,
                transform=transform,
                fetch_windows=None if full_range else [_hccl_fetch_window(window) for window in query_windows],
            )
        else:
            stats_rows, simulated = _scan_chrome(
                item, query_windows, consume, max_rows=max_rows, timeout_s=csv_timeout_s)
        observations = []
        for index, window in enumerate(query_windows):
            accumulator = accounting[index]
            if window.source == "full_range":
                bounds = (
                    (accumulator.first_ns, accumulator.last_ns)
                    if accumulator.first_ns is not None and accumulator.last_ns is not None else shadow_bounds[index]
                )
                if bounds is None:
                    _record_empty_source(limitations, rank_id)
                    continue
                window = replace(window, start_ns=bounds[0], end_ns=bounds[1])
                accumulator.window = window
            stats = stats_rows[index]
            events = sorted(samples[index], key=lambda event: (event.start_ns, event.end_ns, event.task_id))
            totals = accumulator.finish(request_wall_ns=request_wall_ns)
            scan = capture_structure
            if scan is None:
                detector = detectors[index]
                scan = StructureScan(detector.finish(), detector.layer_timings)
            observations.append(Observation(
                rank_id, item.rank_index, window, totals, events, source, stats,
                hotspot_rows=list(hotspots[index].groups.values()), clock_coverage=coverage[index].send(window),
                structure=scan,
            ))
            query_timings.append({
                "rank_id": rank_id, "phase": "read", "window": stats.window_label,
                "rows_read": stats.rows_read, "rows_selected": stats.rows_selected,
                "elapsed_ms": stats.elapsed_ms, "bad_rows": stats.bad_rows, "shared_scan": True,
                "retained_event_count": len(events),
                "omitted_hotspot_event_count": hotspots[index].omitted_count,
                "omitted_hotspot_ms": round(hotspots[index].omitted_duration_ns / 1_000_000, 6),
            })
    if any(obs.stats.rows_selected > len(obs.events) for obs in observations):
        _add(limitations, "bounded_event_evidence", rank_id,
             "Event-level enrichment and mappings use a bounded prefix. Window totals use every selected event.",
             "medium")
    if any(accumulator.omitted_count for accumulator in hotspots):
        _add(limitations, "hotspot_variant_budget", rank_id,
             "Some high-cardinality or oversized variants were omitted from hotspot ranking. Window totals still include them.",
             "medium")
    if schema is None:
        schema_rows.append({"rank_id": rank_id, "kind": "trace", "schema_version": schema_version,
                            "simulated": simulated})
        return source, observations
    schema_rows.append(
        {
            "rank_id": rank_id,
            "kind": "csv",
            "basename": source.basename,
            "schema_version": schema.schema_version,
            "schema_variant": schema.schema_variant,
            "header_sha256": schema.header_sha256,
            "columns": len(schema.header),
            "block_column": schema.block_column,
            "mix_block_column": schema.mix_block_column,
            "optional_missing": list(schema.optional_missing),
            "size_bytes": schema.size_bytes,
        }
    )
    if schema.optional_missing:
        _add(
            limitations,
            "optional_csv_column_absent",
            rank_id,
            "CSV lacks optional columns: " + ", ".join(schema.optional_missing),
            "low",
        )
    bad_rows = max((obs.stats.bad_rows for obs in observations), default=0)
    if bad_rows:
        _add(limitations, "bad_csv_rows", rank_id, f"{bad_rows} CSV rows lacked valid start/duration and were skipped", "high")
    if comm_facts is not None and (bad_rows or any(obs.stats.rows_read >= max_rows for obs in observations)):
        comm_facts.invalid = True
    return source, observations


@contextmanager
def _closing_clock_collector(window, unaligned_accounting=None):
    collector = clock_coverage_collector(window, unaligned_accounting=unaligned_accounting)
    try:
        next(collector)
        yield collector
    finally:
        collector.close()


def _retainable_event(event: Event) -> bool:
    return sum(len(text) for text in (
        event.name, event.op_type, event.task_type, event.core, event.device_id, event.stream_id, event.task_id,
        event.input_shapes, event.input_dtypes, event.input_formats, event.output_shapes, event.output_dtypes,
        event.output_formats, event.op_state, str(event.locator.get("transport") or ""),
    )) <= 4096 and len(event.pmu) <= 64


def _scan_chrome(item, windows, consume, *, max_rows, timeout_s):
    started = time.perf_counter()
    stats = [QueryStats(item.rank_id, w.label or str(w.step), budget=max_rows) for w in windows]
    rows_read = 0
    simulated_events = False
    trace_metadata: dict[str, Any] = {}

    def device_events():
        nonlocal rows_read, simulated_events
        for index, row in iter_chrome_rows(
            item.trace_path, max_rows=max_rows, timeout_s=timeout_s, trace_metadata=trace_metadata,
        ):
            rows_read += 1
            args = row.get("args")
            simulated_events |= declares_simulated_trace(row) or (
                isinstance(args, Mapping) and declares_simulated_trace(args))
            event = chrome_event(item, index, row)
            if event is not None:
                event.source_row = index + 1
                wait_ns = args.get("wait_ns") if isinstance(args, Mapping) else None
                if type(wait_ns) is int and wait_ns >= 0:
                    event.wait_ns = wait_ns
                    event.wait_status = "bound"
                    event.wait_source = "traceEvents.args.wait_ns"
                    event.wait_provenance = {"row_index": index, "raw_wait_ns": wait_ns}
                yield event

    for event in classify_ordered(_normalize_hccl_stream(device_events())):
        for index, window in enumerate(windows):
            if event.clipped(window.start_ns, window.end_ns) is not None:
                consume(index, event)
                stats[index].rows_selected += 1
                stats[index].compute_rows += 1
    elapsed_ms = round((time.perf_counter() - started) * 1000, 6)
    for row in stats:
        row.rows_read = rows_read
        row.elapsed_ms = elapsed_ms
    return stats, simulated_events or declares_simulated_trace(trace_metadata)


def _aggregate_observation(item, digest, limitations):
    path = Path(item.path)
    try:
        read = safe_read_bounded(path, root=path.parent, max_bytes=8 * 1024 * 1024)
        if read.truncated:
            raise ProfilerSchemaError(f"{path.name}: worker summary exceeds 8 MiB")
        size = len(read.data)
        payload = json.loads(read.data.decode("utf-8-sig"))
    except (ValueError, PreconditionError, RecursionError) as exc:
        raise ProfilerSchemaError(f"{path.name}: invalid worker summary: {exc}") from exc

    def counter(row, key):
        value = row.get(key)
        if type(value) is not int or not 0 <= value < 2**64:
            raise ProfilerSchemaError(f"{path.name}: missing or invalid {key}")
        return value

    operators = payload.get("operators") if isinstance(payload, dict) else None
    if not isinstance(operators, list) or len(operators) > 4096 or any(not isinstance(row, dict) for row in operators):
        raise ProfilerSchemaError(f"{path.name}: invalid worker operator table")
    busy = counter(payload, "device_busy_union_ns")
    span = counter(payload, "observed_event_span_ns")
    comm = counter(payload, "exposed_comm_ns")
    uncovered = counter(payload, "device_uncovered_ns")
    if busy > span or comm > busy or uncovered != span - busy:
        raise ProfilerSchemaError(f"{path.name}: inconsistent worker interval totals")
    window = Window(0, max(1, span), label="capture_aggregate", source="aggregate_only")
    totals = Accounting(
        available=bool(span or operators), event_count=counter(payload, "interval_count"),
        comm_event_count=0, aicpu_event_count=0, stream_count=0, window_span_ns=window.span_ns,
        observed_event_span_ns=span or None, busy_union_ns=busy, exposed_comm_ns=comm, device_uncovered_ns=uncovered,
        underfeed_ratio=uncovered / span if span else None,
    )
    raw_sample = payload.get("sample_events")
    sample_events: list[Event] = []
    op_block_ns: dict[int, dict[str, int]] = {}
    sample_counts: Counter[int] = Counter()
    wrapper_counts: Counter[int] = Counter()
    wrapper_ns: Counter[int] = Counter()
    normalized_samples: list[Event] = []
    if isinstance(raw_sample, list) and raw_sample:
        raw_objs: list[Event] = []
        for idx, entry in enumerate(raw_sample):
            if not isinstance(entry, list) or len(entry) < 3:
                continue
            op_idx, rel_s, dur_ev = entry[0], entry[1], entry[2]
            if not (isinstance(op_idx, int) and 0 <= op_idx < len(operators)):
                continue
            if not (isinstance(rel_s, int) and isinstance(dur_ev, int) and dur_ev > 0):
                continue
            row = operators[op_idx]
            name = str(row.get("name") or row.get("comm_name") or row.get("op_type") or "<missing>")
            op_type = str(row.get("op_type") or "")
            is_comm_row = row.get("kind") in {"hccl", "comm"}
            ev = Event(
                rank_id=item.rank_id, rank_index=item.rank_index,
                table="COMMUNICATION_OP" if is_comm_row else "TASK",
                name=name, op_type=op_type, task_type="HCCL" if is_comm_row else "AI_CORE",
                core="hccl" if is_comm_row else "aicore",
                stream_id="0", task_id=str(idx), device_id="0",
                start_ns=rel_s, end_ns=rel_s + dur_ev, source_kind="aggregate",
                source_row=idx + 1,
                locator={"source": item.path, "row_index": idx, "operator_index": op_idx},
            )
            raw_objs.append(ev)
            sample_counts[op_idx] += 1
        for ev in classify_ordered(_normalize_hccl_stream(raw_objs)):
            normalized_samples.append(ev)
            wrapper = ev.locator.get("hccl_wrapper")
            if wrapper is not None:
                wrapper_index = wrapper["locator"]["row_index"]
                wrapper_op, _, wrapper_duration = raw_sample[wrapper_index][:3]
                wrapper_counts[wrapper_op] += 1
                wrapper_ns[wrapper_op] += wrapper_duration
            if ev.is_hccl_aicpu_shadow:
                continue
            op_idx = ev.locator["operator_index"]
            lbl = "FFN" if ev.in_ffn_pattern else ev.block
            bucket = op_block_ns.setdefault(op_idx, {})
            bucket[lbl] = bucket.get(lbl, 0) + max(0, ev.end_ns - ev.start_ns)
        sample_events = normalized_samples[:_AGGREGATE_SAMPLE_LIMIT]
        if normalized_samples:
            max_end = max(ev.end_ns for ev in normalized_samples)
            window = Window(0, max(window.end_ns, max_end), label="capture_aggregate", source="aggregate_only")

    hotspots = []
    hccl_roles: set[str] = set()
    comm_count = 0
    complete_intervals = bool(normalized_samples) and sum(sample_counts.values()) == totals.event_count
    for op_idx, row in enumerate(operators):
        name = str(row.get("name") or row.get("comm_name") or row.get("op_type") or "<missing>")
        op_type = str(row.get("op_type") or "")
        duration = counter(row, "total_ns")
        count = counter(row, "count")
        max_duration = counter(row, "max_ns")
        complete_intervals &= count == sample_counts[op_idx]
        match = classify_event(name=name, op_type=op_type,
                               table="COMMUNICATION_OP" if row.get("kind") in {"hccl", "comm"} else "")
        if match.is_hccl_aicpu_shadow:
            totals.aicpu_schedule_shadow_event_count += count
            continue
        if count and match.is_comm and (role := _hccl_candidate_role(name, op_type)):
            hccl_roles.add(role)
        count = max(0, count - wrapper_counts[op_idx])
        duration = max(0, duration - wrapper_ns[op_idx])
        if not count:
            continue
        comm_count += count if match.is_comm else 0
        totals.aicpu_event_count += count if match.is_aicpu else 0
        sample_dist = op_block_ns.get(op_idx)
        dominant_block = match.block
        if sample_dist and sum(sample_dist.values()) > 0:
            s_total = sum(sample_dist.values())
            dominant_block = max(sample_dist.items(), key=lambda kv: kv[1])[0]
            assigned = 0
            items_dist = list(sample_dist.items())
            for pos, (blk_lbl, blk_dur) in enumerate(items_dist):
                share = (duration - assigned) if pos == len(items_dist) - 1 else int(round(duration * (blk_dur / s_total)))
                assigned += share
                if blk_lbl == "FFN":
                    totals.block_duration_ns["Unclassified"] = totals.block_duration_ns.get("Unclassified", 0) + share
                    totals.model_ffn_pattern_ns += share
                else:
                    totals.block_duration_ns[blk_lbl] = totals.block_duration_ns.get(blk_lbl, 0) + share
            totals.block_event_count[dominant_block if dominant_block != "FFN" else "Unclassified"] = (
                totals.block_event_count.get(dominant_block if dominant_block != "FFN" else "Unclassified", 0) + count
            )
        else:
            totals.block_duration_ns[match.block] = totals.block_duration_ns.get(match.block, 0) + duration
            totals.block_event_count[match.block] = totals.block_event_count.get(match.block, 0) + count
        hotspots.append({
            "rank_id": item.rank_id, "semantic_block": dominant_block, "kernel_name": name,
            "input_shapes": "", "input_dtypes": "", "input_formats": "", "duration_ns": duration,
            "count": count, "durations": [], "duration_max": max_duration, "complete_count": count,
            "clipped_event_count": 0, "execution_engines": {match.execution_engine}, "bound_families": {"unknown"},
            "op_type": op_type, "locators": [], "aggregate_only": True,
        })
    totals.comm_event_count = comm_count
    totals.device_activity_sum_ns = sum(totals.block_duration_ns.values())
    totals.total_cost_ns = totals.device_activity_sum_ns + uncovered
    source = _source_ref(item, schema_version="mspti-worker-aggregate/1", schema_variant="worker_summary",
                         sha256=digest, size_bytes=size)
    _add(limitations, "aggregate_only", item.rank_id,
         "Worker summary provides whole-capture interval totals and operator aggregates. Step timing, per-call quantiles, layer cadence and event-level evidence are unavailable.", "high")
    dropped = (payload.get("interval_overflow") or payload.get("operator_table_overflow")
               or payload.get("operator_records_dropped") or payload.get("mspti_records_dropped")
               or payload.get("incomplete"))
    if dropped:
        _add(limitations, "capture_records_dropped", item.rank_id,
             "The worker reported dropped records or overflow. Aggregate totals may be incomplete.", "high")
    possible_wrapper_pair = hccl_roles == {"wrapper", "child"}
    if complete_intervals and not dropped:
        totals = account_window(normalized_samples, window)
    elif totals.aicpu_schedule_shadow_event_count or possible_wrapper_pair:
        totals.event_count = None
        totals.observed_event_span_ns = totals.busy_union_ns = totals.exposed_comm_ns = None
        totals.device_uncovered_ns = totals.total_cost_ns = totals.underfeed_ratio = None
        if possible_wrapper_pair:
            totals.comm_event_count = totals.device_activity_sum_ns = None
            totals.block_event_count.pop("Comm", None)
            totals.block_duration_ns.pop("Comm", None)
            hotspots = [row for row in hotspots if row["semantic_block"] != "Comm"]
        _add(limitations, "aggregate_comm_normalization_incomplete", item.rank_id,
             "Worker intervals are partial; HCCL wrapper pairing or scheduler shadow exclusion "
             "cannot be verified for the full capture. Affected device accounting is unavailable.",
             "high")
    return source, [Observation(item.rank_id, item.rank_index, window, totals, sample_events, source,
                                QueryStats(item.rank_id, "capture_aggregate", rows_read=len(operators), rows_selected=len(operators)),
                                hotspot_rows=hotspots)]


_AGGREGATE_SAMPLE_LIMIT = 512
_DEPLOYMENT_STATUS_ANCESTORS = 6
_MAX_STATUS_JSON_BYTES = 4 * 1024 * 1024
_CAPTURE_SUBDIR_RE = re.compile(
    r"^(?:"
    r"ascend_profiler_output|mindstudio_profiler_output|profile|"
    r"prof_[a-z0-9_.-]+|device_\d+|node[_-]?\d+|\d{1,3}(?:\.\d{1,3}){3}|"
    r"(?:pf|dc|prefill|decode|bench|warmup)(?:[_-][a-z0-9_.-]+)?"
    r")$",
    re.IGNORECASE,
)


def _is_internal_capture_dir(directory: Path) -> bool:
    name = directory.name
    folded = name.lower()
    if "rank" in folded or "_ascend_" in folded or _CAPTURE_SUBDIR_RE.match(name):
        return True
    return directory.parent.name.lower() == "profile"


def _capture_deployment_image(
    root: str | Path,
) -> tuple[str | None, str, Mapping[str, Any] | None]:
    """Read the nearest same-capture status.json prepare record, bounded."""
    current = Path(root).expanduser().resolve()
    if current.is_file():
        current = current.parent
    for _ in range(_DEPLOYMENT_STATUS_ANCESTORS + 1):
        path = current / "status.json"
        if path.is_file():
            try:
                read = safe_read_bounded(path, root=current, max_bytes=_MAX_STATUS_JSON_BYTES)
                if read.truncated:
                    return None, "invalid_capture_status", None
                data = json.loads(read.data.decode("utf-8-sig"))
            except TimeoutError:
                raise
            except (OSError, ValueError, PreconditionError, RecursionError):
                return None, "invalid_capture_status", None
            if not isinstance(data, Mapping):
                return None, "invalid_capture_status", None
            implementation = data.get("implementation")
            implementation = implementation if isinstance(implementation, Mapping) else None
            digests = set()
            prepare = data.get("prepare")
            if isinstance(prepare, Sequence) and not isinstance(prepare, (str, bytes)):
                for item in prepare:
                    if not isinstance(item, Mapping):
                        continue
                    if item.get("created") is False or item.get("success") is False:
                        continue
                    digest = image_digest(
                        item.get("image_id")
                        or item.get("oci_image_digest")
                        or item.get("deployment_image_id")
                    )
                    if digest:
                        digests.add(digest)
            if len(digests) == 1:
                return next(iter(digests)), "capture_status_prepare", implementation
            if len(digests) > 1:
                return None, "ambiguous_capture_prepare", implementation
            return None, "capture_status_without_prepare", implementation
        parent = current.parent
        if (
            parent == current
            or not _is_internal_capture_dir(current)
            or parent.name.startswith("pytest-")
            or parent.name in {"tmp", "temp", "var", "private", "Users", "home"}
        ):
            break
        current = parent
    return None, "absent", None


def _communication_sidecars(
    sources: Sequence[RankSource], rank_windows: Mapping[str, list[tuple[int, int]]] | None,
    windows: list[tuple[int, int]] | None, limitations: list[dict],
) -> dict[str, Any]:
    """Report rank-local vendor operation measurements independently of CSV joins."""
    ranks = {}
    for source in sources:
        if source.csv_path is None:
            continue
        path = Path(source.csv_path).with_name("communication.json")
        if not path.is_file():
            continue
        bounds = rank_windows.get(source.rank_id, ()) if rank_windows is not None else windows
        try:
            operations = read_communication(path)
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            _add(limitations, "communication_sidecar_invalid", source.rank_id, str(exc), "high")
            continue
        selected = tuple(dict.fromkeys(
            row for row in operations
            if bounds is None or (bounds and any(matching_intervals(row.start_ns, row.end_ns, bounds)))
        ))
        ranks[source.rank_id] = {
            "source": path.name,
            "operation_count": len(selected),
            "collective_counts": dict(Counter(row.kind for row in selected)),
            "elapsed_ns_sum": sum(row.duration_ns for row in selected),
        }
    return {"status": "observed" if any(row["operation_count"] for row in ranks.values()) else "unavailable",
            "ranks": ranks}


def _track_analysis(analyze):
    @wraps(analyze)
    def tracked(root, **options):
        output = options.get("output")
        with ProgressTracker("profiler", "analyze", out_dir=Path(output).parent if output else None,
                             emit_stderr=progress_stderr()) as progress:
            progress.stage("discover", item=str(root))
            return analyze(root, **options, _progress=progress)

    return tracked


def _capture_provenance(
    root: Path, sources: Sequence[RankSource],
) -> tuple[DvfsEvidence, CaptureModeProvenance, bool]:
    directory = root.parent if root.is_file() else root
    evidence = None
    if root.exists():
        try:
            evidence = read_capture_evidence(root)
        except TimeoutError:
            raise
        except (ProfilerSchemaError, OSError) as exc:
            _dfx_trace.record_degraded("capture_evidence_unreadable", str(exc))
    csv_paths = [Path(source.csv_path) for source in sources if source.csv_path]
    db_paths = [Path(source.db_path) for source in sources if source.db_path]
    trace_paths = [Path(source.trace_path) for source in sources if source.trace_path]
    rank_dirs = [Path(source.rank_dir) for source in sources]
    csv_parents = [path.parent for path in csv_paths]
    candidates = dict.fromkeys(
        parent for base_dir in (directory, *rank_dirs, *csv_parents)
        for parent in (base_dir, base_dir / "ASCEND_PROFILER_OUTPUT")
    )
    for parent in candidates:
        if not parent.is_dir():
            continue
        for timeline_dir in (parent, parent / "timeline"):
            if timeline_dir.is_dir():
                trace_paths.extend(
                    sorted(
                        path for path in timeline_dir.glob("aicore_freq*.json*")
                        if path.is_file() and path.name.lower().endswith((".json", ".json.gz"))
                    )
                )
        for name in ("trace_view.json", "trace_view.json.gz"):
            if (path := parent / name).is_file():
                trace_paths.append(path)
        if (db_candidate := parent / "ascend_pytorch_profiler.db").is_file():
            db_paths.append(db_candidate)
    # An empty discovery result must not trigger the extractor's recursive scan.
    trace_paths = list(dict.fromkeys(path.resolve() for path in trace_paths))
    db_paths = list(dict.fromkeys(path.resolve() for path in db_paths))
    dvfs = extract_dvfs_evidence(
        directory, evidence=evidence, trace_paths=trace_paths, db_paths=db_paths,
        max_trace_bytes=None if trace_paths else 0,
    )
    mode = extract_capture_mode_provenance(directory, evidence=evidence)
    return dvfs, mode, detect_pipe_utilization_present(csv_paths)


@_track_analysis
def analyze_profile(
    root: str | Path,
    *,
    ranks: Iterable[str] | None = None,
    windows: Iterable[Window] | None = None,
    full_range: bool = False,
    auto_step: bool | None = None,
    decode_requests: str | Path | None = None,
    jobs: int | None = None,
    source: str = "auto",
    top_n: int = 8,
    hash_sources: bool = False,
    skip_db_pmu: bool = False,
    max_rows: int = 1_000_000,
    query_timeout_s: float = 20.0,
    csv_timeout_s: float = 30.0,
    offline_export_timeout_s: float = DEFAULT_EXPORT_TIMEOUT_S,
    group_by: str = "variant",
    request_wall_ms: float | None = None,
    aic_count: int | None = None,
    deployment_image_id: str | None = None,
    implementation_evidence: Mapping[str, Any] | None = None,
    sparse_geometry: Mapping[str, Any] | None = None,
    scene: dict[str, Any] | None = None,
    dp: int | None = None,
    tp: int | None = None,
    model_provider: Any | None = None,
    model_inputs: Any | None = None,
    model_hardware: Any | None = None,
    modeling_sku: str | None = None,
    windows_by_rank: Mapping[str, Sequence[Window]] | None = None,
    steady_config: Any | None = None,
    structure: Any | None = None,
    sim_case: Any | None = None,
    structure_tokens: int | None = None,
    structure_sequences: int | None = None,
    structure_context: int | None = None,
    structure_bindings: Any | None = None,
    structure_correlations: Sequence[Any] | None = None,
    structure_module_traces: Sequence[str | Path] | None = None,
    mapping_limit: int = 200,
    max_mapping_events: int = 100_000,
    output: str | Path | None = None,
    _progress: ProgressTracker,
) -> dict:
    """[Cohesive-Pipeline] Analyze explicit windows and return the enriched C7 report dict.

    ``windows`` must carry explicit nanosecond bounds.  Use
    ``segment.parse_step_windows`` / ``parse_windows`` for CLI-style parsing.
    ``decode_requests`` points to a directory of same-host streaming request
    and clock records and selects complete single-rank primary-to-primary intervals.
    In a replica-scoped capture, ``ranks`` accepts exact discovered IDs or
    decimal rank indices. ``dp`` and ``tp`` override the corresponding scene
    metadata fields when supplied.

    Optional modeling injection is explicit: ``model_provider`` must implement
    the versioned provider protocol, ``model_inputs`` must be keyed by kernel
    name/rank, and ``model_hardware`` is only used when the supplied kernel
    inputs omit hardware.  Without both provider and inputs, hotspot fields
    remain ``unmodeled`` with a reason.  Core accounting definitions are never
    replaced by the enrichment fragment.
    """

    started = time.perf_counter()
    if structure is None and (
        structure_bindings is not None or structure_correlations or structure_module_traces
    ):
        raise ProfilerUsageError("structure bindings/correlations/module traces require a structure manifest")
    if top_n <= 0:
        raise ProfilerUsageError("top_n must be positive")
    if max_rows <= 0:
        raise ProfilerUsageError("max_rows must be positive")
    if group_by not in {"variant", "kernel"}:
        raise ProfilerUsageError("group_by must be 'variant' or 'kernel'")
    request_wall_ns: int | None = None
    if request_wall_ms is not None:
        if (
            not isinstance(request_wall_ms, (int, float))
            or not math.isfinite(float(request_wall_ms))
            or request_wall_ms < 0
        ):
            raise ProfilerUsageError("request_wall_ms must be a finite non-negative number")
        request_wall_ns = int(round(float(request_wall_ms) * 1_000_000))
    if aic_count is not None and (
        isinstance(aic_count, bool) or not isinstance(aic_count, int) or aic_count <= 0
    ):
        raise ProfilerUsageError("aic_count must be a positive integer")
    if sparse_geometry is not None and not isinstance(sparse_geometry, Mapping):
        raise ProfilerUsageError("sparse_geometry must be a mapping")
    if dp is not None or tp is not None:
        scene = dict(scene or {})
        for key, degree in (("dp", dp), ("tp", tp)):
            if degree is None:
                continue
            if isinstance(degree, bool) or not isinstance(degree, int) or degree <= 0:
                raise ProfilerUsageError(f"{key} must be a positive integer")
            scene[key] = degree

    from .analyze_windows import (
        NoAutoStepWindows,
        format_missing_window_error,
        parallel_map,
        read_capture_markers,
        resolve_auto_step_windows,
        resolve_decode_windows,
    )

    root_path = Path(root).expanduser()
    if not root_path.exists():
        raise ProfilerUsageError(f"profiling root not found: {root_path}")
    selected_windows = _normalize_windows(windows)
    if decode_requests is not None and (selected_windows or windows_by_rank or full_range or auto_step):
        raise ProfilerUsageError("--decode-requests supplies its own windows. Omit other window selectors.")
    if ranks is not None:
        ranks = tuple(ranks)
    default_auto_step = auto_step is None
    if auto_step is None:
        auto_step = not (selected_windows or windows_by_rank or full_range)
    if auto_step and full_range:
        raise ProfilerUsageError(
            "--auto-step and --full-range are mutually exclusive; auto-step "
            "already discovers measured steady windows")
    normalized_root = root_path.resolve()
    offline_exported_dirs: list[str] = []
    try:
        discovered = discover_rank_sources(normalized_root, source=source)
    except _NoParsedRankSources:
        from ..capture.offline_export import export_raw_trace_dirs, find_unparsed_raw_trace_dirs

        if not any(find_unparsed_raw_trace_dirs(normalized_root).values()):
            raise
        if not selected_windows and not full_range and not auto_step and decode_requests is None:
            raise ProfilerUsageError(format_missing_window_error(root, ranks)) from None
        export_started = time.perf_counter()
        offline_exported_dirs = export_raw_trace_dirs(
            normalized_root, timeout_s=offline_export_timeout_s,
        )["offline_exported_dirs"]
        started += time.perf_counter() - export_started
        discovered = discover_rank_sources(normalized_root, source=source)
    sources = resolve_ranks(discovered, ranks)
    if not sources:
        raise ProfilerUsageError("no ranks selected")
    if skip_db_pmu and not any(item.kind == "db" for item in sources):
        raise ProfilerUsageError("--skip-db-pmu requires a selected DB source")
    decode = None
    if decode_requests is not None:
        decode = resolve_decode_windows(
            Path(decode_requests).expanduser(), sources, timeout_s=query_timeout_s,
            csv_timeout_s=csv_timeout_s, max_rows=max_rows,
        )
        selected_windows = list(decode.windows)
        auto_step = False
    aggregate_only = all(item.kind == "aggregate" for item in sources)
    if aggregate_only:
        if selected_windows or windows_by_rank:
            raise ProfilerUsageError("worker summaries contain whole-capture aggregates; use --full-range")
        full_range, auto_step = True, False
    if not selected_windows and not full_range and not auto_step:
        raise ProfilerUsageError(format_missing_window_error(root, ranks))
    validate_selection(selected_windows, full_range=full_range or auto_step)
    per_rank_windows: dict[str, list[Window]] | None = (
        {str(rank): list(items) for rank, items in windows_by_rank.items()}
        if windows_by_rank is not None else None)
    auto_provenance: dict[str, Any] | None = None
    no_complete_csv_forward = False
    capture_structure: dict[str, StructureScan] = {}
    markers_by_rank: dict[str, tuple[StepMarker, ...]] = {}
    limitations: list[dict] = []
    if auto_step and per_rank_windows is None:
        try:
            per_rank_windows, auto_provenance = resolve_auto_step_windows(
                normalized_root, sources, timeout_s=max(0.1, query_timeout_s),
                csv_timeout_s=max(0.1, csv_timeout_s),
                max_rows=max_rows, capture_structure=capture_structure, jobs=jobs)
        except NoAutoStepWindows as exc:
            no_complete_csv_forward = len(capture_structure) == len(sources) and all(
                scan.structure.complete_forward_count == 0 and scan.structure.reason != "single_operator_only"
                for scan in capture_structure.values()
            )
            if not no_complete_csv_forward:
                if not default_auto_step:
                    raise
                raise ProfilerUsageError(f"Analysis requires an explicit window selection. {exc}") from exc
            per_rank_windows = {item.rank_id: [] for item in sources}
            auto_provenance = {
                "mode": "auto_step", "selection_basis": "no_complete_layer",
                "native_step_count": None, "step_summaries": {},
                "missing_forward_ranks": list(per_rank_windows),
            }
            _add(limitations, "no_complete_layer", "global", "No complete forward was found in the selected CSV ranks.")
        selected_windows = list(per_rank_windows[sources[0].rank_id])
        for rank_id, rank_windows in per_rank_windows.items():
            if any(window.source == "full_range" for window in rank_windows):
                _add(limitations, "auto_step_unscoped_full_range", rank_id,
                     "No matching step window was found. Accounting covers the full rank capture.", "high")
    elif auto_step and per_rank_windows is not None:
        missing = [source.rank_id for source in sources if source.rank_id not in per_rank_windows]
        if missing:
            raise ProfilerUsageError(
                "auto-step rank coverage is incomplete: " + ",".join(missing))
        selected_windows = list(per_rank_windows[sources[0].rank_id])
    if auto_provenance is not None:
        native_step_count = auto_provenance["native_step_count"]
        step_summaries = auto_provenance["step_summaries"]
    else:
        markers_by_rank, step_summaries = read_capture_markers(sources, timeout_s=max(0.1, query_timeout_s))
        native_step_count = len({marker.step for markers in markers_by_rank.values() for marker in markers}) or None
    requested_steps = sorted({
        window.step
        for item_windows in (per_rank_windows.values() if per_rank_windows else [selected_windows])
        for window in item_windows if window.step is not None
    })
    query_timings: list[dict] = []
    schema_rows: list[dict] = []
    observations: list[Observation] = []
    source_refs: list[SourceRef] = []

    if ranks is None:
        _add(
            limitations,
            "rank_not_selected",
            "global",
            "No --rank filter was supplied; all discovered ranks are included and no target rank was inferred.",
            "medium",
        )
    if len(sources) == 1:
        _add(limitations, "single_rank", sources[0].rank_id, "Only one rank was selected; cross-rank slowest analysis is unavailable.", "medium")
    if not requested_steps and not aggregate_only:
        _add(
            limitations,
            "step_not_provided",
            "global",
            "No scheduler step was selected; steady_steps is empty.",
            "high",
        )
    if (not scene or not scene.get("clock_domain")) and len(sources) > 1:
        _add(limitations, "clock_domain_unknown", "global", "Cross-rank comparison assumes comparable clocks; no --clock-domain was supplied.", "medium")

    from .accounting import merge_intervals as _merge_comm_intervals
    from .collective_readiness import CsvCommStreamFacts
    from .collective_readiness_db import normalize_intervals as _normalize_comm_intervals

    readiness_windows = (
        None
        if full_range or not selected_windows or per_rank_windows
        else [(w.start_ns, w.end_ns) for w in selected_windows]
    )
    readiness_by_rank = (
        {
            rank_id: [(window.start_ns, window.end_ns) for window in rank_windows]
            for rank_id, rank_windows in per_rank_windows.items()
        }
        if per_rank_windows else None
    )
    shared_comm_intervals = _normalize_comm_intervals(None, None, readiness_windows)

    def read_rank(item: Any) -> Any:
        local_limitations: list[dict] = []
        local_query_timings: list[dict] = []
        local_schema_rows: list[dict] = []
        rank_windows = (per_rank_windows.get(item.rank_id, selected_windows)
                        if per_rank_windows else selected_windows)
        rank_comm_facts = CsvCommStreamFacts() if item.kind == "csv" and item.csv_path else None
        rank_comm_windows = (
            _merge_comm_intervals(readiness_by_rank[item.rank_id])
            if readiness_by_rank is not None and item.rank_id in readiness_by_rank
            else shared_comm_intervals
        )
        source_ref, rank_observations = _observations_for_rank(
            item,
            rank_windows,
            full_range=full_range,
            hash_sources=hash_sources,
            skip_db_pmu=skip_db_pmu,
            max_rows=max_rows,
            query_timeout_s=max(0.1, query_timeout_s),
            csv_timeout_s=max(0.1, csv_timeout_s),
            sample_limit=4096 // len(sources),
            group_limit=8192 // len(sources),
            request_wall_ns=request_wall_ns,
            limitations=local_limitations,
            query_timings=local_query_timings,
            schema_rows=local_schema_rows,
            capture_structure=capture_structure.get(item.rank_id),
            markers=markers_by_rank.get(item.rank_id, ()),
            comm_facts=rank_comm_facts,
            comm_windows=rank_comm_windows,
        )
        return source_ref, rank_observations, local_limitations, local_query_timings, local_schema_rows, rank_comm_facts

    precomputed_csv_comm: dict[str, CsvCommStreamFacts] = {}
    _progress.stage("parse_kernels", item=",".join(item.rank_id for item in sources), items_total=len(sources))
    for source_ref, rank_observations, local_lim, local_qt, local_schema, rank_comm_facts in parallel_map(
            sources, read_rank, jobs=jobs):
        if rank_comm_facts is not None and not rank_comm_facts.invalid:
            precomputed_csv_comm[source_ref.rank_id] = rank_comm_facts
        limitations.extend(local_lim)
        query_timings.extend(local_qt)
        schema_rows.extend(local_schema)
        source_refs.append(source_ref)
        _progress.advance(item=source_ref.rank_id)
        observations.extend(rank_observations)
        for observation in rank_observations:
            accounting = observation.accounting
            if not accounting.available:
                _add(
                    limitations,
                    "empty_window",
                    f"{observation.rank_id}:{observation.window.label or observation.window.step}",
                    "Selected window contains no kernel events; accounting metrics are null (not zero).",
                    "high",
                )
            elif accounting.coverage_ratio is not None and accounting.coverage_ratio < 0.98:
                _add(
                    limitations,
                    "partial_window_coverage",
                    f"{observation.rank_id}:{observation.window.label or observation.window.step}",
                    f"Observed event span covers {accounting.coverage_ratio:.1%} of the requested window; "
                    "head/tail idle outside the span is not included in observed_event_span/device_uncovered.",
                    "medium",
                )

    expected_rank_ids = {source.rank_id for source in source_refs}
    if requested_steps:
        observed = {
            (obs.rank_id, obs.window.step)
            for obs in observations
            if obs.window.step is not None and obs.accounting.available
        }
        for rank_id in sorted(expected_rank_ids):
            for step in requested_steps:
                if (rank_id, step) not in observed:
                    _add(
                        limitations,
                        "rank_step_missing",
                        f"{rank_id}:step_{step}",
                        "No kernel events for this explicit rank/step window; medians exclude it.",
                        "high",
                    )
    _add(
        limitations,
        "modeling_not_run",
        "global",
        "Roofline and causal performance modeling is owned by mindie-sim; "
        "ideal lower bounds and model predictions remain null with an unmodeled_reason.",
        "high",
    )

    _progress.stage("align_topology", item=str(normalized_root), carry_items=True)
    status_digest, status_basis, status_implementation = _capture_deployment_image(normalized_root)
    effective_impl = implementation_evidence if implementation_evidence is not None else status_implementation
    if status_basis == "invalid_capture_status":
        _add(
            limitations,
            "invalid_capture_status",
            "global",
            "Same-capture status.json could not be parsed; deployment image identity was not certified from status.json.",
            "medium",
        )
    elif status_basis == "ambiguous_capture_prepare":
        _add(
            limitations,
            "ambiguous_capture_prepare",
            "global",
            "Same-capture status.json recorded multiple distinct prepare image digests; deployment image identity was not certified from status.json.",
            "medium",
        )
    declared_digest = image_digest(deployment_image_id) if deployment_image_id else ""
    if status_digest and declared_digest:
        if status_digest == declared_digest:
            source_identity = deployment_source_identity(
                declared_digest, basis="capture_status_and_user_declared",
                implementation=effective_impl
            )
        else:
            _add(
                limitations,
                "conflicting_deployment_image_identity",
                "global",
                "Explicit --deployment-image-id disagrees with same-capture status.json prepare digest; deployment source was marked conflicting and not certified.",
                "high",
            )
            source_identity = {
                "source_scope": "conflicting",
                "image_digest": None,
                "basis": "conflicting_status_and_user_declared",
                "status_image_digest": status_digest,
                "declared_image_digest": declared_digest,
            }
    elif declared_digest:
        source_identity = deployment_source_identity(
            declared_digest, basis="user_declared", implementation=effective_impl)
    elif status_digest:
        source_identity = deployment_source_identity(
            status_digest, basis=status_basis, implementation=effective_impl)
    else:
        source_identity = deployment_source_identity(
            None, basis=status_basis, implementation=effective_impl)

    from .collective_readiness import (
        MIN_SQLITE_LOCK_BUDGET_S,
        SQLITE_CLEANUP_GRACE_S,
        read_collective_readiness,
    )
    from .collective_readiness import (
        SCHEMA as READINESS_SCHEMA,
    )

    db_rank_count = sum(1 for item in sources if item.db_path and source != "csv")
    per_rank_budget_s = (
        max(MIN_SQLITE_LOCK_BUDGET_S, float(query_timeout_s))
        + MIN_SQLITE_LOCK_BUDGET_S
        + SQLITE_CLEANUP_GRACE_S
    )
    stream_rank_count = sum(item.kind in {"csv", "trace"} for item in sources)
    readiness_timeout_s = per_rank_budget_s * db_rank_count + max(0.1, csv_timeout_s) * stream_rank_count + 1.0
    try:
        collective_readiness = read_collective_readiness(
            normalized_root,
            source=source,
            ranks=[item.rank_id for item in sources],
            windows=readiness_windows,
            windows_by_rank=readiness_by_rank,
            timeout_s=readiness_timeout_s,
            resolved_sources=sources,
            jobs=jobs,
            precomputed_csv_comm=precomputed_csv_comm or None,
            observations=[obs for obs in observations if not requested_steps or obs.window.step is not None],
        )
    except ProfilerError as exc:
        _add(
            limitations,
            "collective_readiness_failed",
            "global",
            f"Collective readiness extraction failed after primary profile analysis completed: {exc}",
            "high",
        )
        collective_readiness = {
            "schema": READINESS_SCHEMA,
            "status": "error",
            "error": str(exc),
            "error_type": type(exc).__name__,
            "calls": [],
            "rank_count": len(sources),
            "clock": {
                "cross_rank_aligned": False,
                "basis": "rank-local DB timestamps; no runtime clock correlation",
            },
            "limitations": ["collective_readiness_query_failed"],
        }

    communication = _communication_sidecars(sources, readiness_by_rank, readiness_windows, limitations)

    from .correlate import read_windowed_host_events

    host_events = []
    for item in sources:
        rank_windows = [obs.window for obs in observations if obs.rank_id == item.rank_id and obs.accounting.available]
        try:
            rows, truncated = read_windowed_host_events(
                item, rank_windows, timeout_s=min(3.0, query_timeout_s), limit=2048 // len(sources),
            )
        except (TimeoutError, ProfilerQueryError) as exc:
            timeout = isinstance(exc, TimeoutError) or any(
                word in str(exc).lower() for word in ("interrupt", "deadline", "locked", "timeout")
            )
            code = "host_events_query_timeout" if timeout else "host_events_query_failed"
            _add(limitations, code, item.rank_id, str(exc), "medium")
            _dfx_trace.record_degraded(code, f"{item.rank_id}:{exc}")
        else:
            host_events.extend(rows)
            if truncated:
                _add(limitations, "host_events_truncated", item.rank_id,
                     "Host evidence exceeded the per-rank preview budget.", "medium")

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 6)
    _progress.stage("build_report", item=str(output or normalized_root), carry_items=True)
    resolved_scene, scene_provided = _auto_resolve_scene(normalized_root, scene, source_refs, schema_rows)
    simulated = declares_simulated_trace(resolved_scene) or any(row.get("simulated") for row in schema_rows)
    if simulated:
        resolved_scene.update(clock_domain="camodel_simulated", simulated=True, qualification="research_only")
    dvfs, capture_mode, pipe_utilization_present = _capture_provenance(normalized_root, sources)
    report = build_report(
        sources=source_refs,
        observations=observations,
        requested_steps=requested_steps,
        scene=resolved_scene,
        scene_provided=scene_provided,
        limitations=limitations,
        query_timings=query_timings,
        elapsed_ms=elapsed_ms,
        schema_rows=schema_rows,
        output_path=str(output) if output is not None else None,
        top_n=top_n,
        group_by=group_by,
        native_step_count=native_step_count,
        step_summaries=step_summaries,
        dvfs=dvfs,
        capture_mode=capture_mode,
        pipe_utilization_present=pipe_utilization_present,
    )
    if simulated:
        if structure is not None or sim_case is not None:
            raise ProfilerUsageError("simulated trace cannot be bound to measured structure evidence")
        report.update(simulated=True, qualification="research_only")
        report["evidence"] = {"source_class": "simulated", "qualification": "research_only",
                              "clock_domain": "camodel_simulated"}
        for row in report["top_hotspot_kernels"]:
            for key in tuple(row):
                if key.startswith("measured_device_ms"):
                    row[key.replace("measured", "simulated", 1)] = row.pop(key)
    else:
        report = enrich_report(
            report,
            observations=observations,
            requested_steps=requested_steps,
            scene=resolved_scene,
            model_provider=model_provider,
            model_inputs=model_inputs,
            model_hardware=model_hardware,
            steady_config=steady_config,
            physical_owners=aic_count,
            source_identity=source_identity,
            sparse_geometry=sparse_geometry,
            host_events=host_events,
        )
        report["enrichment"]["deployment_source"] = dict(source_identity)
    if decode is not None:
        from .decode import attach_decode_evidence

        if simulated:
            raise ProfilerUsageError("Cannot align streaming requests to a simulated clock")
        attach_decode_evidence(report, observations, decode)
        report["comparison_window_basis"] = "request_overlap"
    elif full_range:
        report["comparison_window_basis"] = "whole_capture"
    elif not auto_step:
        report["comparison_window_basis"] = "explicit_steps"
    if offline_exported_dirs:
        report["offline_exported_dirs"] = offline_exported_dirs
    if auto_provenance is not None:
        report["window_provenance"] = dict(auto_provenance)
    if structure is not None or sim_case is not None:
        from .sim_structure_ingress import apply_structure_ingress

        apply_structure_ingress(
            report, [
                replace(obs, events=[event for event in obs.events if not event.is_hccl_aicpu_shadow])
                for obs in observations
            ], structure=structure, sim_case=sim_case,
            phase=(scene or {}).get("phase"), tokens=structure_tokens,
            sequences=structure_sequences, context=structure_context,
            bindings=structure_bindings, correlations=structure_correlations,
            module_traces=structure_module_traces,
            mapping_limit=mapping_limit, max_events=max_mapping_events)
    report["collective_readiness"] = collective_readiness
    if communication["ranks"]:
        report["communication"] = communication
        readiness_communication = collective_readiness.get("communication")
        if readiness_communication is not None:
            readiness_communication["exporter_sidecar"] = communication
    if no_complete_csv_forward:
        report["step_count"] = 0
        report["unsliceable_reason"] = "no_complete_layer"
    report["aggregate_only"] = aggregate_only
    reasons = [item for item in report["limitations"] if item.get("code") in {
        "empty_source", "empty_window", "collective_readiness_failed", "capture_records_dropped", "host_events_query_timeout", "host_events_query_failed",
        "partial_window_coverage", "unresolved_string_ids", "auto_step_unscoped_full_range", "no_complete_layer",
        "aggregate_comm_normalization_incomplete",
    }]
    report["degraded"] = bool(reasons)
    report["degradation_reasons"] = reasons
    report["degraded_reasons"] = reasons
    if output is not None:
        write_report(report, output)
    return report
