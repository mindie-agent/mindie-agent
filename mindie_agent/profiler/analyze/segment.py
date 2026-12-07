# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit rank discovery and step/time-window selection.

[Role]
  Discover rank directories and their DB/CSV sources, parse caller-supplied
  step windows and plain time windows, and resolve explicit rank filters.

[Invariants]
  * No step is inferred from kernel order, timestamps, or a CSV header.  A
    step exists only when the caller supplies ``STEP=START:END`` (or a steps
    file); an unlabelled window stays unlabelled.
  * Multiple DB candidates in one rank directory are never resolved by newest
    mtime.  The caller must pass an explicit DB, and ``inventory`` lists all
    candidates instead.
  * Units are explicit at the CLI/API boundary and converted once to integer
    nanoseconds.  Report values are milliseconds.
  * Repeated local rank ids are qualified by replica scope. Duplicate sources
    within one scope require explicit selection.

[Timeouts & Locks]
  Discovery is a bounded filesystem walk (no symlink following); no locks.

[Side-Effect Policy]
  Read-only directory listing.  No files are created or modified.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal, DecimalException, InvalidOperation
from pathlib import Path
from typing import Any
from urllib.parse import quote

from mindie_agent.contracts.capture_evidence import CaptureEvidence
from mindie_agent.core.io import read_text_utf8_sig
from mindie_agent.profiler.sources import _dfx_trace
from mindie_agent.profiler.sources.capture_bundle import (
    auxiliary_input,
    bind_rank_file,
    capture_root,
    is_kernel_csv,
    kernel_csv_candidates,
    numbered_csv_rank,
    read_capture_evidence,
)
from mindie_agent.profiler.sources.events import (
    ClockDomain,
    Event,
    ProfilerQueryError,
    ProfilerSchemaError,
    ProfilerUsageError,
    Window,
)
from mindie_agent.profiler.sources.sources_csv import (
    MINDSTUDIO_OUTPUT_DIR,
    find_mindstudio_csv_candidates,
)
from mindie_agent.profiler.sources.sources_trace_stream import (
    _check_deadline,
    _JsonStream,
    _ns_from_us,
)

_DB_GLOB = "ascend_pytorch_profiler*.db"
_DB_PREFIXES = ("ascend_pytorch_profiler", "msprof_")
_DB_SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")
_DB_INDEX_SUFFIXES = ("_index", "-index", "_sidecar", "-sidecar")
_TRACE_GLOB = "trace_view*.json"
WORKER_SUMMARY = re.compile(r"worker_pid(\d+)_dev(-?\d+)_gen(\d+)\.json\Z")
_TRACE_STEP = re.compile(r"ProfilerStep#(\d+)", re.IGNORECASE)
_DEVICE_CATEGORIES = {"kernel", "ascend kernel", "npu kernel", "npu", "device", "device kernel", "aicore", "aicpu", "sdma", "hccl", "memcpy", "communication"}
_TRACE_CLOCK = ClockDomain("chrome_trace", "us", scale_ns=1000, source="Chrome trace ts/dur")
_OUTPUT_DIR = "ASCEND_PROFILER_OUTPUT"
_RANK_PATTERNS = (
    re.compile(r"(dp\d+_pp\d+_tp\d+_dcp\d+_ep\d+_rank\d+)", re.IGNORECASE),
    re.compile(r"(rank[_-]?\d+)", re.IGNORECASE),
    re.compile(r"(device[_-]?\d+)", re.IGNORECASE),
)
_CANONICAL_RANK_DIR_RE = re.compile(
    r"(?:dp\d+_pp\d+_tp\d+_dcp\d+_ep\d+_)?(?:rank|device)[_-]?\d+$",
    re.IGNORECASE,
)
_PROF_LEAF_RE = re.compile(r"prof_\d+.*$", re.IGNORECASE)
_ASCEND_LEAF_RE = re.compile(r".*_ascend_(?:pt|ms)$", re.IGNORECASE)
_INDEX_RE = re.compile(r"(?:rank|device)[_-]?(\d+)", re.IGNORECASE)
_SAFE_RE = re.compile(r"[^A-Za-z0-9_]+")
_RANK_SCOPE_SEPARATOR = "~"


@dataclass(frozen=True, slots=True)
class RankSource:
    rank_id: str
    rank_index: int | None
    rank_dir: str
    db_path: str | None
    csv_path: str | None
    kind: str | None
    notes: tuple[str, ...] = ()
    db_candidates: tuple[str, ...] = ()
    csv_candidates: tuple[str, ...] = ()
    trace_candidates: tuple[str, ...] = ()
    trace_path: str | None = None
    physical_device: int | None = None
    local_rank: int | None = None
    replica: int | None = None

    @property
    def path(self) -> str | None:
        return {"db": self.db_path, "csv": self.csv_path}.get(self.kind, self.trace_path)


def _bundle_root_for_leaf(rank_dir: Path) -> Path:
    """Return the innermost rank bundle root for a direct file or leaf directory."""
    current = rank_dir.resolve()
    if current.name.lower() in {"ascend_profiler_output", "mindstudio_profiler_output"}:
        current = current.parent
    if _PROF_LEAF_RE.fullmatch(current.name) and current.parent != current:
        current = current.parent
    if _ASCEND_LEAF_RE.fullmatch(current.name) and current.parent != current:
        current = current.parent
    if current.name.lower() == "profile" and current.parent != current:
        current = current.parent
    elif current.parent.name.lower() == "profile" and current.parent.parent != current.parent:
        current = current.parent.parent
    return current


def _is_bundle_wrapper_dir(name: str) -> bool:
    return bool(_PROF_LEAF_RE.fullmatch(name) or _ASCEND_LEAF_RE.fullmatch(name))


def _rank_label(
    rank_dir: Path,
    *,
    stop_at: Path | None = None,
    stop_before: Path | None = None,
) -> tuple[Path, str] | None:
    """Find the rank label and its directory within the caller's root.

    Real bundles use ``.../rank0/profile/<export-hash>/ASCEND_PROFILER_OUTPUT`` or
    ``.../rank0/<host>_<pid>_<ts>_ascend_pt/ASCEND_PROFILER_OUTPUT``; the leaf
    directory is not the physical rank.  Walks at most four parents and stops
    inclusively at ``stop_at`` (or exclusively at legacy ``stop_before``) so
    external ancestor names above the caller's root never contaminate rank
    discovery while preserving a rank label on ``root`` itself.
    """
    resolved_dir = rank_dir.resolve()
    resolved_at = stop_at.resolve() if stop_at is not None else None
    resolved_before = stop_before.resolve() if stop_before is not None else None
    wrapper_fallback: tuple[Path, str] | None = None
    for depth, base in enumerate((resolved_dir, *list(resolved_dir.parents)[:4])):
        if depth > 0 and resolved_before is not None and base == resolved_before:
            break
        matched: str | None = None
        for pattern in _RANK_PATTERNS:
            match = pattern.search(base.name)
            if match:
                matched = match.group(1)
                break
        if matched is not None:
            if _is_bundle_wrapper_dir(base.name):
                if wrapper_fallback is None:
                    wrapper_fallback = (base, matched)
            else:
                return base, matched
        if resolved_at is not None and base == resolved_at:
            break
    return wrapper_fallback


def infer_rank_id(
    rank_dir: Path,
    ordinal: int = 0,
    *,
    stop_at: Path | None = None,
    stop_before: Path | None = None,
) -> str:
    label = _rank_label(rank_dir, stop_at=stop_at, stop_before=stop_before)
    text = label[1] if label is not None else rank_dir.name
    for pattern in _RANK_PATTERNS:
        match = pattern.search(text)
        if match:
            value = match.group(1)
            simple = re.fullmatch(r"(?i)rank[_-]?(\d+)", value)
            if simple:
                return f"rank_{int(simple.group(1))}"
            return _SAFE_RE.sub("_", value).strip("_").lower()
    safe = _SAFE_RE.sub("_", text).strip("_").lower()
    return safe or f"rank_{ordinal}"


def infer_rank_index(
    rank_dir_text: str | Path,
    *,
    stop_at: Path | None = None,
    stop_before: Path | None = None,
) -> int | None:
    if isinstance(rank_dir_text, Path):
        label = _rank_label(rank_dir_text, stop_at=stop_at, stop_before=stop_before)
        text = label[1] if label is not None else rank_dir_text.name
    else:
        text = rank_dir_text
    matches = _INDEX_RE.findall(text)
    return int(matches[-1]) if matches else None


def is_analysis_db_name(name: str | Path) -> bool:
    """Return True for ``msprof`` summary ``analysis*.db`` sidecar databases."""
    filename = Path(str(name)).name.lower()
    if not filename.endswith(".db"):
        return False
    stem = filename.removesuffix(".db")
    if stem.endswith(_DB_SIDECAR_SUFFIXES) or stem.endswith(_DB_INDEX_SUFFIXES):
        return False
    return stem == "analysis" or stem.startswith("analysis_")


def is_capture_db_name(name: str | Path) -> bool:
    """One shared predicate for native profiler and ``msprof`` capture DBs.

    Sidecars (``-wal``/``-shm``/``-journal``) and derived index databases are
    never capture sources, so discovery cannot offer them as ranks.
    """
    filename = Path(str(name)).name.lower()
    if not filename.endswith(".db"):
        return False
    stem = filename.removesuffix(".db")
    if stem.endswith(_DB_SIDECAR_SUFFIXES) or stem.endswith(_DB_INDEX_SUFFIXES):
        return False
    return stem.startswith(_DB_PREFIXES)


def find_db_candidates(rank_dir: Path | str) -> list[Path]:
    """Return every DB candidate in deterministic order (capture DBs before summary ``analysis*.db``)."""

    base_dir = Path(rank_dir)
    capture: list[Path] = []
    analysis: list[Path] = []
    for base in (base_dir, base_dir / _OUTPUT_DIR, base_dir / MINDSTUDIO_OUTPUT_DIR):
        if base.is_dir():
            for candidate in base.glob("*.db"):
                if is_capture_db_name(candidate.name):
                    capture.append(candidate)
                elif is_analysis_db_name(candidate.name):
                    analysis.append(candidate)
    ordered_cap = sorted(set(capture), key=lambda item: (str(item.parent), item.name))
    ordered_ana = sorted(set(analysis), key=lambda item: (str(item.parent), item.name))
    return ordered_cap + [item for item in ordered_ana if item not in ordered_cap]


def find_csv_discovery_candidates(rank_dir: Path | str) -> list[Path]:
    """Return every CSV candidate (all layouts) for inventory/discovery."""
    base_dir = Path(rank_dir)
    found = [*kernel_csv_candidates(base_dir), *kernel_csv_candidates(base_dir / _OUTPUT_DIR)]
    mindstudio = find_mindstudio_csv_candidates(base_dir)
    found.extend(mindstudio["op_summary"])
    found.extend(mindstudio["task_time"])
    return sorted(set(found), key=str)


def find_csv_candidates(rank_dir: Path | str) -> list[Path]:
    """Return the selected analysis CSV candidates.

    A unique op_summary projection wins over task_time.  Classic
    kernel_details.csv remains a separate candidate; if both classic and new
    layouts exist the caller must disambiguate explicitly.
    """
    base_dir = Path(rank_dir)
    classic = [path for directory in (base_dir, base_dir / _OUTPUT_DIR)
               for path in kernel_csv_candidates(directory) if numbered_csv_rank(path) is None]
    standard = [path for path in classic if path.name in {"kernel_details.csv", "kernel_details.csv.gz"}]
    classic = standard or classic
    mindstudio = find_mindstudio_csv_candidates(base_dir)
    selected = mindstudio["op_summary"] or mindstudio["task_time"]
    return sorted(set(classic + selected), key=str)


def find_trace_candidates(rank_dir: Path | str) -> list[Path]:
    base_dir = Path(rank_dir)
    found: list[Path] = []
    for base in (base_dir, base_dir / _OUTPUT_DIR, base_dir / MINDSTUDIO_OUTPUT_DIR):
        if base.is_dir():
            found.extend(base.glob(_TRACE_GLOB))
    return sorted(set(found), key=str)


def _find_db(rank_dir: Path, *, allow_analysis: bool = True) -> tuple[Path | None, tuple[str, ...], tuple[Path, ...]]:
    """Resolve a single DB only when it is unambiguous.

    A rank directory with several DBs returns ``None`` plus the full candidate
    list.  Summary ``analysis*.db`` sidecars never shadow full capture DBs or
    ``kernel_details.csv`` under ``--source auto``.
    """

    found = find_db_candidates(rank_dir)
    if not found:
        return None, (), ()
    capture = [item for item in found if is_capture_db_name(item.name)]
    pool = capture if capture else (found if allow_analysis else [])
    if not pool:
        return None, (), tuple(found)
    if len(pool) > 1:
        names = ", ".join(item.name for item in pool)
        return None, (f"{len(pool)} profiler db candidates ({names}); pass one explicitly",), tuple(found)
    return pool[0], (), tuple(found)


def _rank_dir_for_file(path: Path) -> Path:
    if path.parent.name in {_OUTPUT_DIR, MINDSTUDIO_OUTPUT_DIR}:
        return path.parent.parent
    return path.parent


def _source_for_dir(
    rank_dir: Path,
    *,
    ordinal: int,
    source: str,
    explicit_file: Path | None = None,
    stop_at: Path | None = None,
) -> RankSource | None:
    boundary = stop_at if stop_at is not None else _bundle_root_for_leaf(rank_dir)
    rank_id = infer_rank_id(rank_dir, ordinal, stop_at=boundary)
    rank_index = infer_rank_index(rank_dir, stop_at=boundary)
    if explicit_file is not None:
        if problem := auxiliary_input(explicit_file):
            raise ProfilerUsageError(f"{explicit_file.name}: {problem}")
        numbered = numbered_csv_rank(explicit_file)
        if numbered is not None:
            label = _rank_label(rank_dir, stop_at=boundary)
            if (label is not None and (_CANONICAL_RANK_DIR_RE.fullmatch(label[0].name) or _is_bundle_wrapper_dir(label[0].name))
                    and rank_index != numbered):
                raise ProfilerUsageError(f"{explicit_file.name}: file and directory rank disagree")
            rank_id, rank_index = f"rank_{numbered}", numbered
    trace_candidates = find_trace_candidates(rank_dir)
    if explicit_file is None:
        db_path, db_notes, db_candidates = _find_db(rank_dir, allow_analysis=(source == "db"))
        csv_candidates = find_csv_candidates(rank_dir)
        csv_path = csv_candidates[0] if len(csv_candidates) == 1 else None
        notes = db_notes
        if len(csv_candidates) > 1:
            notes += (f"{len(csv_candidates)} CSV candidates; pass one explicitly",)
    else:
        db_notes = notes = ()
        filename = explicit_file.name.lower()
        if filename.endswith((".db", ".sqlite")):
            db_path, csv_path = explicit_file, None
            db_candidates = (explicit_file,)
            csv_candidates = []
        elif filename.endswith((".csv", ".csv.gz")):
            csv_path, db_path = explicit_file, None
            csv_candidates = [explicit_file]
            db_candidates = ()
        elif filename.endswith((".json", ".json.gz")):
            if filename.endswith(".json") and (source == "trace" or (
                source == "auto" and WORKER_SUMMARY.fullmatch(explicit_file.name)
            )):
                return _json_source(explicit_file, rank_id, rank_index)
            raise ProfilerUsageError(
                f"{explicit_file.name}: use --source trace for Chrome JSON in analyze "
                "or use the trace subcommands for standalone Chrome traces"
            )
        else:
            raise ProfilerUsageError(
                f"unsupported explicit source file type: {explicit_file.name}; "
                "expected .db, .sqlite, .csv, .csv.gz, or .json")
    if source == "trace":
        kind = None
    elif source == "db":
        if db_path is None and len(db_candidates) > 1:
            names = ", ".join(item.name for item in db_candidates)
            raise ProfilerUsageError(
                f"duplicate rank id {rank_id!r}: {rank_dir} has {len(db_candidates)} profiler db candidates "
                f"({names}); pass an explicit .db path"
            )
        kind = "db" if db_path else None
    elif source == "csv":
        if len(csv_candidates) > 1:
            names = ", ".join(item.name for item in csv_candidates)
            raise ProfilerUsageError(
                f"duplicate rank id {rank_id!r}: {rank_dir} has {len(csv_candidates)} CSV candidates "
                f"({names}); pass one explicit .csv path"
            )
        kind = "csv" if csv_path else None
    else:
        if db_path is None and db_notes:
            raise ProfilerUsageError(
                f"duplicate rank id {rank_id!r}: {rank_dir} has {db_notes[0]} or run inventory to list them"
            )
        if db_path is not None:
            kind = "db"
        elif len(csv_candidates) > 1:
            names = ", ".join(item.name for item in csv_candidates)
            raise ProfilerUsageError(
                f"duplicate rank id {rank_id!r}: {rank_dir} has {len(csv_candidates)} CSV candidates "
                f"({names}); pass one explicit .csv path"
            )
        else:
            kind = "csv" if csv_path else None
    if kind is None:
        if source == "trace" and trace_candidates:
            if len(trace_candidates) > 1:
                raise ProfilerUsageError(
                    f"duplicate rank id {rank_id!r}: {rank_dir} has multiple Chrome traces; pass an explicit JSON path"
                )
            return _json_source(trace_candidates[0], rank_id, rank_index)
        return None
    return RankSource(
        rank_id=rank_id,
        rank_index=rank_index,
        rank_dir=str(rank_dir.resolve()),
        db_path=str(db_path.resolve()) if db_path else None,
        csv_path=str(csv_path.resolve()) if csv_path else None,
        kind=kind,
        notes=notes,
        db_candidates=tuple(str(item.resolve()) for item in db_candidates),
        csv_candidates=tuple(str(item.resolve()) for item in csv_candidates),
        trace_candidates=tuple(str(item.resolve()) for item in trace_candidates),
    )


def _json_source(path: Path, rank_id: str, rank_index: int | None) -> RankSource:
    worker = WORKER_SUMMARY.fullmatch(path.name)
    if worker:
        pid, device, generation = worker.groups()
        return RankSource(f"dev{device}_pid{pid}_gen{generation}", int(device), str(path.parent),
                          None, None, "aggregate", trace_path=str(path.resolve()))
    return RankSource(rank_id, rank_index, str(_rank_dir_for_file(path)), None, None, "trace",
                      trace_candidates=(str(path.resolve()),), trace_path=str(path.resolve()))


def _chrome_span(row, *, path, index, strict: bool = True):
    if row.get("ph") != "X":
        return None
    try:
        start, duration = _ns_from_us(row.get("ts")), _ns_from_us(row.get("dur"))
    except DecimalException:
        start, duration = None, None
    if start is None or duration is None or duration <= 0:
        if strict:
            raise ProfilerSchemaError(f"{path}: traceEvents[{index}] has invalid ts or dur")
        return None
    return start, start + duration


def _chrome_args(row):
    args = row.get("args")
    return args if isinstance(args, dict) else {}


def _chrome_device(row):
    category = str(row.get("cat") or "").lower().replace("_", " ")
    return any(key.strip() in _DEVICE_CATEGORIES for key in category.split(",")) or (
        "Task Type" in _chrome_args(row) and "Stream Id" in _chrome_args(row)
    )


def iter_chrome_rows(path, *, timeout_s: float, max_rows: int,
                     trace_metadata: dict[str, Any] | None = None):
    """Read indexed trace rows, counting every raw array entry."""
    path = Path(path)
    deadline = time.perf_counter() + max(0.1, timeout_s)
    try:
        with _JsonStream(path, deadline=deadline) as stream:
            if stream.peek() == "[":
                yield from _indexed_trace_array(stream, path, max_rows, deadline)
            else:
                stream.expect("{")
                found = False
                if stream.peek() != "}":
                    while True:
                        key = stream.value()
                        if not isinstance(key, str):
                            raise stream._error("expected string key in trace object")
                        stream.expect(":")
                        if key == "traceEvents":
                            if found:
                                raise stream._error("duplicate traceEvents array")
                            found = True
                            yield from _indexed_trace_array(stream, path, max_rows, deadline)
                        elif key == "profilingType":
                            if stream.value() == "op":
                                raise ProfilerSchemaError(
                                    f"{path.name}: pipe timeline; supply an exported native device trace"
                                )
                        elif trace_metadata is not None and key in {"simulated", "clock_domain", "qualification"}:
                            trace_metadata[key] = stream.value()
                        else:
                            stream.skip_value(deadline=deadline)
                        if stream.peek() != ",":
                            break
                        stream.expect(",")
                stream.expect("}")
                if not found:
                    raise stream._error("object root has no traceEvents array")
            stream.expect_eof()
    except (ProfilerSchemaError, UnicodeError, RecursionError) as exc:
        _dfx_trace.record_integrity(skipped_corrupt_lines=1)
        if isinstance(exc, ProfilerSchemaError):
            raise
        raise ProfilerSchemaError(f"{path}: invalid JSON trace: {exc}") from exc


def _indexed_trace_array(stream, path: Path, max_rows: int, deadline: float):
    for index, row in enumerate(stream.iter_array()):
        if index % 1024 == 0:
            _check_deadline(path, deadline)
        if index >= max_rows:
            raise ProfilerQueryError(f"{path}: Chrome trace row budget {max_rows} exceeded")
        if isinstance(row, dict):
            yield index, row
        else:
            reason = type(row).__name__
            _dfx_trace.record_degraded("non_object_trace_event", reason)
            _dfx_trace.record_integrity(
                dropped_records=1, dropped_reasons=[f"non_object_trace_event:{reason}"])


def chrome_step_windows(path, *, timeout_s: float, max_rows: int):
    for index, row in iter_chrome_rows(path, timeout_s=timeout_s, max_rows=max_rows):
        step = _TRACE_STEP.fullmatch(str(row.get("name") or "").strip())
        span = _chrome_span(row, path=path, index=index) if step else None
        if span:
            yield {"source_table": "ProfilerStep#", "step": int(step[1]), "name": step[0],
                   "start_ns": span[0], "end_ns": span[1], "duration_ms": (span[1] - span[0]) / 1_000_000}


# Ascend Chrome exporters put physical identifiers in these args fields.
_CHROME_PHYSICAL_IDS = {
    "stream": ("Stream Id", "stream_id"),
    "task": ("Task Id", "task_id"),
    "device": ("Device Id", "device_id"),
}


def _chrome_physical_id(args, identity: str) -> str:
    for key in _CHROME_PHYSICAL_IDS[identity]:
        value = args.get(key)
        if isinstance(value, (int, str)) and not isinstance(value, bool) and str(value).strip():
            return str(value).strip()
    return ""


def chrome_event(source: RankSource, index: int, row) -> Event | None:
    if not _chrome_device(row) or _TRACE_STEP.fullmatch(str(row.get("name") or "").strip()):
        return None
    span = _chrome_span(row, path=source.trace_path, index=index)
    if span is None:
        return None
    args = _chrome_args(row)
    category = str(row.get("cat") or "")
    task_type = str(args.get("Task Type") or args.get("task_type") or args.get("taskType") or "")
    core = str(args.get("Accelerator Core") or args.get("core") or task_type or category)
    locator = {"source": source.trace_path, "table": "traceEvents", "row_index": index,
               "pid": row.get("pid"), "tid": row.get("tid")}
    transport = args.get("Transport") or args.get("transport")
    if transport or category.lower() in {"hccl", "communication"}:
        locator["transport"] = str(transport or category)
    return Event(
        source.rank_id, source.rank_index, str(row.get("name") or "<missing>"),
        str(args.get("OP Type") or args.get("op_type") or ""), task_type, core,
        _chrome_physical_id(args, "stream"),
        _chrome_physical_id(args, "task"),
        _chrome_physical_id(args, "device"),
        span[0], span[1], "trace", "traceEvents", clock=_TRACE_CLOCK,
        input_shapes=str(args.get("Input Shapes") or ""), input_dtypes=str(args.get("Input Data Types") or ""),
        input_formats=str(args.get("Input Formats") or ""), locator=locator,
    )


def _rank_listing_error(exc: OSError) -> None:
    if isinstance(exc, TimeoutError):
        raise exc
    raise ProfilerUsageError(f"cannot list profiling directory {exc.filename}: {exc}") from exc


def _rank_directory_names(path: Path, *, optional: bool = False) -> set[str]:
    try:
        return {entry.name for entry in path.iterdir()}
    except FileNotFoundError:
        if optional:
            return set()
        raise ProfilerUsageError(f"profiling directory disappeared: {path}") from None
    except TimeoutError:
        raise
    except OSError as exc:
        raise ProfilerUsageError(f"cannot list profiling directory {path}: {exc}") from exc


class _NoParsedRankSources(ProfilerUsageError):
    """No parsed artifacts were found, so analysis may try offline export."""


def _replica_scope(item: RankSource, root_path: Path) -> str:
    rank_dir = Path(item.rank_dir)
    if item.kind == "aggregate":
        # The worker summary filename carries the rank identity.
        return rank_dir.relative_to(root_path).as_posix()
    label = _rank_label(rank_dir, stop_at=root_path)
    rank_base = label[0] if label is not None else rank_dir
    return rank_base.relative_to(root_path).parent.as_posix()


def _disambiguate_rank_sources(items: list[RankSource], root_path: Path) -> list[RankSource]:
    counts = Counter(item.rank_id for item in items)
    if len(counts) == len(items):
        return items

    scope_counts = Counter(
        (_replica_scope(item, root_path), item.rank_id) for item in items
    )
    scoped = sorted(
        ((_replica_scope(item, root_path), item) for item in items),
        key=lambda pair: (pair[0], pair[1].rank_index is None, pair[1].rank_index, pair[1].rank_dir),
    )
    resolved: dict[str, RankSource] = {}
    for index, (scope, item) in enumerate(scoped):
        rank_id = item.rank_id
        if counts[rank_id] > 1:
            # Encode separators and punctuation so nested scopes work in a single filename.
            encoded_scope = quote(scope, safe='', errors='surrogatepass')
            if scope_counts[scope, rank_id] > 1 and item.physical_device is not None:
                encoded_scope = f"{encoded_scope}~device_{item.physical_device}"
            rank_id = f"{encoded_scope}{_RANK_SCOPE_SEPARATOR}{rank_id}"
        if rank_id in resolved:
            raise ProfilerUsageError(
                f"duplicate rank id {item.rank_id!r} in scope {scope!r}: "
                f"{resolved[rank_id].rank_dir} and {item.rank_dir}; pass an explicit source"
            )
        resolved[rank_id] = replace(item, rank_id=rank_id, rank_index=index)
    ordered = list(resolved.values())
    if all(item.physical_device is not None for item in ordered):
        devices = {item.physical_device for item in ordered}
        if len(devices) == len(ordered):
            return [replace(item, rank_index=item.physical_device)
                    for item in sorted(ordered, key=lambda item: item.physical_device)]
    return ordered


def _bind_sources(items: list[RankSource], root: Path) -> list[RankSource]:
    declarations: dict[Path, CaptureEvidence] = {}
    bound = []
    for item in items:
        physical_device, declaration = None, None
        if item.csv_path is not None and item.kind == "csv":
            path = Path(item.csv_path)
            owner = capture_root(path)
            if owner not in declarations:
                declarations[owner] = read_capture_evidence(owner)
            physical_device, declaration = bind_rank_file(path, declarations[owner])
        explicit_replica = re.match(r"dp(\d+)_pp\d+_tp(\d+)_", item.rank_id)
        local_rank = item.rank_index
        replica = None
        if declaration is not None:
            replica = declaration.replica
            if declaration.local_rank is not None:
                local_rank = declaration.local_rank
        if explicit_replica is not None and replica is None:
            replica = int(explicit_replica[1])
        if explicit_replica is not None and (declaration is None or declaration.local_rank is None):
            local_rank = int(explicit_replica[2])
        bound.append(replace(item, physical_device=physical_device, local_rank=local_rank, replica=replica))
    return _disambiguate_rank_sources(bound, root)


def discover_rank_sources(
    root: str | Path,
    *,
    source: str = "auto",
    max_dirs: int = 4096,
) -> list[RankSource]:
    """Discover sources and qualify repeated local IDs as ``<scope>~<rank_id>``.

    The scope is the encoded relative parent path of the rank-bearing
    directory. Captures with repeated IDs get capture-wide indices ordered by
    scope, local index, and rank directory.
    """
    if source not in {"auto", "db", "csv", "trace"}:
        raise ProfilerUsageError(f"unknown source mode {source!r}; expected auto/db/csv/trace")
    root_path = Path(root).expanduser()
    if not root_path.exists():
        raise ProfilerUsageError(f"profiling root not found: {root_path}")
    if root_path.is_file():
        rank_dir = _rank_dir_for_file(root_path)
        item = _source_for_dir(rank_dir, ordinal=0, source=source, explicit_file=root_path)
        if item is None:
            raise ProfilerUsageError(f"no usable {source} source at {root_path}")
        return _bind_sources([item], rank_dir.resolve())
    root_path = root_path.resolve()
    if root_path.name in {_OUTPUT_DIR, MINDSTUDIO_OUTPUT_DIR}:
        root_path = root_path.parent
    _rank_directory_names(root_path)
    for name in (_OUTPUT_DIR, MINDSTUDIO_OUTPUT_DIR):
        _rank_directory_names(root_path / name, optional=True)
    own_db, own_db_notes, _own_db_candidates = _find_db(root_path, allow_analysis=(source == "db"))
    own_csv_candidates = find_csv_candidates(root_path)
    if len(own_csv_candidates) > 1 and (source == "csv" or (not own_db and not own_db_notes)):
        names = ", ".join(item.name for item in own_csv_candidates)
        raise ProfilerUsageError(
            f"duplicate rank id {infer_rank_id(root_path, stop_at=_bundle_root_for_leaf(root_path))!r}: "
            f"{root_path} has {len(own_csv_candidates)} CSV candidates ({names}); pass one explicitly"
        )
    own_csv = own_csv_candidates[0] if len(own_csv_candidates) == 1 else None
    if (own_db or own_csv or own_db_notes) and source != "trace":
        item = _source_for_dir(root_path, ordinal=0, source=source)
        if item is None:
            raise ProfilerUsageError(f"no usable {source} source under {root_path}")
        return _bind_sources([item], root_path)

    if source == "trace" and find_trace_candidates(root_path):
        item = _source_for_dir(root_path, ordinal=0, source=source)
        if item is not None:
            return [item]
    numbered_paths: list[Path] = []
    worker_paths: list[Path] = []
    discovered: list[Path] = []
    seen: set[Path] = set()
    include_analysis = source == "db"
    walked = 0
    has_parsed_trace = False
    for current, dirnames, filenames in os.walk(root_path, followlinks=False, onerror=_rank_listing_error):
        walked += 1
        if walked > max_dirs:
            raise ProfilerUsageError(f"rank discovery exceeded {max_dirs} directories under {root_path}")
        current_path = Path(current)
        if source in {"auto", "trace"}:
            worker_paths.extend(current_path / name for name in filenames if WORKER_SUMMARY.fullmatch(name))
        if source in {"auto", "csv"}:
            numbered_paths.extend(current_path / name for name in filenames
                                  if numbered_csv_rank(Path(name)) is not None)
        has_trace = any(
            name.startswith("trace_view") and name.endswith(".json") for name in filenames
        )
        has_parsed_trace |= has_trace
        has_db = any(is_capture_db_name(name) or (include_analysis and is_analysis_db_name(name)) for name in filenames)
        has_csv = any(is_kernel_csv(name) and numbered_csv_rank(Path(name)) is None for name in filenames)
        has_mindstudio = MINDSTUDIO_OUTPUT_DIR in dirnames or any(
            (name.startswith("op_summary_") or name.startswith("task_time_")) and name.endswith(".csv")
            for name in filenames
        )
        has_output = _OUTPUT_DIR in dirnames
        if has_mindstudio:
            mindstudio_names = _rank_directory_names(
                current_path / MINDSTUDIO_OUTPUT_DIR,
                optional=MINDSTUDIO_OUTPUT_DIR not in dirnames,
            )
            mindstudio = find_mindstudio_csv_candidates(current_path)
            has_mindstudio_db = any(
                (is_capture_db_name(name) or is_analysis_db_name(name)) for name in mindstudio_names)
            if (mindstudio["op_summary"] or mindstudio["task_time"]
                    or has_mindstudio_db):
                if current_path not in seen:
                    discovered.append(current_path)
                    seen.add(current_path)
                dirnames[:] = []
                continue
        if has_db or has_csv or (source == "trace" and has_trace):
            if current_path not in seen:
                discovered.append(current_path)
                seen.add(current_path)
            dirnames[:] = []
            continue
        if has_output:
            output_path = current_path / _OUTPUT_DIR
            output_names = _rank_directory_names(output_path)
            output_has_trace = any(
                name.startswith("trace_view") and name.endswith(".json") for name in output_names
            )
            has_parsed_trace |= output_has_trace
            if (
                any(is_kernel_csv(name) and numbered_csv_rank(Path(name)) is None for name in output_names)
                or any(is_capture_db_name(name) or is_analysis_db_name(name) for name in output_names)
                or (source == "trace" and output_has_trace)
            ):
                if current_path not in seen:
                    discovered.append(current_path)
                    seen.add(current_path)
                dirnames[:] = []
    items = [
        item
        for ordinal, rank_dir in enumerate(sorted(discovered, key=str))
        if (
            item := _source_for_dir(
                rank_dir, ordinal=ordinal, source=source, stop_at=root_path
            )
        )
        is not None
    ]
    items.extend(
        _source_for_dir(path.parent, ordinal=0, source=source,
                        explicit_file=path, stop_at=root_path)
        for path in sorted(numbered_paths)
    )
    if not items and worker_paths and source in {"auto", "trace"}:
        items = [_json_source(path, "", None) for path in sorted(worker_paths)]
    if not items:
        error_type = ProfilerUsageError if discovered or has_parsed_trace else _NoParsedRankSources
        raise error_type(
            f"no kernel_details.csv, mindstudio op_summary/task_time CSV, or "
            f"{_DB_GLOB}/msprof_*.db, trace, or worker summary found under {root_path} for source={source}"
        )
    return _bind_sources(items, root_path)


def resolve_ranks(sources: Sequence[RankSource], selected: Iterable[str] | None) -> list[RankSource]:
    if selected is None:
        return list(sources)
    wanted = [str(value).strip() for value in selected if str(value).strip()]
    if not wanted:
        return list(sources)
    has_scoped_ranks = any(_RANK_SCOPE_SEPARATOR in item.rank_id for item in sources)
    resolved: list[RankSource] = []
    for token in wanted:
        exact = [item for item in sources if item.rank_id == token]
        if exact:
            resolved.extend(exact)
            continue
        if not has_scoped_ranks:
            token_match = re.fullmatch(r"(?:rank|device)[_-]?(\d+)", token, flags=re.IGNORECASE)
            if token_match:
                token = token_match.group(1)
        index_matches = [
            item for item in sources if item.rank_index is not None and str(item.rank_index) == token
        ]
        if len(index_matches) == 1:
            resolved.append(index_matches[0])
            continue
        if len(index_matches) > 1:
            raise ProfilerUsageError(
                f"rank {token!r} is ambiguous; choose one of {[item.rank_id for item in index_matches]}"
            )
        raise ProfilerUsageError(
            f"rank {token!r} not found; available={[item.rank_id for item in sources]}"
        )
    unique: dict[str, RankSource] = {item.rank_id: item for item in resolved}
    return list(unique.values())


@dataclass(frozen=True, slots=True)
class CaptureBundle:
    evidence: CaptureEvidence
    ranks: tuple[RankSource, ...]


def resolve_capture(
    root: str | Path, *, source: str = "auto", ranks: Iterable[str] | None = None,
) -> CaptureBundle:
    """Bind capture declarations and validate the selected profiler ranks."""
    sources = resolve_ranks(discover_rank_sources(root, source=source), ranks)
    return CaptureBundle(read_capture_evidence(root), tuple(sources))


def _to_ns(value: object, unit: str) -> int:
    try:
        number = Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ProfilerUsageError(f"non-numeric time bound {value!r}") from exc
    if unit == "ns":
        multiplier = Decimal(1)
    elif unit == "ms":
        multiplier = Decimal(1_000_000)
    else:
        multiplier = Decimal(1000)
    return int((number * multiplier).to_integral_value())


def _pair(text: str, unit: str) -> tuple[int, int]:
    part = text.strip()
    if ":" not in part:
        raise ProfilerUsageError(f"window {text!r} must be START:END")
    left, right = part.split(":", 1)
    return _to_ns(left, unit), _to_ns(right, unit)


def parse_step_windows(specs: Iterable[str], *, unit: str = "us") -> list[Window]:
    windows: list[Window] = []
    seen_steps: set[int] = set()
    for spec in specs:
        text = str(spec).strip()
        if not text:
            continue
        if "=" not in text:
            raise ProfilerUsageError(
                f"step window {text!r} must be STEP=START:END (microseconds by default)"
            )
        step_text, range_text = text.split("=", 1)
        try:
            step = int(step_text)
        except ValueError as exc:
            raise ProfilerUsageError(f"step window {text!r} has a non-integer step") from exc
        if step in seen_steps:
            raise ProfilerUsageError(f"step {step} supplied more than once; merge the window explicitly")
        seen_steps.add(step)
        start_ns, end_ns = _pair(range_text, unit)
        windows.append(Window(start_ns=start_ns, end_ns=end_ns, step=step, label=f"step_{step}"))
    return windows


def parse_windows(specs: Iterable[str], *, unit: str = "us") -> list[Window]:
    windows: list[Window] = []
    for index, spec in enumerate(specs):
        text = str(spec).strip()
        if not text:
            continue
        start_ns, end_ns = _pair(text, unit)
        windows.append(Window(start_ns=start_ns, end_ns=end_ns, step=None, label=f"window_{index}"))
    return windows


def load_steps_file(path: str | Path, *, unit: str = "us") -> list[Window]:
    source = Path(path)
    try:
        doc: Any = json.loads(
            read_text_utf8_sig(source), parse_float=Decimal)
    except FileNotFoundError as exc:
        raise ProfilerUsageError(f"steps file not found: {source}") from exc
    except json.JSONDecodeError as exc:
        raise ProfilerUsageError(f"{source.name}: invalid JSON: {exc}") from exc
    records = doc.get("steps") if isinstance(doc, dict) else doc
    if not isinstance(records, list) or not records:
        raise ProfilerUsageError(f"{source.name}: expected a non-empty 'steps' list")
    file_unit = str(doc.get("time_unit", unit)) if isinstance(doc, dict) else unit
    windows: list[Window] = []
    seen: set[int] = set()
    for record in records:
        if not isinstance(record, dict):
            raise ProfilerUsageError(f"{source.name}: every step must be an object")
        try:
            step = int(record["step"])
            if "start_us" in record or "end_us" in record:
                start = record["start_us"]
                end = record["end_us"]
                record_unit = "us"
            else:
                start = record["start"]
                end = record["end"]
                record_unit = file_unit
        except (KeyError, TypeError, ValueError) as exc:
            raise ProfilerUsageError(f"{source.name}: step needs step/start_us/end_us: {record!r}") from exc
        if step in seen:
            raise ProfilerUsageError(f"{source.name}: duplicate step {step}")
        seen.add(step)
        windows.append(
            Window(
                start_ns=_to_ns(start, record_unit),
                end_ns=_to_ns(end, record_unit),
                step=step,
                label=f"step_{step}",
            )
        )
    return windows


def validate_selection(windows: Sequence[Window], *, full_range: bool) -> None:
    if not windows and not full_range:
        raise ProfilerUsageError(
            "an explicit --step-window, --window, or --full-range is required; "
            "kernel detail rows carry no step id, so this tool will not infer one"
        )
    if windows and full_range:
        raise ProfilerUsageError("--full-range cannot be combined with explicit windows")
