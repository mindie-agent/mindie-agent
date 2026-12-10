# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Streaming CANN CSV sources with verified header resolution.

[Role]
  Probe and stream the classic ``kernel_details.csv`` projection and the
  CANN 9.2 ``mindstudio_profiler_output/op_summary_*.csv`` /
  ``task_time_*.csv`` layouts through the same normalized Event path.

[Invariants]
  * Header aliases are case-insensitive; layout-specific aliases do not make
    a second parser.  A missing Name/start/duration(or end) column raises
    ``ProfilerSchemaError``.
  * CSV times are microseconds and are converted once to integer nanoseconds.
    The original start/duration/end tokens are kept on the Event clock fields;
    they are never reconstructed from the rounded ns values.
  * Wait/duration values with their own columns become typed fields; aic/aiv
    time columns become ns PMU values; ratios/cycles/percent stay native.
  * The scan is single-pass and bounded by a row budget and wall-clock
    deadline; invalid timing rows are counted, not converted to zero.
  * No step id is fabricated: a CSV row only belongs to a window the caller
    supplied explicitly.  CSV units never imply a shared cross-rank clock.

[Timeouts & Locks]
  ``timeout_s`` (default 30s) is checked every 1024 rows; no lock is held.

[Side-Effect Policy]
  Read-only streaming of the supplied CSV; no writes and no network.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import math
import re
import time
from bisect import bisect_right
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from decimal import Decimal, DecimalException, InvalidOperation
from functools import lru_cache
from itertools import pairwise
from operator import itemgetter
from pathlib import Path
from typing import Any

from . import _dfx_trace
from .events import (
    ClockDomain,
    Event,
    ProfilerQueryError,
    ProfilerSchemaError,
    ProfilerUsageError,
    QueryStats,
    Window,
)
from .sources_db import load_mapping

MINDSTUDIO_OUTPUT_DIR = "mindstudio_profiler_output"
_TASK_TIME_ALIASES: dict[str, tuple[str, ...]] = {
    "name": ("kernel_name",),
    "core": ("kernel_type",),
    "start_us": ("task_start(us)", "task_start"),
    "duration_us": ("task_time(us)", "task_time"),
    "end_us": ("task_stop(us)", "task_stop"),
}
_TASK_TIME_MARKER_TYPES = frozenset({
    "MODEL_EXECUTE", "MODEL_WAIT_COMPLETE", "EVENT_WAIT", "EVENT_RECORD",
    "NOTIFY_WAIT", "NOTIFY_RECORD", "PROFILING_ENABLE", "PROFILING_DISABLE",
    "STREAM_SWITCH", "MAINTENANCE",
})
_CSV_SOURCE_KINDS = {
    "kernel_details": "kernel_details_csv",
    "op_summary": "mindstudio_op_summary_csv",
    "task_time": "mindstudio_task_time_csv",
}
_CSV_DOMAINS = {
    "kernel_details": "kernel_details_csv_us",
    "op_summary": "mindstudio_op_summary_us",
    "task_time": "mindstudio_task_time_us",
}
_CSV_TABLES = {
    "kernel_details": "kernel_details.csv",
    "op_summary": "op_summary.csv",
    "task_time": "task_time.csv",
}


@dataclass(frozen=True, slots=True)
class CsvSchema:
    path: str
    layout: str
    header: tuple[str, ...]
    header_sha256: str
    columns: Mapping[str, int]
    block_column: str | None
    mix_block_column: str | None
    wait_column: str | None
    pmu_columns: Mapping[str, int]
    pmu_units: Mapping[str, str]
    pmu_scales: Mapping[str, float]
    pmu_missing: tuple[str, ...]
    optional_missing: tuple[str, ...]
    clock: ClockDomain
    source_id: str
    capture_id: str
    size_bytes: int

    @property
    def schema_version(self) -> str:
        if self.layout == "kernel_details":
            return f"kernel_details_csv_{len(self.header)}col"
        return f"{self.layout}_csv_{len(self.header)}col"

    @property
    def schema_variant(self) -> str:
        prefix = "csv_" if self.layout == "kernel_details" else f"mindstudio_{self.layout}_"
        variant = prefix + ("blockDim" if self.block_column == "Block Dim" else "verified_aliases")
        if self.wait_column:
            variant += "_wait"
        if self.pmu_columns:
            variant += "_pmu"
        return variant

    @property
    def source_kind(self) -> str:
        return _CSV_SOURCE_KINDS[self.layout]

    @property
    def table_name(self) -> str:
        return _CSV_TABLES[self.layout]

    @property
    def clock_domain(self) -> str:
        return _CSV_DOMAINS[self.layout]

    @property
    def table_kind(self) -> str:
        return self.layout


def _fold(value: str) -> str:
    return str(value).strip().lower()


def _resolve(header: list[str], aliases: list[str]) -> int | None:
    columns = {_fold(name): index for index, name in enumerate(header)}
    for alias in aliases:
        if _fold(alias) in columns:
            return columns[_fold(alias)]
    return None


def _header_digest(header: tuple[str, ...]) -> str:
    return hashlib.sha256("\x1f".join(header).encode("utf-8")).hexdigest()


def _layout_for(path: Path, header: tuple[str, ...]) -> str:
    folded = {_fold(name) for name in header}
    if "kernel_name" in folded or "task_time(us)" in folded:
        return "task_time"
    if path.name.startswith("op_summary_") or {
        "task start time(us)",
        "op type",
    } <= folded:
        return "op_summary"
    return "kernel_details"


def _aliases_for(mapping: Mapping[str, Any], layout: str) -> dict[str, list[str]]:
    aliases = {name: list(values) for name, values in mapping["csv"]["aliases"].items()}
    if layout == "task_time":
        for logical, extra in _TASK_TIME_ALIASES.items():
            aliases[logical] = [*extra, *aliases.get(logical, [])]
    return aliases


def _open_csv_text(path: Path):
    """Compressed exports use the same decoder and decompressed row locators."""
    if path.name.endswith(".csv.gz"):
        return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    return path.open("r", encoding="utf-8-sig", newline="")


def _source_id_for(path: Path, size_bytes: int) -> str:
    digest = hashlib.sha256(f"{path.resolve()}\x1f{size_bytes}".encode()).hexdigest()
    return f"SRC-{digest[:16].upper()}"


def _capture_id_for(path: Path) -> str:
    if path.parent.name == MINDSTUDIO_OUTPUT_DIR or path.parent.name == "ASCEND_PROFILER_OUTPUT":
        capture_root = path.parent.parent
    else:
        capture_root = path.parent
    digest = hashlib.sha256(str(capture_root.resolve()).encode("utf-8")).hexdigest()
    return f"CAP-{digest[:16].upper()}"


def probe_csv(path: str | Path, *, mapping: Mapping[str, Any] | None = None) -> CsvSchema:
    mapping = mapping or load_mapping()
    csv_path = Path(path)
    if not csv_path.is_file():
        raise ProfilerSchemaError(f"kernel_details.csv not found: {csv_path}")
    try:
        with _open_csv_text(csv_path) as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
    except TimeoutError:
        raise
    except OSError as exc:
        raise ProfilerSchemaError(f"cannot read {csv_path.name}: {exc}") from exc
    if not header:
        raise ProfilerSchemaError(f"{csv_path.name}: empty CSV (no header)")
    header = tuple(str(name).strip() for name in header)
    layout = _layout_for(csv_path, header)
    aliases = _aliases_for(mapping, layout)
    required = mapping["csv"]["required_fields"]
    columns: dict[str, int] = {}
    missing: list[str] = []
    for logical in required:
        index = _resolve(list(header), aliases[logical])
        if index is None:
            missing.append(f"{logical} ({'/'.join(aliases[logical])})")
        else:
            columns[logical] = index
    if not any(_resolve(list(header), aliases[key]) is not None for key in mapping["csv"]["duration_or_end"]):
        missing.append("duration_us or end_us")
    if missing:
        raise ProfilerSchemaError(f"{csv_path.name}: unknown CSV schema, missing {', '.join(missing)}")
    for logical, alias_list in aliases.items():
        index = _resolve(list(header), alias_list)
        if index is not None:
            columns[logical] = index
    for logical, candidates in {
        "type": ["Type", "OP Type", "op_type"],
        "model_id": ["Model ID", "Graph ID"],
    }.items():
        index = _resolve(list(header), candidates)
        if index is not None:
            columns[logical] = index
    type_index = columns.get("type")
    if type_index is not None and (
        type_index == columns.get("core")
        or header[type_index].casefold() in {"task type", "kernel type", "kernel_type"}
    ):
        del columns["type"]
    pmu_columns: dict[str, int] = {}
    pmu_units: dict[str, str] = {}
    pmu_scales: dict[str, float] = {}
    pmu_missing: list[str] = []
    for canonical, spec in mapping["pmu_metrics"].items():
        csv_column = spec.get("csv_column")
        if not csv_column:
            continue
        index = _resolve(list(header), [str(csv_column)])
        if index is None:
            pmu_missing.append(canonical)
            continue
        pmu_columns[canonical] = index
        pmu_units[canonical] = str(spec.get("unit", "unknown"))
        pmu_scales[canonical] = float(spec.get("csv_scale", 1.0))
    optional_missing = tuple(
        logical
        for logical in (
            "core", "type", "stream_id", "task_id", "device_id",
            "block_dim", "mix_block_dim", "op_state",
            "input_shapes", "input_dtypes", "input_formats",
            "output_shapes", "output_dtypes", "output_formats", "wait_us",
        )
        if logical not in columns
    )
    if not pmu_columns:
        optional_missing = optional_missing + ("pmu_columns",)
    clock = _csv_clock(layout, _CSV_TABLES[layout], header, columns)
    size_bytes = csv_path.stat().st_size
    return CsvSchema(
        path=str(csv_path.resolve()),
        layout=layout,
        header=header,
        header_sha256=_header_digest(header),
        columns=columns,
        block_column=header[columns["block_dim"]] if "block_dim" in columns else None,
        mix_block_column=header[columns["mix_block_dim"]] if "mix_block_dim" in columns else None,
        wait_column=header[columns["wait_us"]] if "wait_us" in columns else None,
        pmu_columns=pmu_columns,
        pmu_units=pmu_units,
        pmu_scales=pmu_scales,
        pmu_missing=tuple(pmu_missing),
        optional_missing=optional_missing,
        clock=clock,
        source_id=_source_id_for(csv_path, size_bytes),
        capture_id=_capture_id_for(csv_path),
        size_bytes=size_bytes,
    )


def find_mindstudio_csv_candidates(
    root: str | Path,
) -> dict[str, list[Path]]:
    """Return CANN 9.2 mindstudio op_summary/task_time CSV candidates."""
    base = Path(root)
    directories = [base] if base.name == MINDSTUDIO_OUTPUT_DIR else [
        base / MINDSTUDIO_OUTPUT_DIR,
        base,
    ]
    found: dict[str, set[Path]] = {"op_summary": set(), "task_time": set()}
    for directory in directories:
        if not directory.is_dir():
            continue
        found["op_summary"].update(directory.glob("op_summary_*.csv"))
        found["task_time"].update(directory.glob("task_time_*.csv"))
    return {
        layout: sorted(paths, key=lambda item: (str(item.parent), item.name))
        for layout, paths in found.items()
    }


def select_mindstudio_csv(root: str | Path) -> tuple[Path | None, str | None]:
    """Select one MINDSTUDIO output, preferring the richer op_summary layout."""
    candidates = find_mindstudio_csv_candidates(root)
    for layout in ("op_summary", "task_time"):
        paths = candidates[layout]
        if len(paths) == 1:
            return paths[0], layout
        if len(paths) > 1:
            names = ", ".join(path.name for path in paths)
            raise ProfilerUsageError(
                f"{len(paths)} {layout} CSV candidates ({names}); pass one explicitly"
            )
    return None, None


def _number(text: str) -> Decimal | None:
    if not text:
        return None
    try:
        value = Decimal(text)
        return value if value.is_finite() else None
    except (InvalidOperation, ValueError):
        return None


def _us_to_ns(value: Decimal) -> int:
    return int((value * Decimal(1000)).to_integral_value())


_DECIMAL_TICK = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _fast_us_to_ns(text: str) -> tuple[int, bool] | None:
    """Convert microsecond decimal string to (ns, is_zero) without Decimal allocation on common inputs."""
    if not text:
        return None
    if len(text) > 4 and text[-4] == ".":
        digits = text.replace(".", "", 1)
        if digits.isascii() and digits.isdigit():
            ns = int(digits)
            return ns, ns == 0
    if "e" in text or "E" in text or text.startswith("-"):
        if _DECIMAL_TICK.fullmatch(text) is None:
            return None
        val = _number(text)
        if val is None or val < 0:
            return None
        return _us_to_ns(val), val == 0
    raw = text.removeprefix("+")
    if not raw:
        return None
    whole_s, dot, frac_s = raw.partition(".")
    if not dot:
        if not (whole_s.isascii() and whole_s.isdigit()):
            return None
        whole = int(whole_s)
        return whole * 1000, whole == 0
    if (not whole_s and not frac_s) or (whole_s and not (whole_s.isascii() and whole_s.isdigit())) or (
        frac_s and not (frac_s.isascii() and frac_s.isdigit())
    ):
        return None
    whole = int(whole_s) if whole_s else 0
    if len(frac_s) > 3 and len(whole_s) <= 19:
        frac_s = frac_s.rstrip("0")
    if len(frac_s) <= 3:
        frac_ns = int(frac_s) if len(frac_s) == 3 else int((frac_s + "000")[:3])
        ns = whole * 1000 + frac_ns
        return ns, ns == 0
    # Preserve exact half-even rounding via Decimal when >3 fractional digits are present.
    val = _number(text)
    if val is None or val < 0:
        return None
    return _us_to_ns(val), val == 0


_duration_ns = lru_cache(maxsize=4096)(_fast_us_to_ns)
_UNSIGNED_WAIT = re.compile(r"[0-9]{1,19}(?:\.[0-9]{1,9})?")


def _csv_wait(tick: str, retain_evidence: bool) -> tuple[int | None, str]:
    if not tick:
        return None, "absent"
    if not retain_evidence and _UNSIGNED_WAIT.fullmatch(tick):
        return None, "bound"
    if (parsed := _duration_ns(tick)) is not None:
        return parsed[0], "bound"
    wait_us = _number(tick)
    if wait_us is None:
        return None, "absent"
    if wait_us < 0:
        return None, "invalid_value"
    return _us_to_ns(wait_us), "bound"


@lru_cache(maxsize=8192)
def _fast_pmu_float(text: str) -> tuple[float, float] | None:
    if "e" in text or "E" in text:
        val = _number(text)
        if val is None or not val.is_finite():
            return None
        return float(val), float(Decimal(1).scaleb(val.as_tuple().exponent))
    try:
        value = float(text)
    except ValueError as exc:
        _dfx_trace.record_degraded("csv_pmu_invalid", str(exc))
        return None
    if not math.isfinite(value):
        return None
    dot = text.find(".")
    if dot < 0:
        return value, 1.0
    places = len(text) - dot - 1
    return value, _POW10_NEG[places] if places < len(_POW10_NEG) else 10.0 ** -places


@lru_cache(maxsize=256)
def _pmu_measurements(
    columns: tuple[tuple[str, int, float], ...], values: tuple[str, ...],
) -> tuple[tuple[tuple[str, float], ...], tuple[tuple[str, float], ...]]:
    pairs, resolutions = [], []
    for (canonical, _, scale), raw in zip(columns, values, strict=True):
        if (text := raw.strip()) and (parsed := _fast_pmu_float(text)) is not None:
            value, resolution = parsed
            pairs.append((canonical, value * scale))
            resolutions.append((canonical, resolution * scale))
    return tuple(pairs), tuple(resolutions)


@lru_cache(maxsize=8192)
def _pmu_bound(raw: str) -> bool:
    text = raw.strip()
    return bool(text) and _fast_pmu_float(text) is not None


def _export_id(text: str) -> str | None:
    return None if text.casefold() in {"", "-1", "4294967295", "n/a"} else text


def _optional_int(text: str) -> int | None:
    if not text:
        return None
    if text.isascii() and text.isdigit():
        return int(text)
    value = _number(text)
    return int(value) if value is not None and value == value.to_integral_value() else None


def _csv_clock(
    layout: str,
    table_name: str,
    header: tuple[str, ...],
    columns: Mapping[str, int],
) -> ClockDomain:
    def column(logical: str) -> str:
        index = columns.get(logical)
        return header[index] if index is not None else "missing"

    return ClockDomain(
        domain=_CSV_DOMAINS[layout],
        unit="us",
        scale_ns=1000,
        offset_ns=None,
        reference_domain=None,
        source=(
            f"{table_name} times are microseconds in {column('start_us')} / "
            f"{column('duration_us')} / {column('end_us')}; converted once to "
            "integer ns; no cross-rank synchronization anchor; raw tick retained "
            "where present"
        ),
    )


_POW10_NEG: tuple[float, ...] = (
    1.0, 0.1, 0.01, 0.001, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10,
)
_SCHEMA_PLAN_CACHE: dict[int, tuple[CsvSchema, tuple[Any, ...]]] = {}


def _compiled_schema_plan(schema: CsvSchema) -> tuple[Any, ...]:
    key = id(schema)
    cached = _SCHEMA_PLAN_CACHE.get(key)
    if cached is not None and cached[0] is schema:
        return cached[1]
    cols = schema.columns
    pmu_items = tuple((c, idx, schema.pmu_scales[c]) for c, idx in sorted(schema.pmu_columns.items()))
    get_pmu_values = itemgetter(*(idx for _, idx, _ in pmu_items)) if len(pmu_items) > 1 else None
    field_indices = tuple(cols.get(key) for key in (
        "name", "core", "type", "stream_id", "task_id", "device_id",
        "input_shapes", "input_dtypes", "input_formats", "output_shapes", "output_dtypes", "output_formats",
        "block_dim", "mix_block_dim", "op_state", "model_id",
    ))
    if None not in field_indices:
        get_fields = itemgetter(*field_indices)
    else:
        def get_fields(row):
            return (row[index] if index is not None else "" for index in field_indices)
    plan = (
        len(schema.header),
        cols.get("start_us"),
        cols.get("duration_us"),
        cols.get("end_us"),
        cols.get("wait_us"),
        get_fields,
        pmu_items, get_pmu_values,
    )
    if len(_SCHEMA_PLAN_CACHE) > 32:
        _SCHEMA_PLAN_CACHE.clear()
    _SCHEMA_PLAN_CACHE[key] = (schema, plan)
    return plan


def _invalid_csv_timing(
    schema: CsvSchema, row_index: int, stats: QueryStats, strict: bool,
    start_tick: str | None, raw_duration: str | None, end_tick: str | None,
) -> None:
    stats.bad_rows += 1
    if strict:
        raise ProfilerSchemaError(
            f"{schema.path}: CSV line {row_index + 2} has invalid timing "
            f"(start={start_tick!r}, duration={raw_duration!r}, end={end_tick!r})")


def _decode_csv_span(
    row: list[str], row_index: int, schema: CsvSchema, stats: QueryStats, *,
    strict: bool, include_zero_duration: bool,
    n_hdr: int, i_start: int | None, i_dur: int | None, i_end: int | None,
) -> tuple[int, int, str, str | None, str | None] | None:
    """Validate timing and account for a rejected row once."""
    row_len = len(row)
    if row_len < n_hdr:
        stats.bad_rows += 1
        if strict:
            raise ProfilerSchemaError(
                f"{schema.path}: CSV line {row_index + 2} is truncated ({row_len}/{n_hdr} columns)")
        return None

    start_tick = (row[i_start].strip() or None) if i_start is not None else None
    raw_duration = row[i_dur] if i_dur is not None else None
    duration_tick = (raw_duration.strip() or None) if raw_duration else None
    end_tick = (row[i_end].strip() or None) if i_end is not None else None
    try:
        parsed_start = _fast_us_to_ns(start_tick) if start_tick is not None else None
        # The mapped end column permits timing with an absent duration.
        parsed_span = (_duration_ns(duration_tick) if duration_tick is not None else
                       _fast_us_to_ns(end_tick) if end_tick is not None else None)
    except (DecimalException, ValueError):
        return _invalid_csv_timing(schema, row_index, stats, strict, start_tick, raw_duration, end_tick)
    if parsed_start is None or parsed_span is None:
        return _invalid_csv_timing(schema, row_index, stats, strict, start_tick, raw_duration, end_tick)
    start_ns, _ = parsed_start
    if duration_tick is not None:
        duration_ns, exact_zero = parsed_span
        end_ns = start_ns + duration_ns
    else:
        end_ns, _ = parsed_span
        exact_zero = end_ns == start_ns and _number(end_tick) == _number(start_tick)
    if exact_zero and not include_zero_duration:
        return None
    if end_ns <= start_ns and not exact_zero:
        return _invalid_csv_timing(schema, row_index, stats, strict, start_tick, raw_duration, end_tick)
    return start_ns, end_ns, start_tick, duration_tick, end_tick


class _WindowIndex:
    """Interval tree for immutable query windows, independent of CSV row order."""

    def __init__(self, ordered: list[tuple[int, int, int]]) -> None:
        self.center = ordered[len(ordered) // 2][0]
        left, right, crossing = [], [], []
        for bounds in ordered:
            start, end, _ = bounds
            if end <= self.center:
                left.append(bounds)
            elif start > self.center:
                right.append(bounds)
            else:
                crossing.append(bounds)
        self.by_start = crossing
        self.by_end = sorted(crossing, key=lambda item: item[1], reverse=True)
        self.left = _WindowIndex(left) if left else None
        self.right = _WindowIndex(right) if right else None

    def overlaps(self, start: int, end: int) -> bool:
        return next(self.matching(start, end), None) is not None

    def matching(self, start: int, end: int) -> Iterator[int]:
        if end <= self.center:
            for lower, _, index in self.by_start:
                if lower >= end:
                    break
                yield index
        elif start >= self.center:
            for _, upper, index in self.by_end:
                if upper <= start:
                    break
                yield index
        else:
            for _, _, index in self.by_start:
                yield index
        if start < self.center and self.left is not None:
            yield from self.left.matching(start, end)
        if end > self.center and self.right is not None:
            yield from self.right.matching(start, end)


class _DisjointWindows:
    def __init__(self, ordered: list[tuple[int, int, int]]) -> None:
        self.bounds = ordered
        self.ends = [end for _, end, _ in ordered]

    def overlaps(self, start: int, end: int) -> bool:
        index = bisect_right(self.ends, start)
        return index < len(self.bounds) and self.bounds[index][0] < end

    def matching(self, start: int, end: int) -> Iterator[int]:
        for index in range(bisect_right(self.ends, start), len(self.bounds)):
            lower, _, original = self.bounds[index]
            if lower >= end:
                break
            yield original


def _index_windows(windows: list[Window] | None) -> _WindowIndex | _DisjointWindows | None:
    if not windows:
        return None
    ordered = sorted((w.start_ns, w.end_ns, i) for i, w in enumerate(windows))
    if all(left[1] <= right[0] for left, right in pairwise(ordered)):
        return _DisjointWindows(ordered)
    return _WindowIndex(ordered)


@lru_cache(maxsize=128)
def _csv_core(core: str) -> tuple[str, bool]:
    key = core.upper().replace(" ", "_")
    return key, not any(token in key for token in ("AI_CPU", "AICPU", "COMMUNICATION", "HCCL"))


def decode_csv_row(row: list[str], row_index: int, schema: CsvSchema, *,
                   rank_id: str, rank_index: int | None, stats: QueryStats,
                   strict: bool = False, include_zero_duration: bool = False,
                   windows: list[Window] | None = None,
                   retain_evidence: bool = True,
                   _plan: tuple[Any, ...] | None = None,
                   _window_index: _WindowIndex | _DisjointWindows | None = None) -> Event | None:
    """Decode one exporter row; analysis counts malformed times, raw reads fail."""
    if _plan is None:
        _plan = _compiled_schema_plan(schema)
    n_hdr, i_start, i_dur, i_end, i_wait, get_fields, pmu_items, get_pmu_values = _plan
    span = _decode_csv_span(
        row, row_index, schema, stats, strict=strict, include_zero_duration=include_zero_duration,
        n_hdr=n_hdr, i_start=i_start, i_dur=i_dur, i_end=i_end,
    )
    if span is None:
        return None
    start_ns, end_ns, start_tick, duration_tick, end_tick = span
    if _window_index is not None:
        if not _window_index.overlaps(start_ns, end_ns):
            return None
    elif windows is not None and not any(start_ns < w.end_ns and end_ns > w.start_ns for w in windows):
        return None
    (name, core, op_type, stream_id, task_id, device_id, in_sh, in_dt, in_fm, out_sh, out_dt,
     out_fm, blk_raw, mix_raw, op_state, model_id) = map(str.strip, get_fields(row))
    if i_wait is None:
        wait_ns, wait_status = None, "not_available"
    else:
        wait_ns, wait_status = _csv_wait(row[i_wait].strip(), retain_evidence)
    core_key, pmu_applicable = _csv_core(core)
    if schema.layout == "task_time" and core_key in _TASK_TIME_MARKER_TYPES:
        return None
    pmu_pairs, pmu_resolution, pmu_count = (), (), 0
    if pmu_applicable and pmu_items:
        values = get_pmu_values(row) if get_pmu_values is not None else (row[pmu_items[0][1]],)
        if retain_evidence:
            pmu_pairs, pmu_resolution = _pmu_measurements(pmu_items, values)
            pmu_count = len(pmu_pairs)
        else:
            pmu_count = sum(map(_pmu_bound, values))
    if not pmu_items:
        pmu_status = "not_available"
    elif not pmu_applicable:
        pmu_status = "not_applicable"
    elif not pmu_count:
        pmu_status = "absent"
    else:
        pmu_status = "bound"
    event = Event(
        rank_id, rank_index, name, op_type, core, core, stream_id, task_id, device_id,
        start_ns, end_ns, schema.source_kind, schema.table_name,
        clock=schema.clock, source_row=row_index + 1, csv_source=schema.path, csv_layout=schema.layout,
    )
    event.input_shapes, event.input_dtypes, event.input_formats = in_sh, in_dt, in_fm
    event.output_shapes, event.output_dtypes, event.output_formats = out_sh, out_dt, out_fm
    event.model_id = _export_id(model_id)
    event.wait_status = wait_status
    event.pmu_status = pmu_status
    if retain_evidence:
        event.clock_start_tick, event.clock_duration_tick, event.clock_end_tick = start_tick, duration_tick, end_tick
        event.source_id, event.capture_id, event.table_kind = schema.source_id, schema.capture_id, schema.table_kind
        event.field_presence = {
            "clock": True,
            "op_type": bool(op_type),
            "abi": bool(in_sh or out_sh),
            "step": False,
            "state": bool(op_state),
        }
        event.block_dim, event.mix_block_dim = _optional_int(blk_raw), _optional_int(mix_raw)
        event.op_state = op_state
        event.wait_ns, event.wait_source = wait_ns, schema.wait_column
        event.wait_provenance = {
            "table": schema.table_name,
            "column": schema.wait_column,
            "row_index": row_index,
            "status": wait_status,
            "raw_wait_ns": wait_ns,
        }
        event.pmu, event.pmu_source = pmu_pairs, schema.table_name
        event.pmu_kind = "aicore" if pmu_applicable else "not_applicable"
        event.pmu_provenance = {
            "table": schema.table_name,
            "row_index": row_index,
            "status": pmu_status,
            "raw_rows": pmu_count,
            "metric_count": pmu_count,
            "binding": "per_row",
            "export_resolution": dict(pmu_resolution),
        }
    else:
        event.pmu_provenance["metric_count"] = pmu_count
    return event


class CsvSource:
    """A probed CSV.  Its single pass fills all requested windows."""

    def __init__(self, schema: CsvSchema, *, rank_id: str, rank_index: int | None) -> None:
        self.schema = schema
        self.rank_id = rank_id
        self.rank_index = rank_index

    def iter_events(
        self, *, max_rows: int = 5_000_000, timeout_s: float = 30.0,
        stats: QueryStats | None = None, strict: bool = False,
        include_zero_duration: bool = False, windows: list[Window] | None = None,
        _window_index: _WindowIndex | _DisjointWindows | None = None,
        _retain_evidence: Callable[[], bool] | None = None,
    ):
        """Stream normalized events without retaining the full capture."""
        if stats is None:
            stats = QueryStats(rank_id=self.rank_id, window_label="csv_scan", budget=max_rows)
        deadline = time.perf_counter() + max(0.1, timeout_s)
        path = Path(self.schema.path)
        plan = _compiled_schema_plan(self.schema)
        schema = self.schema
        rank_id = self.rank_id
        rank_index = self.rank_index
        index = _window_index or _index_windows(windows)
        with _open_csv_text(path) as handle:
            reader = csv.reader(handle)
            next(reader, None)
            for row_index, row in enumerate(reader):
                if row_index % 1024 == 0 and time.perf_counter() > deadline:
                    raise ProfilerQueryError(
                        f"{path.name}: CSV scan exceeded {timeout_s:.1f}s after {row_index} rows")
                if row_index >= max_rows:
                    raise ProfilerQueryError(
                        f"{path.name}: CSV row budget {max_rows} exceeded; narrow the capture or raise --max-rows")
                stats.rows_read += 1
                event = decode_csv_row(
                    row, row_index, schema, rank_id=rank_id,
                    rank_index=rank_index, stats=stats, strict=strict,
                    include_zero_duration=include_zero_duration, windows=windows, _plan=plan, _window_index=index,
                    retain_evidence=_retain_evidence is None or _retain_evidence())
                if event is not None:
                    yield event

    def scan_windows(self, windows, consume, *, max_rows: int, timeout_s: float, transform=iter,
                     fetch_windows: list[Window] | None = None,
                     retain_evidence: Callable[[], bool] | None = None):
        """Scan selected windows, counting bound PMU even when its values are no longer needed."""
        started = time.perf_counter()
        scan_stats = QueryStats(rank_id=self.rank_id, window_label="csv_scan", budget=max_rows)
        window_stats = [
            QueryStats(rank_id=self.rank_id, window_label=window.label or str(window.step),
                       budget=max_rows, shared_scan=True)
            for window in windows
        ]
        window_index = _index_windows(windows)
        if window_index is None:
            return window_stats
        events = self.iter_events(
            max_rows=max_rows, timeout_s=timeout_s, stats=scan_stats,
            _window_index=window_index if fetch_windows is None else _index_windows(fetch_windows),
            _retain_evidence=retain_evidence,
        )
        single = windows[0] if len(windows) == 1 else None
        for event in transform(events):
            if single is None:
                indices = sorted(window_index.matching(event.start_ns, event.end_ns))
            elif event.start_ns < single.end_ns and event.end_ns > single.start_ns:
                indices = (0,)
            else:
                continue
            for index in indices:
                consume(index, event)
                stats = window_stats[index]
                stats.rows_selected += 1
                stats.compute_rows += 1
                stats.wait_bound_rows += event.wait_status == "bound"
                if event.pmu_status == "bound":
                    stats.pmu_bound_rows += 1
                    stats.pmu_rows += event.pmu_provenance["metric_count"]
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 6)
        for stats in window_stats:
            stats.rows_read = scan_stats.rows_read
            stats.bad_rows = scan_stats.bad_rows
            stats.elapsed_ms = elapsed_ms
        return window_stats

    def read_windows(
        self, windows: list[Window], *, max_rows: int = 5_000_000, timeout_s: float = 30.0,
    ) -> dict[int, tuple[list[Event], QueryStats]]:
        events: list[list[Event]] = [[] for _ in windows]

        def retain(index, event):
            events[index].append(event)

        stats = self.scan_windows(windows, retain, max_rows=max_rows, timeout_s=timeout_s)
        for rows in events:
            rows.sort(key=lambda item: (item.start_ns, item.end_ns, item.task_id))
        return dict(enumerate(zip(events, stats, strict=True)))
