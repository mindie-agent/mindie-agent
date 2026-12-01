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
from dataclasses import dataclass
from decimal import Decimal, DecimalException, InvalidOperation
from pathlib import Path
from typing import Any, Mapping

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
    digest = hashlib.sha256(f"{path.resolve()}\x1f{size_bytes}".encode("utf-8")).hexdigest()
    return f"SRC-{digest[:16].upper()}"


def _capture_id_for(path: Path) -> str:
    if path.parent.name == MINDSTUDIO_OUTPUT_DIR:
        capture_root = path.parent.parent
    elif path.parent.name == "ASCEND_PROFILER_OUTPUT":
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


def _cell(row: list[str], index: int | None) -> str:
    if index is None or index >= len(row):
        return ""
    return str(row[index]).strip()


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
    if "." not in raw:
        if not (raw.isascii() and raw.isdigit()):
            return None
        whole = int(raw)
        return whole * 1000, whole == 0
    whole_s, frac_s = raw.split(".", 1)
    if (not whole_s and not frac_s) or (whole_s and not (whole_s.isascii() and whole_s.isdigit())) or (
        frac_s and not (frac_s.isascii() and frac_s.isdigit())
    ):
        return None
    whole = int(whole_s) if whole_s else 0
    if len(frac_s) <= 3:
        frac_ns = int((frac_s + "000")[:3])
        ns = whole * 1000 + frac_ns
        return ns, ns == 0
    # Preserve exact half-even rounding via Decimal when >3 fractional digits are present.
    val = _number(text)
    if val is None or val < 0:
        return None
    return _us_to_ns(val), val == 0


def _fast_pmu_float(text: str, scale: float) -> tuple[float, float] | None:
    val = _number(text)
    if val is None or not val.is_finite():
        return None
    return float(val) * scale, float(Decimal(1).scaleb(val.as_tuple().exponent)) * scale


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
    plan = (
        len(schema.header),
        cols.get("start_us"),
        cols.get("duration_us"),
        cols.get("end_us"),
        cols.get("name"),
        cols.get("core"),
        cols.get("type"),
        cols.get("wait_us"),
        cols.get("stream_id"),
        cols.get("task_id"),
        cols.get("device_id"),
        cols.get("input_shapes"),
        cols.get("input_dtypes"),
        cols.get("input_formats"),
        cols.get("output_shapes"),
        cols.get("output_dtypes"),
        cols.get("output_formats"),
        cols.get("block_dim"),
        cols.get("mix_block_dim"),
        cols.get("op_state"),
        tuple((c, idx, schema.pmu_scales[c]) for c, idx in sorted(schema.pmu_columns.items())),
    )
    if len(_SCHEMA_PLAN_CACHE) > 32:
        _SCHEMA_PLAN_CACHE.clear()
    _SCHEMA_PLAN_CACHE[key] = (schema, plan)
    return plan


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

    raw_duration = row[i_dur] if i_dur is not None else None

    def invalid_timing() -> None:
        stats.bad_rows += 1
        if strict:
            raise ProfilerSchemaError(
                f"{schema.path}: CSV line {row_index + 2} has invalid timing "
                f"(start={start_tick!r}, duration={raw_duration!r}, end={end_tick!r})")
        return None

    start_tick = _cell(row, i_start) or None
    duration_tick = _cell(row, i_dur) or None
    end_tick = _cell(row, i_end) or None
    try:
        parsed_start = _fast_us_to_ns(start_tick) if start_tick is not None else None
        # The mapped end column permits timing with an absent duration.
        span_tick = duration_tick if duration_tick is not None else end_tick
        parsed_span = _fast_us_to_ns(span_tick) if span_tick is not None else None
    except (DecimalException, ValueError):
        return invalid_timing()
    if parsed_start is None or parsed_span is None:
        return invalid_timing()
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
        return invalid_timing()
    return start_ns, end_ns, start_tick, duration_tick, end_tick


def decode_csv_row(row: list[str], row_index: int, schema: CsvSchema, *,
                   rank_id: str, rank_index: int | None, stats: QueryStats,
                   strict: bool = False, include_zero_duration: bool = False,
                   windows: list[Window] | None = None,
                   _plan: tuple[Any, ...] | None = None) -> Event | None:
    """Decode one exporter row; analysis counts malformed times, raw reads fail."""
    if _plan is None:
        _plan = _compiled_schema_plan(schema)
    (
        n_hdr, i_start, i_dur, i_end, i_name, i_core, i_type, i_wait,
        i_stream, i_task, i_dev, i_in_sh, i_in_dt, i_in_fm,
        i_out_sh, i_out_dt, i_out_fm, i_blk, i_mix, i_state, pmu_items,
    ) = _plan
    span = _decode_csv_span(
        row, row_index, schema, stats, strict=strict, include_zero_duration=include_zero_duration,
        n_hdr=n_hdr, i_start=i_start, i_dur=i_dur, i_end=i_end,
    )
    if span is None:
        return None
    start_ns, end_ns, start_tick, duration_tick, end_tick = span
    row_len = len(row)
    if windows is not None and not any(start_ns < w.end_ns and end_ns > w.start_ns for w in windows):
        return None
    name = row[i_name].strip() if i_name is not None and i_name < row_len else ""
    core = row[i_core].strip() if i_core is not None and i_core < row_len else ""
    op_type = _cell(row, i_type)
    if schema.wait_column is None:
        wait_ns, wait_status = None, "not_available"
    else:
        wait_tick = row[i_wait].strip() if i_wait is not None and i_wait < row_len else ""
        if not wait_tick:
            wait_ns, wait_status = None, "absent"
        else:
            parsed_wait = _fast_us_to_ns(wait_tick)
            if parsed_wait is not None:
                wait_ns, wait_status = parsed_wait[0], "bound"
            else:
                wait_us = _number(wait_tick)
                if wait_us is None:
                    wait_ns, wait_status = None, "absent"
                elif wait_us < 0:
                    wait_ns, wait_status = None, "invalid_value"
                else:
                    wait_ns, wait_status = _us_to_ns(wait_us), "bound"
    core_key = core.upper().replace(" ", "_")
    if schema.layout == "task_time" and core_key in _TASK_TIME_MARKER_TYPES:
        return None
    pmu_applicable = not (
        "AI_CPU" in core_key
        or "AICPU" in core_key
        or "COMMUNICATION" in core_key
        or "HCCL" in core_key
    )
    pmu_pairs: list[tuple[str, float]] = []
    pmu_resolution: dict[str, float] = {}
    if pmu_applicable and pmu_items:
        pow10 = _POW10_NEG
        for canonical, index, scale in pmu_items:
            if index >= row_len:
                continue
            cell_val = row[index].strip()
            if not cell_val:
                continue
            if "e" not in cell_val and "E" not in cell_val:
                try:
                    fval = float(cell_val)
                except ValueError:
                    continue
                if not math.isfinite(fval):
                    continue
                dot = cell_val.find(".")
                if dot >= 0:
                    flen = len(cell_val) - dot - 1
                    res = (pow10[flen] if flen < 11 else 10.0 ** -flen) * scale
                else:
                    res = float(scale)
                pmu_pairs.append((canonical, fval * scale))
                pmu_resolution[canonical] = res
            else:
                parsed = _fast_pmu_float(cell_val, scale)
                if parsed is not None:
                    pmu_pairs.append((canonical, parsed[0]))
                    pmu_resolution[canonical] = parsed[1]
    if not pmu_items:
        pmu_status = "not_available"
    elif not pmu_applicable:
        pmu_status = "not_applicable"
    elif not pmu_pairs:
        pmu_status = "absent"
    else:
        pmu_status = "bound"
    stream_id = row[i_stream].strip() if i_stream is not None and i_stream < row_len else ""
    task_id = row[i_task].strip() if i_task is not None and i_task < row_len else ""
    device_id = row[i_dev].strip() if i_dev is not None and i_dev < row_len else ""
    in_sh = row[i_in_sh].strip() if i_in_sh is not None and i_in_sh < row_len else ""
    in_dt = row[i_in_dt].strip() if i_in_dt is not None and i_in_dt < row_len else ""
    in_fm = row[i_in_fm].strip() if i_in_fm is not None and i_in_fm < row_len else ""
    out_sh = row[i_out_sh].strip() if i_out_sh is not None and i_out_sh < row_len else ""
    out_dt = row[i_out_dt].strip() if i_out_dt is not None and i_out_dt < row_len else ""
    out_fm = row[i_out_fm].strip() if i_out_fm is not None and i_out_fm < row_len else ""
    blk_raw = row[i_blk].strip() if i_blk is not None and i_blk < row_len else ""
    mix_raw = row[i_mix].strip() if i_mix is not None and i_mix < row_len else ""
    op_state = row[i_state].strip() if i_state is not None and i_state < row_len else ""
    block_dim = int(blk_raw) if (blk_raw.isascii() and blk_raw.isdigit()) else (_optional_int(blk_raw) if blk_raw else None)
    mix_block_dim = int(mix_raw) if (mix_raw.isascii() and mix_raw.isdigit()) else (_optional_int(mix_raw) if mix_raw else None)
    pmu_count = len(pmu_pairs)
    locator: dict[str, Any] = {
        "source": schema.path,
        "table": schema.table_name,
        "row_index": row_index,
        "csv_line": row_index + 2,
        "task_id": task_id,
        "stream_id": stream_id,
        "device_id": device_id,
    }
    if schema.layout != "kernel_details":
        locator["layout"] = schema.layout
    return Event(
        rank_id=rank_id,
        rank_index=rank_index,
        name=name,
        op_type=op_type,
        task_type=core,
        core=core,
        stream_id=stream_id,
        task_id=task_id,
        device_id=device_id,
        start_ns=start_ns,
        end_ns=end_ns,
        source_kind=schema.source_kind,
        table=schema.table_name,
        clock=schema.clock,
        clock_start_tick=start_tick,
        clock_duration_tick=duration_tick,
        clock_end_tick=end_tick,
        source_id=schema.source_id,
        capture_id=schema.capture_id,
        table_kind=schema.table_kind,
        field_presence={
            "clock": True,
            "op_type": bool(op_type),
            "abi": bool(in_sh or out_sh),
            "step": False,
            "state": bool(op_state),
        },
        input_shapes=in_sh,
        input_dtypes=in_dt,
        input_formats=in_fm,
        output_shapes=out_sh,
        output_dtypes=out_dt,
        output_formats=out_fm,
        block_dim=block_dim,
        mix_block_dim=mix_block_dim,
        op_state=op_state,
        wait_ns=wait_ns,
        wait_status=wait_status,
        wait_source=(schema.wait_column if schema.wait_column else None),
        wait_provenance={
            "table": schema.table_name,
            "column": schema.wait_column,
            "row_index": row_index,
            "status": wait_status,
            "raw_wait_ns": wait_ns,
        },
        pmu=tuple(pmu_pairs),
        pmu_status=pmu_status,
        pmu_source=schema.table_name,
        pmu_kind="aicore" if pmu_applicable else "not_applicable",
        pmu_provenance={
            "table": schema.table_name,
            "row_index": row_index,
            "status": pmu_status,
            "raw_rows": pmu_count,
            "metric_count": pmu_count,
            "binding": "per_row",
            "export_resolution": pmu_resolution,
        },
        locator=locator,
    )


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
                    include_zero_duration=include_zero_duration, windows=windows, _plan=plan)
                if event is not None:
                    yield event

    def scan_windows(self, windows, consume, *, max_rows: int, timeout_s: float, transform=iter):
        """Scan a capture once and send each decoded row to its selected windows."""
        started = time.perf_counter()
        scan_stats = QueryStats(rank_id=self.rank_id, window_label="csv_scan", budget=max_rows)
        window_stats = [
            QueryStats(rank_id=self.rank_id, window_label=window.label or str(window.step), budget=max_rows)
            for window in windows
        ]
        events = self.iter_events(max_rows=max_rows, timeout_s=timeout_s, stats=scan_stats, windows=windows)
        for event in transform(events):
            for index, window in enumerate(windows):
                if event.start_ns >= window.end_ns or event.end_ns <= window.start_ns:
                    continue
                consume(index, event)
                stats = window_stats[index]
                stats.rows_selected += 1
                stats.compute_rows += 1
                stats.wait_bound_rows += event.wait_status == "bound"
                if event.pmu_status == "bound":
                    stats.pmu_bound_rows += 1
                    stats.pmu_rows += len(event.pmu)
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
