# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Strictly read-only query & waterfall rendering engine for unified `logs/trace/trace-0..3.jsonl`.

[Role] Powers `mindie-agent diag trace [op_id|last]` and `mindie-agent diag slow`
with zero disk writes, zero directory creation, and zero SQLite I/O.
[Invariants]
- Strictly read-only: creates ZERO directories, files, locks, or SQLite DBs even when
  diagnostics root is absent.
- Reads only regular non-symlink `trace-0..3.jsonl` files under `<diag_root>/logs/trace/`.
- Corrupt JSONL lines are counted explicitly via `skipped_corrupt_lines` (never crash).
- Always handles `except TimeoutError: raise` before `except OSError:`.
[Timeouts & Locks] Lock-free read-only bounded scan (<= 4 MiB total across 4 slots).
[Side-Effect Policy] Zero filesystem writes, zero network calls, zero subprocesses.
"""

from __future__ import annotations

import json
import math
import os
import stat
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from mindie_agent.core.observability import record_degraded
from mindie_agent.core.platform import resolve_diagnostics_root
from mindie_agent.diagnostics.ring import (
    has_diagnostic_leaks,
    project_diagnostic_record,
    redact_diagnostic_text,
)

__all__ = (
    "SLOW_VIEW_SCHEMA",
    "TRACE_SLOT_FILENAMES",
    "TRACE_VIEW_SCHEMA",
    "classify_bottleneck",
    "query_slow_traces",
    "query_trace",
    "render_slow_text",
    "render_trace_text",
)

TRACE_VIEW_SCHEMA: Literal["mindie-diag-trace-view/1"] = "mindie-diag-trace-view/1"
SLOW_VIEW_SCHEMA: Literal["mindie-diag-slow-view/1"] = "mindie-diag-slow-view/1"
TRACE_SLOT_FILENAMES: tuple[str, ...] = (
    "trace-0.jsonl",
    "trace-1.jsonl",
    "trace-2.jsonl",
    "trace-3.jsonl",
)
_MAX_SLOT_READ_BYTES = 2 * 1024 * 1024
_MAX_INLINE_CHILDREN = 10
_MAX_CHILDREN_BYTES = 16 * 1024
_MAX_TRACE_VIEW_BYTES = 32 * 1024

_BOTTLENECK_CLASS_MAP: dict[str, str] = {
    "ssh_connect_ms": "ssh_connect",
    "lock_wait_ms": "lock_wait",
    "remote_exec_ms": "remote_exec",
    "parse_ms": "local_parse",
    "resolve_target_ms": "local_parse",
    "kb_query_ms": "kb_query",
    "spill_write_ms": "spill_io",
    "model_load_ms": "sim_model_load",
    "calibration_check_ms": "sim_calibration",
    "topology_build_ms": "sim_topology",
    "solver_ms": "sim_solver",
    "report_emit_ms": "sim_solver",
    "capture_ms": "profiler_capture",
    "transfer_or_locate_ms": "profiler_locate",
    "sqlite_index_ms": "profiler_sqlite_index",
    "remote_analyze_ms": "profiler_remote_analyze",
    "align_ms": "profiler_align",
    "compare_ms": "profiler_align",
    "unattributed_overhead_ms": "unattributed_overhead",
}


def classify_bottleneck(
    bottleneck_phase: str | None,
    *,
    degraded_reasons: tuple[str, ...] | list[str] = (),
) -> str | None:
    """Map canonical phase name (+ sim fallback signals) to DFX bottleneck attribution class."""
    if any("python_fallback" in str(r) for r in degraded_reasons) and bottleneck_phase in (
        None,
        "solver_ms",
        "report_emit_ms",
    ):
        return "sim_python_fallback"
    if not bottleneck_phase:
        return None
    return _BOTTLENECK_CLASS_MAP.get(bottleneck_phase, bottleneck_phase.removesuffix("_ms"))


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw:
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _read_regular_slot_lines(path: Path) -> tuple[list[dict[str, Any]], int] | None:
    """Read a single trace slot safely (nofollow + regular file) returning (events, corrupt_count)."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise OSError("Trace slot is not a regular file")
        fd = os.open(str(path), flags)
    except TimeoutError:
        raise
    except FileNotFoundError:
        return None

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError("Trace slot is not a regular file")
        chunks: list[bytes] = []
        remaining = _MAX_SLOT_READ_BYTES
        while remaining > 0:
            block = os.read(fd, min(65536, remaining))
            if not block:
                break
            chunks.append(block)
            remaining -= len(block)
        raw = b"".join(chunks)
        truncated = remaining == 0 and bool(os.read(fd, 1))
    finally:
        try:
            os.close(fd)
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("DIAG_TRACE_SLOT_CLOSE_FAILED", type(exc).__name__)

    events: list[dict[str, Any]] = []
    corrupt = int(truncated)
    if truncated and not raw.endswith(b"\n"):
        raw = raw[:raw.rfind(b"\n") + 1]
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            corrupt = corrupt + 1
            continue
        if isinstance(parsed, dict) and parsed.get("schema") == "mindie-dfx-trace/1":
            try:
                parsed = project_diagnostic_record(parsed)
                if has_diagnostic_leaks(parsed):
                    corrupt += 1
                    continue
                _validate_timings(parsed)
            except RecursionError:
                corrupt += 1
                continue
            except ValueError as exc:
                parsed["_timing_error"] = str(exc)
                corrupt += 1
            else:
                parsed.pop("_timing_error", None)
            events.append(parsed)
        else:
            corrupt += 1
    return events, corrupt


def _scan_trace_ring(
    diagnostics_root: Path | str | None,
) -> tuple[list[dict[str, Any]], int, int, list[str]]:
    """Return events and coverage diagnostics from the four trace slots."""
    root = Path(diagnostics_root) if diagnostics_root is not None else resolve_diagnostics_root()
    trace_dir = root / "logs" / "trace"

    all_events: list[dict[str, Any]] = []
    scanned_files = 0
    skipped_corrupt = 0
    unreadable_slots: list[str] = []

    for fname in TRACE_SLOT_FILENAMES:
        slot_path = trace_dir / fname
        try:
            res = _read_regular_slot_lines(slot_path)
        except TimeoutError:
            raise
        except OSError:
            unreadable_slots.append(fname)
            continue
        if res is None:
            continue
        slot_events, corrupt = res
        scanned_files += 1
        skipped_corrupt += corrupt
        # Within a single slot file, later lines are newer; trace-0 is newest slot overall.
        all_events.extend(reversed(slot_events))

    return all_events, scanned_files, skipped_corrupt, unreadable_slots


def _duration(value: Any, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite nonnegative duration")
    try:
        duration = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite nonnegative duration") from exc
    if not math.isfinite(duration) or duration < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative duration")
    return duration


def _validate_timings(event: Mapping[str, Any]) -> None:
    total = _duration(event.get("total_ms"), "total_ms")
    for name in ("slow_threshold_ms", "lock_wait_ms"):
        if name in event:
            _duration(event[name], name)
    timings = event.get("phase_timings_ms")
    if not isinstance(timings, Mapping):
        raise ValueError("phase_timings_ms must be an object")
    for name, value in timings.items():
        duration = _duration(value, f"phase_timings_ms.{name}")
        if name != "total_ms" and duration > 0 and (total == 0 or not math.isfinite(100 * (duration / total))):
            raise ValueError(f"phase_timings_ms.{name} has no usable percentage denominator")


def _build_phase_waterfall(
    phase_timings: Mapping[str, Any],
    total_ms: float,
) -> tuple[list[dict[str, Any]], float]:
    phases: list[tuple[str, float]] = []
    unattributed = 0.0
    for key, val in phase_timings.items():
        if key == "total_ms":
            continue
        ms = _duration(val, key)
        if key == "unattributed_overhead_ms":
            unattributed = round(ms, 3)
        phases.append((str(key), round(ms, 3)))

    phases.sort(key=lambda kv: kv[1], reverse=True)
    denom = total_ms
    waterfall = [
        {
            "phase": name,
            "ms": ms,
            "pct": round((ms / denom) * 100.0, 2) if denom > 0.0 else 0.0,
        }
        for name, ms in phases
    ]
    return waterfall, unattributed


def _project_trace_view(
    event: Mapping[str, Any],
    *,
    skipped_corrupt_lines: int,
) -> dict[str, Any]:
    op_id = str(event.get("op_id", ""))
    total_ms = float(event.get("total_ms", 0.0) or 0.0)
    slow_threshold = float(event.get("slow_threshold_ms", 5000.0) or 5000.0)
    degraded = bool(event.get("degraded", False))
    degraded_reasons = list(event.get("degraded_reasons", []) or [])
    raw_timings = event.get("phase_timings_ms")
    timings_map: Mapping[str, Any] = raw_timings if isinstance(raw_timings, Mapping) else {}
    waterfall, unattributed = _build_phase_waterfall(timings_map, total_ms)

    bottleneck_phase = event.get("bottleneck_phase")
    if not bottleneck_phase and waterfall:
        bottleneck_phase = waterfall[0]["phase"]
    b_phase_str = str(bottleneck_phase) if bottleneck_phase else None
    b_class = classify_bottleneck(b_phase_str, degraded_reasons=degraded_reasons)

    lock_wait_ms = float(event.get("lock_wait_ms", 0.0) or 0.0)
    lock_key = event.get("lock_key")
    outcome = str(event.get("outcome", "succeeded"))
    error_code = event.get("error_code")
    original_error = event.get("original_error")
    evidence_ref = event.get("evidence_ref")

    error_obj: dict[str, Any] | None = None
    if outcome != "succeeded" or error_code or original_error:
        error_obj = {
            "error_code": error_code,
            "original_error": original_error,
            "failed_phase": b_phase_str,
            "evidence_ref": evidence_ref,
        }

    is_slow = total_ms >= slow_threshold
    if error_obj is not None:
        next_action = f"Inspect error {error_code or outcome} in phase {b_phase_str or 'unknown'} and run 'mindie-agent diag status --json'."
    elif degraded:
        next_action = f"Resolve degraded condition ({degraded_reasons[0] if degraded_reasons else 'degraded'}) for {event.get('command_or_tool')}."
    elif is_slow:
        next_action = f"Optimize bottleneck phase '{b_phase_str}' ({b_class or 'unknown'}) accounting for slow execution."
    else:
        next_action = "No action required."

    return {
        "schema": TRACE_VIEW_SCHEMA,
        "found": True,
        "op_id": op_id,
        "parent_op_id": event.get("parent_op_id"),
        "ts_utc": event.get("ts_utc"),
        "surface": event.get("surface"),
        "command_or_tool": event.get("command_or_tool"),
        "outcome": outcome,
        "effect_state": event.get("effect_state"),
        "degraded": degraded,
        "degraded_reasons": degraded_reasons,
        "total_ms": round(total_ms, 3),
        "slow_threshold_ms": round(slow_threshold, 3),
        "is_slow": is_slow,
        "bottleneck_phase": b_phase_str,
        "bottleneck_class": b_class,
        "unattributed_overhead_ms": unattributed,
        "phase_waterfall": waterfall,
        "lock_contention": {
            "lock_wait_ms": round(lock_wait_ms, 3),
            "lock_key": lock_key,
            "contended": lock_wait_ms > 0.0 or lock_key is not None,
        },
        "subprocess_summary": event.get("subprocess_summary"),
        "error": error_obj,
        "sim_provenance": event.get("sim_provenance"),
        "profiler_integrity": event.get("profiler_integrity"),
        "children": [],
        "children_total": 0,
        "children_truncated": False,
        "child_op_ids": [],
        "recommended_next_action": next_action,
        "skipped_corrupt_lines": skipped_corrupt_lines,
    }


def _add_trace_children(view: dict[str, Any], events: list[dict[str, Any]]) -> None:
    """Inline compact child summaries and list follow-up IDs within the same byte budget."""
    matches = [
        event for event in events
        if event.get("parent_op_id") == view["op_id"] and "_timing_error" not in event
    ]
    children = view["children"]
    child_op_ids = view["child_op_ids"]
    base_size = len(json.dumps(view, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    remaining = min(_MAX_CHILDREN_BYTES, _MAX_TRACE_VIEW_BYTES - base_size - 8)
    for child in matches[:_MAX_INLINE_CHILDREN]:
        summary = {
            key: child.get(key)
            for key in (
                "op_id", "command_or_tool", "surface", "outcome", "total_ms", "bottleneck_phase"
            )
        }
        size = len(json.dumps(summary, separators=(",", ":"))) + 1
        if size > remaining:
            break
        children.append(summary)
        remaining -= size
    for child in matches[len(children):]:
        op_id = str(child.get("op_id", ""))
        size = len(json.dumps(op_id)) + 1
        if size > remaining:
            break
        child_op_ids.append(op_id)
        remaining -= size
    view["children_total"] = len(matches)
    view["children_truncated"] = len(children) < len(matches)


def query_trace(
    op_id: str | None = None,
    *,
    include_children: bool = False,
    diagnostics_root: Path | str | None = None,
) -> dict[str, Any]:
    """Query a single trace event (or `'last'`) strictly read-only from `logs/trace/trace-0..3.jsonl`."""
    events, _, skipped_corrupt, unreadable_slots = _scan_trace_ring(diagnostics_root)
    coverage_complete = not (unreadable_slots or skipped_corrupt)
    target = "last" if op_id is None or not str(op_id).strip() else str(op_id).strip()

    matched: dict[str, Any] | None = None
    if target == "last":
        matched = events[0] if events else None
    else:
        for ev in events:
            if str(ev.get("op_id", "")) == target:
                matched = ev
                break

    if matched is None:
        return {
            "schema": TRACE_VIEW_SCHEMA,
            "found": None if not coverage_complete else False,
            "op_id": redact_diagnostic_text(target),
            "parent_op_id": None,
            "ts_utc": None,
            "surface": None,
            "command_or_tool": None,
            "outcome": None,
            "effect_state": None,
            "degraded": False,
            "degraded_reasons": [],
            "total_ms": 0.0,
            "slow_threshold_ms": 0.0,
            "is_slow": False,
            "bottleneck_phase": None,
            "bottleneck_class": None,
            "unattributed_overhead_ms": 0.0,
            "phase_waterfall": [],
            "lock_contention": {"lock_wait_ms": 0.0, "lock_key": None, "contended": False},
            "subprocess_summary": None,
            "error": None,
            "sim_provenance": None,
            "profiler_integrity": None,
            "children": [],
            "children_total": 0,
            "children_truncated": False,
            "child_op_ids": [],
            "recommended_next_action": (
                "No matching trace found. Run an operational command or widen lookup."
                if coverage_complete else "Repair trace coverage before ruling out a matching trace."
            ),
            "coverage_complete": coverage_complete,
            "unreadable_slots": unreadable_slots,
            "skipped_corrupt_lines": skipped_corrupt,
        }

    if "_timing_error" in matched:
        return {
            "schema": TRACE_VIEW_SCHEMA,
            "found": True,
            "op_id": matched.get("op_id"),
            "outcome": "unknown",
            "error": {
                "error_code": "TRACE_TIMINGS_INVALID",
                "original_error": matched["_timing_error"],
            },
            "coverage_complete": False,
            "unreadable_slots": unreadable_slots,
            "skipped_corrupt_lines": skipped_corrupt,
        }
    view = _project_trace_view(matched, skipped_corrupt_lines=skipped_corrupt)
    view.update(coverage_complete=coverage_complete, unreadable_slots=unreadable_slots)
    if include_children and view["op_id"]:
        _add_trace_children(view, events)
    return view


def query_slow_traces(
    *,
    threshold_ms: float | None = None,
    limit: int = 10,
    surface: str | None = None,
    since_minutes: float | None = 60.0,
    diagnostics_root: Path | str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Scan unified trace ring strictly read-only and return top slow/degraded operations."""
    events, scanned_files, skipped_corrupt, unreadable_slots = _scan_trace_ring(diagnostics_root)
    ref_now = now if now is not None else datetime.now(UTC)
    cutoff = (
        ref_now - timedelta(minutes=float(since_minutes))
        if (since_minutes is not None and since_minutes > 0)
        else None
    )
    eff_limit = max(1, min(int(limit), 200))

    matched_items: list[dict[str, Any]] = []
    histogram: Counter[str] = Counter()

    for ev in events:
        if "_timing_error" in ev:
            continue
        if surface and str(ev.get("surface") or "") != surface:
            continue
        if cutoff is not None:
            ts = _parse_iso_utc(ev.get("ts_utc"))
            if ts is not None and ts < cutoff:
                continue

        total_ms = float(ev.get("total_ms", 0.0) or 0.0)
        ev_threshold = float(ev.get("slow_threshold_ms", 5000.0))
        degraded = bool(ev.get("degraded", False))
        if threshold_ms is not None:
            if total_ms < float(threshold_ms):
                continue
        else:
            if total_ms < ev_threshold and not degraded:
                continue

        op_id = str(ev.get("op_id", ""))
        degraded_reasons = list(ev.get("degraded_reasons", []) or [])
        b_phase = ev.get("bottleneck_phase")
        b_phase_str = str(b_phase) if b_phase else None
        b_class = classify_bottleneck(b_phase_str, degraded_reasons=degraded_reasons) or "unknown"
        histogram[b_class] += 1

        matched_items.append(
            {
                "op_id": op_id,
                "ts_utc": ev.get("ts_utc"),
                "surface": ev.get("surface"),
                "command_or_tool": ev.get("command_or_tool"),
                "outcome": ev.get("outcome"),
                "degraded": degraded,
                "total_ms": round(total_ms, 3),
                "slow_threshold_ms": round(ev_threshold, 3),
                "bottleneck_phase": b_phase_str,
                "bottleneck_class": b_class,
                "lock_wait_ms": round(float(ev.get("lock_wait_ms", 0.0) or 0.0), 3),
                "phase_timings_ms": dict(ev.get("phase_timings_ms") or {}),
                "inspect_command": f"mindie-agent diag trace {op_id} --json",
            }
        )

    matched_items.sort(key=lambda item: float(item["total_ms"]), reverse=True)
    return {
        "schema": SLOW_VIEW_SCHEMA,
        "scanned_files": scanned_files,
        "coverage_complete": not (unreadable_slots or skipped_corrupt),
        "unreadable_slots": unreadable_slots,
        "scanned_events": len(events),
        "skipped_corrupt_lines": skipped_corrupt,
        "matched_count": len(matched_items),
        "bottleneck_histogram": dict(histogram),
        "items": matched_items[:eff_limit],
    }


def render_trace_text(view: Mapping[str, Any]) -> str:
    """Render human-readable waterfall for `mindie-agent diag trace`."""
    if view.get("found") is None:
        return f"diag trace: op_id={view.get('op_id')} unconfirmed (incomplete trace coverage)\n"
    if (view.get("error") or {}).get("error_code") == "TRACE_TIMINGS_INVALID":
        return f"diag trace: op_id={view.get('op_id')} invalid timings: {view['error']['original_error']}\n"
    if not view.get("found"):
        return f"diag trace: op_id={view.get('op_id')} not found\n"
    lines = [
        f"diag trace ({view.get('schema')}): op_id={view.get('op_id')} "
        f"cmd={view.get('command_or_tool')} surface={view.get('surface')} "
        f"outcome={view.get('outcome')} total_ms={view.get('total_ms')} "
        f"bottleneck={view.get('bottleneck_phase')} ({view.get('bottleneck_class')})",
    ]
    if view.get("degraded"):
        lines.append(f"  degraded_reasons: {view.get('degraded_reasons')}")
    if not view.get("coverage_complete", True):
        lines.append("  trace coverage incomplete")
    for item in view.get("phase_waterfall", ()):
        lines.append(f"  - {item['phase']}: {item['ms']} ms ({item['pct']}%)")
    if view.get("children_total"):
        lines.append(f"  children ({len(view['children'])} inline of {view['children_total']}):")
        for child in view["children"]:
            lines.append(
                f"    - {child.get('op_id')} {child.get('command_or_tool')} "
                f"total_ms={child.get('total_ms')} outcome={child.get('outcome')}"
            )
        if view["child_op_ids"]:
            lines.append(f"  remaining child op IDs: {', '.join(view['child_op_ids'])}")
        omitted = view["children_total"] - len(view["children"]) - len(view["child_op_ids"])
        if omitted:
            lines.append(f"  {omitted} additional child op IDs exceed the output budget")
    return "\n".join(lines) + "\n"


def render_slow_text(view: Mapping[str, Any]) -> str:
    """Render human-readable slow operation table for `mindie-agent diag slow`."""
    lines = [
        f"diag slow ({view.get('schema')}): matched={view.get('matched_count')} "
        f"(scanned_files={view.get('scanned_files')}, scanned_events={view.get('scanned_events')})",
    ]
    if not view.get("coverage_complete", True):
        lines.append("  trace coverage incomplete")
    for item in view.get("items", ()):
        lines.append(
            f"  - {item['op_id']} {item['command_or_tool']} [{item['surface']}] "
            f"total_ms={item['total_ms']} bottleneck={item['bottleneck_phase']} ({item['bottleneck_class']})"
        )
    return "\n".join(lines) + "\n"
