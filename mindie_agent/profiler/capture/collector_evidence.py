# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Steps-file and DB-clock evidence derived only from real capture records.

[Role]
Turn ``framework_capture`` per-step wall/monotonic records into the explicit
caller step file consumed by ``segment.load_steps_file`` and the compare
acceptance driver.  Also inspect the exported kernel DB's actual timestamp
range and declare whether it aligns with the capture's wall interval.

[Invariants]
- Step IDs come only from the caller-declared capture range and the active
  step records; they are never inferred from kernel rows, CSV order, or names.
- Every step file timestamp is an integer ``time.time_ns`` value with a
  matching epoch-float ``*_ts`` field.  ``time.perf_counter_ns`` bounds are
  retained separately and are never used as epoch time.
- Kernel DB alignment is checked against the actual DB ``TASK.startNs/endNs``
  range.  No offset is guessed, added, or fabricated; unknown clocks are
  reported as unknown instead of being forced to match.
- Only a successful capture with active records can produce a step file.

[Timeouts & Locks]
The DB read is a bounded read-only SQLite query with ``busy_timeout``.  No
network, subprocess, lock, or sleep.

[Side-Effect Policy]
Reads the exported DB and writes only the caller-requested steps JSON.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.profiler.capture.bundle_verify import verify_kernel_csv
from mindie_agent.profiler.sources.events import ProfilerUsageError, Window

SCHEMA_VERSION = "mindie-steps-evidence/1"
DB_CLOCK_SCHEMA = "mindie-kernel-db-clock/1"
ALIGNMENT_SCHEMA = "mindie-capture-db-alignment/1"
EPOCH_NS_MIN = 1_500_000_000_000_000_000
EPOCH_NS_MAX = 4_000_000_000_000_000_000


class CollectorEvidenceError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _active_records(capture: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    if capture.get("status") != "ok":
        raise CollectorEvidenceError("capture_not_ok",
                                     f"capture status is {capture.get('status')!r}; export is not valid")
    records = capture.get("step_records")
    if not isinstance(records, list):
        raise CollectorEvidenceError("step_records_missing", "capture has no step_records list")
    active = [item for item in records if isinstance(item, Mapping) and item.get("segment") == "active"]
    if not active:
        raise CollectorEvidenceError("active_records_missing", "capture has no active step records")
    plan = capture.get("plan")
    capture_plan = plan.get("capture") if isinstance(plan, Mapping) else None
    expected = capture_plan.get("captured_step_ids") if isinstance(capture_plan, Mapping) else None
    if not isinstance(expected, list) or not all(isinstance(item, int) for item in expected):
        raise CollectorEvidenceError("captured_ids_missing", "capture plan has no explicit captured_step_ids")
    actual = [item.get("step") for item in active]
    if actual != expected:
        raise CollectorEvidenceError("captured_ids_mismatch",
                                     f"active records {actual!r} do not equal declared capture {expected!r}")
    for item in active:
        for key in ("wall_start_ns", "wall_end_ns", "wall_start_ts", "wall_end_ts",
                    "perf_start_ns", "perf_end_ns", "duration_ms"):
            if key not in item:
                raise CollectorEvidenceError("step_field_missing", f"step {item.get('step')} lacks {key}")
        if int(item["wall_end_ns"]) <= int(item["wall_start_ns"]):
            raise CollectorEvidenceError("step_interval_invalid", f"step {item.get('step')} has non-positive wall bounds")
        if int(item["perf_end_ns"]) <= int(item["perf_start_ns"]):
            raise CollectorEvidenceError("step_interval_invalid", f"step {item.get('step')} has non-positive perf bounds")
    return sorted(active, key=lambda item: item["step"])


def build_steps_document(capture: Mapping[str, Any], *, clock_domain: str = "unix_wall") -> dict[str, Any]:
    """Build ``mindie-steps`` JSON with explicit IDs and actual invocation bounds."""
    active = _active_records(capture)
    if not isinstance(clock_domain, str) or not clock_domain.strip():
        raise ValueError("clock_domain must be non-empty")
    steps = []
    for item in active:
        steps.append({
            "step": int(item["step"]),
            "start": int(item["wall_start_ns"]),
            "end": int(item["wall_end_ns"]),
            "start_ns": int(item["wall_start_ns"]),
            "end_ns": int(item["wall_end_ns"]),
            "start_ts": float(item["wall_start_ts"]),
            "end_ts": float(item["wall_end_ts"]),
            "perf_start_ns": int(item["perf_start_ns"]),
            "perf_end_ns": int(item["perf_end_ns"]),
            "duration_ms": float(item["duration_ms"]),
            "clock_domain": clock_domain,
            "identity_source": "framework_capture.step_records",
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "time_unit": "ns",
        "clock_domain": clock_domain,
        "capture_wall": {
            "start_ns": capture.get("capture_wall_start_ns"),
            "end_ns": capture.get("capture_wall_end_ns"),
            "start_ts": capture.get("capture_wall_start_ts"),
            "end_ts": capture.get("capture_wall_end_ts"),
        },
        "capture_active_wall": {
            "start_ns": capture.get("active_wall_start_ns"),
            "end_ns": capture.get("active_wall_end_ns"),
            "start_ts": capture.get("active_wall_start_ts"),
            "end_ts": capture.get("active_wall_end_ts"),
        },
        "source": "caller_declared_capture_active_records",
        "steps": steps,
    }


def write_steps_file(path: str | Path, capture: Mapping[str, Any], *, clock_domain: str = "unix_wall") -> dict[str, Any]:
    document = build_steps_document(capture, clock_domain=clock_domain)
    atomic_write_text(path, json.dumps(document, indent=2, ensure_ascii=False) + "\n", mode=0o600)
    return document


def find_capture_db(capture: Mapping[str, Any]) -> Path | None:
    artifacts = capture.get("artifacts")
    entries = artifacts.get("artifacts") if isinstance(artifacts, Mapping) else None
    if not isinstance(entries, list):
        return None
    candidates = [
        item for item in entries
        if isinstance(item, Mapping) and item.get("kind") == "db"
        and item.get("non_empty") and item.get("path")
    ]
    if not candidates:
        return None
    chosen = max(candidates, key=lambda item: item.get("modified_ns") or 0)
    return Path(str(chosen["path"]))


def _readonly_authorizer(
    action: int, arg1: str | None, arg2: str | None, _db: str | None, _trigger: str | None,
) -> int:
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA and (arg1 or "").lower() == "query_only" and arg2 is None:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _connect_ro(path: Path, timeout_s: float = 2.0) -> sqlite3.Connection:
    conn = open_database(
        path,
        policy=SqlitePolicy(readonly=True, create=False, busy_timeout_ms=max(1, int(timeout_s * 1000))),
        deadline=Deadline.from_timeout(timeout_s, cleanup_grace_s=0.0),
    )
    if conn is None:
        raise CollectorEvidenceError("db_missing", f"kernel DB not found: {path}")
    conn.set_authorizer(_readonly_authorizer)
    return conn


def inspect_kernel_db_clock_range(
    db_path: str | Path, *, busy_timeout_ms: int = 5000,
    active_steps: list[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Read the exported DB's actual TASK timestamp range without guessing."""
    path = Path(db_path)
    if not path.is_file():
        raise CollectorEvidenceError("db_missing", f"kernel DB not found: {path}")
    try:
        connection = _connect_ro(path, timeout_s=busy_timeout_ms / 1000.0)
    except TimeoutError as exc:
        raise CollectorEvidenceError("db_clock_query_timeout", f"TASK timestamp query timed out: {exc}") from exc
    except sqlite3.Error as exc:
        raise CollectorEvidenceError("db_open_failed", f"cannot open kernel DB read-only: {exc}") from exc
    try:
        try:
            row = connection.execute(
                "SELECT MIN(startNs), MAX(endNs), COUNT(*) FROM TASK WHERE endNs > startNs"
            ).fetchone()
            step_observations = []
            for step in active_steps or []:
                start_ns, end_ns = step["wall_start_ns"], step["wall_end_ns"]
                count = connection.execute(
                    "SELECT COUNT(*) FROM TASK WHERE endNs > startNs AND startNs < ? AND endNs > ?",
                    (end_ns, start_ns),
                ).fetchone()[0]
                step_observations.append({
                    "step": step["step"], "start_ns": start_ns, "end_ns": end_ns,
                    "task_overlap_count": int(count),
                })
        except TimeoutError as exc:
            raise CollectorEvidenceError("db_clock_query_timeout", f"TASK timestamp query timed out: {exc}") from exc
        except sqlite3.Error as exc:
            raise CollectorEvidenceError("db_clock_query_failed", f"TASK timestamp query failed: {exc}") from exc
    finally:
        connection.close()
    if not row or row[0] is None or row[1] is None:
        return {
            "schema_version": DB_CLOCK_SCHEMA, "db_path": str(path), "table": "TASK",
            "min_ns": None, "max_ns": None, "row_count": 0,
            "clock_domain": "unknown", "status": "unavailable",
        }
    minimum, maximum, count = int(row[0]), int(row[1]), int(row[2])
    domain = "unix_epoch_ns" if EPOCH_NS_MIN <= minimum <= EPOCH_NS_MAX and EPOCH_NS_MIN <= maximum <= EPOCH_NS_MAX else "unknown_non_epoch_ns"
    return {
        "schema_version": DB_CLOCK_SCHEMA,
        "db_path": str(path),
        "table": "TASK",
        "min_ns": minimum,
        "max_ns": maximum,
        "row_count": count,
        "active_step_observations": step_observations,
        "clock_domain": domain,
        "status": "ok" if domain == "unix_epoch_ns" else "unknown_clock_domain",
    }


def align_capture_to_db(
    capture: Mapping[str, Any], db_clock: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Declare overlap/containment between capture wall bounds and DB timestamps."""
    active_start = capture.get("active_wall_start_ns")
    active_end = capture.get("active_wall_end_ns")
    capture_start = capture.get("capture_wall_start_ns")
    capture_end = capture.get("capture_wall_end_ns")
    base = {
        "schema_version": ALIGNMENT_SCHEMA,
        "capture_clock_domain": "unix_wall",
        "capture_wall_start_ns": capture_start,
        "capture_wall_end_ns": capture_end,
        "active_wall_start_ns": active_start,
        "active_wall_end_ns": active_end,
        "db_clock_domain": None,
        "db_min_ns": None,
        "db_max_ns": None,
        "offset_applied_ns": 0,
        "offset_guessed": False,
        "status": "unavailable",
    }
    if not isinstance(db_clock, Mapping) or db_clock.get("status") != "ok":
        base["reason"] = "kernel DB clock is unavailable or non-epoch"
        return base
    if not all(isinstance(value, int) and not isinstance(value, bool)
               for value in (active_start, active_end, capture_start, capture_end)):
        base["reason"] = "capture wall bounds are incomplete"
        return base
    db_min, db_max = int(db_clock["min_ns"]), int(db_clock["max_ns"])
    base.update({
        "db_clock_domain": db_clock.get("clock_domain"),
        "db_min_ns": db_min,
        "db_max_ns": db_max,
        "db_contains_active": db_min <= active_start and db_max >= active_end,
        "db_contains_total_capture": db_min <= capture_start and db_max >= capture_end,
        "capture_contains_db": capture_start <= db_min and db_max <= capture_end,
        "overlap_total_capture_ns": max(0, min(db_max, capture_end) - max(db_min, capture_start)),
        "overlap_active_ns": max(0, min(db_max, active_end) - max(db_min, active_start)),
    })
    observations = db_clock.get("active_step_observations") or []
    active_records = [row for row in capture.get("step_records", []) if row.get("segment") == "active"]
    observed_windows = [(row["step"], row["start_ns"], row["end_ns"]) for row in observations]
    actual_windows = [(row["step"], row["wall_start_ns"], row["wall_end_ns"]) for row in active_records]
    base["active_step_observations"] = observations
    base["every_active_step_has_device_tasks"] = bool(
        actual_windows and observed_windows == actual_windows
        and all(row["task_overlap_count"] > 0 for row in observations)
    )
    if base["capture_contains_db"] and base["every_active_step_has_device_tasks"]:
        base["status"] = "aligned"
        base["reason"] = "epoch DB is inside capture and has tasks in every caller step; no offset applied"
    elif base["overlap_total_capture_ns"] > 0:
        base["status"] = "partial_overlap"
        base["reason"] = "capture overlaps DB but per-step task or total capture containment evidence is incomplete"
    else:
        base["status"] = "no_overlap"
        base["reason"] = "DB TASK range does not overlap capture wall bounds"
    return base


def verified_capture_windows(capture: Mapping[str, Any], db: str | Path, timeout_s: float) -> list[Window]:
    """Use the recorded step bounds only when TASK rows verify every step on the same clock."""
    try:
        active = _active_records(capture)
        clock = inspect_kernel_db_clock_range(db, busy_timeout_ms=int(timeout_s * 1000), active_steps=active)
        alignment = align_capture_to_db(capture, clock)
    except CollectorEvidenceError as exc:
        raise ProfilerUsageError(f"{exc.code}: {exc}") from exc
    if alignment["status"] != "aligned":
        raise ProfilerUsageError(str(alignment["reason"]))
    return [Window(row["wall_start_ns"], row["wall_end_ns"], step=row["step"],
                   source="framework_capture.step_records") for row in active]


__all__ = [
    "CollectorEvidenceError",
    "align_capture_to_db",
    "build_steps_document",
    "find_capture_db",
    "inspect_kernel_db_clock_range",
    "write_steps_file",
]


def make_text_profiler(
    torch_npu: Any, output_dir: Path, *, aic_metrics: str,
    data_simplification: bool, worker_name: str | None = None,
) -> Any:
    """Build a synchronous torch_npu text export with an explicitly named metric."""
    profiler = torch_npu.profiler
    metric = vars(profiler.AiCMetrics).get(aic_metrics)
    if metric is None or aic_metrics.startswith("_"):
        raise ProfilerUsageError(f"unknown torch_npu AiCMetrics member: {aic_metrics!r}")
    output_dir.mkdir(parents=True, exist_ok=True)
    experimental = profiler._ExperimentalConfig(
        export_type=[profiler.ExportType.Text], profiler_level=profiler.ProfilerLevel.Level1,
        aic_metrics=metric, data_simplification=data_simplification,
    )
    return profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        experimental_config=experimental,
        on_trace_ready=profiler.tensorboard_trace_handler(
            str(output_dir), worker_name=worker_name, analyse_flag=True, async_mode=False,
        ),
    )


def text_profile_output(root: Path) -> Path:
    """Require exactly one complete text export in an isolated profile session."""
    outputs = sorted(path for path in root.rglob("ASCEND_PROFILER_OUTPUT") if path.is_dir()
                     and (path / "kernel_details.csv").is_file()
                     and (path / "trace_view.json").is_file())
    if len(outputs) != 1:
        raise CollectorEvidenceError(
            "text_export_incomplete", f"expected one complete kernel/trace export in {root}, found {len(outputs)}",
        )
    return outputs[0]


def collect_text_profile(
    source: Path, bundle: Path, *, rank: int | None = None,
) -> dict[str, Any]:
    """Copy an export and return the verified, bundle-relative kernel declaration."""
    relative = Path("ASCEND_PROFILER_OUTPUT") if rank is None else Path(f"rank{rank}/ASCEND_PROFILER_OUTPUT")
    target = bundle / relative
    shutil.copytree(source, target)
    kernel = target / "kernel_details.csv"
    result = verify_kernel_csv(kernel, root=bundle)
    if result.errors:
        raise CollectorEvidenceError("kernel_csv_invalid", "; ".join(result.errors))
    return {
        "file": result.relative_path,
        "relative_path": result.relative_path,
        "sha256": result.sha256,
        "row_count": result.row_count,
        "pipe_utilization_present": result.has_pipe_utilization,
    }
