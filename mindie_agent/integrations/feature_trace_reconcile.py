# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read a single explicit device window and compare it with a structural design."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from mindie_agent.contracts.feature_trace import FeatureTraceReport, TraceSource, TraceWindow
from mindie_agent.contracts.reconciliation import (
    ObservedKernelRecord,
    ObservedStepAccounting,
    ObservedStepBundle,
)


def _window(
    path: Path, window: TraceWindow
) -> tuple[tuple[ObservedKernelRecord, ...], TraceSource]:
    from mindie_agent.profiler.reconcile.classify import union_ns
    from mindie_agent.profiler.reconcile.ingest import capture_device_rows, read_kernel_details

    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    raw = read_kernel_details(path, rank_csvs=())
    chosen = tuple(row for row in raw if window.includes(row))
    if not chosen:
        raise ValueError("no profiler events in the explicit window")
    if len({row.device_id for row in chosen}) != 1:
        raise ValueError("select exactly one device_id")
    if window.unit == "rows" and window.stop > len(raw):
        raise ValueError("source row window exceeds kernel_details.csv")
    if window.unit == "steps":
        ids = {int(row.step.step_id) for row in chosen if row.step}
        if len(ids) != window.stop - window.start:
            raise ValueError("incomplete range of native step IDs")
    if any(
        row.step and row.step.phase in ("decode", "prefill") and row.step.phase != window.phase
        for row in chosen
    ):
        raise ValueError("trace window phase conflicts with profiler step metadata")
    if window.scope != "excerpt" and (
        len({r.capture_window_id for r in chosen if r.capture_window_id}) > 1
        or any(r.step and (r.step.phase == "mixed" or not r.step.complete) for r in chosen)
    ):
        raise ValueError("mixed or incomplete capture needs an excerpt")
    spans = [x.interval_ns for x in chosen]
    wall = max(r for _, r in spans) - min(left for left, _ in spans)
    busy = union_ns(spans)
    compute = union_ns([x.interval_ns for x in chosen if x.collective_kind is None])
    activity = sum(right - left for left, right in spans)
    # This adapter accepts the profiler's microsecond accounting. Downstream
    # arithmetic always uses its original integer nanosecond intervals.
    accounting = ObservedStepAccounting(
        wall / 1000, busy / 1000, activity / 1000, (busy - compute) / 1000, (wall - busy) / 1000
    )
    bundle = ObservedStepBundle(
        path.name, digest, "subgraph", window.rank, None, chosen, accounting
    )
    device, records = capture_device_rows(bundle)
    events = tuple(x for x in device if x.core_type != "LAUNCH" and x.interval_ns[1] > x.start_ns)
    if not events:
        raise ValueError("no positive device kernels in the requested window")
    if (
        window.unit == "steps"
        and len({r.step.step_id for r in events if r.step}) != window.stop - window.start
    ):
        raise ValueError("a selected step has no device work")
    if window.scope != "excerpt" and any(record.join_status == "ambiguous" for record in records):
        raise ValueError("ambiguous HCCL wrappers require an excerpt")
    return events, {
        "file": path.name,
        "sha256": digest,
        "window": asdict(window),
        "device_id": chosen[0].device_id,
        "selected_rows": len(chosen),
        "normalized_device_rows": len(events),
        "removed_or_tagged": [
            {"kind": x.record_kind, "name": x.op_or_event_name, "status": x.join_status}
            for x in records
        ],
    }


def reconcile_feature_trace(
    path: Path, request: Mapping[str, object], window: TraceWindow, *, plan_id: int = 0
) -> FeatureTraceReport:
    """Use the profiler's CSV, HCCL wrapper and launch normalization without engine coupling."""
    from mindie_agent.feature_design.api import calibration_workorders, solve_envelope
    from mindie_agent.feature_design.reconciliation import reconcile_events

    rows, source = _window(path, window)
    design = solve_envelope(dict(request))
    bounds = (
        (window.start, window.stop)
        if window.unit == "time_ns"
        else (min(r.start_ns for r in rows), max(r.interval_ns[1] for r in rows))
    )
    result = reconcile_events(
        design,
        plan_id,
        rows,
        source,
        window.phase,
        window.scope,
        window.layer_start,
        window.layer_stop,
        bounds,
    )
    return {**result, "calibration": calibration_workorders([result])}


def verify_feature_trace(
    path: Path,
    request: Mapping[str, object],
    window: TraceWindow,
    report: Mapping[str, object],
    *,
    plan_id: int = 0,
    lean: str = "lean",
    timeout: int = 900,
) -> str:
    """Re-read the named capture and request before checking the portable arithmetic proof."""
    from mindie_agent.feature_design.api import verify_with_lean

    actual = reconcile_feature_trace(path, request, window, plan_id=plan_id)
    if actual != report:
        raise ValueError("capture, input request or reconciliation differs from its replay")
    return verify_with_lean(report, lean=lean, timeout=timeout)
