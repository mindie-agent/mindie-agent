# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""In-process torch_npu profiler capture with explicit caller step bounds.

[Role]
Run one real ``torch_npu.profiler`` window in the calling process with
``_ExperimentalConfig(profiler_level=Level1, aic_metrics=PipeUtilization,
export_type=Db)``.  The caller declares global step bounds; the runner derives
the schedule, executes exactly the required model steps, performs one terminal
flush step, then stops and exports under a bounded lifecycle.

[Invariants]
- The schedule is derived only from the caller's ``[start_step, end_step)``:
  ``skip_first=max(0,start-1)``, ``warmup=0 if start==0 else 1``,
  ``active=end-start``, ``wait=0``, ``repeat=1``.  Capture must land exactly
  inside the declared bounds; the inequality is validated before start.
- ``prof.step()`` calls required by the schedule are
  ``skip_first+wait+warmup+active*repeat`` plus one terminal flush.  A plan
  that cannot satisfy this is rejected before any profiler object is created.
- Step identities come from the caller's integer loop.  No step ID is parsed,
  inferred, or guessed from a trace, CSV, or event order.
- torch and torch_npu are imported only when a capture is actually requested.
  Importing this module works on a CPU-only Mac.
- Export is synchronous (``async_mode=False``); its wall time is reported
  against a caller-supplied budget and an external process timeout is the hard
  bound.  Missing DB artifacts are an explicit failure, not success.

[Timeouts & Locks]
No subprocess, network, lock, or sleep.  ``export_budget_s`` is a reporting
budget; the live acceptance driver applies the hard subprocess timeout.

[Side-Effect Policy]
Creates the caller-provided output directory, starts one profiler, and writes
profiler/export artifacts there.  No service, container, image, or workspace
mutation.  The module never imports or initializes torch_npu at import time.
"""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import OpenerDirector, Request

from mindie_agent.contracts.ascend_smi import parse_npu_smi_info
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.net import build_loopback_opener
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import (
    BoundedPipeCapture,
    OwnedProcess,
    ProcessSpec,
    SpawnSpec,
    run_owned,
    spawn_owned,
)

from . import lease_receipt
from .bundle_verify import sha256_file, trace_aicore_frequency_mhz, write_bundle_sha256sums
from .collector_evidence import CollectorEvidenceError, collect_text_profile, text_profile_output

SCHEMA_VERSION = "mindie-framework-capture/1"
PLAN_SCHEMA = "mindie-framework-capture-plan/1"
DEFAULT_EXPORT_BUDGET_S = 600.0
MAX_EXPORT_BUDGET_S = 3600.0
MAX_SCAN_FILES = 20_000
EXPERIMENTAL_CONFIG = {
    "profiler_level": "Level1",
    "aic_metrics": "PipeUtilization",
    "export_type": "Db",
}
ACTIVITIES = ("CPU", "NPU")
ARTIFACT_PATTERNS = {
    "db": "ascend_pytorch_profiler*.db",
    "msprof_db": "msprof_*.db",
    "kernel_details": "kernel_details.csv",
    "trace_view": "trace_view.json",
    "npu_module_mem": "npu_module_mem_*.csv",
    "memory_record": "memory_record*.csv",
}
SUPPORTED_CAPTURE_FRAMEWORKS = ("torch_npu", "vllm", "xllm", "mindie-sd")


class ProfileWindowError(ValueError):
    """A caller-declared window cannot be mapped to a safe schedule."""

    def __init__(self, code: str, message: str, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = dict(details or {})


class FrameworkCaptureUnavailable(RuntimeError):
    """The installed runtime is absent or does not expose the required API."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _integer(value: Any, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ProfileWindowError("invalid_step", f"{field} must be an integer", {field: value})
    return value


def build_xllm_capture_plan(
    start_step: int,
    end_step: int,
    *,
    command: list[str] | tuple[str, ...] | None = None,
    output_dir: str | Path = "./xllm_profile",
) -> dict[str, Any]:
    """Build an xLLM capture plan using USE_MSPTI=1, LLM_MSTX_RANGE, and msprof wrapping."""
    base = build_capture_plan(start_step, end_step, framework="xllm", command=command, output_dir=output_dir)
    return base


def build_capture_plan(
    start_step: int,
    end_step: int,
    *,
    repeat: int = 1,
    framework: str = "torch_npu",
    command: list[str] | tuple[str, ...] | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Map caller bounds to the exact torch_npu or xLLM MSPTI/msprof schedule and prove containment."""
    start_step = _integer(start_step, "start_step")
    end_step = _integer(end_step, "end_step")
    repeat = _integer(repeat, "repeat")
    fw = str(framework or "torch_npu").strip().lower()
    if fw not in SUPPORTED_CAPTURE_FRAMEWORKS:
        raise ProfileWindowError("unsupported_framework", f"unsupported framework {framework!r}", {"framework": framework})
    if start_step < 0:
        raise ProfileWindowError("invalid_step", "start_step must be non-negative", {"start_step": start_step})
    if end_step <= start_step:
        raise ProfileWindowError("empty_window", "end_step must be greater than start_step",
                                 {"start_step": start_step, "end_step": end_step})
    if repeat != 1:
        raise ProfileWindowError("repeat_unsupported",
                                 "explicit step windows require repeat=1", {"repeat": repeat})
    active = end_step - start_step
    skip_first = max(0, start_step - 1)
    warmup = 0 if start_step == 0 else 1
    wait = 0
    capture_start = skip_first + wait + warmup
    capture_end = capture_start + active * repeat
    scheduled_steps = skip_first + wait + warmup + active * repeat
    required_calls = scheduled_steps + 1
    declared_calls = end_step + 1
    inequality = {
        "expression": "skip_first + wait + warmup + active*repeat + terminal_flush",
        "skip_first": skip_first,
        "wait": wait,
        "warmup": warmup,
        "active": active,
        "repeat": repeat,
        "scheduled_steps": scheduled_steps,
        "terminal_flush_calls": 1,
        "required_prof_step_calls": required_calls,
        "declared_model_steps": end_step,
        "declared_prof_step_calls": declared_calls,
        "capture_start_step": capture_start,
        "capture_end_step": capture_end,
        "capture_within_declared": capture_start >= start_step and capture_end <= end_step,
        "capture_matches_declared": capture_start == start_step and capture_end == end_step,
        "calls_match_declared": required_calls == declared_calls,
        "satisfied": (
            capture_start == start_step
            and capture_end == end_step
            and required_calls == declared_calls
        ),
    }
    if not inequality["satisfied"]:
        raise ProfileWindowError("window_crosses_bounds",
                                 "derived schedule escapes the caller-declared window", inequality)
    plan: dict[str, Any] = {
        "schema_version": PLAN_SCHEMA,
        "framework": fw,
        "caller_window": {
            "start_step": start_step,
            "end_step": end_step,
            "end_exclusive": True,
            "step_count": active,
        },
        "schedule": {
            "skip_first": skip_first,
            "wait": wait,
            "warmup": warmup,
            "active": active,
            "repeat": repeat,
        },
        "capture": {
            "start_step": capture_start,
            "end_step": capture_end,
            "captured_step_ids": list(range(capture_start, capture_end)),
            "step_identity_source": "caller_declared_range",
        },
        "inequality": inequality,
        "execution": {
            "model_step_ids": list(range(0, end_step)),
            "terminal_flush_step_id": end_step,
            "terminal_flush_is_model_step": False,
        },
        "experimental_config": dict(EXPERIMENTAL_CONFIG),
        "activities": list(ACTIVITIES),
    }
    if fw == "xllm":
        out_str = str(output_dir or "./xllm_profile")
        app_argv = [str(x) for x in (command or ("xllm",))]
        plan["xllm_capture"] = {
            "profiler_backend": "mspti_msprof",
            "env": {
                "USE_MSPTI": "1",
                "LLM_MSTX_RANGE": f"{start_step}:{end_step}",
            },
            "output_dir": out_str,
            "application_argv": app_argv,
            "msprof_argv": [
                "msprof",
                f"--output={out_str}",
                "--mstx=on",
                "--aic-metrics=PipeUtilization",
                "--sys-hardware-mem=on",
                "--application=" + " ".join(app_argv),
            ],
        }
    return plan


def validate_window_inequality(start_step: int, end_step: int, *, repeat: int = 1) -> dict[str, Any]:
    """Return the checked containment inequality for caller bounds."""
    return build_capture_plan(start_step, end_step, repeat=repeat)["inequality"]


def assert_plan_satisfied(plan: Mapping[str, Any]) -> None:
    inequality = plan.get("inequality") if isinstance(plan, Mapping) else None
    if not isinstance(inequality, Mapping) or not inequality.get("satisfied"):
        raise ProfileWindowError("window_crosses_bounds", "capture plan inequality is not satisfied",
                                 dict(inequality or {}))


class _LimitedWriter(io.TextIOBase):
    def __init__(self, limit: int = 64 * 1024) -> None:
        self.limit = limit
        self.parts: list[str] = []
        self.size = 0
        self.truncated = False

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            text = str(text)
        remaining = self.limit - self.size
        if remaining > 0:
            chunk = text[:remaining]
            self.parts.append(chunk)
            self.size += len(chunk)
        if len(text) > remaining:
            self.truncated = True
        return len(text)

    def getvalue(self) -> str:
        return "".join(self.parts)


def _load_runtime() -> tuple[Any, Any]:
    try:
        import torch  # type: ignore[import-not-found]
        import torch_npu  # type: ignore[import-not-found]
    except ImportError as exc:
        raise FrameworkCaptureUnavailable("torch_npu_missing",
                                          f"torch/torch_npu import failed: {exc}") from exc
    npu = getattr(torch_npu, "npu", None)
    if npu is None:
        raise FrameworkCaptureUnavailable("torch_npu_api_missing", "torch_npu.npu is missing")
    is_available = getattr(npu, "is_available", None)
    if not callable(is_available) or not is_available():
        raise FrameworkCaptureUnavailable("npu_unavailable", "torch_npu.npu.is_available() is false")
    profiler = getattr(torch_npu, "profiler", None)
    if profiler is None:
        raise FrameworkCaptureUnavailable("torch_npu_api_missing", "torch_npu.profiler is missing")
    required = (
        "_ExperimentalConfig", "ProfilerLevel", "AiCMetrics", "ExportType",
        "ProfilerActivity", "profile", "schedule", "tensorboard_trace_handler",
    )
    missing = [name for name in required if not hasattr(profiler, name)]
    for parent, name in (("ProfilerLevel", "Level1"), ("AiCMetrics", "PipeUtilization"),
                         ("ExportType", "Db"), ("ProfilerActivity", "CPU"),
                         ("ProfilerActivity", "NPU")):
        owner = getattr(profiler, parent, None)
        if owner is not None and not hasattr(owner, name):
            missing.append(f"{parent}.{name}")
    if missing:
        raise FrameworkCaptureUnavailable("torch_npu_api_missing",
                                          "torch_npu.profiler is missing: " + ", ".join(missing))
    return torch, torch_npu


def _build_profiler(torch_npu: Any, plan: Mapping[str, Any], output_dir: Path,
                    *, profile_memory: bool, export_events: list[dict[str, Any]]) -> Any:
    profiler = torch_npu.profiler
    experimental = profiler._ExperimentalConfig(
        profiler_level=profiler.ProfilerLevel.Level1,
        aic_metrics=profiler.AiCMetrics.PipeUtilization,
        export_type=profiler.ExportType.Db,
    )
    activity = profiler.ProfilerActivity
    schedule = plan["schedule"]
    export_trace = profiler.tensorboard_trace_handler(
        str(output_dir), analyse_flag=True, async_mode=False
    )

    def measured_export(profile: Any) -> Any:
        # Scheduled capture calls the export handler from step() on the final
        # active step. stop() may therefore do no analysis at all.
        event = {"wall_start_ns": time.time_ns(), "status": "running"}
        started_ns = time.perf_counter_ns()
        try:
            result = export_trace(profile)
            event["status"] = "completed"
            return result
        except TimeoutError:
            raise
        except Exception as exc:
            event.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            event["duration_ms"] = _ms(started_ns, time.perf_counter_ns())
            event["wall_end_ns"] = time.time_ns()
            export_events.append(event)

    return profiler.profile(
        activities=[activity.CPU, activity.NPU],
        record_shapes=False,
        profile_memory=bool(profile_memory),
        with_stack=False,
        experimental_config=experimental,
        schedule=profiler.schedule(
            wait=schedule["wait"],
            warmup=schedule["warmup"],
            active=schedule["active"],
            repeat=schedule["repeat"],
            skip_first=schedule["skip_first"],
        ),
        on_trace_ready=measured_export,
    )


def scan_capture_artifacts(root: str | Path, *, max_files: int = MAX_SCAN_FILES) -> dict[str, Any]:
    """Scan exported artifacts by filename only; no step identity is inferred."""
    base = Path(root)
    if not base.is_dir():
        return {"ok": False, "root": str(base), "artifacts": [], "by_kind": {},
                "error": "output directory does not exist"}
    artifacts: list[dict[str, Any]] = []
    seen = 0
    for directory, _dirs, files in os.walk(base):
        for name in files:
            seen += 1
            if seen > max_files:
                return {"ok": False, "root": str(base), "artifacts": artifacts,
                        "by_kind": {}, "error": f"artifact scan exceeded {max_files} files"}
            path = Path(directory) / name
            kind = next((kind for kind, pattern in ARTIFACT_PATTERNS.items()
                         if path.match(pattern)), None)
            if kind is None:
                continue
            try:
                size = path.stat().st_size
            except TimeoutError:
                raise
            except OSError as exc:
                artifacts.append({"kind": kind, "path": str(path), "size_bytes": None,
                                  "error": str(exc), "relative_path": str(path.relative_to(base))})
                continue
            artifacts.append({
                "kind": kind,
                "path": str(path),
                "relative_path": str(path.relative_to(base)),
                "size_bytes": size,
                "non_empty": size > 0,
                "modified_ns": path.stat().st_mtime_ns,
            })
    by_kind: dict[str, int] = {}
    for item in artifacts:
        by_kind[item["kind"]] = by_kind.get(item["kind"], 0) + 1
    return {"ok": True, "root": str(base), "artifacts": sorted(artifacts, key=lambda item: item["path"]),
            "by_kind": by_kind, "error": None}


def _stats(durations_ns: list[int]) -> dict[str, Any] | None:
    if not durations_ns:
        return None
    values = [value / 1e6 for value in durations_ns]
    return {
        "count": len(values),
        "total_ms": sum(values),
        "min_ms": min(values),
        "max_ms": max(values),
        "mean_ms": sum(values) / len(values),
    }


def _ms(start_ns: int, end_ns: int) -> float:
    return (end_ns - start_ns) / 1e6


def _validate_export_budget(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError("export_budget_s must be a positive number")
    return min(float(value), MAX_EXPORT_BUDGET_S)


def export_budget_exceeded(stop_and_export_ms: float, budget_s: float) -> bool:
    """Compare a millisecond measurement with a second budget explicitly."""
    if isinstance(stop_and_export_ms, bool) or not isinstance(stop_and_export_ms, (int, float)):
        raise ValueError("stop_and_export_ms must be numeric")
    if isinstance(budget_s, bool) or not isinstance(budget_s, (int, float)) or budget_s <= 0:
        raise ValueError("budget_s must be positive")
    return float(stop_and_export_ms) > float(budget_s) * 1000.0


def evaluate_capture_success(
    artifacts: Mapping[str, Any],
    *,
    stop_acknowledged: bool,
    capture_contains_active: bool,
    export_within_budget: bool,
) -> dict[str, Any]:
    """Gate success on a real, non-empty DB export and contained active timing."""
    non_empty = [item for item in artifacts.get("artifacts", []) if item.get("non_empty")]
    db_non_empty = [item for item in non_empty if item.get("kind") in ("db", "msprof_db")]
    requirements = {
        "stop_acknowledged": bool(stop_acknowledged),
        "artifact_scan_ok": bool(artifacts.get("ok")),
        "non_empty_db_present": bool(db_non_empty),
        "capture_contains_active": bool(capture_contains_active),
        "export_within_budget": bool(export_within_budget),
    }
    if not requirements["stop_acknowledged"]:
        return {"status": "failed", "requirements": requirements,
                "error": {"code": "stop_not_acknowledged",
                          "message": "profiler.stop() did not report a completed stop"}}
    if not requirements["artifact_scan_ok"]:
        return {"status": "failed", "requirements": requirements,
                "error": {"code": "artifact_scan_failed", "message": artifacts.get("error")}}
    if not requirements["non_empty_db_present"]:
        return {"status": "missing_db_export", "requirements": requirements,
                "error": {"code": "missing_db_export",
                          "message": "no non-empty ascend_pytorch_profiler*.db artifact found"}}
    if not requirements["capture_contains_active"]:
        return {"status": "failed", "requirements": requirements,
                "error": {"code": "active_window_outside_capture",
                          "message": "active step wall bounds are not contained by the total capture window"}}
    if not requirements["export_within_budget"]:
        return {"status": "export_over_budget", "requirements": requirements,
                "error": {"code": "export_over_budget",
                          "message": "export/analysis exceeded the caller's export budget"}}
    return {"status": "ok", "requirements": requirements, "error": None}


def run_framework_capture(
    step_fn: Callable[[int], Any],
    *,
    start_step: int,
    end_step: int,
    output_dir: str | Path,
    profile_memory: bool = False,
    export_budget_s: float = DEFAULT_EXPORT_BUDGET_S,
    device: int | None = None,
) -> dict[str, Any]:
    """Run one real in-process capture and return a traceable receipt."""
    if not callable(step_fn):
        raise TypeError("step_fn must be callable")
    plan = build_capture_plan(start_step, end_step)
    assert_plan_satisfied(plan)
    budget = _validate_export_budget(export_budget_s)
    if type(profile_memory) is not bool:
        raise ProfileWindowError("invalid_profile_memory", "profile_memory must be a boolean", {})
    from .native_capture import validate_capture_destination

    validate_capture_destination(output_dir)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "failed",
        "clock_domain": "unix_wall",
        "wall_clock": "time.time_ns",
        "monotonic_clock": "time.perf_counter_ns",
        "phase_units": "ms",
        "plan": plan,
        "output_dir": str(root),
        "device": device,
        "phases": {},
        "steps": {},
        "step_records": [],
        "artifacts": None,
        "success_requirements": None,
        "profiler_output": {"stdout": "", "stderr": "", "truncated": False,
                            "error_lines": []},
        "error": None,
        "export_budget_s": budget,
        "export_budget_ms": budget * 1000.0,
    }
    run_wall_start_ns = time.time_ns()
    total_start = time.perf_counter_ns()
    result["run_wall_start_ns"] = run_wall_start_ns
    result["run_wall_start_ts"] = run_wall_start_ns / 1e9
    result["perf_start_ns"] = total_start
    writer = _LimitedWriter()
    profiler = None
    started = False
    terminal_done = False
    capture_wall_start_ns = None
    capture_wall_end_ns = None
    active_wall_start_ns = None
    active_wall_end_ns = None
    export_events: list[dict[str, Any]] = []
    try:
        import_start = time.perf_counter_ns()
        torch_module, torch_npu = _load_runtime()
        result["phases"]["import"] = _ms(import_start, time.perf_counter_ns())
        result["environment"] = {
            "torch_version": getattr(torch_module, "__version__", None),
            "torch_npu_version": getattr(torch_npu, "__version__", None),
            "device": device,
            "profile_memory": bool(profile_memory),
        }
        build_start = time.perf_counter_ns()
        profiler = _build_profiler(torch_npu, plan, root, profile_memory=profile_memory,
                                   export_events=export_events)
        result["phases"]["build"] = _ms(build_start, time.perf_counter_ns())
        capture_wall_start_ns = time.time_ns()
        capture_perf_start_ns = time.perf_counter_ns()
        result["capture_wall_start_ns"] = capture_wall_start_ns
        result["capture_wall_start_ts"] = capture_wall_start_ns / 1e9
        result["capture_perf_start_ns"] = capture_perf_start_ns
        start_start = time.perf_counter_ns()
        with _redirect(writer):
            profiler.start()
        started = True
        result["phases"]["start"] = _ms(start_start, time.perf_counter_ns())
        if getattr(profiler, "stopped", False):
            raise RuntimeError("profiler reported stopped immediately after start()")
        schedule = plan["schedule"]
        skipped_end = schedule["skip_first"]
        warmup_end = skipped_end + schedule["warmup"]
        durations = {"skipped": [], "warmup": [], "active": []}
        step_records: list[dict[str, Any]] = []
        loop_start = time.perf_counter_ns()
        for step in range(0, end_step):
            segment = "skipped" if step < skipped_end else ("warmup" if step < warmup_end else "active")
            wall_start_ns = time.time_ns()
            perf_start_ns = time.perf_counter_ns()
            step_fn(step)
            perf_end_ns = time.perf_counter_ns()
            wall_end_ns = time.time_ns()
            duration_ns = perf_end_ns - perf_start_ns
            durations[segment].append(duration_ns)
            if segment == "active":
                active_wall_start_ns = wall_start_ns if active_wall_start_ns is None else active_wall_start_ns
                active_wall_end_ns = wall_end_ns
            profiler_wall_start_ns = time.time_ns()
            profiler_perf_start_ns = time.perf_counter_ns()
            with _redirect(writer):
                profiler.step()
            profiler_perf_end_ns = time.perf_counter_ns()
            profiler_wall_end_ns = time.time_ns()
            step_records.append({
                "step": step,
                "segment": segment,
                "wall_start_ns": wall_start_ns,
                "wall_end_ns": wall_end_ns,
                "wall_start_ts": wall_start_ns / 1e9,
                "wall_end_ts": wall_end_ns / 1e9,
                "perf_start_ns": perf_start_ns,
                "perf_end_ns": perf_end_ns,
                "duration_ms": duration_ns / 1e6,
                "profiler_step_wall_start_ns": profiler_wall_start_ns,
                "profiler_step_wall_end_ns": profiler_wall_end_ns,
                "profiler_step_perf_start_ns": profiler_perf_start_ns,
                "profiler_step_perf_end_ns": profiler_perf_end_ns,
                "profiler_step_duration_ms": (profiler_perf_end_ns - profiler_perf_start_ns) / 1e6,
                "clock_domain": "unix_wall",
            })
        result["phases"]["loop"] = _ms(loop_start, time.perf_counter_ns())
        result["phases"]["collect"] = result["phases"]["loop"]
        result["phases"]["active"] = sum(durations["active"]) / 1e6
        flush_start = time.perf_counter_ns()
        with _redirect(writer):
            profiler.step()
        terminal_done = True
        result["phases"]["terminal_flush"] = _ms(flush_start, time.perf_counter_ns())
        stop_start = time.perf_counter_ns()
        with _redirect(writer):
            profiler.stop()
        stop_end = time.perf_counter_ns()
        stop_ms = _ms(stop_start, stop_end)
        export_ms = sum(event["duration_ms"] for event in export_events)
        result["phases"]["export_and_analysis"] = export_ms
        result["phases"]["stop_and_export"] = stop_ms
        result["analysis_included_in_export"] = True
        result["analysis_timing"] = {
            "status": "included_in_export_and_analysis",
            "export_and_analysis_ms": export_ms,
            "measurement_source": "synchronous_on_trace_ready_callback",
            "separately_measured": False,
        }
        result["export_events"] = export_events
        result["export_budget_exceeded"] = export_budget_exceeded(export_ms, budget)
        result["stop_acknowledged"] = getattr(profiler, "stopped", None) is True
        capture_wall_end_ns = time.time_ns()
        capture_perf_end_ns = time.perf_counter_ns()
        result["capture_wall_end_ns"] = capture_wall_end_ns
        result["capture_wall_end_ts"] = capture_wall_end_ns / 1e9
        result["capture_perf_end_ns"] = capture_perf_end_ns
        result["phases"]["capture_total"] = _ms(capture_perf_start_ns, capture_perf_end_ns)
        result["active_wall_start_ns"] = active_wall_start_ns
        result["active_wall_end_ns"] = active_wall_end_ns
        result["active_wall_start_ts"] = None if active_wall_start_ns is None else active_wall_start_ns / 1e9
        result["active_wall_end_ts"] = None if active_wall_end_ns is None else active_wall_end_ns / 1e9
        result["capture_contains_active"] = (
            capture_wall_start_ns is not None
            and capture_wall_end_ns is not None
            and active_wall_start_ns is not None
            and active_wall_end_ns is not None
            and capture_wall_start_ns <= active_wall_start_ns
            and active_wall_end_ns <= capture_wall_end_ns
        )
        result["step_records"] = step_records
        result["steps"] = {
            "model_step_calls": end_step,
            "skipped": _stats(durations["skipped"]),
            "warmup": _stats(durations["warmup"]),
            "active": _stats(durations["active"]),
            "active_sample_ms": [value / 1e6 for value in durations["active"]],
            "captured_step_ids": plan["capture"]["captured_step_ids"],
            "terminal_flush_executed": terminal_done,
            "step_identity_source": plan["capture"]["step_identity_source"],
        }
        scan_start = time.perf_counter_ns()
        artifacts = scan_capture_artifacts(root)
        result["phases"]["artifact_scan"] = _ms(scan_start, time.perf_counter_ns())
        result["artifacts"] = artifacts
        if result["error"] is None:
            decision = evaluate_capture_success(
                artifacts,
                stop_acknowledged=bool(result["stop_acknowledged"]),
                capture_contains_active=bool(result["capture_contains_active"]),
                export_within_budget=not bool(result["export_budget_exceeded"]),
            )
            result["success_requirements"] = decision["requirements"]
            result["status"] = decision["status"]
            result["error"] = decision["error"]
    except FrameworkCaptureUnavailable as exc:
        result["error"] = {"code": exc.code, "message": str(exc)}
        result["status"] = "failed"
    except TimeoutError:
        raise
    except Exception as exc:
        result["error"] = {"code": getattr(exc, "code", "capture_failed"),
                           "message": f"{type(exc).__name__}: {exc}"}
        result["status"] = "failed"
    finally:
        if profiler is not None and started and not result["phases"].get("stop_and_export"):
            cleanup_start = time.perf_counter_ns()
            try:
                with _redirect(writer):
                    profiler.stop()
            except TimeoutError:
                raise
            except Exception as exc:
                result["cleanup_error"] = {"code": "cleanup_stop_failed", "message": str(exc)}
            result["phases"]["cleanup_stop"] = _ms(cleanup_start, time.perf_counter_ns())
        if capture_wall_end_ns is None:
            capture_wall_end_ns = time.time_ns()
            result["capture_wall_end_ns"] = capture_wall_end_ns
            result["capture_wall_end_ts"] = capture_wall_end_ns / 1e9
        output = writer.getvalue()
        result["profiler_output"].update({
            "stdout": output,
            "truncated": writer.truncated,
            "error_lines": [line for line in output.splitlines() if "[ERROR]" in line],
        })
        run_total_ms = _ms(total_start, time.perf_counter_ns())
        result["export_events"] = export_events
        result["phases"]["run_total"] = run_total_ms
        result["phases"]["total"] = result["phases"].get("capture_total", run_total_ms)
        result["run_wall_end_ns"] = time.time_ns()
        result["run_wall_end_ts"] = result["run_wall_end_ns"] / 1e9
        result["perf_end_ns"] = time.perf_counter_ns()
    if result["status"] == "ok" and result["profiler_output"]["error_lines"]:
        result["status"] = "degraded"
        result["warning"] = {"code": "profiler_error_output",
                            "message": "profiler wrote error-like lines; artifacts were still produced"}
    return result


class _redirect:
    def __init__(self, writer: _LimitedWriter) -> None:
        self.writer = writer
        self._stdout = None
        self._stderr = None

    def __enter__(self):
        self._stdout, self._stderr = sys.stdout, sys.stderr
        sys.stdout = self.writer
        sys.stderr = self.writer
        return self

    def __exit__(self, *_exc):
        sys.stdout, sys.stderr = self._stdout, self._stderr
        return False


def write_capture_result(path: str | Path, result: Mapping[str, Any]) -> None:
    """Write a capture receipt atomically to the caller's path."""
    atomic_write_text(path, json.dumps(result, indent=2, ensure_ascii=False) + "\n", mode=0o600)


__all__ = [
    "EXPERIMENTAL_CONFIG",
    "FrameworkCaptureUnavailable",
    "ProfileWindowError",
    "SUPPORTED_CAPTURE_FRAMEWORKS",
    "assert_plan_satisfied",
    "build_capture_plan",
    "build_xllm_capture_plan",
    "evaluate_capture_success",
    "export_budget_exceeded",
    "run_framework_capture",
    "validate_window_inequality",
    "scan_capture_artifacts",
    "write_capture_result",
]


SERVING_CAPTURE_MODES = ("full", "full_and_piecewise", "piecewise", "eager")
SERVING_MODE_TO_ACLGRAPH = {
    "full": "FULL_DECODE_ONLY", "full_decode_only": "FULL_DECODE_ONLY",
    "full_and_piecewise": "FULL_AND_PIECEWISE", "piecewise": "PIECEWISE", "eager": "EAGER",
}
_SERVING_LOG_BYTES = 1024 * 1024
_SERVING_STOP_GRACE_S = 5.0
_SMI_BUDGET_S = 45.0

# Runs solely in the serving interpreter. Delay importing either runtime until
# the vLLM-Ascend worker creates its own profiler.
_SERVING_SITECUSTOMIZE = """
import importlib.abc
import importlib.machinery
import os
import sys
from pathlib import Path

TARGET = "vllm_ascend.profiler.torch_npu_profiler"


class CaptureLoader(importlib.abc.Loader):
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        self.loader.exec_module(module)
        wrapper = module.TorchNPUProfilerWrapper
        original_init = wrapper.__init__

        def create(config, trace_name):
            import torch_npu
            from mindie_agent.profiler.capture.collector_evidence import make_text_profiler
            from vllm.distributed import get_tensor_model_parallel_rank

            path = Path(os.environ["MINDIE_SERVING_PROFILE_PTR"]).read_text(encoding="utf-8").strip()
            rank = get_tensor_model_parallel_rank()
            return make_text_profiler(
                torch_npu, Path(path) / f"rank{rank}",
                aic_metrics="PipeUtilization", data_simplification=True, worker_name=trace_name,
            )

        def init(self, config, trace_name):
            # Some vLLM-Ascend releases construct the profiler inline.
            original_init(self, config, trace_name)
            self.profiler = create(config, trace_name)

        if "_create_profiler" in vars(wrapper):
            class CaptureWrapper(wrapper):
                _create_profiler = staticmethod(create)
        else:
            class CaptureWrapper(wrapper):
                __init__ = init
        module.TorchNPUProfilerWrapper = CaptureWrapper


class CaptureFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is not None and spec.loader is not None:
            spec.loader = CaptureLoader(spec.loader)
        return spec


sys.meta_path.insert(0, CaptureFinder())
"""


@dataclass(frozen=True, slots=True)
class ServingModeCellPlan:
    mode: str
    aclgraph_mode: str
    capture_id: str
    model_path: str
    output_dir: str
    tp: int
    batch_size: int
    seq_len: int
    max_tokens: int
    serve_argv: tuple[str, ...]
    compilation_config: str | None


def parse_mode_matrix(raw: str | Sequence[str]) -> tuple[str, ...]:
    modes = []
    for part in raw.split(",") if isinstance(raw, str) else raw:
        if not isinstance(part, str) or part.strip().lower() not in SERVING_MODE_TO_ACLGRAPH:
            raise ProfileWindowError("invalid_mode_matrix", f"unknown serving capture mode {part!r}")
        mode = part.strip().lower()
        modes.append("full" if mode == "full_decode_only" else mode)
    if not modes:
        raise ProfileWindowError("invalid_mode_matrix", "at least one serving capture mode is required")
    return tuple(dict.fromkeys(modes))


def build_serving_mode_matrix_plan(
    modes: str | Sequence[str], *, model_path: str, output_dir: str | Path,
    devices: Sequence[int], tp: int = 1, batch_size: int = 4, seq_len: int = 256,
    max_tokens: int = 64, load_format: str = "auto", port_base: int = 28600, max_model_len: int = 4096,
) -> dict[str, Any]:
    matrix = parse_mode_matrix(modes)
    dies = lease_receipt.parse_phy_id_list(tuple(devices), field_name="devices")
    values = (tp, batch_size, seq_len, max_tokens, port_base, max_model_len)
    if (any(type(value) is not int or value < 1 for value in values) or tp != len(dies)
            or seq_len + max_tokens > max_model_len or port_base + len(matrix) - 1 > 65535
            or not model_path.strip() or not load_format.strip()):
        raise ProfileWindowError("invalid_serving_matrix", "invalid serving model, shapes, ports, or TP device list")
    cells = []
    for index, mode in enumerate(matrix):
        aclgraph_mode = SERVING_MODE_TO_ACLGRAPH[mode]
        capture_id = f"{mode}-tp{tp}-bs{batch_size}-s{seq_len}-t{max_tokens}"
        directory = Path(output_dir).absolute() / capture_id
        compilation = None if mode == "eager" else json.dumps({"cudagraph_mode": aclgraph_mode})
        mode_args = ("--enforce-eager",) if compilation is None else ("--compilation-config", compilation)
        profiler_config = json.dumps({
            "profiler": "torch", "torch_profiler_dir": str(directory / "_scratch" / "profiles"),
            "torch_profiler_with_stack": False, "torch_profiler_with_memory": False,
        }, sort_keys=True)
        cell = ServingModeCellPlan(
            mode, aclgraph_mode, capture_id, model_path, str(directory), tp, batch_size, seq_len, max_tokens,
            ("vllm", "serve", model_path, "--host", "127.0.0.1", "--port", str(port_base + index),
             "--served-model-name", capture_id, "--distributed-executor-backend", "mp",
             "--tensor-parallel-size", str(tp), "--max-model-len", str(max_model_len),
             "--max-num-seqs", str(max(batch_size, 16)), "--gpu-memory-utilization", "0.80",
             "--no-enable-prefix-caching", "--load-format", load_format,
             "--profiler-config", profiler_config, *mode_args),
            compilation,
        )
        cells.append({**asdict(cell), "port": port_base + index})
    return {"schema": "mindie-serving-mode-matrix/1", "devices": list(dies), "modes": list(matrix), "cells": cells}


def _infer_model_quant(model_path: str) -> str | None:
    """Read quantization or base weight dtype from a local HuggingFace config.json."""
    config_file = Path(model_path) / "config.json"
    if not config_file.is_file():
        return None
    try:
        config = json.loads(config_file.read_text(encoding="utf-8-sig"))
    except TimeoutError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ProfileWindowError("serving_model_config_invalid", f"invalid model config {config_file}: {exc}") from exc
    if not isinstance(config, Mapping):
        return None
    qcfg = config.get("quantization_config")
    if isinstance(qcfg, Mapping):
        method = qcfg.get("quant_method") or qcfg.get("quant_type")
        if isinstance(method, str) and method.strip():
            return method.strip().upper()
    raw_dtype = config.get("torch_dtype") or config.get("dtype")
    if not isinstance(raw_dtype, str) and isinstance(config.get("text_config"), Mapping):
        text_cfg = config["text_config"]
        raw_dtype = text_cfg.get("torch_dtype") or text_cfg.get("dtype")
    if isinstance(raw_dtype, str) and raw_dtype.strip():
        mapping = {
            "bfloat16": "BF16", "bf16": "BF16",
            "float16": "FP16", "fp16": "FP16",
            "float32": "FP32", "fp32": "FP32",
        }
        return mapping.get(raw_dtype.strip().lower(), raw_dtype.strip().upper())
    return None


def write_serving_capture_meta(
    bundle_dir: Path, *, capture_id: str, model: str, model_path: str, mode: str,
    aclgraph_mode: str, phase: str, devices: Sequence[int], tp: int, batch_size: int, seq_len: int,
    kernel_csvs: Sequence[Mapping[str, Any]], driver_version: str | None = None,
    cann_version: str | None = None, observed_aicore_freq_mhz: float | None = None,
    precheck_log: str | None = None, release_receipt_path: str | None = None,
    serve_argv: Sequence[str] = (), sku: str | None = None, quant: str | None = None,
    profiled_requests: Sequence[Mapping[str, Any]] | None = None,
    weights_mode: str | None = None,
) -> Path:
    base = bundle_dir.resolve()
    if len(kernel_csvs) != tp:
        raise ProfileWindowError("serving_kernel_csv_count", "serving metadata requires one kernel CSV per rank")
    entries = []
    paths = set()
    for item in kernel_csvs:
        name = next((item[key] for key in ("relative_path", "path", "file") if key in item), None)
        if not isinstance(name, (str, Path)):
            raise ProfileWindowError("serving_kernel_csv_missing", "kernel artifact requires a path")
        path = Path(name)
        absolute = (base / path).resolve()
        relative = absolute.relative_to(base).as_posix()
        if relative in paths:
            raise ProfileWindowError("serving_kernel_csv_duplicate", f"duplicate kernel artifact: {relative}")
        paths.add(relative)
        digest = sha256_file(absolute)
        if "sha256" in item and digest != item["sha256"]:
            raise ProfileWindowError("serving_kernel_csv_checksum", f"checksum mismatch for {relative}")
        entries.append({
            **{key: value for key, value in item.items() if key not in ("path", "file", "relative_path")},
            "file": relative, "relative_path": relative, "sha256": digest,
        })
    meta: dict[str, Any] = {
        "schema_version": "mindie-serving-capture/1", "capture_id": capture_id, "model": model,
        "model_path": model_path, "mode": mode, "execution_mode": mode,
        "features": {"aclgraph_mode": aclgraph_mode}, "phase": phase, "devices": list(devices),
        "tp": tp, "parallel_strategy": {"tp": tp, "dp": 1}, "batch_size": batch_size, "seq_len": seq_len,
        "serve_argv": list(serve_argv), "kernel_csvs": entries, "kernel_details_sha256": entries[0]["sha256"],
        "kernel_details_path": entries[0]["relative_path"], "driver_version": driver_version,
        "cann_version": cann_version, "precheck_log": precheck_log, "release_receipt_path": release_receipt_path,
        "aic_metrics": "PipeUtilization",
    }
    if sku is not None:
        meta["sku"] = sku
        meta["hardware_sku"] = sku
    if quant is not None:
        meta["quant"] = quant
    if weights_mode is not None:
        meta["weights_mode"] = weights_mode
    if profiled_requests:
        meta["profiled_requests"] = [dict(row) for row in profiled_requests]
    if observed_aicore_freq_mhz is not None:
        meta["observed_aicore_freq_mhz"] = observed_aicore_freq_mhz
    path = base / "capture_meta.json"
    write_capture_result(path, meta)
    write_bundle_sha256sums(base)
    return path


def _serving_http(
    opener: OpenerDirector, url: str, endpoint: str, deadline: Deadline,
    payload: Mapping[str, Any] | None = None,
) -> Any:
    remaining = deadline.remaining_s()
    if not remaining:
        raise TimeoutError(f"serving capture exceeded its deadline at {endpoint}")
    body = json.dumps(payload).encode() if payload is not None else None
    request = Request(url + endpoint, data=body, headers={"Content-Type": "application/json"})
    with opener.open(request, timeout=remaining) as response:
        raw = response.read(_SERVING_LOG_BYTES + 1)
    if len(raw) > _SERVING_LOG_BYTES:
        raise ProfileWindowError("serving_response_too_large", f"response exceeded limit at {endpoint}")
    return json.loads(raw) if raw.strip() else None


def _wait_serving_ready(
    proc: OwnedProcess, opener: OpenerDirector, url: str, capture_id: str, deadline: Deadline,
) -> None:
    last_error = "model is absent"
    while deadline.remaining_s() > 0:
        code = proc.poll()
        if code is not None:
            raise FrameworkCaptureUnavailable("serve_exited", f"vLLM exited before readiness ({code})")
        try:
            probe = deadline.tighter(Deadline.from_timeout(2.0))
            doc = _serving_http(opener, url, "/v1/models", probe)
            if any(item["id"] == capture_id for item in doc["data"]):
                return
        except (URLError, TimeoutError, KeyError, TypeError, ValueError) as exc:
            last_error = str(exc)
        time.sleep(min(0.5, deadline.remaining_s()))
    raise TimeoutError(f"vLLM readiness deadline for {capture_id}: {last_error}")


def _analyse_serving_session() -> None:
    import torch_npu

    torch_npu.profiler.profiler.analyse(sys.argv[1])


def _serve_one_cell(
    cell: Mapping[str, Any], out_dir: Path, devices: tuple[int, ...],
    ready_timeout_s: float, capture_timeout_s: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    port = int(cell["port"])
    with socket.socket() as check:
        check.bind(("127.0.0.1", port))
    capture_id = cell["capture_id"]
    profiled_requests: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix=".serve-", dir=out_dir) as scratch:
        work = Path(scratch)
        prof = work / "profiles"
        pointer = work / "profile-out"
        atomic_write_text(pointer, str(prof))
        atomic_write_text(work / "sitecustomize.py", _SERVING_SITECUSTOMIZE)
        pythonpath = [scratch, str(Path(__file__).resolve().parents[3])]
        inherited = os.environ.get("PYTHONPATH")
        if inherited:
            pythonpath.append(inherited)
        from mindie_agent.profiler.bench.operators_common import discover_custom_op_env_overrides

        custom_env = discover_custom_op_env_overrides()
        env = (
            *custom_env.items(),
            ("PYTHONPATH", os.pathsep.join(pythonpath)),
            ("MINDIE_SERVING_PROFILE_PTR", str(pointer)),
            ("ASCEND_RT_VISIBLE_DEVICES", ",".join(map(str, devices))),
            ("VLLM_SERVER_DEV_MODE", "1"),
            ("VLLM_NO_USAGE_STATS", "1"),
            ("HF_HUB_OFFLINE", "1"),
            ("TRANSFORMERS_OFFLINE", "1"),
            ("VLLM_HOST_IP", "127.0.0.1"),
            ("HCCL_IF_IP", "127.0.0.1"),
            ("HCCL_SOCKET_IFNAME", "lo"),
            ("GLOO_SOCKET_IFNAME", "lo"),
        )
        proc = spawn_owned(SpawnSpec(
            argv=tuple(cell["serve_argv"]), env_overrides=env, stdin_pipe=False,
            start_new_session=True, bypass_proxy_loopback=True,
        ))
        streams = [(name, BoundedPipeCapture(), stream) for name, stream in
                   (("stdout", proc.stdout), ("stderr", proc.stderr))]
        readers = [
            threading.Thread(target=capture.drain_stream, args=(stream, _SERVING_LOG_BYTES), daemon=True)
            for _, capture, stream in streams
        ]
        try:
            for reader in readers:
                reader.start()
            url = f"http://127.0.0.1:{port}"
            opener = build_loopback_opener()
            _wait_serving_ready(proc, opener, url, capture_id, Deadline.from_timeout(ready_timeout_s))
            deadline = Deadline.from_timeout(capture_timeout_s)
            prompt = [100 + index % 300 for index in range(cell["seq_len"])]
            request = {"model": capture_id, "prompt": prompt, "temperature": 0, "ignore_eos": True}
            _serving_http(opener, url, "/v1/completions", deadline,
                          {**request, "max_tokens": min(cell["max_tokens"], 4)})
            _serving_http(opener, url, "/start_profile", deadline, {})
            try:
                prompts = [[100 + (index + row) % 300 for index in range(cell["seq_len"])]
                           for row in range(cell["batch_size"])]
                result = _serving_http(opener, url, "/v1/completions", deadline, {
                    **request, "prompt": prompts, "max_tokens": cell["max_tokens"],
                })
                if len(result["choices"]) != cell["batch_size"]:
                    raise ProfileWindowError("serving_decode_incomplete", "vLLM did not finish every decode request")
                profiled_requests = [
                    {"usage": {"prompt_tokens": int(cell["seq_len"]), "completion_tokens": int(cell["max_tokens"])}}
                    for _ in result["choices"]
                ]
            finally:
                capture_error = sys.exc_info()[1]
                try:
                    _serving_http(opener, url, "/stop_profile", deadline, {})
                except TimeoutError:
                    raise
                except (URLError, ValueError) as stop_error:
                    if capture_error is None:
                        raise
                    # The process is terminated below even if the stop endpoint fails.
                    atomic_write_text(out_dir / "serve_stop_failure.log", str(stop_error) + "\n")
        finally:
            try:
                proc.terminate_tree(grace_s=_SERVING_STOP_GRACE_S)
            finally:
                try:
                    for (name, capture, _), reader in zip(streams, readers, strict=True):
                        if reader.ident is not None:
                            reader.join(timeout=1.0)
                        raw, truncated = capture.finalize(None)
                        suffix = "\n[server log truncated]\n" if truncated else ""
                        atomic_write_text(out_dir / f"serve_{name}.log", raw.decode("utf-8", errors="replace") + suffix)
                finally:
                    proc.close()
                    shutil.rmtree(out_dir / "_scratch", ignore_errors=True)
        artifacts = []
        for rank in range(cell["tp"]):
            rank_root = prof / f"rank{rank}"
            try:
                source = text_profile_output(rank_root)
            except CollectorEvidenceError as exc:
                raw_sessions = sorted(rank_root.glob("*_ascend_pt"))
                if len(raw_sessions) != 1:
                    raise
                result = run_owned(ProcessSpec(
                    argv=(sys.executable, "-c",
                          "from mindie_agent.profiler.capture.framework_capture import _analyse_serving_session; "
                          "_analyse_serving_session()",
                          str(raw_sessions[0])),
                    deadline=Deadline.from_timeout(capture_timeout_s),
                ))
                if result.exit_code != 0 or result.timed_out:
                    raise FrameworkCaptureUnavailable(
                        "serving_analysis_failed", result.stderr.decode("utf-8", errors="replace"),
                    ) from exc
                source = text_profile_output(rank_root)
            artifact = collect_text_profile(source, out_dir, rank=rank)
            if not artifact["pipe_utilization_present"]:
                raise FrameworkCaptureUnavailable("serving_pmu_missing", f"rank {rank} has no PipeUtilization values")
            artifacts.append({
                **artifact, "rank": rank, "physical_device_id": devices[rank],
                "physical_device_ids": [devices[rank]],
            })
        return artifacts, profiled_requests


def run_serving_mode_matrix(
    modes: str | Sequence[str], *, model_path: str, output_dir: str | Path, devices: Sequence[int],
    tp: int = 1, batch_size: int = 4, seq_len: int = 256, max_tokens: int = 64,
    load_format: str = "auto", require_idle_dies: bool = False, emit_release_receipt: bool = False,
    ready_timeout_s: float = 300.0, capture_timeout_s: float = 120.0,
    dry_run: bool = False, port_base: int = 28600,
) -> dict[str, Any]:
    plan = build_serving_mode_matrix_plan(
        modes, model_path=model_path, output_dir=output_dir, devices=devices, tp=tp,
        batch_size=batch_size, seq_len=seq_len, max_tokens=max_tokens, load_format=load_format, port_base=port_base,
    )
    if dry_run:
        return plan
    if any(not math.isfinite(timeout) or timeout <= 0 for timeout in (ready_timeout_s, capture_timeout_s)):
        raise ProfileWindowError("invalid_serving_timeout", "serving deadlines must be finite and positive")
    from mindie_agent.profiler.bench.env_fingerprint import probe_cann_version, probe_driver_version

    root = Path(output_dir).absolute()
    root.mkdir(parents=True, exist_ok=True)
    dies = tuple(plan["devices"])
    completed = []
    failures = []
    try:
        for cell in plan["cells"]:
            bundle = Path(cell["output_dir"])
            bundle.mkdir()
            precheck = None
            if require_idle_dies:
                precheck = lease_receipt.verify_idle_dies(
                    dies, Deadline.from_timeout(_SMI_BUDGET_S),
                    precheck_output=bundle / "npu_smi_precheck.txt",
                    receipt_output=bundle / "npu_smi_precheck_receipt.json",
                )
            try:
                kernels, profiled_requests = _serve_one_cell(cell, bundle, dies, ready_timeout_s, capture_timeout_s)
            except TimeoutError:
                raise
            except (FrameworkCaptureUnavailable, ProfileWindowError, CollectorEvidenceError, OSError) as exc:
                failure = {"capture_id": cell["capture_id"], "status": "failed",
                           "error": f"{type(exc).__name__}: {exc}", "output_dir": str(bundle)}
                write_capture_result(bundle / "capture_failure.json", failure)
                failures.append(failure)
                continue
            frequency = trace_aicore_frequency_mhz(
                (bundle / kernels[0]["relative_path"]).with_name("trace_view.json")
            )
            observed_sku: str | None = None
            if precheck is not None:
                info = parse_npu_smi_info((bundle / "npu_smi_precheck.txt").read_text(encoding="utf-8"))
                pairs = {(die.npu_id, die.chip_id) for die in precheck.dies}
                observed_sku = next(
                    (row.soc_name for row in info.devices if (row.npu_id, row.chip_id) in pairs and row.soc_name),
                    None,
                )
            meta = write_serving_capture_meta(
                bundle, capture_id=cell["capture_id"], model=Path(model_path).name, model_path=model_path,
                mode=cell["mode"], aclgraph_mode=cell["aclgraph_mode"], phase="decode", devices=dies,
                tp=tp, batch_size=batch_size, seq_len=seq_len, kernel_csvs=kernels,
                driver_version=precheck.driver_version if precheck is not None else probe_driver_version(),
                cann_version=probe_cann_version()["cann_version"], observed_aicore_freq_mhz=frequency,
                precheck_log="npu_smi_precheck.txt" if precheck is not None else None,
                serve_argv=cell["serve_argv"], sku=observed_sku, quant=_infer_model_quant(model_path),
                profiled_requests=profiled_requests,
                weights_mode="dummy" if load_format == "dummy" else "real",
            )
            completed.append(str(meta))
    finally:
        if emit_release_receipt:
            release_path = root / "npu_smi_release_receipt.json"
            raw_path = root / "npu_smi_after.txt"
            lease_receipt.emit_release_receipt(
                dies, Deadline.from_timeout(_SMI_BUDGET_S),
                output_path=release_path, raw_output_path=raw_path,
            )
            for name in completed:
                meta_path = Path(name)
                bundle = meta_path.parent
                for artifact_path in (release_path, raw_path):
                    atomic_write_text(bundle / artifact_path.name, artifact_path.read_text(encoding="utf-8"))
                metadata = json.loads(meta_path.read_text(encoding="utf-8"))
                metadata["release_receipt_path"] = release_path.name
                write_capture_result(meta_path, metadata)
                write_bundle_sha256sums(bundle)
    status = ("partial" if completed else "failed") if failures else "ok"
    return {**plan, "status": status, "capture_meta_paths": completed, "failed_cells": failures,
            "release_receipt_path": str(root / "npu_smi_release_receipt.json") if emit_release_receipt else None}


__all__ += [
    "SERVING_CAPTURE_MODES", "SERVING_MODE_TO_ACLGRAPH", "ServingModeCellPlan",
    "build_serving_mode_matrix_plan", "parse_mode_matrix", "run_serving_mode_matrix", "write_serving_capture_meta",
]
