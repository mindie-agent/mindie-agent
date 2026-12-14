# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CANN 9.x framework-agnostic steady-state NPU profiling collector.

[Role]
  Orchestrate fast-mode (MSPTI in-memory kernel/HCCL/comm summary, zero ``msprof``)
  and deep-mode (windowed ``aclprofStart``/``aclprofStop`` + bounded ``msprof`` export
  + ``analyze_profile`` summary) captures in both Launch Mode and Attach Mode over
  the ``/dev/shm`` multi-worker control plane.

[Invariants]
  * Enforces ``outer_timeout_s >= warmup_timeout_s + capture_timeout_s +
    export_timeout_s + cleanup_grace_s`` (Principle 10).
  * Distinguishes ``completed`` and ``failed`` honestly; incomplete capture
    windows fail the run, while ``transient_contaminated`` is audited
    post-capture from measured window invariants (L3 gate).
  * Never imports ``torch_npu`` or creates NPU device contexts in the controller.

[Timeouts & Locks]
  Bounded polling loop (10 ms cadence) over ``CaptureShmSession`` with background
  pipe draining; subprocess calls always re-raise ``TimeoutError`` before ``OSError``.

[Side-Effect Policy]
  Writes per-generation outputs under ``output_dir/gen_<N>`` and optional
  ``output`` JSON via atomic ``os.replace``.  Cleans up launch ``/dev/shm`` files.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shlex
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path

from mindie_agent.contracts.ascend_identity import normalize_soc_name
from mindie_agent.contracts.ascend_smi import parse_npu_smi_info
from mindie_agent.core.io import atomic_write_text, safe_read_bounded
from mindie_agent.core.outcome import Deadline, PreconditionError, TimeoutBudgetError
from mindie_agent.core.process import (
    OwnedProcess,
    ProcessOutcome,
    ProcessSpec,
    SpawnSpec,
    run_owned,
    spawn_owned,
)
from mindie_agent.profiler.analyze.classify import EVENT_BLOCKS, classify_event
from mindie_agent.profiler.analyze.report import write_report
from mindie_agent.profiler.analyze.segment import discover_rank_sources
from mindie_agent.profiler.sources import _dfx_trace
from mindie_agent.profiler.sources._host_exec import which_native
from mindie_agent.profiler.sources.events import (
    ProfilerError,
    ProfilerLockTimeoutError,
    ProfilerSchemaError,
    ProfilerUsageError,
)

from .cann_abi import (
    SHIM_CACHE_MAX_ENTRIES,
    Cann9Installation,
    ShimBuildTimeoutError,
    build_cann_runtime_env,
    capability_matrix,
    discover_cann9,
    ensure_capture_shim_binary,
    require_linux_capture,
    resolve_msprof,
    validate_shim_lru_max,
)
from .lease_receipt import observe_capture_dies, validate_capture_lease, validate_capture_mask
from .native_capture_shm import (
    AICORE_METRICS_MAP,
    DEFAULT_GEAR2_PROF_MASK,
    GEAR_DEEP_ACLPROF,
    GEAR_FAST_MSPTI,
    GEAR_L0_MSPTI,
    MINDIE_MAX_WINDOW_STEPS,
    MODE_AUTONOMOUS,
    MODE_COORDINATED,
    PHASE_ARMED,
    PHASE_STANDBY,
    PHASE_START_NOW,
    PHASE_STOP_NOW,
    WORKER_CAPTURING,
    WORKER_DONE,
    WORKER_ERROR,
    WORKER_GATE_READY,
    CaptureShmSession,
    PipeTailDrainer,
    audit_worker_steady_state,
    resolve_shm_backing_path,
    validate_session_id,
)
from .worker_summary import validate_worker_summary, worker_counter

_LOGGER = logging.getLogger(__name__)

CAPTURE_SCHEMA = "mindie-native-capture/1"
_FATAL_NOTE_PREFIXES = (
    "warmup_timeout", "capture_timeout", "process_drain_timeout", "worker_error",
    "incomplete_capture_window", "incomplete_worker_count", "msprof", "analyze_profile",
    "gear2_", "mspti_operator_table_overflow", "mspti_interval_overflow",
    "mspti_records_dropped:", "worker_slot_exhausted:",
    "empty_mspti_capture_window", "worker_json", "target_command_nonzero", "no_npu_workers",
)


def _ns_to_ms(value: int | float | None) -> float | None:
    return None if value is None else round(float(value) / 1_000_000.0, 6)


def _ns_to_us(value: int | float | None) -> float | None:
    return None if value is None else round(float(value) / 1_000.0, 4)


def _resolve_gear(gear: str) -> int:
    folded = (gear or "").strip().lower()
    if folded == "l0":
        return GEAR_L0_MSPTI
    if folded in {"fast", "l1", "gear1", "mspti"}:
        return GEAR_FAST_MSPTI
    if folded in {"deep", "l2", "gear2", "aclprof"}:
        return GEAR_DEEP_ACLPROF
    raise ProfilerUsageError(
        f"unsupported capture gear {gear!r}; choose l0, l1, l2, fast, or deep"
    )


def _resolve_aicore_metrics(metrics: str) -> int:
    key = (metrics or "pipe_utilization").strip().lower()
    if key not in AICORE_METRICS_MAP:
        choices = ", ".join(sorted(AICORE_METRICS_MAP))
        raise ProfilerUsageError(
            f"unsupported aicore_metrics {metrics!r}; choose from {choices}"
        )
    return AICORE_METRICS_MAP[key]


class CaptureTimeoutBudgetError(TimeoutBudgetError, ProfilerUsageError):
    """A timeout budget violation reported as a usage error by the profiler CLI."""


def validate_capture_timeouts(
    *,
    gear: str,
    warmup_timeout_s: float,
    capture_timeout_s: float,
    export_timeout_s: float,
    cleanup_grace_s: float,
    outer_timeout_s: float | None,
    reserve_fast_export: bool = False,
) -> tuple[float, float]:
    """Return the outer and effective export budgets for the selected gear.

    The warmup budget covers workload startup and worker readiness, including
    workers that load model weights after a standby session is armed.
    """
    gear_code = _resolve_gear(gear)
    for name, val in (
        ("warmup_timeout_s", warmup_timeout_s),
        ("capture_timeout_s", capture_timeout_s),
        ("export_timeout_s", export_timeout_s),
        ("cleanup_grace_s", cleanup_grace_s),
    ):
        if not math.isfinite(val) or val < 0:
            raise CaptureTimeoutBudgetError(f"{name} must be finite and >= 0, got {val}")
    if warmup_timeout_s <= 0 or capture_timeout_s <= 0:
        raise CaptureTimeoutBudgetError("warmup and capture timeout budgets must be positive")
    if gear_code == GEAR_DEEP_ACLPROF:
        if export_timeout_s <= 0:
            raise CaptureTimeoutBudgetError("the deep capture export budget must be positive")
    elif not reserve_fast_export:
        export_timeout_s = 0.0
    required_outer = (
        warmup_timeout_s + capture_timeout_s + export_timeout_s + cleanup_grace_s
    )
    if not math.isfinite(required_outer) or required_outer <= 0:
        raise CaptureTimeoutBudgetError("total capture timeout budget must be > 0")
    if outer_timeout_s is None:
        return required_outer, export_timeout_s
    if not math.isfinite(outer_timeout_s) or outer_timeout_s < required_outer:
        raise CaptureTimeoutBudgetError(
            f"outer_timeout_s ({outer_timeout_s}s) violates Principle 10: must be >= "
            f"warmup_timeout_s ({warmup_timeout_s}s) + capture_timeout_s ({capture_timeout_s}s) "
            f"+ export_timeout_s ({export_timeout_s}s) + cleanup_grace_s ({cleanup_grace_s}s) "
            f"= {required_outer}s"
        )
    return outer_timeout_s, export_timeout_s


def validate_capture_destination(directory: str | os.PathLike[str] | None) -> None:
    if directory is None:
        return
    target = Path(directory).expanduser()
    for path in (target, *target.parents):
        if path.exists() or path.is_symlink():
            if not path.is_dir():
                raise ProfilerUsageError(f"capture destination is not a directory: {path}")
            if not os.access(path, os.W_OK | os.X_OK):
                raise ProfilerUsageError(f"capture destination is not writable: {path}")
            return


def capture_preflight(
    *,
    command: Sequence[str] | None,
    session_id: str | None,
    output_dir: str | os.PathLike[str] | None,
    gear: str,
    cann_root: str | os.PathLike[str] | None,
    expected_workers: int,
    steps: Sequence[int],
    max_cv_pct: float,
    min_step_interval_us: float,
    lock_timeout_s: float | None,
    warmup_timeout_s: float,
    capture_timeout_s: float,
    export_timeout_s: float,
    cleanup_grace_s: float,
    outer_timeout_s: float | None,
    env: Mapping[str, str] | None = None,
    local: bool = True,
    plan_backend: bool = False,
    reserve_fast_export: bool = False,
) -> tuple[float, float]:
    if command and session_id is not None:
        raise ProfilerUsageError("a capture session cannot be combined with a launch command")
    if session_id is not None:
        if session_id != session_id.strip():
            raise ProfilerUsageError("invalid capture session_id")
        validate_session_id(session_id)
    if not 1 <= expected_workers <= 32:
        raise ProfilerUsageError("expected_workers must be in 1..32")
    if any(step < 1 for step in steps):
        raise ProfilerUsageError("capture step counts and limits must be positive")
    if len(steps) >= 2 and steps[1] > MINDIE_MAX_WINDOW_STEPS:
        raise ProfilerUsageError(
            f"steady_window_steps must be in 1..{MINDIE_MAX_WINDOW_STEPS}, got {steps[1]}"
        )
    if not 0 < max_cv_pct < 100:
        raise ProfilerUsageError("max_cv_pct must be finite and in (0, 100)")
    if expected_workers >= 2 and max_cv_pct > 15.0:
        raise ProfilerUsageError("max_cv_pct must be <= 15.0 for multi-worker capture")
    if not math.isfinite(min_step_interval_us) or min_step_interval_us < 0:
        raise ProfilerUsageError("min_step_interval_us must be finite and nonnegative")
    if lock_timeout_s is not None and (not math.isfinite(lock_timeout_s) or lock_timeout_s < 0):
        raise ProfilerUsageError("lock_timeout_s must be finite and nonnegative")
    if local:
        validate_capture_destination(output_dir)
        if command and which_native(command[0], path=(env or {}).get("PATH")) is None:
            raise ProfilerUsageError(f"capture executable is unavailable: {command[0]!r}")
        install = discover_cann9(cann_root) if cann_root is not None else None
        if command and plan_backend:
            if install is None:
                try:
                    install = discover_cann9()
                except ProfilerUsageError as exc:
                    if resolve_msprof(None) is None:
                        _LOGGER.debug("CANN discovery deferred: %s", exc)
                    else:
                        gear = "deep"
            if (install is not None and (install.major_version, install.minor_version) < (9, 2)
                    and resolve_msprof(install, allow_host_msprof=cann_root is None) is not None):
                gear = "deep"
    budgets = validate_capture_timeouts(
        gear=gear, warmup_timeout_s=warmup_timeout_s, capture_timeout_s=capture_timeout_s,
        export_timeout_s=export_timeout_s, cleanup_grace_s=cleanup_grace_s,
        outer_timeout_s=outer_timeout_s,
        reserve_fast_export=reserve_fast_export,
    )
    validate_capture_mask(env, expected_workers, planning=plan_backend)
    return budgets


def build_preload_env(
    install: Cann9Installation,
    shim_so: Path,
    shm_path: Path,
    *,
    gear_code: int,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build runtime environment with CANN 9.x paths and absolute preload libraries."""

    env = build_cann_runtime_env(install, base_env=base_env)
    abs_shim = str(Path(shim_so).expanduser().resolve())
    abs_shm = str(Path(shm_path).expanduser().resolve())
    abs_acl = str(Path(install.libascendcl_so).expanduser().resolve())
    preload_items: list[str] = []
    if gear_code != GEAR_DEEP_ACLPROF:
        abs_mspti = str(Path(install.libmspti_so).expanduser().resolve())
        preload_items.append(abs_mspti)
        env["MINDIE_CAPTURE_LIBMSPTI"] = abs_mspti
    preload_items.append(abs_shim)
    existing_preload = (env.get("LD_PRELOAD") or "").strip()
    if existing_preload:
        for item in existing_preload.split(":"):
            if item and item not in preload_items:
                preload_items.append(item)
    env["LD_PRELOAD"] = ":".join(preload_items)
    env["MINDIE_CAPTURE_SHM_PATH"] = abs_shm
    env["MINDIE_CAPTURE_LIBASCENDCL"] = abs_acl
    return env


def _abi_diagnostics(capability: Mapping[str, object], gear: str) -> str:
    return (
        f"gear={gear}, version={capability.get('cann_version')}, "
        f"probe_reason={capability.get('probe_reason')}, "
        f"missing_paths={capability.get('missing_paths')}, "
        f"probe_error={capability.get('probe_error')}, "
        f"probe_timed_out={capability.get('probe_timed_out')}, "
        f"probe_exit_code={capability.get('probe_exit_code')}, "
        f"probe_stderr={capability.get('probe_stderr')}"
    )


def prepare_standby_session(
    session_id: str,
    *,
    output_dir: str | os.PathLike[str],
    gear: str = "fast",
    cann_root: str | os.PathLike[str] | None = None,
    shm_dir: str | os.PathLike[str] | None = None,
    cache_root: str | os.PathLike[str] | None = None,
    shim_lru_max: int = SHIM_CACHE_MAX_ENTRIES,
    lock_timeout_s: float | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Create persistent STANDBY SHM before launching any server workers.

    Worker readiness is governed by capture_profile's warmup_timeout_s when
    the session is armed for capture.
    """

    require_linux_capture()
    validate_shim_lru_max(shim_lru_max)
    clean_id = validate_session_id(session_id)
    validate_capture_destination(output_dir)
    gear_code = _resolve_gear(gear)
    install = discover_cann9(cann_root)
    capability = capability_matrix(install, gear=gear, allow_host_msprof=cann_root is None)
    if not capability["native_shim"]:
        prefix = (
            "standby sessions require the CANN 9.2+ native capture ABI"
            if (install.major_version, install.minor_version) < (9, 2)
            else "standby native capture ABI unavailable"
        )
        raise ProfilerUsageError(f"{prefix}: {_abi_diagnostics(capability, gear)}")
    shim_so = ensure_capture_shim_binary(
        install, gear=gear, cache_root=cache_root, shim_lru_max=shim_lru_max, lock_timeout_s=lock_timeout_s,
    )
    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    shm_path = resolve_shm_backing_path(clean_id, shm_dir=shm_dir)

    with CaptureShmSession(shm_path, create=True, unlink_on_close=False, exclusive_controller=True) as sess:
        sess.configure_run(
            session_id=clean_id, output_dir=out_path, gear=gear_code,
            control_mode=MODE_COORDINATED, desired_phase=PHASE_STANDBY,
            min_warmup_steps=5, steady_window_steps=5, target_capture_steps=10,
            max_cv_ppm=150_000, libmsprofiler_path=str(install.libmsprofiler_so), bump_generation=False,
        )
    base_env = {**os.environ, "PYTHONPATH": extra_env["PYTHONPATH"]} if extra_env and "PYTHONPATH" in extra_env else None
    preload_env = build_preload_env(install, shim_so, shm_path, gear_code=gear_code, base_env=base_env)
    inject_keys = (
        "LD_PRELOAD", "MINDIE_CAPTURE_SHM_PATH", "MINDIE_CAPTURE_LIBASCENDCL",
        "MINDIE_CAPTURE_LIBMSPTI", "LD_LIBRARY_PATH", "PATH", "PYTHONPATH",
        "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_AICPU_PATH", "ASCEND_OPP_PATH", "TOOLCHAIN_HOME",
    )
    inject_env = {k: preload_env[k] for k in inject_keys if k in preload_env}
    inject_env.update((k, v) for k, v in (extra_env or {}).items() if k != "PYTHONPATH")
    return {
        "schema_version": CAPTURE_SCHEMA,
        "status": "standby_ready",
        "session_id": clean_id,
        "gear": gear,
        "shm_path": str(shm_path),
        "shim_so": str(shim_so),
        "output_dir": str(out_path),
        "cann": install.as_dict(),
        "inject_env": inject_env,
    }


def _aggregate_gear1_worker_payload(
    raw_worker: Mapping[str, object],
    *,
    top_n: int,
    source: str = "MSPTI worker summary",
) -> dict[str, object]:
    validate_worker_summary(raw_worker, source=source)
    operators = raw_worker["operators"]
    block_ns: dict[str, int] = {block: 0 for block in EVENT_BLOCKS}
    total_activity_ns = 0
    enriched_ops: list[dict[str, object]] = []

    for op in operators:
        kind = str(op.get("kind") or "kernel")
        op_type = str(op.get("op_type") or "")
        name = str(op.get("name") or "unknown")
        count = op["count"]
        total_ns = op["total_ns"]
        min_ns = int(op.get("min_ns") or 0)
        max_ns = int(op.get("max_ns") or 0)
        cls = classify_event(
            name=name, op_type=op_type if kind != "kernel" else "",
            task_type=op_type if kind == "kernel" else "",
            table="COMMUNICATION_OP" if kind in {"hccl", "comm"} else "",
        )
        if kind in {"kernel", "hccl"}:
            block_ns[cls.block] = block_ns.get(cls.block, 0) + total_ns
            total_activity_ns += total_ns
        enriched_ops.append({
            "kind": kind, "kernel_name": name, "op_type": op_type,
            "comm_name": op.get("comm_name") or None, "semantic_block": cls.block,
            "execution_engine": cls.execution_engine, "call_count": count,
            "total_ms": _ns_to_ms(total_ns),
            "mean_us": _ns_to_us(total_ns / count) if count > 0 else None,
            "min_us": _ns_to_us(min_ns) if count > 0 else None,
            "max_us": _ns_to_us(max_ns) if count > 0 else None,
            "bw_gbps_mean": round(float(op.get("bw_gbps_mean") or 0.0), 4) if kind == "hccl" else None,
            "_total_ns": total_ns,
        })

    enriched_ops.sort(key=lambda item: (int(item["_total_ns"]), str(item["kernel_name"])), reverse=True)
    hotspots: list[dict[str, object]] = []
    for item in enriched_ops[: max(1, top_n)]:
        row = {k: v for k, v in item.items() if k != "_total_ns"}
        row["share_of_activity_pct"] = (
            round(100.0 * float(item["_total_ns"]) / float(total_activity_ns), 4)
            if total_activity_ns > 0 and item["kind"] in {"kernel", "hccl"}
            else None
        )
        hotspots.append(row)

    interval_count = raw_worker["interval_count"]
    interval_overflow = bool(raw_worker.get("interval_overflow"))
    op_overflow = bool(raw_worker.get("operator_table_overflow"))
    op_dropped = int(raw_worker.get("operator_records_dropped") or 0)
    dropped = int(raw_worker.get("mspti_records_dropped") or 0)
    exhausted = int(raw_worker.get("mspti_pool_exhausted_requests") or 0)
    incomplete = bool(raw_worker.get("incomplete") or dropped or exhausted or op_overflow or interval_overflow)
    empty_window = interval_count == 0 and not operators
    limitations: list[dict[str, str]] = []
    if empty_window:
        limitations.append({"code": "empty_window", "detail": "No MSPTI kernel or HCCL activities were recorded in the captured window."})
    if op_overflow:
        limitations.append({"code": "operator_table_overflow", "detail": f"MSPTI operator table exceeded 4096 distinct keys ({op_dropped} records omitted)."})
    if dropped or exhausted:
        limitations.append({"code": "mspti_records_dropped", "detail": f"{dropped} drops, {exhausted} refused buffer requests."})
    if interval_overflow:
        limitations.append({"code": "interval_overflow", "detail": "MSPTI interval ring exceeded capacity; union timing is incomplete."})

    span_ns = raw_worker.get("observed_event_span_ns")
    busy_ns = raw_worker.get("device_busy_union_ns")
    uncovered_ns = raw_worker.get("device_uncovered_ns")
    exposed_comm_ns = raw_worker.get("exposed_comm_ns")

    return {
        "observed_event_span_ms": None if empty_window else _ns_to_ms(span_ns),
        "device_busy_union_ms": None if empty_window else _ns_to_ms(busy_ns),
        "device_activity_sum_ms": None if empty_window else _ns_to_ms(total_activity_ns),
        "exposed_comm_ms": None if empty_window else _ns_to_ms(exposed_comm_ns),
        "device_uncovered_ms": None if empty_window else _ns_to_ms(uncovered_ns),
        "underfeed_bubble_ratio": (
            round(float(uncovered_ns) / float(span_ns), 6) if (not empty_window and span_ns > 0) else None
        ),
        "interval_count": interval_count,
        "incomplete": incomplete,
        "mspti_records_dropped": dropped,
        "mspti_pool_exhausted_requests": exhausted,
        "interval_overflow": interval_overflow,
        "operator_table_overflow": op_overflow,
        "operator_records_dropped": op_dropped,
        "distinct_operator_count": len(enriched_ops),
        "limitations": limitations,
        "block_activity_ms": {
            block: (None if empty_window else _ns_to_ms(ns_val)) for block, ns_val in block_ns.items()
        },
        "block_share_pct": {
            block: (
                None if empty_window else (round(100.0 * float(ns_val) / float(total_activity_ns), 4) if total_activity_ns > 0 else 0.0)
            )
            for block, ns_val in block_ns.items()
        },
        "hotspots": hotspots,
    }


def summarize_mspti_artifacts(root: str | Path, *, top_n: int) -> dict[str, object]:
    """Summarize a native fast/l0 generation in place, for local and remote workflows."""
    directory = Path(root).expanduser()
    if not directory.is_dir():
        raise ProfilerUsageError(f"capture summary source is not a directory: {directory}")
    reports = []
    stepping_reports = []
    kernels: dict[str, float] = {}
    rank_csvs: list[str] = []
    try:
        for receipt_name in ("status.json", "capture_meta.json"):
            receipt_path = directory / receipt_name
            if not receipt_path.is_file():
                continue
            receipt = safe_read_bounded(receipt_path, root=directory, max_bytes=4 * 1024 * 1024)
            if receipt.truncated:
                raise ValueError(f"capture status exceeds read limit: {receipt_path}")
            status = json.loads(receipt.data)
            if not isinstance(status, dict):
                raise ValueError(f"expected capture status object: {receipt_path}")
            if status.get("status") in {"failed", "error", "timeout", "aborted", "partial"}:
                return {
                    "ok": False, "status": "failed", "error_code": "CAPTURE_FAILED",
                    "failure_class": status.get("failure_class"), "error": status.get("error"),
                    "notes": status.get("notes"), "receipt": str(receipt_path),
                }
        for index, (current, _, names) in enumerate(os.walk(directory)):
            if index >= 4096:
                raise ValueError("MSPTI artifact discovery exceeded the directory limit")
            for name in sorted(names):
                if (name.startswith(("kernel_details", "op_summary_"))
                        and name.endswith((".csv", ".csv.gz"))):
                    rank_csvs.append(str(Path(current) / name))
                if not (name.startswith("worker_") and name.endswith(".json")):
                    continue
                if len(reports) >= 32:
                    raise ValueError("MSPTI worker count exceeds capture capacity")
                path = Path(current) / name
                data = safe_read_bounded(path, root=directory, max_bytes=4 * 1024 * 1024)
                if data.truncated:
                    raise ValueError(f"MSPTI worker summary exceeds read limit: {path}")
                raw = json.loads(data.data)
                source = str(path)
                summary = _aggregate_gear1_worker_payload(raw, top_n=top_n, source=source)
                steps = worker_counter(raw, "captured_steps", source=source)
                if summary["incomplete"] or summary["observed_event_span_ms"] is None:
                    raise ValueError(f"incomplete MSPTI worker summary: {path}")
                step_sum_ns = worker_counter(raw, "capture_step_sum_ns", source=source, optional=True)
                wall_ns = worker_counter(raw, "capture_wall_ns", source=source, optional=True)
                span_ms = float(summary["observed_event_span_ms"])
                shares = summary["block_share_pct"]
                row = {
                    "step_ms": _ns_to_ms(step_sum_ns / steps) if steps > 0 and step_sum_ns else None,
                    "capture_wall_ms": _ns_to_ms(wall_ns) if wall_ns is not None else None,
                    "bubble_pct": round(float(summary["underfeed_bubble_ratio"]) * 100, 4) if span_ms > 0 else None,
                    "hccl_pct": round(100 * float(summary["exposed_comm_ms"]) / span_ms, 4)
                    if span_ms > 0 and raw.get("gear") != "l0" else None,
                    "aicpu_pct": shares.get("aicpu") if "aicpu" in shares else None,
                }
                reports.append(row)
                if steps > 0:
                    stepping_reports.append(row)
                for hotspot in summary["hotspots"]:
                    if hotspot["kind"] == "kernel":
                        kernel = str(hotspot["kernel_name"])
                        kernels[kernel] = kernels.get(kernel, 0.0) + float(hotspot["total_ms"])
        if reports and not stepping_reports:
            raise ValueError("incomplete MSPTI worker summary: no worker recorded captured steps")
    except TimeoutError:
        raise
    except (OSError, ValueError, TypeError, PreconditionError, ProfilerSchemaError) as exc:
        return {"ok": False, "error_code": "INVALID_MSPTI_ARTIFACT", "error_message": str(exc)[:512]}
    if not reports:
        if rank_csvs:
            return {"ok": True, "status": "csv_discovered", "rank_csvs": sorted(rank_csvs)}
        return {"ok": False, "status": "absent", "error_code": "CAPTURE_ARTIFACTS_ABSENT"}
    top = sorted(kernels.items(), key=lambda item: (-item[1], item[0]))[:min(top_n, 12)]
    decomposition = dict(max(stepping_reports, key=lambda row: row["step_ms"] or 0.0))
    if any(row["step_ms"] is None for row in stepping_reports):
        decomposition["step_ms"] = None
    return {
        "schema": "mindie-profile-analysis-rollup/1", "ok": True, "zero_raw_pull": True,
        "decomposition": decomposition,
        "rank_count": len(reports), "rank_csvs": sorted(rank_csvs),
        "top_kernels": [{"name": name[:128], "total_ms": round(total, 6)} for name, total in top],
    }


def _export_and_analyze_gear2(
    install: Cann9Installation,
    worker_dirs: Sequence[Path],
    *,
    gen_out_dir: Path,
    export_deadline: float,
    export_timeout_s: float,
    top_n: int,
    msprof: str | None = None,
) -> tuple[list[dict[str, object]], dict[str, object] | None, list[str]]:
    env = build_cann_runtime_env(install)
    prof_dirs: list[Path] = []
    export_receipts: list[dict[str, object]] = []
    errors: list[str] = []
    for idx, wdir in enumerate(worker_dirs):
        w_profs = sorted(wdir.glob("PROF_*")) if wdir.is_dir() else []
        if not w_profs:
            errors.append(f"msprof_missing_prof_dir_for_worker:{idx}:{wdir}")
        prof_dirs.extend(w_profs)
    if errors or not prof_dirs:
        return export_receipts, None, errors or ["msprof_no_prof_dirs_produced_by_aclprof"]

    for prof_dir in prof_dirs:
        remaining = export_deadline - time.monotonic()
        if remaining <= 0:
            errors.append(f"msprof_export_timeout_exceeded:{export_timeout_s}s")
            break
        cmd = [msprof or str(install.msprof_bin), "--export=on", f"--output={prof_dir}"]
        proc = _run_capture_tool(cmd, env, export_deadline)
        export_receipts.append({"prof_dir": str(prof_dir), "returncode": proc.exit_code, "elapsed_ms": proc.elapsed_ms})
        if proc.timed_out:
            errors.append(f"msprof_export_timeout_exceeded:{export_timeout_s}s on {prof_dir}")
            break
        if proc.exit_code != 0:
            tail = (proc.stderr or proc.stdout).decode(errors="replace").strip()[-400:]
            errors.append(f"msprof --export=on failed (rc={proc.exit_code}) on {prof_dir}: {tail}")

    c7_report: dict[str, object] | None = None
    if not errors:
        for prof_dir in prof_dirs:
            try:
                if not discover_rank_sources(prof_dir):
                    errors.append(f"msprof_missing_exported_source:{prof_dir}")
            except ProfilerError as exc:
                errors.append(f"msprof_missing_exported_source:{prof_dir}:{exc}")
    if not errors:
        rem_analyze = export_deadline - time.monotonic()
        if rem_analyze <= 0:
            errors.append(f"gear2_analyze_timeout_exceeded:{export_timeout_s}s")
            return export_receipts, None, errors
        per_rank_timeout = max(0.05, rem_analyze / max(1, len(prof_dirs)))
        analyze_root = prof_dirs[0] if len(prof_dirs) == 1 else gen_out_dir
        c7_tmp = gen_out_dir / f".c7_analyze_{uuid.uuid4().hex[:8]}.json"
        pkg_root = str(Path(__file__).resolve().parents[3])
        py_path = f"{pkg_root}{os.pathsep}{os.environ['PYTHONPATH']}" if os.environ.get("PYTHONPATH") else pkg_root
        analyze_cmd = [
            sys.executable, "-m", 'mindie_agent.profiler', "analyze", "--root", str(analyze_root),
            "--full-range", "--top", str(top_n), "--query-timeout-s", f"{per_rank_timeout:.4f}",
            "--csv-timeout-s", f"{per_rank_timeout:.4f}", "--output", str(c7_tmp),
        ]
        an_env = {**os.environ, "PYTHONPATH": py_path, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
        try:
            proc_an = _run_capture_tool(analyze_cmd, an_env, export_deadline)
            if proc_an.timed_out:
                errors.append(f"gear2_analyze_timeout_exceeded:{export_timeout_s}s")
            elif proc_an.exit_code == 0 or c7_tmp.is_file():
                # The analyzer writes a report before returning failure for an empty window.
                c7_report = json.loads(c7_tmp.read_text(encoding="utf-8"))
                lims = c7_report.get("limitations") if isinstance(c7_report, Mapping) else None
                timed_out_lim = isinstance(lims, list) and any(
                    isinstance(it, Mapping) and str(it.get("code") or "") in {"query_timeout", "csv_timeout"}
                    for it in lims
                )
                if timed_out_lim or time.monotonic() > export_deadline:
                    errors.append(f"gear2_analyze_timeout_exceeded:{export_timeout_s}s")
                empty_scopes = [
                    str(it.get("scope") or "global") for it in (lims or [])
                    if isinstance(it, Mapping) and str(it.get("code") or "") in {"empty_window", "empty_source"}
                ]
                has_hotspots = isinstance(c7_report, Mapping) and c7_report.get("top_hotspot_kernels")
                if empty_scopes or (proc_an.exit_code == 0 and not has_hotspots):
                    errors.append(f"gear2_empty_capture_window:{','.join(empty_scopes) or analyze_root}")
                if proc_an.exit_code == 0 or errors:
                    prov_sources = ((c7_report.get("source_identity") or {}).get("sources") or []) if isinstance(c7_report, Mapping) else []
                    if len(prov_sources) < len(worker_dirs):
                        errors.append(f"gear2_missing_worker_rank_in_c7:{len(prov_sources)}/{len(worker_dirs)}")
            if proc_an.exit_code != 0 and not errors:
                tail = (proc_an.stderr or proc_an.stdout).decode(errors="replace").strip()[-300:]
                errors.append(f"analyze_profile failed on exported deep-capture root: {tail}")
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            errors.append(f"analyze_profile failed on exported deep-capture root: {exc}")
        finally:
            c7_tmp.unlink(missing_ok=True)
    return export_receipts, c7_report, errors


def _run_capture_tool(argv: Sequence[str], env: Mapping[str, str], deadline: float) -> ProcessOutcome:
    return run_owned(ProcessSpec(
        argv=tuple(argv), deadline=Deadline(deadline, cleanup_grace_s=0.0),
        env_overrides=tuple(env.items()), max_capture_bytes=16 * 1024,
    ))


def _new_generation_dir(root: Path, generation: int) -> Path:
    path = root / f"gen_{generation}"
    try:
        path.mkdir(parents=True)
    except FileExistsError:
        path = root / f"gen_{generation}_{uuid.uuid4().hex[:12]}"
        path.mkdir()
    return path


def _remove_empty_generation(path: Path) -> None:
    entries = sorted(path.rglob("*"), key=lambda item: len(item.parts), reverse=True)
    try:
        if any(item.is_symlink() or (not item.is_dir() and (
            not item.is_file() or item.stat().st_size > 0
        )) for item in entries):
            return
        for item in entries:
            if item.is_dir():
                item.rmdir()
            else:
                item.unlink(missing_ok=True)
        path.rmdir()
    except TimeoutError:
        raise
    except OSError as exc:
        _LOGGER.warning("Could not clean empty capture generation %s: %s", path, exc)


def _probe_local_chip() -> str | None:
    npu_smi = which_native("npu-smi")
    if not npu_smi:
        return None
    try:
        res = run_owned(ProcessSpec(
            argv=(npu_smi, "info"),
            deadline=Deadline.from_timeout(3.0, cleanup_grace_s=0.0),
            max_capture_bytes=8192,
        ))
    except TimeoutError:
        raise
    except OSError as exc:
        _dfx_trace.record_degraded("native_capture_chip_probe_failed", str(exc))
        return None
    if res.timed_out or res.exit_code != 0:
        return None
    text = res.stdout.decode("utf-8", errors="replace")
    devices = parse_npu_smi_info(text).devices
    if devices:
        return devices[0].soc_name
    # Abbreviated output may contain a card name without a complete device row.
    match = re.search(r"Ascend\s*([0-9A-Za-z_]+(?:-[0-9]+)?)", text, re.I)
    if match is None:
        match = re.search(r"\b(910B[0-9]?(?:-[0-9]+)?|910_93\d\d|950[A-Za-z0-9_]*|310P\d?)\b", text, re.I)
    if match:
        return normalize_soc_name(f"Ascend{match[1]}")
    return None


def _write_scene(
    directory: Path, *, framework: str, devices: Sequence[int], steps: int | None,
) -> None:
    scene: dict[str, object] = {
        "framework": framework, "device": "ascend", "device_ids": list(devices), "step_count": steps,
    }
    chip = _probe_local_chip()
    if chip:
        scene["chip"] = chip
    atomic_write_text(directory / "scene.json", json.dumps(scene, separators=(",", ":")) + "\n")


def _capture_msprof(
    command: Sequence[str], *, msprof: str, install: Cann9Installation | None, gear: str,
    out_dir: Path, deadline: Deadline, export_s: float, framework: str, extra_env: Mapping[str, str] | None,
) -> dict[str, object]:
    gen_dir = _new_generation_dir(out_dir, 1)
    env = {**os.environ, **(extra_env or {})}
    if install is not None:
        env = build_cann_runtime_env(install, base_env=env)
    tier = {GEAR_L0_MSPTI: "l0", GEAR_FAST_MSPTI: "l1", GEAR_DEEP_ACLPROF: "l2"}[_resolve_gear(gear)]
    argv = [msprof, f"--application={shlex.join(command)}", f"--output={gen_dir}",
            f"--task-time={'l0' if tier == 'l0' else 'l1'}", f"--hccl={'off' if tier == 'l0' else 'on'}",
            f"--aicpu={'on' if tier == 'l2' else 'off'}"]
    if tier == "l2":
        argv.append("--aic-metrics=PipeUtilization")
    capture = _run_capture_tool(argv, env, deadline.deadline_monotonic - export_s - deadline.cleanup_grace_s)
    notes = ["msprof_application_range_capture_without_steady_step_gate"]
    report: dict[str, object] = {
        "backend": "msprof", "capture_tier": tier, "generation_output_dir": str(gen_dir),
        "process_exit_code": capture.exit_code, "notes": notes,
        "process_stderr_tail": capture.stderr.decode(errors="replace")[-800:] or None,
    }
    failure = None
    if capture.timed_out:
        failure = "timeout"
    elif capture.exit_code != 0:
        failure = "target_crashed"
    else:
        existing_csv = any(gen_dir.rglob("op_summary_*.csv")) or any(gen_dir.rglob("kernel_details.csv"))
        existing_db = any(gen_dir.rglob("*.db"))
        export_ok = True
        if not (existing_csv or existing_db):
            export = _run_capture_tool(
                [msprof, "--export=on", f"--output={gen_dir}"], env,
                min(deadline.deadline_monotonic - deadline.cleanup_grace_s, time.monotonic() + export_s),
            )
            if export.timed_out:
                failure = "timeout"
                export_ok = False
            elif export.exit_code != 0:
                failure = "target_crashed"
                notes.append(f"msprof_export_failed:{export.stderr.decode(errors='replace')[-400:]}")
                export_ok = False
        if export_ok:
            for out_sub in sorted({p.parent for p in gen_dir.rglob("op_summary_*.csv")}):
                for pattern in ("op_summary_*.csv", "task_time_*.csv"):
                    cands = sorted(out_sub.glob(pattern), key=lambda p: p.stat().st_mtime_ns)
                    for stale in cands[:-1]:
                        stale.unlink(missing_ok=True)
            try:
                sources = discover_rank_sources(gen_dir)
            except ProfilerError as exc:
                sources = []
                notes.append(f"msprof_export_evidence:{exc}")
            if not sources:
                failure = "no_steps_detected"
    if failure:
        _remove_empty_generation(gen_dir)
    else:
        devices = [int(item) for item in env.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",") if item.isdecimal()]
        _write_scene(gen_dir, framework=framework, devices=devices, steps=None)
    return {**report, "status": "failed" if failure else "completed", "failure_class": failure}


def _cleanup_observation(
    report: dict[str, object], dies: tuple[int, ...], deadline: Deadline, *,
    allowed_pids: frozenset[int] = frozenset(),
) -> dict[str, object]:
    retry_until = min(deadline.deadline_monotonic, time.monotonic() + 2.0)
    last_exc: ProfilerUsageError | None = None
    while True:
        try:
            observe_capture_dies(dies, deadline, allowed_pids=allowed_pids)
            return {**report, "cleanup_observed": True}
        except ProfilerUsageError as exc:
            last_exc = exc
            if "is occupied" not in str(exc) or time.monotonic() >= retry_until:
                break
            time.sleep(min(0.2, max(0.01, retry_until - time.monotonic())))
    return {**report, "status": "failed",
            "failure_class": report.get("failure_class") or "cleanup_unconfirmed",
            "cleanup_observed": False, "cleanup_error": str(last_exc)}


def capture_profile(
    *,
    command: Sequence[str] | None = None,
    attach_session_id: str | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    output: str | os.PathLike[str] | None = None,
    gear: str = "fast",
    cann_root: str | os.PathLike[str] | None = None,
    shm_dir: str | os.PathLike[str] | None = None,
    cache_root: str | os.PathLike[str] | None = None,
    shim_lru_max: int = SHIM_CACHE_MAX_ENTRIES,
    lock_timeout_s: float | None = None,
    min_warmup_steps: int = 5,
    steady_window_steps: int = 5,
    target_capture_steps: int = 10,
    max_cv_pct: float = 15.0,
    replays_per_step: int = 1,
    require_zero_alloc_steps: bool = True,
    min_step_interval_us: float = 50.0,
    expected_workers: int = 1,
    coordinated: bool | None = None,
    aicore_metrics: str = "pipe_utilization",
    aclprof_mask: int = DEFAULT_GEAR2_PROF_MASK,
    terminate_after_capture: bool = False,
    warmup_timeout_s: float = 120.0,
    capture_timeout_s: float = 60.0,
    export_timeout_s: float = 90.0,
    cleanup_grace_s: float = 10.0,
    outer_timeout_s: float | None = None,
    top_n: int = 12,
    extra_env: Mapping[str, str] | None = None,
    framework: str = "unknown",
    lease_overlay: Mapping[str, object] | None = None,
    required_hbm_mib: int = 0,
    reserve_fast_export: bool = False,
) -> dict[str, object]:
    """Execute a steady-state CANN 9.x NPU capture in launch or attach mode."""

    require_linux_capture()
    if bool(command) == bool(attach_session_id):
        raise ProfilerUsageError("specify exactly one of 'command' (launch mode) or 'attach_session_id' (attach mode)")
    gear_code = _resolve_gear(gear)
    metrics_code = _resolve_aicore_metrics(aicore_metrics)
    validate_shim_lru_max(shim_lru_max)
    resolved_outer_s, effective_export_s = capture_preflight(
        command=command, session_id=attach_session_id, output_dir=output_dir, gear=gear,
        cann_root=cann_root, expected_workers=expected_workers,
        steps=(min_warmup_steps, steady_window_steps, target_capture_steps,
               replays_per_step, top_n),
        max_cv_pct=max_cv_pct, min_step_interval_us=min_step_interval_us,
        lock_timeout_s=lock_timeout_s, env=extra_env,
        warmup_timeout_s=warmup_timeout_s, capture_timeout_s=capture_timeout_s,
        export_timeout_s=export_timeout_s, cleanup_grace_s=cleanup_grace_s, outer_timeout_s=outer_timeout_s,
        reserve_fast_export=reserve_fast_export,
    )
    if required_hbm_mib < 0:
        raise ProfilerUsageError("required HBM must be nonnegative")
    t_begin = time.monotonic()
    outer = Deadline(t_begin + resolved_outer_s, cleanup_grace_s=cleanup_grace_s)
    outer_deadline = outer.deadline_monotonic
    is_attach = attach_session_id is not None
    session_id = validate_session_id(attach_session_id) if attach_session_id is not None else f"cap_{uuid.uuid4().hex[:12]}"
    out_dir = Path(output_dir).expanduser().resolve() if output_dir is not None else Path.cwd() / "mindie_captures" / session_id
    common: dict[str, object] = {
        "schema_version": CAPTURE_SCHEMA, "mode": "attach" if is_attach else "launch", "gear": gear,
        "session_id": session_id, "output_dir": str(out_dir), "worker_count": 0,
        "workers": [], "transient_contaminated": None,
    }

    def finish(**fields: object) -> dict[str, object]:
        result = {**common, **fields, "elapsed_ms": round((time.monotonic() - t_begin) * 1000.0, 2)}
        if output is not None:
            write_report(result, str(output))
        return result

    discovery_error = ""
    try:
        install = discover_cann9(cann_root)
    except ProfilerUsageError as exc:
        if cann_root is not None:
            raise
        discovery_error = str(exc)
        install = None
    capability = capability_matrix(install, gear=gear, allow_host_msprof=cann_root is None)
    describe_install = getattr(install, "as_dict", None)
    if callable(describe_install):
        common["cann"] = describe_install()
    msprof = capability.get("msprof")
    if install is None or not capability["native_shim"]:
        # Keep diagnostics available even if the workload runs via msprof.
        common["capability"] = capability
        if not is_attach and command is not None and isinstance(msprof, str):
            # Fast native capture normally needs no export budget. The fallback uses the same
            # explicit outer cap, or includes export in its default phase budget.
            fallback_outer_s, fallback_export_s = validate_capture_timeouts(
                gear="deep", warmup_timeout_s=warmup_timeout_s, capture_timeout_s=capture_timeout_s,
                export_timeout_s=export_timeout_s, cleanup_grace_s=cleanup_grace_s,
                outer_timeout_s=outer_timeout_s,
            )
            fallback_deadline = Deadline(t_begin + fallback_outer_s, cleanup_grace_s=cleanup_grace_s)
            leased_dies = validate_capture_lease(lease_overlay, extra_env, expected_workers)
            observe_capture_dies(leased_dies, fallback_deadline, required_hbm_mib=required_hbm_mib)
            report = _capture_msprof(
                command, msprof=msprof, install=install, gear=gear, out_dir=out_dir,
                deadline=fallback_deadline, export_s=fallback_export_s, framework=framework, extra_env=extra_env,
            )
            return finish(**_cleanup_observation(report, leased_dies, fallback_deadline))
        if cann_root is not None:
            raise ProfilerUsageError(
                f"CANN root {cann_root!s} lacks the native capture ABI: {_abi_diagnostics(capability, gear)}"
            )
        detail = "Attach requires a standby shim on CANN 9.2+." if is_attach else (
            "Install CANN 9.2+ with the capture ABI, or install msprof and add it to PATH."
        )
        return finish(status="failed", failure_class="abi_missing", notes=[discovery_error or detail, detail]
                      if discovery_error else [detail])

    non_export_deadline = outer_deadline - effective_export_s
    active_run_deadline = non_export_deadline - cleanup_grace_s
    build_deadline = Deadline(active_run_deadline, cleanup_grace_s=0.0)
    validate_capture_lease(lease_overlay, extra_env, expected_workers)
    if build_deadline.is_expired():
        return finish(status="failed", failure_class="timeout", notes=["capture deadline exhausted before shim build"])
    try:
        shim_so = ensure_capture_shim_binary(
            install, gear=gear, cache_root=cache_root, shim_lru_max=shim_lru_max,
            lock_timeout_s=lock_timeout_s, deadline=build_deadline,
        )
    except (ShimBuildTimeoutError, ProfilerLockTimeoutError) as exc:
        return finish(status="failed", failure_class="timeout", notes=[str(exc)])
    except TimeoutError:
        # A caller deadline may interrupt the build, including from a signal handler.
        raise
    except (ProfilerError, OSError) as exc:
        return finish(status="failed", failure_class="shim_compile_failed", notes=[str(exc)])
    if build_deadline.is_expired():
        return finish(status="failed", failure_class="timeout", notes=["capture deadline exhausted before launching target workload"])
    leased_dies = validate_capture_lease(lease_overlay, extra_env, expected_workers)
    if not is_attach:
        observe_capture_dies(leased_dies, build_deadline, required_hbm_mib=required_hbm_mib)
    shm_path = resolve_shm_backing_path(session_id, shm_dir=shm_dir)
    use_coordinated = (expected_workers > 1 or is_attach) if coordinated is None else bool(coordinated)
    control_mode = MODE_COORDINATED if use_coordinated else MODE_AUTONOMOUS
    max_cv_ppm = max(0, int(round(max_cv_pct * 10_000.0)))

    proc: OwnedProcess | None = None
    attach_stop_ack = None
    drainer: PipeTailDrainer | None = None
    process_exit_code: int | None = None
    process_stderr_tail = ""
    barrier_skew_ms: float | None = None
    controller_terminated_after_capture = False
    controller_notes: list[str] = []
    driver_slots: set[int] = set()
    async_peer_slots: set[int] = set()

    with CaptureShmSession(
        shm_path, create=not is_attach, unlink_on_close=not is_attach, exclusive_controller=True
    ) as sess:
        if is_attach and int(sess.view.header.gear) != gear_code:
            raise ProfilerUsageError(
                f"attached session {session_id!r} was initialized with gear="
                f"{sess.view.header.gear}, cannot switch to gear={gear!r} mid-process"
            )
        if is_attach:
            attach_obs_end = min(build_deadline.deadline_monotonic, time.monotonic() + 5.0)
            while True:
                standby_workers = sess.snapshot_workers(generation=int(sess.view.header.generation))
                standby_dies = {int(worker["physical_device_id"]) for worker in standby_workers
                                if int(worker["physical_device_id"]) >= 0}
                if not standby_dies <= set(leased_dies):
                    raise ProfilerUsageError("standby session uses physical dies outside the lease")
                standby_pids = frozenset(int(worker["pid"]) for worker in standby_workers)
                try:
                    observe_capture_dies(leased_dies, build_deadline, required_hbm_mib=required_hbm_mib,
                                         allowed_pids=standby_pids)
                    break
                except ProfilerUsageError as exc:
                    if (
                        "is occupied" in str(exc)
                        and len(standby_workers) < expected_workers
                        and time.monotonic() < attach_obs_end
                    ):
                        time.sleep(min(0.15, max(0.01, attach_obs_end - time.monotonic())))
                        continue
                    raise
        next_gen = int(sess.view.header.generation) + 1
        gen_out_dir = _new_generation_dir(out_dir, next_gen)
        try:
            generation = sess.configure_run(
                session_id=session_id, output_dir=gen_out_dir, gear=gear_code,
                control_mode=control_mode, desired_phase=PHASE_ARMED,
                min_warmup_steps=min_warmup_steps, steady_window_steps=steady_window_steps,
                target_capture_steps=target_capture_steps, max_cv_ppm=max_cv_ppm,
                replays_per_step=replays_per_step, require_zero_alloc_steps=require_zero_alloc_steps,
                min_step_interval_ns=int(round(min_step_interval_us * 1000.0)),
                aclprof_data_type_mask=aclprof_mask, aclprof_aicore_metrics=metrics_code,
                libmsprofiler_path=str(install.libmsprofiler_so), bump_generation=True,
            )
        except BaseException:
            _remove_empty_generation(gen_out_dir)
            raise
        armed_at = time.monotonic()

        if command is not None:
            from mindie_agent.profiler.bench.operators_common import (
                discover_custom_op_env_overrides,
            )

            merged_env = {**os.environ, **{str(k): str(v) for k, v in extra_env.items()}} if extra_env else dict(os.environ)
            merged_env.update(discover_custom_op_env_overrides(merged_env))
            launch_env = build_preload_env(
                install, shim_so, shm_path, gear_code=gear_code, base_env=merged_env
            )
            try:
                if build_deadline.is_expired():
                    _remove_empty_generation(gen_out_dir)
                    return finish(status="failed", failure_class="timeout", notes=["capture deadline exhausted before launching target workload"])
                proc = spawn_owned(SpawnSpec(argv=tuple(command), env_overrides=tuple(launch_env.items()), stdin_pipe=False))
                drainer = PipeTailDrainer(proc.stdout, proc.stderr)
            except TimeoutError:
                raise
            except OSError as exc:
                _remove_empty_generation(gen_out_dir)
                return finish(status="failed", failure_class="target_crashed", notes=[f"failed to launch target command: {exc}"])

        warmup_deadline = min(active_run_deadline, armed_at + warmup_timeout_s)
        capture_deadline = min(active_run_deadline, warmup_deadline + capture_timeout_s)
        capture_started = False
        driver_stop_sent = False
        ready_window_start: dict[int, tuple[int, int]] = {}
        peer_step_clocks: dict[int, tuple[int, int]] = {}

        try:
            while True:
                now = time.monotonic()
                workers = sess.snapshot_workers(generation=generation)
                if driver_slots and not driver_stop_sent:
                    finished_drivers = {
                        w["slot_index"] for w in workers
                        if w["worker_state_code"] == WORKER_DONE and w["summary_written"]
                        and int(w["captured_steps"]) >= target_capture_steps
                    }
                    if driver_slots <= finished_drivers:
                        sess.set_phase(PHASE_STOP_NOW)
                        driver_stop_sent = True

                if proc is not None and proc.poll() is not None:
                    process_exit_code = proc.returncode
                    break

                if workers:
                    all_finished = len(workers) >= expected_workers and all(
                        w["worker_state_code"] in {WORKER_DONE, WORKER_ERROR}
                        and (w["summary_written"] or w["worker_state_code"] == WORKER_ERROR)
                        for w in workers
                    )
                    if all_finished:
                        if proc is not None and terminate_after_capture:
                            controller_terminated_after_capture = proc.poll() is None
                        break

                    if not capture_started:
                        if control_mode == MODE_COORDINATED:
                            if any(w["worker_state_code"] == WORKER_ERROR for w in workers):
                                sess.set_phase(PHASE_STOP_NOW)
                                controller_notes.append("worker_error_aborted")
                                break
                            ready = [w for w in workers if w["worker_state_code"] == WORKER_GATE_READY]
                            if len(ready) < expected_workers:
                                if ready and len(workers) >= expected_workers and all(
                                    int(w["total_steps"]) >= min_warmup_steps and w["active_graph_captures"] == 0
                                    for w in workers
                                ):
                                    ready_clocks = {
                                        int(w["slot_index"]): (int(w["total_steps"]), int(w["last_step_ns"]))
                                        for w in ready
                                    }
                                    peer_clocks = {
                                        int(w["slot_index"]): (int(w["total_steps"]), int(w["last_step_ns"]))
                                        for w in workers if w["worker_state_code"] != WORKER_GATE_READY
                                    }
                                    # Restart the shared observation window on any peer activity or
                                    # readiness change. Repeated polls alone cannot advance it.
                                    if peer_clocks != peer_step_clocks or ready_clocks.keys() != ready_window_start.keys():
                                        ready_window_start = ready_clocks
                                        peer_step_clocks = peer_clocks
                                    if any(
                                        steps - ready_window_start[slot][0] >= steady_window_steps
                                        for slot, (steps, _) in ready_clocks.items()
                                    ):
                                        driver_slots = {
                                            slot for slot, clock in ready_clocks.items()
                                            if clock != ready_window_start[slot]
                                        }
                                        async_peer_slots = peer_clocks.keys() | (ready_clocks.keys() - driver_slots)
                                else:
                                    ready_window_start.clear()
                                    peer_step_clocks.clear()
                            if len(ready) >= expected_workers or driver_slots:
                                sess.set_phase(PHASE_START_NOW)
                                capture_started = True
                                capture_deadline = min(active_run_deadline, now + capture_timeout_s)
                        elif any(w["worker_state_code"] in {WORKER_CAPTURING, WORKER_DONE} for w in workers):
                            capture_started = True
                            capture_deadline = min(active_run_deadline, now + capture_timeout_s)
                elif not capture_started:
                    ready_window_start.clear()
                    peer_step_clocks.clear()

                if not capture_started and now >= warmup_deadline:
                    sess.set_phase(PHASE_STOP_NOW)
                    controller_notes.append(f"warmup_timeout_exceeded:{warmup_timeout_s}s")
                    break

                if capture_started and now >= capture_deadline:
                    if not driver_stop_sent:
                        sess.set_phase(PHASE_STOP_NOW)
                    controller_notes.append(f"capture_timeout_exceeded:{capture_timeout_s}s")
                    break

                time.sleep(0.01)

            if proc is not None and proc.poll() is None and not (controller_notes or controller_terminated_after_capture):
                remaining = active_run_deadline - time.monotonic()
                if remaining <= 0:
                    controller_notes.append("process_drain_timeout_terminated")
                else:
                    try:
                        proc.wait(timeout=remaining)
                        process_exit_code = proc.returncode
                    except TimeoutError as exc:
                        controller_notes.append("process_drain_timeout_terminated")
                        _LOGGER.warning("Target process drain timed out (exit code: %s): %s", proc.poll(), exc)
            elif proc is not None:
                process_exit_code = proc.returncode
        finally:
            if is_attach:
                if not driver_stop_sent:
                    sess.set_phase(PHASE_STOP_NOW)
                stop_wait_end = min(non_export_deadline, time.monotonic() + max(0.02, cleanup_grace_s))
                attach_stop_ack = "unknown"
                while True:
                    active_now = sess.snapshot_workers(generation=generation)
                    if len(active_now) >= expected_workers and all(
                        w["worker_state_code"] == WORKER_DONE and w["summary_written"] for w in active_now
                    ):
                        attach_stop_ack = "confirmed"
                        sess.set_phase(PHASE_STANDBY)
                        break
                    if time.monotonic() >= stop_wait_end:
                        controller_notes.append("attach_stop_unconfirmed")
                        break
                    time.sleep(min(0.01, max(1e-4, stop_wait_end - time.monotonic())))
            elif proc is not None:
                grace = max(0.0, min(cleanup_grace_s, non_export_deadline - time.monotonic()))
                process_exit_code = proc.terminate_tree(grace_s=grace * 0.8 if proc.poll() is None else 0.0)
            if drainer is not None:
                drain_t = max(0.02, min(max(0.05, cleanup_grace_s), non_export_deadline - time.monotonic()))
                _, stderr_tail = drainer.finish(timeout_s=drain_t)
                process_stderr_tail = stderr_tail.strip()[-800:]

        final_workers = sess.snapshot_workers(generation=generation)
        slot_overflow = sess.slot_overflow_count

    start_times = [int(w["capture_start_mono_ns"]) for w in final_workers if int(w["capture_start_mono_ns"]) > 0]
    if len(start_times) >= 2:
        barrier_skew_ms = _ns_to_ms(max(start_times) - min(start_times))

    worker_reports: list[dict[str, object]] = []
    gear2_dirs: list[Path] = []
    any_contaminated = False
    all_workers_ok = len(final_workers) >= expected_workers and slot_overflow == 0
    all_audits_verified = all_workers_ok
    if slot_overflow > 0:
        controller_notes.append(f"worker_slot_exhausted:{slot_overflow}")
    if final_workers and len(final_workers) < expected_workers:
        controller_notes.append(
            f"incomplete_worker_count:{len(final_workers)}/{expected_workers}"
        )

    audits = {
        int(w["slot_index"]): audit_worker_steady_state(
            w, target_capture_steps=target_capture_steps, max_cv_ppm=max_cv_ppm,
            require_zero_alloc_steps=require_zero_alloc_steps,
        )
        for w in final_workers
    }
    verified_drivers = {
        int(w["slot_index"]) for w in final_workers
        if w["worker_state_code"] == WORKER_DONE and w["summary_written"] and w["last_error_code"] == 0
        and audits[int(w["slot_index"])]["steady_state_verified"]
        and audits[int(w["slot_index"])]["transient_contaminated"] is False
    }
    drivers_verified = driver_stop_sent and driver_slots <= verified_drivers

    for w in final_workers:
        slot = int(w["slot_index"])
        audit = audits[slot]
        art_str = str(w.get("artifact_path") or "").strip()
        artifact_valid = False
        w_entry: dict[str, object] = {
            **w,
            "window_mean_ms": _ns_to_ms(int(w.get("window_mean_ns") or 0)),
            "steady_audit": audit,
        }
        if int(w["last_error_code"]) != 0 or int(w["worker_state_code"]) == WORKER_ERROR:
            all_workers_ok = False
        dropped_recs = int(w.get("mspti_records_dropped") or 0)
        if dropped_recs > 0:
            all_workers_ok = False
            controller_notes.append(f"mspti_records_dropped:slot_{w['slot_index']}:{dropped_recs}")

        if gear_code != GEAR_DEEP_ACLPROF and art_str and Path(art_str).is_file():
            try:
                raw_json = json.loads(Path(art_str).read_text(encoding="utf-8"))
                fast_sum = _aggregate_gear1_worker_payload(raw_json, top_n=top_n, source=art_str)
                w_entry["fast_summary"] = fast_sum
                artifact_valid = not fast_sum["incomplete"] and fast_sum["observed_event_span_ms"] is not None
                if fast_sum["incomplete"]:
                    all_workers_ok = False
                    if not dropped_recs and (fast_sum["mspti_records_dropped"] or fast_sum["mspti_pool_exhausted_requests"]):
                        controller_notes.append(f"mspti_records_dropped:slot_{w['slot_index']}:{fast_sum['mspti_records_dropped']}")
                if fast_sum.get("observed_event_span_ms") is None:
                    all_workers_ok = False
                    controller_notes.append(f"empty_mspti_capture_window:slot_{w['slot_index']}")
                if fast_sum.get("operator_table_overflow"):
                    all_workers_ok = False
                    controller_notes.append(f"mspti_operator_table_overflow:slot_{w['slot_index']}")
                if fast_sum.get("interval_overflow"):
                    all_workers_ok = False
                    controller_notes.append(f"mspti_interval_overflow:slot_{w['slot_index']}")
            except TimeoutError:
                raise
            except (OSError, ValueError, ProfilerSchemaError) as exc:
                all_workers_ok = False
                controller_notes.append(f"worker_json_read_error:{exc}")
        elif gear_code == GEAR_DEEP_ACLPROF and art_str:
            artifact_dir = Path(art_str)
            artifact_valid = artifact_dir.is_dir()
            gear2_dirs.append(artifact_dir)
        else:
            all_workers_ok = False

        driver_synced = (
            drivers_verified and slot in async_peer_slots
            and w["captured_steps"] == 0 and w["total_steps"] == w["capture_start_step"]
            and w["worker_state_code"] == WORKER_DONE and w["summary_written"] and artifact_valid
            and w["last_error_code"] == 0 and w["graph_captures_in_window"] == 0
            and (not require_zero_alloc_steps or w["allocs_in_window"] == 0)
            and w["mspti_records_dropped"] == 0
        )
        if driver_synced:
            audit.update(
                steady_state_verified=True, transient_contaminated=False,
                audit_flags=["driver_synced_async_worker"],
            )
        elif int(w["captured_steps"]) < target_capture_steps:
            all_workers_ok = False
            controller_notes.append(
                f"incomplete_capture_window:slot_{slot}:{w['captured_steps']}/{target_capture_steps}"
            )
        any_contaminated = any_contaminated or bool(audit["transient_contaminated"])
        if not audit["steady_state_verified"]:
            all_audits_verified = all_workers_ok = False
            controller_notes.append(f"unverified_steady_state:slot_{slot}")
        worker_reports.append(w_entry)

    export_receipts: list[dict[str, object]] = []
    c7_summary: dict[str, object] | None = None
    if gear_code == GEAR_DEEP_ACLPROF and gear2_dirs and all_workers_ok:
        export_deadline = min(outer_deadline, time.monotonic() + effective_export_s)
        export_receipts, c7_summary, export_errors = _export_and_analyze_gear2(
            install, gear2_dirs, gen_out_dir=gen_out_dir,
            export_deadline=export_deadline, export_timeout_s=effective_export_s, top_n=top_n,
            msprof=msprof if isinstance(msprof, str) else None,
        )
        if export_errors:
            all_workers_ok = False
            controller_notes.extend(export_errors)

    if command is not None and not controller_terminated_after_capture and process_exit_code not in {0, None}:
        all_workers_ok = False
        controller_notes.append(f"target_command_nonzero_exit:{process_exit_code}")
    if not final_workers:
        controller_notes.append("no_npu_workers_registered_in_shm")

    has_fatal_note = any(n.startswith(_FATAL_NOTE_PREFIXES) for n in controller_notes)
    status = "completed" if all_workers_ok and not has_fatal_note and attach_stop_ack != "unknown" else "failed"
    failure = None
    if status == "failed":
        if any("timeout" in note for note in controller_notes):
            failure = "timeout" if capture_started or any(w["total_steps"] for w in final_workers) else "no_steps_detected"
        elif process_exit_code not in {0, None} and not controller_terminated_after_capture:
            failure = "target_crashed"
        elif not any(w["captured_steps"] for w in final_workers):
            failure = "no_steps_detected"
        else:
            failure = "incomplete_capture"
        if attach_stop_ack != "unknown":
            _remove_empty_generation(gen_out_dir)
    else:
        _write_scene(
            gen_out_dir, framework=framework,
            devices=sorted({int(w["physical_device_id"]) for w in final_workers if int(w["physical_device_id"]) >= 0}),
            steps=min(
                int(w["captured_steps"]) for w in final_workers
                if not driver_slots or w["slot_index"] in driver_slots
            ),
        )

    report = {
        "status": status, "failure_class": failure, "backend": "native_shim",
        "attach_stop_ack": attach_stop_ack,
        "mode": "attach" if is_attach else "launch",
        "gear": gear,
        "session_id": session_id, "generation": generation,
        "output_dir": str(out_dir), "generation_output_dir": str(gen_out_dir),
        "shim_so": str(shim_so),
        "gate_policy": {
            "control_mode": "coordinated" if use_coordinated else "autonomous",
            "min_warmup_steps": min_warmup_steps, "steady_window_steps": steady_window_steps,
            "target_capture_steps": target_capture_steps, "max_cv_pct": max_cv_pct,
            "replays_per_step": replays_per_step, "require_zero_alloc_steps": require_zero_alloc_steps,
        },
        "transient_contaminated": True if any_contaminated else False if all_audits_verified else None,
        "worker_count": len(worker_reports),
        "multi_worker_barrier_skew_ms": barrier_skew_ms, "process_exit_code": process_exit_code,
        "process_stderr_tail": process_stderr_tail or None,
        "notes": controller_notes, "workers": worker_reports,
    }
    if gear_code == GEAR_DEEP_ACLPROF:
        report["gear2_exports"] = export_receipts
        report["c7_summary"] = c7_summary

    live_pids = frozenset(int(worker["pid"]) for worker in final_workers) if is_attach else frozenset()
    return finish(**_cleanup_observation(report, leased_dies, outer, allowed_pids=live_pids))
