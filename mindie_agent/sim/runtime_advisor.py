# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Runtime environment probe, worker budgeting and agent compute-offload advisor.

[Role]
  Probe usable CPU cores, available RAM and C11 ``_engine_accel`` readiness using
  only the Python standard library; bound parallel worker counts within the
  remembered memory headroom (Principle 18); and emit actionable compute-offload
  guidance for calling AI agents and CLI users.
[Invariants]
  Zero non-stdlib dependencies (no ``psutil``); never mutates simulation physics
  or caches evaluation results; worker count is always ``>= 1`` and bounded by
  ``min(cpu_count, ram_budget_workers, task_count, MAX_AUTO_POOL_WORKERS)``.
  Container limits (cgroup v2 and v1 CPU quota / memory) always win over host
  totals, and one workflow uses exactly one flat worker pool.
[Timeouts & Locks]
  All probes are in-process syscalls or bounded ``<= 5s`` subprocess queries;
  ``except TimeoutError: raise`` precedes every ``except OSError:``.
[Side-Effect Policy]
  Pure probe by default; ``doctor_report(compile_accel=True)`` compiles into the
  configured ``MINDIE_CACHE_HOME``; ``emit_heavy_run_notice`` writes only to
  ``sys.stderr`` when warranted.
"""
from __future__ import annotations

import os
import platform
import sys
from typing import Any, Mapping

from mindie_agent.sim.sweep.mapreduce import (
    MAX_AUTO_POOL_WORKERS,
    probe_memory_gib,
    resolve_jobs,
    usable_cpu_count,
)

LOW_CORE_THRESHOLD = 4
LOW_RAM_GIB_THRESHOLD = 8.0
RECOMMENDED_OFFLOAD_CORES = 32
RECOMMENDED_OFFLOAD_RAM_GIB = 64
HEAVY_WORK_UNIT_THRESHOLD = 8
CGROUP_ROOT = "/sys/fs/cgroup"
CGROUP_V1_CPU_FIELDS = 2
#: A cgroup memory limit at or above this value is the kernel's "no limit".
MIB_PER_GIB = 1024

#: Execution labels.  Build availability is never execution coverage.
BACKEND_C11 = "c11_accel"
BACKEND_PYTHON = "python_fallback"
BACKEND_PYTHON_REQUESTED = "python"
BACKEND_MIXED = "c11_accel+python"
C_NATIVE_BACKENDS = frozenset({"c_native", "c_native_ready"})


def _compiler_identity() -> tuple[bool, str | None, str | None]:
    """``(available, basename, reason)`` without exposing a host path."""
    from .prediction.runtime import accel_build
    try:
        path, reason = accel_build.discover_compiler()
    except TimeoutError:
        raise
    except (OSError, RuntimeError) as error:
        return False, None, f"compiler_probe_failed:{error}"
    if path is None:
        return False, None, reason
    return True, os.path.basename(str(path)), None


def probe_host_environment(*, ensure_accel: bool = False) -> dict[str, Any]:
    """Inspect usable CPU/RAM headroom, compiler availability and build state."""
    from .prediction.runtime import accel_build
    cpu_count = usable_cpu_count()
    total_ram_gib, avail_ram_gib = probe_memory_gib()
    compiler_available, compiler_name, compiler_reason = _compiler_identity()
    build_status = accel_build.build_accel(
        check_only=not (ensure_accel and compiler_available))
    library_ready = bool(build_status.get("ok"))
    warnings: list[str] = []
    if not compiler_available:
        warnings.append(
            "No C compiler (clang/gcc/cc/cl.exe) detected on PATH; "
            "mindie-sim runs on the pure-Python Engine fallback (~20-60x slower)."
        )
    elif not library_ready:
        warnings.append(
            f"C11 _engine_accel is not built yet ({build_status.get('reason')}); "
            "run `mindie-sim doctor` or `mindie-sim build-accel` to prebuild."
        )
    # An existing usable binary stays available even without a compiler.
    return {
        # Build availability and execution coverage are separate facts.
        "engine_backend": BACKEND_PYTHON,
        "execution_backend": BACKEND_PYTHON,
        "c11_accel_available": library_ready,
        "c11_accel_active": False,
        "compiler_available": compiler_available,
        "compiler": compiler_name,
        "compiler_reason": compiler_reason,
        "library_ready": library_ready,
        "library_reason": (None if library_ready
                           else (build_status.get("reason") or "unavailable")),
        "accel_reason": None if library_ready else (
            build_status.get("reason") or "unavailable"),
        "host_cpu_count": cpu_count,
        "host_total_ram_gib": total_ram_gib,
        "host_available_ram_gib": avail_ram_gib,
        "platform": platform.platform(),
        "warnings": warnings,
    }


def canonical_engine_backend(status: Mapping[str, Any] | None) -> str:
    """Truthful label from real execution counters, never from build state.

    ``backend="python"`` stays Python even when a compiled library exists, and
    an attached-but-unused kernel is not reported as native execution.
    """
    if not isinstance(status, Mapping):
        return BACKEND_PYTHON
    if str(status.get("requested") or status.get("accel_backend") or "") in {
            BACKEND_PYTHON_REQUESTED, "py"}:
        return BACKEND_PYTHON_REQUESTED
    native_steps = int(status.get("native_steps") or 0)
    python_steps = int(status.get("python_steps") or 0)
    if native_steps <= 0:
        return BACKEND_PYTHON
    if python_steps > 0:
        return BACKEND_MIXED
    return BACKEND_C11


def aggregate_execution_telemetry(statuses) -> dict[str, Any]:
    """Sum worker execution counters into one honest coverage record."""
    native = python = build_true = 0
    reasons: list[str] = []
    for status in statuses or ():
        if not isinstance(status, Mapping):
            continue
        native += int(status.get("native_steps") or 0)
        python += int(status.get("python_steps") or 0)
        if status.get("c11_accel_available") or status.get("toolchain_ready"):
            build_true += 1
        reason = status.get("fallback_reason") or status.get("accel_reason")
        if reason and reason not in reasons:
            reasons.append(str(reason))
    if native and python:
        backend = BACKEND_MIXED
    elif native:
        backend = BACKEND_C11
    else:
        backend = BACKEND_PYTHON
    return {
        "execution_backend": backend,
        "native_steps": native,
        "python_steps": python,
        "workers_reporting_build": build_true,
        "fallback_reasons": reasons,
    }


def build_runtime_environment(
    *,
    engine: Any = None,
    workers_used: int = 1,
    estimated_work_units: int = 1,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build ``(runtime_environment, agent_advisory)`` for CLI/API outputs."""
    from .prediction.runtime import accel_bridge
    host = probe_host_environment(ensure_accel=False)
    if engine is not None:
        status = accel_bridge.accel_status(engine)
        host["execution_backend"] = canonical_engine_backend(status)
        host["engine_backend"] = host["execution_backend"]
        host["native_steps"] = int(status.get("native_steps") or 0)
        host["python_steps"] = int(status.get("python_steps") or 0)
        host["accel_reason"] = status.get("fallback_reason")
        host["c11_accel_active"] = int(status.get("native_steps") or 0) > 0
    host["workers_used"] = max(1, int(workers_used))
    offload_recommended = (
        host["execution_backend"] == BACKEND_PYTHON
        or host["host_cpu_count"] <= LOW_CORE_THRESHOLD
        or (0.0 < host["host_available_ram_gib"] < LOW_RAM_GIB_THRESHOLD)
        or (estimated_work_units >= HEAVY_WORK_UNIT_THRESHOLD
            and host["host_cpu_count"] < RECOMMENDED_OFFLOAD_CORES // 2)
    )
    reasons: list[str] = list(host["warnings"])
    if host["host_cpu_count"] <= LOW_CORE_THRESHOLD:
        reasons.append(
            f"Only {host['host_cpu_count']} usable CPU cores; multi-SKU/SLA/sweep "
            f"workloads run faster on >= {RECOMMENDED_OFFLOAD_CORES}-core servers."
        )
    advisory = {
        "offload_recommended": offload_recommended,
        "severity": ("warn" if host["execution_backend"] == BACKEND_PYTHON
                     else ("info" if offload_recommended else "ok")),
        "reasons": reasons,
        "recommended_server_spec": {
            "min_cpu_cores": RECOMMENDED_OFFLOAD_CORES,
            "min_ram_gib": RECOMMENDED_OFFLOAD_RAM_GIB,
            "requires_c11_compiler": True,
        },
        "agent_steps": [
            "1. Probe fleet CPU/RAM inventory via the coordinator or `remote-dev` SSH.",
            "2. Select a Linux server with >= 32 usable cores, >= 64 GiB free RAM, gcc/clang.",
            "3. Run `mindie-sim doctor` on the remote host to build and verify C11 accel.",
            "4. Run `mindie-sim compare-skus ... --jobs auto` or `mindie-sim sla ... --jobs auto`.",
        ] if offload_recommended else [],
    }
    return host, advisory


def emit_heavy_run_notice(command: str, *, workers: int, work_units: int) -> None:
    """Emit an immediate one-line stderr notice before heavy degraded runs."""
    env, advisory = build_runtime_environment(
        workers_used=workers, estimated_work_units=work_units)
    if not advisory["offload_recommended"]:
        return
    reason = "; ".join(advisory["reasons"]) or "large simulation batch"
    sys.stderr.write(
        f"[mindie-sim:{command}] advisory: backend={env['execution_backend']} "
        f"workers={workers}/{env['host_cpu_count']}cpu "
        f"avail_ram={env['host_available_ram_gib']}GiB ({reason}). "
        f"Run `mindie-sim doctor` for offload guidance.\n")
    sys.stderr.flush()


def doctor_report(*, compile_accel: bool = True) -> dict[str, Any]:
    """Build and verify C11 ``_engine_accel`` and report agent readiness."""
    host = probe_host_environment(ensure_accel=compile_accel)
    recommended = resolve_jobs("auto", task_count=MAX_AUTO_POOL_WORKERS)
    _env, advisory = build_runtime_environment(
        workers_used=recommended,
        estimated_work_units=HEAVY_WORK_UNIT_THRESHOLD)
    return {
        "ok": bool(host["c11_accel_available"]),
        "runtime_environment": host,
        "recommended_auto_workers": recommended,
        "agent_offload_guidance": advisory,
    }
