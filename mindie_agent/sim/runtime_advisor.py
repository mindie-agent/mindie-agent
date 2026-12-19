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
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Literal, NotRequired, Protocol, TypedDict, TypeVar

from mindie_agent.sim.backends.abi_registry import registered_soc_archs
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.prediction.runtime.accel_loader import probe_native_step as _probe_native_step
from mindie_agent.sim.prediction.runtime.accel_runtime import NativeRuntime
from mindie_agent.sim.schema.json_wire import (
    JsonObject,
    JsonTree,
    PlainJsonValue,
    normalize_json_object,
    plain_json_object,
)
from mindie_agent.sim.sweep.mapreduce import (
    MAX_AUTO_POOL_WORKERS,
    SMALL_RAM_HOST_GIB,
    HostMemoryTelemetry,
    PressureLevel,
    probe_host_memory_telemetry,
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
PREFLIGHT_SLOW_LOCAL_GATE_S = 120.0
_LOCAL_SWEEP_MIN_RAM_GIB = 3.5
_BASELINE_CANDIDATE_S_C11: dict[str, float] = {
    "solve": 0.45, "sweep": 0.60, "sla": 0.55,
    "compare-skus": 1.20, "matrix": 0.90, "ceiling": 1.50, "export": 0.30,
}
_BASELINE_CANDIDATE_S_PYTHON: dict[str, float] = {
    "solve": 12.0, "sweep": 18.0, "sla": 15.0,
    "compare-skus": 28.0, "matrix": 22.0, "ceiling": 35.0, "export": 3.0,
}
_PREFLIGHT_ACTIONS = (
    "1. List remote Linux servers with `mindie host list` and offload with "
    "`--target auto` or `--target <alias>`.",
    "2. Ensure native C11 accelerator is available (auto-built when gcc/clang is on PATH, "
    "or run `mindie doctor` to verify C11 accel).",
    "3. Narrow the search space (`--devices`, `--parallel`, `--top-k`, or fewer SKUs/scenarios).",
    "4. Explicitly acknowledge slow local execution with `--allow-slow-local` "
    "(optionally paired with `--budget-s <seconds>`).",
)

#: Execution labels.  Build availability is never execution coverage.
BACKEND_C11: Literal["c11_accel"] = "c11_accel"
BACKEND_PYTHON: Literal["python_fallback"] = "python_fallback"
BACKEND_PYTHON_REQUESTED: Literal["python"] = "python"
BACKEND_MIXED: Literal["c11_accel+python"] = "c11_accel+python"
BACKEND_UNOBSERVED: Literal["unobserved"] = "unobserved"
C_NATIVE_BACKENDS = frozenset({"c_native", "c_native_ready"})


class _Stringifiable(Protocol):
    def __str__(self) -> str: ...


_AdmissionValue = TypeVar("_AdmissionValue", PlainJsonValue, _Stringifiable)


@dataclass(frozen=True, slots=True)
class PreflightAdmissionResult:
    """Host evidence and decision before dispatching simulation candidates."""

    ok: bool
    status: Literal["admitted", "local_compute_insufficient"]
    error_code: Literal["local_compute_insufficient"] | None
    decision: Literal["local_admitted", "offload_recommended"]
    command: str
    available_ram_gib: float
    total_ram_gib: float
    swap_used_gib: float
    swap_used_pct: float
    pressure_level: PressureLevel
    safe_workers: int
    c11_active: bool
    candidate_count: int
    estimated_local_eta_s: float
    recommended_actions: tuple[str, ...]

    def to_dict(self) -> dict[str, _AdmissionValue]:
        """Return a fresh receipt for JSON serialization or generic error reporting."""
        receipt: dict[str, _AdmissionValue] = asdict(self)
        recommended_actions: list[PlainJsonValue] = list(self.recommended_actions)
        receipt["recommended_actions"] = recommended_actions
        return receipt


def evaluate_preflight_admission(
    command: str,
    *,
    candidate_count: int,
    safe_workers: int,
    c11_active: bool,
    telemetry: HostMemoryTelemetry | None = None,
    allow_slow_local: bool = False,
    budget_s: float | None = None,
    target: str | None = None,
) -> PreflightAdmissionResult:
    """Apply the local ETA and pressure gates using the admitted worker count."""
    if budget_s is not None and (not isfinite(budget_s) or budget_s <= 0.0):
        raise ValueError("preflight budget must be positive and finite")
    host = telemetry if telemetry is not None else probe_host_memory_telemetry()
    name = command.split()[-1]
    baseline = _BASELINE_CANDIDATE_S_C11 if c11_active else _BASELINE_CANDIDATE_S_PYTHON
    workers = max(1, safe_workers)
    eta = round(max(1, candidate_count) * baseline[name] / workers, 1)
    slow = eta > PREFLIGHT_SLOW_LOCAL_GATE_S
    constrained = workers == 1 and (host.total_gib <= SMALL_RAM_HOST_GIB or host.pressure_level != "ok")
    bypass = allow_slow_local or budget_s is not None or target not in (None, "", "local")
    below_local_sweep_floor = (
        target == "local" and name in {"solve", "matrix"} and host.available_gib < _LOCAL_SWEEP_MIN_RAM_GIB
    )
    offload = below_local_sweep_floor or not bypass and (
        (slow and (not c11_active or constrained))
        or (host.pressure_level == "critical" and candidate_count > 1)
    )
    return PreflightAdmissionResult(
        ok=not offload,
        status="local_compute_insufficient" if offload else "admitted",
        error_code="local_compute_insufficient" if offload else None,
        decision="offload_recommended" if offload else "local_admitted",
        command=command if " " in command else f"sim {name}",
        available_ram_gib=host.available_gib,
        total_ram_gib=host.total_gib,
        swap_used_gib=host.swap_used_gib,
        swap_used_pct=host.swap_used_pct,
        pressure_level=host.pressure_level,
        safe_workers=workers,
        c11_active=c11_active,
        candidate_count=candidate_count,
        estimated_local_eta_s=eta,
        recommended_actions=(
            (_PREFLIGHT_ACTIONS[0], f"Free local memory until {_LOCAL_SWEEP_MIN_RAM_GIB:g} GiB is available.")
            if below_local_sweep_floor else _PREFLIGHT_ACTIONS if offload else ()
        ),
    )


@dataclass(frozen=True, slots=True)
class NativeExecutionReadiness:
    """Independent evidence for the host C11 engine and the packaged CANN ABI."""

    c11_available: bool
    native_step_verified: bool
    abi_snapshot_ready: bool
    backend: Literal["c11_accel", "python_fallback"]
    reason: str | None


def _native_engine_status(*, compile_accel: bool) -> tuple[bool, bool, str | None]:
    from .prediction.runtime import accel_build, accel_sync

    if _native_execution_disabled():
        return False, False, "c11_disabled_by_env"
    try:
        status = accel_build.build_accel(check_only=not compile_accel or accel_sync.accel_read_only())
    except TimeoutError:
        raise
    except (OSError, RuntimeError, MemoryError) as error:
        return False, False, f"native_probe_failed:{type(error).__name__}"
    return _native_smoke_status(status)


def _native_execution_disabled() -> bool:
    from .prediction.runtime import accel_sync

    return accel_sync.resolve_mode() == "python"


def _native_smoke_status(status: JsonObject) -> tuple[bool, bool, str | None]:
    path = status.get("cache_path")
    available = bool(status.get("library_ready") and isinstance(path, str) and path)
    if _native_execution_disabled():
        return available, False, "c11_disabled_by_env"

    if not available or not isinstance(path, str):
        return False, False, str(status.get("reason") or "c11_library_unavailable")
    try:
        verified = _probe_native_step(path, status)
        return True, verified, None if verified else "native_step_unverified"
    except TimeoutError:
        raise
    except (OSError, RuntimeError, MemoryError) as error:
        return available, False, f"native_probe_failed:{type(error).__name__}"


def probe_preflight_c11() -> bool:
    """Verify the cached native engine without compiling or loading ABI catalogs."""
    _, verified, _ = _native_engine_status(compile_accel=False)
    return verified


def probe_native_execution_readiness(*, compile_accel: bool = False) -> NativeExecutionReadiness:
    """Verify a native task and inspect sealed CANN catalogs with optional C11 compilation."""
    c11_available, native_step_verified, reason = _native_engine_status(compile_accel=compile_accel)
    reasons = [reason] if reason else []
    abi_snapshot_ready = False

    try:
        archs = registered_soc_archs()
        registry = resolve_abi_registry()
        abi_snapshot_ready = all(arch in registry.archs and registry.get_snapshot(arch).entries for arch in archs)
        if not abi_snapshot_ready:
            reasons.append("abi_snapshots_incomplete")
    except TimeoutError:
        raise
    except (OSError, ValueError) as error:
        reasons.append(f"abi_snapshot_probe_failed:{type(error).__name__}")

    return NativeExecutionReadiness(
        c11_available, native_step_verified, abi_snapshot_ready,
        BACKEND_C11 if native_step_verified else BACKEND_PYTHON,
        ", ".join(reasons) or None,
    )


def _compiler_identity() -> tuple[bool, str | None, str | None]:
    """``(available, basename, reason)`` without exposing a host path."""
    from .prediction.runtime import accel_build
    try:
        path, reason = accel_build.discover_compiler()
    except TimeoutError:
        raise
    except (OSError, RuntimeError) as error:
        return False, None, f"compiler_probe_failed:{error}"
    if not path.present:
        return False, None, reason
    return True, os.path.basename(path.value), None


class HostEnvironment(TypedDict):
    engine_backend: str
    execution_backend: str
    c11_accel_available: bool
    c11_accel_active: bool
    compiler_available: bool
    compiler: str | None
    compiler_reason: str | None
    library_ready: bool
    library_reason: str | None
    accel_reason: str | None
    host_cpu_count: int
    host_total_ram_gib: float
    host_available_ram_gib: float
    platform: str
    warnings: list[str]
    native_step_verified: NotRequired[bool]
    native_smoke_reason: NotRequired[str | None]
    cache_hit: NotRequired[bool]
    execution_observed: NotRequired[bool]
    native_steps: NotRequired[int]
    python_steps: NotRequired[int]
    workers_used: NotRequired[int]


class _ServerSpec(TypedDict):
    min_cpu_cores: int
    min_ram_gib: int
    requires_c11_compiler: bool


class AgentAdvisory(TypedDict):
    offload_recommended: bool
    severity: Literal["warn", "info", "ok"]
    reasons: list[str]
    recommended_server_spec: _ServerSpec
    agent_steps: list[str]


class ExecutionTelemetry(TypedDict):
    execution_backend: str
    native_steps: int
    python_steps: int
    workers_reporting_build: int
    fallback_reasons: list[str]


@dataclass(frozen=True, slots=True)
class ReplayStepCounts:
    """Integration steps on one Engine, independent of the number of kernels."""

    native_steps: int
    python_steps: int
    backend: str

    @classmethod
    def from_status(cls, status: JsonObject) -> ReplayStepCounts:
        native, python = status.get("native_steps"), status.get("python_steps")
        if type(native) is not int or type(python) is not int or native < 0 or python < 0:
            raise ValueError("invalid_replay_engine_step_counts")
        return cls(native, python, canonical_engine_backend(status))


def probe_host_environment(*, ensure_accel: bool = False, verify_accel: bool = False) -> HostEnvironment:
    """Inspect usable CPU/RAM headroom, compiler availability and build state."""
    from .prediction.runtime import accel_build, accel_sync
    cpu_count = usable_cpu_count()
    total_ram_gib, avail_ram_gib = probe_memory_gib()
    compiler_available, compiler_name, compiler_reason = _compiler_identity()
    disabled = _native_execution_disabled()
    may_build = ensure_accel and compiler_available and not accel_sync.accel_read_only() and not disabled
    build_status = accel_build.build_accel(check_only=not may_build)
    library_ready = bool(build_status.get("ok") and build_status.get("library_ready"))
    verified = False
    smoke_reason = None
    if verify_accel:
        _, verified, smoke_reason = _native_smoke_status(build_status)
    warnings: list[str] = []
    if disabled:
        warnings.append("C11 execution is disabled by the current Sim backend policy.")
    elif not compiler_available and not library_ready:
        warnings.append(
            "No C compiler (clang/gcc/cc/cl.exe) detected on PATH; "
            "`mindie sim` uses the Python Engine in auto mode."
        )
    elif not library_ready and not accel_sync.auto_build_allowed():
        warnings.append("No cached C11 library is available and automatic compilation is disabled.")
    elif not library_ready:
        warnings.append(
            f"C11 _engine_accel is not built yet ({build_status.get('reason')}); "
            "it auto-builds on the next `mindie sim` compute command when a C compiler is on PATH "
            "(or run `mindie doctor` to verify)."
        )
    backend: str
    if disabled:
        backend = BACKEND_PYTHON_REQUESTED
    elif verify_accel:
        backend = BACKEND_C11 if verified else BACKEND_PYTHON
    elif library_ready or (compiler_available and accel_sync.auto_build_allowed()):
        backend = BACKEND_UNOBSERVED
    else:
        backend = BACKEND_PYTHON
    library_reason = None if library_ready else str(build_status.get("reason") or "unavailable")
    host: HostEnvironment = {
        "engine_backend": backend,
        "execution_backend": backend,
        "c11_accel_available": library_ready,
        "c11_accel_active": False,
        "execution_observed": False,
        "compiler_available": compiler_available,
        "compiler": compiler_name,
        "compiler_reason": compiler_reason,
        "library_ready": library_ready,
        "library_reason": library_reason,
        "accel_reason": "c11_disabled_by_env" if disabled else smoke_reason or library_reason,
        "host_cpu_count": cpu_count,
        "host_total_ram_gib": total_ram_gib,
        "host_available_ram_gib": avail_ram_gib,
        "platform": platform.platform(),
        "warnings": warnings,
    }
    if verify_accel:
        host["native_step_verified"] = verified
        host["native_smoke_reason"] = smoke_reason
        host["cache_hit"] = bool(build_status.get("cache_hit"))
        host["native_steps"] = 0
    return host


def _step_count(value: JsonTree) -> int:
    return int(value) if isinstance(value, (str, int, float)) and value else 0


def canonical_engine_backend(status: Mapping[str, JsonTree] | None) -> str:
    """Truthful label from real execution counters, never from build state.

    ``backend="python"`` stays Python even when a compiled library exists, and
    an attached-but-unused kernel is not reported as native execution.
    """
    if not isinstance(status, Mapping):
        return BACKEND_PYTHON
    if str(status.get("requested") or status.get("accel_backend") or "") in {
            BACKEND_PYTHON_REQUESTED, "py"}:
        return BACKEND_PYTHON_REQUESTED
    native_steps = _step_count(status.get("native_steps"))
    python_steps = _step_count(status.get("python_steps"))
    if native_steps <= 0:
        return BACKEND_PYTHON
    if python_steps > 0:
        return BACKEND_MIXED
    return BACKEND_C11


def aggregate_execution_telemetry(statuses: Iterable[Mapping[str, JsonTree] | None] | None) -> ExecutionTelemetry:
    """Sum worker execution counters into one honest coverage record."""
    native = python = build_true = 0
    observed = requested = 0
    reasons: list[str] = []
    for status in statuses or ():
        if not isinstance(status, Mapping):
            continue
        observed += 1
        requested += int(canonical_engine_backend(status) == BACKEND_PYTHON_REQUESTED)
        native += _step_count(status.get("native_steps"))
        python += _step_count(status.get("python_steps"))
        if status.get("c11_accel_available") or status.get("toolchain_ready"):
            build_true += 1
        reason = status.get("fallback_reason") or status.get("accel_reason")
        if reason and str(reason) not in reasons:
            reasons.append(str(reason))
    backend: str
    if native and python:
        backend = BACKEND_MIXED
    elif native:
        backend = BACKEND_C11
    elif observed and observed == requested:
        backend = BACKEND_PYTHON_REQUESTED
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
    engine: NativeRuntime | None = None,
    telemetry: ExecutionTelemetry | None = None,
    workers_used: int = 1,
    estimated_work_units: int = 1,
) -> tuple[HostEnvironment, AgentAdvisory]:
    """Build ``(runtime_environment, agent_advisory)`` for CLI/API outputs."""
    from .prediction.runtime import accel_bridge
    host = probe_host_environment(ensure_accel=False)
    if telemetry is not None:
        if engine is not None:
            raise ValueError("conflicting_engine_telemetry")
        host["execution_backend"] = host["engine_backend"] = telemetry["execution_backend"]
        host["native_steps"], host["python_steps"] = telemetry["native_steps"], telemetry["python_steps"]
        host["c11_accel_active"] = telemetry["native_steps"] > 0
        host["execution_observed"] = telemetry["native_steps"] + telemetry["python_steps"] > 0
        if host["c11_accel_active"]:
            host["accel_reason"] = None
        elif telemetry["fallback_reasons"]:
            host["accel_reason"] = ", ".join(telemetry["fallback_reasons"])
    elif engine is not None:
        status = accel_bridge.accel_status(engine)
        host["execution_backend"] = canonical_engine_backend(status)
        host["engine_backend"] = host["execution_backend"]
        host["native_steps"] = _step_count(status.get("native_steps"))
        host["python_steps"] = _step_count(status.get("python_steps"))
        fallback = status.get("fallback_reason")
        host["accel_reason"] = fallback if isinstance(fallback, str) else None
        host["c11_accel_active"] = _step_count(status.get("native_steps")) > 0
        host["execution_observed"] = host["native_steps"] + host["python_steps"] > 0
    host["workers_used"] = max(1, int(workers_used))
    return host, _agent_offload_guidance(host, estimated_work_units=estimated_work_units)


def _agent_offload_guidance(host: HostEnvironment, *, estimated_work_units: int) -> AgentAdvisory:
    offload_recommended = (
        host["execution_backend"] == BACKEND_PYTHON
        or host["host_cpu_count"] <= LOW_CORE_THRESHOLD
        or (0.0 < host["host_available_ram_gib"] < LOW_RAM_GIB_THRESHOLD)
        or (estimated_work_units >= HEAVY_WORK_UNIT_THRESHOLD
            and host["host_cpu_count"] < RECOMMENDED_OFFLOAD_CORES // 2)
    )
    reasons: list[str] = list(host["warnings"])
    if host["execution_backend"] == BACKEND_PYTHON and not reasons:
        reasons.append(host.get("native_smoke_reason") or "Native C11 step execution has not been observed.")
    if 0.0 < host["host_available_ram_gib"] < LOW_RAM_GIB_THRESHOLD:
        reasons.append(f"Only {host['host_available_ram_gib']} GiB of RAM is available.")
    if host["host_cpu_count"] <= LOW_CORE_THRESHOLD or (
        estimated_work_units >= HEAVY_WORK_UNIT_THRESHOLD
        and host["host_cpu_count"] < RECOMMENDED_OFFLOAD_CORES // 2
    ):
        reasons.append(
            f"Only {host['host_cpu_count']} usable CPU cores; multi-SKU/SLA/sweep "
            f"workloads run faster on >= {RECOMMENDED_OFFLOAD_CORES}-core servers."
        )
    return {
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
            "1. List SSH hosts with `mindie host list` and check connectivity with `mindie remote probe`.",
            "2. Select a Linux server with >= 32 usable cores, >= 64 GiB free RAM, gcc/clang.",
            "3. Run `mindie doctor` on the remote host to verify C11 accel readiness (auto-builds on first `mindie sim` run).",
            "4. Run `mindie sim sweep ... --jobs auto` or `mindie sim ceiling ...`.",
        ] if offload_recommended else [],
    }


def emit_heavy_run_notice(command: str, *, workers: int, work_units: int) -> None:
    """Emit an immediate one-line stderr notice before heavy degraded runs."""
    env, advisory = build_runtime_environment(
        workers_used=workers, estimated_work_units=work_units)
    if not advisory["offload_recommended"]:
        return
    reason = "; ".join(advisory["reasons"]) or "large simulation batch"
    sys.stderr.write(
        f"[mindie sim {command}] advisory: backend={env['execution_backend']} "
        f"workers={workers}/{env['host_cpu_count']}cpu "
        f"avail_ram={env['host_available_ram_gib']}GiB ({reason}). "
        f"Run `mindie doctor` for host/accel readiness.\n")
    sys.stderr.flush()


def doctor_report(*, compile_accel: bool = True) -> dict[str, PlainJsonValue]:
    """Build and verify C11 ``_engine_accel`` and report agent readiness."""
    host = probe_host_environment(ensure_accel=compile_accel, verify_accel=True)
    recommended = resolve_jobs("auto", task_count=MAX_AUTO_POOL_WORKERS)
    advisory = _agent_offload_guidance(host, estimated_work_units=HEAVY_WORK_UNIT_THRESHOLD)
    return plain_json_object(normalize_json_object({
        "ok": bool(host["native_step_verified"]),
        "runtime_environment": host,
        "recommended_auto_workers": recommended,
        "agent_offload_guidance": advisory,
    }))
