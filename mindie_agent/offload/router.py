# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Deterministic T0-T3 offload router, machine selector, lease injector, and SIM-11 doctor aggregator.

[Invariants]
- Automatic CPU placement reads local inventory and fresh probe evidence. Explicit registered targets may be probed.
- Never calls check_local_ram_circuit_breaker() on T0 or remote decisions.
- Never requests or holds any HostQueue NPU lease for T1/T2 CPU offload or any `sim` workload.
- SIM-11 readiness requires execution and ABI evidence from the public Sim advisor.
  Doctor sizing defaults to a single work unit.
- Zero imports of torch, torch_npu, mcp, knowledge, diagnostics, debugger, install, or exp.
[Timeouts & Locks] Remote doctor probing is bounded by PROBE_GLOBAL_DEADLINE_S (15s); local doctor <5s.
[Side-Effect Policy] Local routing and doctor default (compile_accel=False) perform zero disk writes.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import json
import math
import re
import sys
import time
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from mindie_agent.coord.api import (
    DEFAULT_HEARTBEAT_INTERVAL_S,
    DEFAULT_HOST_STATE_DIR,
    HOST_QUEUE_PROTOCOL_VERSION,
    PROBE_CACHE_TTL_S,
    PROBE_GLOBAL_DEADLINE_S,
    STOP_DRAIN_S,
    STOP_GRACE_S,
    FleetProbeSnapshot,
    HostProbeResult,
    LeaseReceipt,
    MachineRecord,
)
from mindie_agent.coord.fleet_probe import probe_hosts, read_probe_cache_entries
from mindie_agent.coord.host_queue_client import HostQueueClient, remote_db_path, remote_script_path
from mindie_agent.coord.machines import MachinesRegistry, MachinesRegistryError, load_machines
from mindie_agent.core.api import (
    ExitCode,
    InputRepairHint,
    LocalRamCheckResult,
    MindieCoreError,
    check_local_ram_circuit_breaker,
    detect_host_spec,
    record_degraded,
    safe_read_bounded,
    which_native,
)
from mindie_agent.core.ascend_env import parse_visible_devices
from mindie_agent.core.platform import (
    SwapMetricKind,
    darwin_memory_pressure_reason,
    read_local_swap_usage,
)
from mindie_agent.core.result import unwrap_mindie_result
from mindie_agent.core.task_target import resolve_task_target
from mindie_agent.offload.api import (
    DoctorReadinessReport,
    DoctorSeverity,
    ExecutionBackend,
    LeaseEnvInjection,
    OffloadDecision,
    OffloadPolicy,
    WorkloadTier,
)
from mindie_agent.remote.api import SUBREAPER_EXIT_HOOK_TIMEOUT_MS

__all__ = (
    "HEAVY_WORK_UNIT_THRESHOLD",
    "LOW_AVAIL_RAM_AUTO_OFFLOAD_GIB",
    "MAX_AUTO_POOL_WORKERS",
    "MIN_REMOTE_AVAIL_RAM_GIB",
    "REMOTE_FIRST_WORK_UNIT_THRESHOLD",
    "SMALL_LOCAL_CORES",
    "SMALL_LOCAL_RAM_GIB",
    "SWAP_AUTO_OFFLOAD_PCT",
    "SWAP_CIRCUIT_BREAKER_PCT",
    "LocalProbeSnapshot",
    "LocalRamCircuitBreakerError",
    "OffloadRoutingError",
    "RemoteHostCandidate",
    "build_subreaper_lease_attachment",
    "collect_doctor_readiness",
    "machines_to_candidates",
    "parse_lease_receipt",
    "probe_local_environment",
    "register_sim_advisor_loader",
    "resolve_heavy_guard_fast_flag",
    "route_workload",
    "run_fixed_sim_doctor_report",
    "select_cpu_offload_host",
    "validate_active_lease",
)

HEAVY_WORK_UNIT_THRESHOLD: int = 8
REMOTE_FIRST_WORK_UNIT_THRESHOLD: int = 4
SWAP_AUTO_OFFLOAD_PCT: float = 75.0
SWAP_CIRCUIT_BREAKER_PCT: float = 80.0
LOW_AVAIL_RAM_AUTO_OFFLOAD_GIB: float = 4.0
MIN_REMOTE_AVAIL_RAM_GIB: float = 8.0
SMALL_LOCAL_RAM_GIB: float = 16.0
SMALL_LOCAL_CORES: int = 10
MAX_AUTO_POOL_WORKERS: int = 32
_GIB: float = float(1024**3)
_FALLBACK_MIN_REMOTE_CORES: int = 16
_SHM_PREFIX: str = "/dev/shm/mindie-sim-"
_WORKFLOW_SHM_PREFIX: str = "/dev/shm/mindie-work-"
_C_COMPILERS: tuple[str, ...] = ("cc", "gcc", "clang", "cl")
_DEP_NAME_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)")
_HEAVY_CPU_COMMANDS: frozenset[str] = frozenset(
    {
        "solve",
        "sweep",
        "matrix",
        "screen",
        "optimize",
        "model-ceiling",
        "model-advisor",
        "ceiling",
        "advisor",
    }
)
_HEAVY_MULTI_CELL_COMMANDS: frozenset[str] = frozenset(
    {"sweep", "matrix", "solve", "optimize", "model-ceiling"}
)
_EXPOSED_FAST_MODE_FLAGS: Mapping[tuple[str, str], tuple[str, ...]] = {
    ("workflow", "model-ceiling"): ("--analytical-only", "--analytical-preview"),
    ("workflow", "model-advisor"): ("--analytical-only", "--analytical-preview"),
}
_FAST_MODE_CANDIDATE_FLAGS: tuple[str, ...] = ("--analytical-only", "--fast", "--analytical-preview")


class OffloadRoutingError(MindieCoreError):
    """Structured fail-fast error raised when workload routing cannot proceed."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str,
        remediation: str = "",
        exit_code: ExitCode = ExitCode.USAGE_ERROR,
        input_repair: tuple[InputRepairHint, ...] = (),
    ) -> None:
        super().__init__(
            message,
            error_code=error_code,
            remediation=remediation,
            reportable=False,
            exit_code=exit_code,
        )
        self.input_repair = input_repair


class LocalRamCircuitBreakerError(OffloadRoutingError):
    """Raised when local RAM or swap/commit saturation fails the circuit breaker for local runs."""

    def __init__(
        self,
        message: str,
        *,
        available_gib: float,
        required_gib: float,
        recommended_target: str | None = None,
        swap_used_pct: float = 0.0,
        swap_saturated: bool = False,
        metric_kind: SwapMetricKind = "swap",
        commit_used_pct: float = 0.0,
        input_repair: tuple[InputRepairHint, ...] = (),
    ) -> None:
        remediation = (
            f"Switch to remote offload via '--target {recommended_target}'"
            if recommended_target
            else "Configure a Linux offload host via `mindie host add <alias>` and use '--target auto', "
            "or reduce batch/work_units."
        )
        super().__init__(
            message,
            error_code="LOCAL_RAM_CIRCUIT_BREAKER",
            remediation=remediation,
            exit_code=ExitCode.RUNTIME_ERROR,
            input_repair=input_repair,
        )
        self.available_gib = available_gib
        self.required_gib = required_gib
        self.recommended_target = recommended_target
        self.swap_used_pct = swap_used_pct
        self.swap_saturated = swap_saturated
        self.metric_kind = metric_kind
        self.commit_used_pct = commit_used_pct


@dataclass(frozen=True, slots=True)
class LocalProbeSnapshot:
    """Local compute and pressure snapshot. Darwin swap_used_pct is relative to physical RAM."""

    cpu_count: int
    total_ram_gib: float
    available_ram_gib: float
    c11_accel_available: bool = False
    c11_accel_active: bool = False
    compiler_available: bool = False
    compiler_name: str | None = None
    c11_abi_version: int | None = None
    execution_backend: ExecutionBackend | None = None
    sim_version: str | None = None
    profiler_version: str | None = None
    profiler_sim_decoupled: bool = True
    swap_total_gib: float = 0.0
    swap_used_gib: float = 0.0
    swap_used_pct: float = 0.0
    swap_metric_kind: SwapMetricKind = "swap"
    commit_total_gib: float = 0.0
    commit_used_gib: float = 0.0
    commit_used_pct: float = 0.0
    vm_pressure_level: int = 0
    native_step_verified: bool = False

    @property
    def c11_ready(self) -> bool:
        return self.c11_accel_active


@dataclass(frozen=True, slots=True)
class RemoteHostCandidate:
    """Read-only host summary extracted from ~/.mindie/machines.json for CPU offload selection."""

    host_id: str
    ssh_host: str
    ssh_port: int = 22
    os_family: str = "linux"
    reachable: bool | None = True
    cpu_cores: int = 0
    ram_gib: float = 0.0
    c11_compiler_available: bool | None = True
    c11_accel_cached: bool = False
    container_name: str | None = None
    available_ram_gib: float | None = None


def _parse_int_strict(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise OffloadRoutingError(
            f"{field_name} must be an integer, got {value!r}",
            error_code="INVALID_LEASE_RECEIPT",
            remediation="Provide a valid mindie-lease-receipt/1 JSON payload.",
        )
    return value


def _detect_local_compiler() -> tuple[bool, str | None]:
    for name in _C_COMPILERS:
        found = which_native(name)
        if found is not None:
            return True, name
    return False, None


_SIM_ADVISOR_LOADER: Callable[[], _SimDoctorAdvisor | None] | None = None


def register_sim_advisor_loader(loader: Callable[[], _SimDoctorAdvisor | None] | None) -> None:
    """Register a lazy loader for optional sim runtime advisor (injected by bridges)."""
    global _SIM_ADVISOR_LOADER
    _SIM_ADVISOR_LOADER = loader


def _has_local_module(module_name: str) -> bool:
    parts = module_name.split(".")
    if not module_name or any(not p for p in parts):
        return False
    return all(importlib.util.find_spec(".".join(parts[:i])) is not None for i in range(1, len(parts) + 1))


def _installed_package_version(dist_name: str) -> str | None:
    bundled_module = {
        "mindie-sim": "mindie_agent.sim",
        "mindie-profiler": "mindie_agent.profiler",
    }.get(dist_name)
    if bundled_module is not None:
        if not _has_local_module(bundled_module):
            return None
        try:
            return importlib.metadata.version("mindie-agent")
        except importlib.metadata.PackageNotFoundError:
            return sys.modules["mindie_agent"].__version__
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError as exc:
        record_degraded("package_version_unavailable", type(exc).__name__)
        return None


def _installed_package_metadata(dist_name: str) -> tuple[str | None, tuple[str, ...]]:
    bundled_module = {
        "mindie-sim": "mindie_agent.sim",
        "mindie-profiler": "mindie_agent.profiler",
    }.get(dist_name)
    if bundled_module is not None and _has_local_module(bundled_module):
        return _installed_package_version(dist_name), ()
    try:
        dist = importlib.metadata.distribution(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return _installed_package_version(dist_name), ()
    return dist.version, tuple(dist.requires or ())


def _check_profiler_sim_decoupled(requires: Sequence[str] | None = None) -> bool:
    """Verify mindie-profiler declares zero hard dependency on mindie-sim (AC-06)."""
    reqs = _installed_package_metadata("mindie-profiler")[1] if requires is None else requires
    for req in reqs:
        # Optional extras (`; extra == ...`) are allowed; hard runtime deps on mindie-sim are not.
        if "; extra ==" in req or ";extra==" in req:
            continue
        match = _DEP_NAME_RE.match(req)
        if match and match.group(1).lower().replace("_", "-") == "mindie-sim":
            return False
    return True


def probe_local_environment(
    *,
    compile_accel: bool = False,
    advisor_module: _SimDoctorAdvisor | None = None,
) -> LocalProbeSnapshot:
    """Collect a read-only local host capability snapshot (zero disk writes when compile_accel=False)."""
    sim_ver = _installed_package_version("mindie-sim")
    advisor = advisor_module
    if advisor is None and sim_ver is not None and _SIM_ADVISOR_LOADER is not None:
        advisor = _SIM_ADVISOR_LOADER()
        if advisor is None:
            raise OffloadRoutingError("Sim advisor loader returned no readiness probe.", error_code="SIM_READINESS_UNCONFIRMED")
    report = run_fixed_sim_doctor_report(advisor, compile_accel=compile_accel) if advisor is not None else None
    return _local_probe_snapshot(sim_ver, report)


def _local_probe_snapshot(sim_ver: str | None, report: Mapping[str, Any] | None) -> LocalProbeSnapshot:
    spec = detect_host_spec()
    compiler_ok, compiler_name = _detect_local_compiler()
    prof_ver, prof_reqs = _installed_package_metadata("mindie-profiler")
    prof_decoupled = _check_profiler_sim_decoupled(prof_reqs)
    c11_avail = False
    c11_active = False
    native_step_verified = False
    abi_ver: int | None = None
    backend: ExecutionBackend | None = None
    if report is not None:
        env = report["runtime_environment"]
        c11_avail, c11_active, backend, abi_ver = _read_execution_evidence(env)
        native_step_verified = env.get("native_step_verified") is True

    swap = read_local_swap_usage()
    return LocalProbeSnapshot(
        cpu_count=max(1, spec.cpu_count),
        total_ram_gib=round(spec.mem_total_bytes / _GIB, 3),
        available_ram_gib=round(spec.mem_available_bytes / _GIB, 3),
        c11_accel_available=c11_avail,
        c11_accel_active=c11_active,
        compiler_available=compiler_ok,
        compiler_name=compiler_name,
        c11_abi_version=abi_ver,
        execution_backend=backend,
        sim_version=sim_ver,
        profiler_version=prof_ver,
        profiler_sim_decoupled=prof_decoupled,
        swap_total_gib=round(swap.total_bytes / _GIB, 3),
        swap_used_gib=round(swap.used_bytes / _GIB, 3),
        swap_used_pct=swap.used_pct,
        swap_metric_kind=swap.metric_kind,
        commit_total_gib=round(swap.commit_total_bytes / _GIB, 3),
        commit_used_gib=round(swap.commit_used_bytes / _GIB, 3),
        commit_used_pct=swap.commit_used_pct,
        vm_pressure_level=swap.vm_pressure_level,
        native_step_verified=native_step_verified,
    )


def _normalize_execution_backend(raw: object, *, c11_active: bool) -> ExecutionBackend:
    if c11_active and raw in ("c11", "c11_accel"):
        return "c11"
    if c11_active and raw == "c11_accel+python":
        return "c11_accel+python"
    if not c11_active and raw == "python_fallback":
        return "python_fallback"
    if not c11_active and raw == "python":
        return "python"
    raise OffloadRoutingError(
        f"Sim reported backend {raw!r} with c11_accel_active={c11_active!r}.",
        error_code="SIM_READINESS_UNCONFIRMED",
    )


def _read_execution_evidence(
    env: Mapping[str, Any],
) -> tuple[bool, bool, ExecutionBackend, int | None]:
    available = env.get("c11_accel_available")
    active = env.get("c11_accel_active")
    abi = env.get("c11_abi_version")
    native_steps = env.get("native_steps")
    if (
        type(available) is not bool
        or type(active) is not bool
        or (active and not available)
        or (active and (type(abi) is not int or abi <= 0))
        or (native_steps is not None and (type(native_steps) is not int or native_steps < 0 or active != (native_steps > 0)))
        or (available and not active and native_steps is None)
    ):
        raise OffloadRoutingError(
            "Sim did not provide consistent execution and C11 ABI evidence.",
            error_code="SIM_READINESS_UNCONFIRMED",
        )
    return available, active, _normalize_execution_backend(
        env.get("execution_backend"), c11_active=active,
    ), abi if active else None


def _observed_ram_gib(value: object) -> float | None:
    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
        return float(value)
    return None


def _record_extras_dict(record: MachineRecord) -> dict[str, Any]:
    extras = record.extra_fields
    if isinstance(extras, Mapping):
        return {str(k): v for k, v in extras.items()}
    out: dict[str, Any] = {}
    for pair in extras:
        if isinstance(pair, tuple) and len(pair) == 2:
            out[str(pair[0])] = pair[1]
    return out


def _candidate_from_machine_record(record: MachineRecord) -> RemoteHostCandidate:
    extras = _record_extras_dict(record)
    tags = {t.strip().lower() for t in record.tags}
    os_family = str(extras.get("os_family") or "linux").strip().lower() or "linux"
    for tag in tags:
        if tag.startswith("os:"):
            os_family = tag.split(":", 1)[1] or os_family
    if "unreachable" in tags or "offline" in tags:
        reachable: bool | None = False
    elif "reachable" in extras and extras["reachable"] is not None:
        reachable = bool(extras["reachable"])
    else:
        reachable = True
    c11_compiler: bool | None = not ("no_c11" in tags or "no-c11" in tags)
    c11_cached = "c11_cached" in tags or "c11-cached" in tags or "c11_accel_cached" in tags

    cpu_cores = 0
    ram_gib = 0.0
    if record.hardware is not None:
        if record.hardware.cpu_cores is not None:
            cpu_cores = max(0, int(record.hardware.cpu_cores))
        if record.hardware.memory_total_mb is not None and record.hardware.memory_total_mb > 0:
            ram_gib = record.hardware.memory_total_mb / 1024.0

    container_name = record.container.name if record.container is not None else None
    return RemoteHostCandidate(
        host_id=record.alias,
        ssh_host=record.ssh_host,
        ssh_port=record.ssh_port,
        os_family=os_family,
        reachable=reachable,
        cpu_cores=cpu_cores,
        ram_gib=round(ram_gib, 3),
        c11_compiler_available=c11_compiler,
        c11_accel_cached=c11_cached,
        container_name=container_name,
    )


def _candidate_from_mapping(alias: str, data: Mapping[str, Any]) -> RemoteHostCandidate:
    hw = data.get("hardware") if isinstance(data.get("hardware"), Mapping) else {}
    raw_cores = data.get("cpu_cores", hw.get("cpu_cores"))
    cpu_cores = raw_cores if type(raw_cores) is int and raw_cores > 0 else 0
    available_ram_gib = _observed_ram_gib(data.get("available_ram_gib"))
    total_mb = _observed_ram_gib(hw.get("memory_total_mb"))
    ram_gib = _observed_ram_gib(data.get("ram_gib"))
    if ram_gib is None:
        ram_gib = total_mb / 1024.0 if total_mb is not None else (available_ram_gib or 0.0)

    container_name: str | None = None
    container = data.get("container")
    if isinstance(container, Mapping) and container.get("name"):
        container_name = str(container["name"])
    elif isinstance(container, str) and container:
        container_name = container

    tags = {str(t).strip().lower() for t in data.get("tags", ())}
    os_family = str(data.get("os_family", "linux")).strip().lower() or "linux"
    for tag in tags:
        if tag.startswith("os:"):
            os_family = tag.split(":", 1)[1] or os_family

    reachable_val = data.get("reachable")
    if "unreachable" in tags or "offline" in tags:
        reachable: bool | None = False
    elif reachable_val is not None:
        reachable = bool(reachable_val)
    else:
        reachable = True

    c11_val = data.get("c11_compiler_available")
    if c11_val is None:
        c11_compiler: bool | None = not ("no_c11" in tags or "no-c11" in tags)
    else:
        c11_compiler = bool(c11_val)

    c11_cached = bool(
        data.get("c11_accel_cached", False)
        or "c11_cached" in tags
        or "c11-cached" in tags
        or "c11_accel_cached" in tags
    )

    return RemoteHostCandidate(
        host_id=str(data.get("host_id") or data.get("alias") or alias),
        ssh_host=str(data.get("ssh_host") or data.get("host") or alias),
        ssh_port=int(data.get("ssh_port", data.get("port", 22)) or 22),
        os_family=os_family,
        reachable=reachable,
        cpu_cores=max(0, cpu_cores),
        ram_gib=round(max(0.0, ram_gib), 3),
        c11_compiler_available=c11_compiler,
        c11_accel_cached=c11_cached,
        container_name=container_name,
        available_ram_gib=round(available_ram_gib, 3) if available_ram_gib is not None else None,
    )


ProbeSnapshotInput = FleetProbeSnapshot | Mapping[str, HostProbeResult] | Sequence[HostProbeResult] | None


def _normalize_probe_snapshot(probe_snapshot: ProbeSnapshotInput) -> dict[str, HostProbeResult]:
    if probe_snapshot is None:
        return {}
    if isinstance(probe_snapshot, FleetProbeSnapshot):
        return {h.alias: h for h in probe_snapshot.hosts}
    if isinstance(probe_snapshot, Mapping):
        return {str(k): v for k, v in probe_snapshot.items() if isinstance(v, HostProbeResult)}
    return {h.alias: h for h in probe_snapshot if isinstance(h, HostProbeResult)}


def _fresh_probe_map(probe_snapshot: ProbeSnapshotInput, now: float) -> dict[str, HostProbeResult]:
    fresh: dict[str, HostProbeResult] = {}
    for alias, probe in _normalize_probe_snapshot(probe_snapshot).items():
        try:
            probed_at = datetime.fromisoformat(probe.probed_at)
        except ValueError:
            continue
        if probed_at.tzinfo is not None and 0.0 <= now - probed_at.timestamp() <= PROBE_CACHE_TTL_S:
            fresh[alias] = probe
    return fresh


def _apply_probe_result_to_candidate(
    cand: RemoteHostCandidate,
    probe_res: HostProbeResult,
    *,
    manual_offline: bool = False,
) -> RemoteHostCandidate:
    """Overlay fresh reachability and current available RAM from a HostProbeResult."""
    if not probe_res.reachable or probe_res.error_code not in (None, "npu_smi_failed"):
        return RemoteHostCandidate(
            host_id=cand.host_id,
            ssh_host=cand.ssh_host,
            ssh_port=cand.ssh_port,
            os_family=cand.os_family,
            reachable=False,
            cpu_cores=cand.cpu_cores,
            ram_gib=cand.ram_gib,
            c11_compiler_available=cand.c11_compiler_available,
            c11_accel_cached=cand.c11_accel_cached,
            container_name=cand.container_name,
        )
    cpu_cores = cand.cpu_cores
    ram_gib = cand.ram_gib
    available_ram_gib: float | None = None
    hw = probe_res.hardware
    raw_cores = hw.cpu_cores if hw is not None and hw.cpu_cores is not None else probe_res.cpu_cores
    raw_total = hw.memory_total_mb if hw is not None and hw.memory_total_mb is not None else probe_res.memory_total_mb
    raw_avail = hw.memory_avail_mb if hw is not None and hw.memory_avail_mb is not None else probe_res.memory_avail_mb
    if raw_cores is not None:
        cpu_cores = max(0, int(raw_cores))
    if raw_total is not None and raw_total > 0:
        ram_gib = round(raw_total / 1024.0, 3)
    observed_mb = _observed_ram_gib(raw_avail)
    if observed_mb is not None:
        available_ram_gib = round(observed_mb / 1024.0, 3)
        if ram_gib <= 0.0:
            ram_gib = available_ram_gib
    return RemoteHostCandidate(
        host_id=cand.host_id,
        ssh_host=cand.ssh_host,
        ssh_port=cand.ssh_port,
        os_family=cand.os_family,
        reachable=not manual_offline,
        cpu_cores=cpu_cores,
        ram_gib=ram_gib,
        c11_compiler_available=cand.c11_compiler_available,
        c11_accel_cached=cand.c11_accel_cached,
        container_name=cand.container_name,
        available_ram_gib=available_ram_gib,
    )


def _overlay_probe_map(
    candidates: Sequence[RemoteHostCandidate],
    probe_map: Mapping[str, HostProbeResult],
    *,
    records_by_alias: Mapping[str, MachineRecord] | None = None,
) -> tuple[RemoteHostCandidate, ...]:
    if not probe_map:
        return tuple(candidates)
    out: list[RemoteHostCandidate] = []
    for cand in candidates:
        probe_res = probe_map.get(cand.host_id)
        if probe_res is None:
            out.append(cand)
            continue
        rec = records_by_alias.get(cand.host_id) if records_by_alias else None
        if rec is not None and probe_res.canonical_host_id != rec.canonical_host_id:
            out.append(cand)
            continue
        manual_offline = (
            "offline" in {t.strip().lower() for t in rec.tags} if rec is not None else False
        )
        out.append(_apply_probe_result_to_candidate(cand, probe_res, manual_offline=manual_offline))
    return tuple(out)


def machines_to_candidates(
    machines: (
        MachinesRegistry
        | Sequence[MachineRecord | RemoteHostCandidate | Mapping[str, Any]]
        | Mapping[str, Any]
        | None
    ),
    *,
    probe_snapshot: ProbeSnapshotInput = None,
) -> tuple[RemoteHostCandidate, ...]:
    """Normalize MachinesRegistry, records, or raw machines.json dicts into RemoteHostCandidate tuples."""
    if machines is None:
        return ()
    probe_map = _normalize_probe_snapshot(probe_snapshot)
    records_by_alias: dict[str, MachineRecord] = {}
    if isinstance(machines, MachinesRegistry):
        records_by_alias = dict(machines.machines)
        base = tuple(_candidate_from_machine_record(rec) for rec in machines.machines.values())
        return _overlay_probe_map(base, probe_map, records_by_alias=records_by_alias)
    if isinstance(machines, Mapping):
        raw_map = machines.get("machines") if isinstance(machines.get("machines"), Mapping) else machines
        out: list[RemoteHostCandidate] = []
        for alias, entry in raw_map.items():
            if isinstance(entry, RemoteHostCandidate):
                out.append(entry)
            elif isinstance(entry, MachineRecord):
                records_by_alias[entry.alias] = entry
                out.append(_candidate_from_machine_record(entry))
            elif isinstance(entry, Mapping):
                out.append(_candidate_from_mapping(str(alias), entry))
        return _overlay_probe_map(out, probe_map, records_by_alias=records_by_alias)
    out = []
    for idx, item in enumerate(machines):
        if isinstance(item, RemoteHostCandidate):
            out.append(item)
        elif isinstance(item, MachineRecord):
            records_by_alias[item.alias] = item
            out.append(_candidate_from_machine_record(item))
        elif isinstance(item, Mapping):
            out.append(_candidate_from_mapping(f"host-{idx}", item))
    return _overlay_probe_map(out, probe_map, records_by_alias=records_by_alias)


def _load_default_candidates_with_diagnostics(
    *,
    now: float | None = None,
    registry: MachinesRegistry | None = None,
    live_probes: Mapping[str, HostProbeResult] | None = None,
) -> tuple[tuple[RemoteHostCandidate, ...], tuple[str, ...]]:
    """Read machines.json + fresh local probe_cache.json read-only, surfacing registry/persistence failures."""
    try:
        if registry is None:
            registry = load_machines()
    except TimeoutError:
        raise
    except (MachinesRegistryError, OSError, ValueError, KeyError) as exc:
        err_code = getattr(exc, "error_code", type(exc).__name__)
        detail = f"machines_registry_load_failed:{err_code}:{exc}"
        record_degraded("offload_machines_registry_load_failed", detail)
        return (), (detail,)

    diag_warnings: list[str] = []
    cache_entries, persist_errors, cache_read_warnings = read_probe_cache_entries()
    for warn in cache_read_warnings:
        if warn not in diag_warnings:
            diag_warnings.append(warn)
    for perr in persist_errors:
        msg = f"probe_machines_persist_failed:{perr}"
        if msg not in diag_warnings:
            diag_warnings.append(msg)

    now_ts = time.time() if now is None else float(now)
    overlay_map: dict[str, HostProbeResult] = {}
    for alias, rec in registry.machines.items():
        cached = cache_entries.get(alias)
        if cached is None:
            continue
        cached_ts, probe_res = cached
        if probe_res.canonical_host_id != rec.canonical_host_id:
            continue
        age_s = now_ts - cached_ts
        if 0.0 <= age_s <= PROBE_CACHE_TTL_S:
            overlay_map[alias] = probe_res

    base = tuple(_candidate_from_machine_record(rec) for rec in registry.machines.values())
    fresh_probes = _fresh_probe_map(overlay_map, now_ts)
    if live_probes is not None:
        fresh_probes.update(live_probes)
    candidates = _overlay_probe_map(base, fresh_probes, records_by_alias=registry.machines)
    return candidates, tuple(diag_warnings)


def _load_default_candidates() -> tuple[RemoteHostCandidate, ...]:
    candidates, _ = _load_default_candidates_with_diagnostics()
    return candidates


def select_cpu_offload_host(
    candidates: Sequence[RemoteHostCandidate],
    *,
    min_cores: int = 32,
    min_ram_gib: float = 64.0,
    fallback_min_cores: int = _FALLBACK_MIN_REMOTE_CORES,
    local_cores: int | None = None,
    local_ram_gib: float | None = None,
    min_available_ram_gib: float | None = None,
) -> tuple[RemoteHostCandidate | None, tuple[str, ...]]:
    """Deterministically pick the best Linux CPU offload host via Tier-A / Tier-B ranking (0 NPU lease).

    Eligibility requires observed available RAM,
    while total RAM is retained as a tie-breaker in ranking.
    Tier A: reachable Linux host with c11_compiler_available != False, cpu_cores >= min_cores (32),
    and effective RAM >= min_ram_gib (64.0), prioritizing c11_accel_cached first.
    Tier B: reachable Linux host with observed available RAM >= avail_floor and strictly stronger than local
    (`remote_cores >= max(8, 2 * local_cores)` OR `effective_ram >= max(24.0, 1.5 * local_ram)`).
    Sort key: (-int(c11_accel_cached), -cpu_cores, -effective_ram_gib, -ram_gib, host_id).
    """
    avail_floor = (
        max(0.0, float(min_available_ram_gib))
        if min_available_ram_gib is not None
        else min(MIN_REMOTE_AVAIL_RAM_GIB, max(0.0, float(min_ram_gib)))
    )
    linux_eligible: list[tuple[RemoteHostCandidate, float]] = []
    for candidate in candidates:
        available = _observed_ram_gib(candidate.available_ram_gib)
        if (
            candidate.os_family.lower() == "linux"
            and candidate.reachable is not False
            and candidate.c11_compiler_available is not False
            and candidate.cpu_cores > 0
            and available is not None
            and available >= avail_floor
        ):
            linux_eligible.append((candidate, available))
    if not linux_eligible:
        return None, ()

    def _sort_key(item: tuple[RemoteHostCandidate, float]) -> tuple[int, int, float, float, str]:
        candidate, available = item
        return (-int(candidate.c11_accel_cached), -candidate.cpu_cores, -available, -candidate.ram_gib, candidate.host_id)

    # Tier A: >= min_cores & >= min_ram_gib observed available RAM (default >=32C & >=64G), C11 cached first.
    tier_a = [
        (c, ram) for c, ram in linux_eligible if c.cpu_cores >= min_cores and ram >= min_ram_gib
    ]
    if tier_a:
        tier_a.sort(key=_sort_key)
        return tier_a[0][0], ()

    # Legacy degraded Tier A: >= fallback_min_cores (16C) & >= min_ram_gib observed available RAM (64G).
    degraded = [
        (c, ram)
        for c, ram in linux_eligible
        if ram >= min_ram_gib and c.cpu_cores >= fallback_min_cores
    ]
    if degraded:
        degraded.sort(key=_sort_key)
        chosen, _ = degraded[0]
        return chosen, (f"remote_host_below_{min_cores}c_degraded_to_{chosen.cpu_cores}c",)

    # Tier B: any reachable Linux host passing avail_floor and strictly stronger than local specs.
    eff_local_cores = max(1, int(local_cores)) if local_cores is not None else 4
    eff_local_ram = max(0.0, float(local_ram_gib)) if local_ram_gib is not None else 16.0
    rel_cores_min = max(8, 2 * eff_local_cores)
    rel_ram_min = max(24.0, 1.5 * eff_local_ram)
    tier_b = [
        (c, ram)
        for c, ram in linux_eligible
        if c.cpu_cores >= rel_cores_min or ram >= rel_ram_min
    ]
    if tier_b:
        tier_b.sort(key=_sort_key)
        chosen, available = tier_b[0]
        return chosen, (
            f"tier_b_relative_remote_host_degraded_to_{chosen.cpu_cores}c_{available:.0f}g",
        )
    return None, ()


def _parse_expires_at_epoch(raw_val: object, *, error_code: str = "INVALID_LEASE_RECEIPT") -> float:
    """Parse a required finite ISO-8601 or Unix expiry."""
    try:
        if isinstance(raw_val, str) and raw_val.strip():
            try:
                epoch = float(raw_val)
            except ValueError:
                dt = datetime.fromisoformat(raw_val.strip().replace("Z", "+00:00"))
                epoch = (dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)).timestamp()
        elif type(raw_val) in (int, float):
            epoch = float(raw_val)
        else:
            raise ValueError("a timestamp is required")
        if not math.isfinite(epoch):
            raise ValueError("expiry must be finite")
    except TimeoutError:
        raise
    except (ValueError, OverflowError, OSError) as exc:
        raise OffloadRoutingError(f"Invalid expires_at {raw_val!r}: {exc}", error_code=error_code) from exc
    return epoch


def _unwrap_lease_envelope(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    """Auto-unwrap `mindie.result/1` and `lease acquire --json` envelopes into the raw receipt dict."""
    try:
        cur = unwrap_mindie_result(
            raw, label="lease acquire", reject_unknown=True,
            default_error_code="LEASE_ENVELOPE_ERROR",
        )
    except ValueError as exc:
        raise OffloadRoutingError(
            str(exc),
            error_code="INVALID_LEASE_RECEIPT",
            remediation="Re-acquire an active lease via `mindie lease acquire <alias> --count <N> --json`.",
        ) from exc
    if cur.get("schema_version") != "mindie-lease-receipt/1" and isinstance(cur.get("receipt"), Mapping):
        if cur.get("ok") is False:
            err_code = str(cur.get("error_code") or "LEASE_ACQUIRE_FAILED")
            raise OffloadRoutingError(
                f"Lease acquire payload failed ({err_code}).",
                error_code="INVALID_LEASE_RECEIPT",
                remediation="Verify NPU availability and re-run `mindie lease acquire <alias> --count <N> --json`.",
            )
        cur = cur["receipt"]
    return cur


def parse_lease_receipt(
    lease_input: LeaseReceipt | Mapping[str, Any] | str | Path,
    *,
    now: float | None = None,
) -> LeaseEnvInjection:
    """Parse and strictly validate mindie-lease-receipt/1 (raw or `mindie.result/1` envelope)."""
    if isinstance(lease_input, LeaseReceipt):
        raw: Mapping[str, Any] = lease_input.to_receipt_dict()
    elif isinstance(lease_input, Mapping):
        raw = lease_input
    elif isinstance(lease_input, Path):
        raw = _load_lease_json_file(lease_input)
    elif isinstance(lease_input, str):
        stripped = lease_input.strip()
        if stripped.startswith("{"):
            try:
                loaded = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise OffloadRoutingError(
                    f"Malformed mindie-lease-receipt/1 JSON: {exc}",
                    error_code="INVALID_LEASE_RECEIPT",
                    remediation="Re-acquire a lease via `mindie lease acquire --json`.",
                ) from exc
            if not isinstance(loaded, Mapping):
                raise OffloadRoutingError(
                    "mindie-lease-receipt/1 payload must be a JSON object",
                    error_code="INVALID_LEASE_RECEIPT",
                )
            raw = loaded
        else:
            raw = _load_lease_json_file(Path(stripped))
    else:
        raise OffloadRoutingError(
            f"Unsupported lease_receipt type: {type(lease_input).__name__}",
            error_code="INVALID_LEASE_RECEIPT",
        )

    raw = _unwrap_lease_envelope(raw)
    schema_ver = raw.get("schema_version")
    if schema_ver != "mindie-lease-receipt/1":
        raise OffloadRoutingError(
            f"Expected schema_version='mindie-lease-receipt/1', got {schema_ver!r}",
            error_code="INVALID_LEASE_RECEIPT",
            remediation="Pass a valid mindie-lease-receipt/1 file via --lease-file.",
            input_repair=(
                InputRepairHint(
                    field="lease_receipt.schema_version",
                    problem=f"Unexpected schema_version {schema_ver!r}",
                    expected="mindie-lease-receipt/1",
                    suggestion="Acquire a fresh lease via `mindie lease acquire <alias> --count 1 --json > lease.json`.",
                    example="mindie lease acquire <alias> --count 1 --json > lease.json",
                ),
            ),
        )

    lease_id = str(raw.get("lease_id") or "").strip()
    if not lease_id:
        raise OffloadRoutingError(
            "mindie-lease-receipt/1 missing non-empty lease_id",
            error_code="INVALID_LEASE_RECEIPT",
        )

    raw_state = raw.get("state")
    if isinstance(raw_state, str) and raw_state.strip():
        state_norm = raw_state.strip().lower()
        if state_norm == "expired":
            raise OffloadRoutingError(
                f"Lease {lease_id!r} receipt has state='expired'.",
                error_code="LEASE_EXPIRED",
                remediation="Acquire a fresh lease via `mindie-agent lease acquire`.",
            )
        if state_norm != "active":
            raise OffloadRoutingError(
                f"Lease {lease_id!r} receipt has non-active state={state_norm!r}.",
                error_code="LEASE_NOT_ACTIVE",
                remediation="Wait for the lease to become active or acquire a fresh lease.",
            )

    expires_epoch = _parse_expires_at_epoch(raw.get("expires_at"))
    now_ts = time.time() if now is None else float(now)
    if expires_epoch <= now_ts:
        raise OffloadRoutingError(
            f"Saved lease {lease_id!r} expired at {raw.get('expires_at')!r}.",
            error_code="LEASE_EXPIRED",
            remediation="Acquire a fresh lease via `mindie-agent lease acquire`.",
        )

    fence_token = _parse_int_strict(raw.get("fence_token"), "fence_token")
    if fence_token <= 0:
        raise OffloadRoutingError(
            f"mindie-lease-receipt/1 requires fence_token > 0, got {fence_token}",
            error_code="INVALID_LEASE_RECEIPT",
        )

    coordination_epoch = raw.get("coordination_epoch")
    if not isinstance(coordination_epoch, str) or not coordination_epoch.strip() or coordination_epoch != coordination_epoch.strip():
        raise OffloadRoutingError(
            "mindie-lease-receipt/1 missing non-empty coordination_epoch",
            error_code="INVALID_LEASE_RECEIPT",
        )

    host = str(raw.get("host_alias") or raw.get("host") or "").strip()
    if not host:
        raise OffloadRoutingError(
            "mindie-lease-receipt/1 missing non-empty host/host_alias",
            error_code="INVALID_LEASE_RECEIPT",
        )

    raw_phy_ids = raw.get("allowed_phy_ids")
    if not isinstance(raw_phy_ids, (list, tuple)) or len(raw_phy_ids) == 0:
        raise OffloadRoutingError(
            "mindie-lease-receipt/1 requires non-empty allowed_phy_ids",
            error_code="INVALID_LEASE_RECEIPT",
        )
    allowed_phy_ids = tuple(_parse_int_strict(x, "allowed_phy_ids[]") for x in raw_phy_ids)
    if any(phy < 0 for phy in allowed_phy_ids):
        raise OffloadRoutingError(
            f"allowed_phy_ids must be non-negative integers, got {allowed_phy_ids}",
            error_code="INVALID_LEASE_RECEIPT",
        )

    visible_raw = str(raw.get("ascend_rt_visible_devices") or "").strip()
    if not visible_raw:
        raise OffloadRoutingError(
            "mindie-lease-receipt/1 missing ascend_rt_visible_devices",
            error_code="INVALID_LEASE_RECEIPT",
        )
    try:
        parsed_visible = parse_visible_devices(visible_raw, empty_entries="skip", duplicates="keep")
    except ValueError as exc:
        raise OffloadRoutingError(
            f"Invalid ascend_rt_visible_devices {visible_raw!r}: {exc}",
            error_code="INVALID_LEASE_RECEIPT",
        ) from exc
    if parsed_visible != allowed_phy_ids:
        raise OffloadRoutingError(
            f"ascend_rt_visible_devices ({visible_raw!r}) does not match "
            f"allowed_phy_ids ({allowed_phy_ids})",
            error_code="INVALID_LEASE_RECEIPT",
        )

    container = _lease_optional_text(raw, "container")
    topology = _lease_topology(raw)
    nnodes = _parse_int_strict(topology.get("nnodes", 1), "nnodes")
    node_rank = _parse_int_strict(topology.get("node_rank", 0), "node_rank")
    nproc_per_node = _parse_int_strict(topology.get("nproc_per_node", len(allowed_phy_ids)), "nproc_per_node")
    master_addr = _lease_optional_text(topology, "master_addr")
    master_port = _parse_int_strict(topology["master_port"], "master_port") if topology.get("master_port") is not None else None

    if nnodes < 1 or not 0 <= node_rank < nnodes or not 1 <= nproc_per_node <= len(allowed_phy_ids):
        raise OffloadRoutingError(
            f"Invalid Gang topology in lease receipt: nnodes={nnodes}, node_rank={node_rank}, "
            f"nproc_per_node={nproc_per_node}",
            error_code="INVALID_LEASE_RECEIPT",
        )
    if master_port is not None and not 1 <= master_port <= 65535:
        raise OffloadRoutingError("Invalid master_port in lease receipt.", error_code="INVALID_LEASE_RECEIPT")
    if (topology is not raw or nnodes > 1) and (master_addr is None or master_port is None):
        raise OffloadRoutingError(
            "Gang lease receipt requires master_addr and master_port.",
            error_code="INVALID_LEASE_RECEIPT",
        )

    local_rank = _parse_int_strict(raw["local_rank"], "local_rank") if "local_rank" in raw else None
    if local_rank is not None and not 0 <= local_rank < nproc_per_node:
        raise OffloadRoutingError("Invalid local_rank for lease topology.", error_code="INVALID_LEASE_RECEIPT")
    exit_hook_timeout_ms = _parse_int_strict(
        raw.get("exit_hook_timeout_ms", SUBREAPER_EXIT_HOOK_TIMEOUT_MS), "exit_hook_timeout_ms"
    )
    if exit_hook_timeout_ms <= 0:
        raise OffloadRoutingError("exit_hook_timeout_ms must be positive.", error_code="INVALID_LEASE_RECEIPT")

    return LeaseEnvInjection(
        lease_id=lease_id,
        fence_token=fence_token,
        coordination_epoch=coordination_epoch,
        host=host,
        container=container,
        allowed_phy_ids=allowed_phy_ids,
        ascend_rt_visible_devices=",".join(str(x) for x in allowed_phy_ids),
        master_addr=master_addr,
        master_port=master_port,
        nnodes=nnodes,
        node_rank=node_rank,
        nproc_per_node=nproc_per_node,
        local_rank=local_rank,
        exit_hook_timeout_ms=exit_hook_timeout_ms,
    )


def _lease_optional_text(raw: Mapping[str, Any], name: str) -> str | None:
    value = raw.get(name)
    if value is not None and (not isinstance(value, str) or not value or value.strip() != value):
        raise OffloadRoutingError(f"Invalid {name} in lease receipt.", error_code="INVALID_LEASE_RECEIPT")
    return value


def _lease_topology(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    gang = raw.get("gang")
    if gang is None:
        return raw
    fields = {"nnodes", "node_rank", "nproc_per_node", "master_addr", "master_port"}
    if not isinstance(gang, Mapping) or not fields <= gang.keys():
        raise OffloadRoutingError("Incomplete or malformed gang topology.", error_code="INVALID_LEASE_RECEIPT")
    # LeaseReceipt serializes mirrored topology fields at the top level.
    for name in fields & raw.keys():
        if type(raw[name]) is not type(gang[name]) or raw[name] != gang[name]:
            raise OffloadRoutingError(f"Conflicting lease topology field {name}.", error_code="INVALID_LEASE_RECEIPT")
    return gang


def validate_active_lease(
    injection: LeaseEnvInjection,
    *,
    host_queue_client: HostQueueClient | None = None,
    status_payload: Mapping[str, Any] | None = None,
    lease_validator: Callable[[LeaseEnvInjection], Mapping[str, Any]] | None = None,
    now: float | None = None,
    timeout_s: float = 10.0,
) -> Mapping[str, Any]:
    """Validate that a parsed T3 lease is still active, un-expired, and unfenced on HostQueue."""
    if lease_validator is not None:
        raw_resp = lease_validator(injection)
    elif status_payload is not None:
        raw_resp = status_payload
    elif host_queue_client is not None:
        raw_resp = host_queue_client.status(
            injection.host,
            lease_id=injection.lease_id,
            timeout_s=timeout_s,
        )
    else:
        raise OffloadRoutingError(
            "validate_active_lease requires host_queue_client, status_payload, or lease_validator.",
            error_code="LEASE_NOT_ACTIVE",
        )
    if not isinstance(raw_resp, Mapping) or type(raw_resp.get("ok")) is not bool:
        raise OffloadRoutingError(
            f"Live validator returned invalid HostQueue status for lease {injection.lease_id!r}.",
            error_code="LEASE_NOT_ACTIVE",
        )

    if raw_resp.get("ok") is False:
        err_code = str(raw_resp.get("error_code") or "").lower()
        if "expired" in err_code:
            raise OffloadRoutingError(
                f"HostQueue reported lease {injection.lease_id!r} expired ({err_code}).",
                error_code="LEASE_EXPIRED",
            )
        if "fence" in err_code or "epoch" in err_code or "device" in err_code:
            raise OffloadRoutingError(
                f"HostQueue reported fence/epoch mismatch for lease {injection.lease_id!r} ({err_code}).",
                error_code="FENCE_MISMATCH",
            )
        raise OffloadRoutingError(
            f"HostQueue rejected lease {injection.lease_id!r} ({err_code or 'unknown'}).",
            error_code="LEASE_NOT_ACTIVE",
        )

    if raw_resp.get("initialized") is not True:
        raise OffloadRoutingError(
            f"HostQueue on {injection.host!r} is not initialized; lease {injection.lease_id!r} is not active.",
            error_code="LEASE_NOT_ACTIVE",
        )

    live_epoch = raw_resp.get("coordination_epoch")
    if not isinstance(live_epoch, str) or not live_epoch.strip():
        raise OffloadRoutingError(
            f"Live HostQueue status omitted the coordination epoch for lease {injection.lease_id!r}.",
            error_code="LEASE_EPOCH_UNCONFIRMED",
        )
    if live_epoch != injection.coordination_epoch:
        raise OffloadRoutingError(
            f"Lease {injection.lease_id!r} coordination_epoch mismatch: "
            f"receipt={injection.coordination_epoch!r} vs live={live_epoch!r}.",
            error_code="FENCE_MISMATCH",
            remediation="Acquire a fresh lease on the current HostQueue coordination_epoch.",
        )

    lease_row: Mapping[str, Any] | None = None
    rows = raw_resp.get("leases")
    if isinstance(rows, (list, tuple)):
        matching_rows = [
            row for row in rows
            if isinstance(row, Mapping) and row.get("lease_id") == injection.lease_id
        ]
        if len(matching_rows) == 1:
            lease_row = matching_rows[0]

    if lease_row is None:
        raise OffloadRoutingError(
            f"Lease {injection.lease_id!r} not found in live HostQueue status on {injection.host!r}.",
            error_code="LEASE_NOT_ACTIVE",
            remediation="Acquire a fresh lease via `mindie-agent lease acquire`.",
        )

    live_state = str(lease_row.get("state") or "").strip().lower()
    if live_state == "expired":
        raise OffloadRoutingError(
            f"Live HostQueue lease {injection.lease_id!r} is expired.",
            error_code="LEASE_EXPIRED",
            remediation="Acquire a fresh lease via `mindie-agent lease acquire`.",
        )
    if live_state != "active":
        raise OffloadRoutingError(
            f"Live HostQueue lease {injection.lease_id!r} is in state={live_state!r}, not 'active'.",
            error_code="LEASE_NOT_ACTIVE",
            remediation="Acquire an active lease before launching T3 workload.",
        )

    live_fence_raw = lease_row.get("fence_token")
    if type(live_fence_raw) is not int or live_fence_raw != injection.fence_token:
        raise OffloadRoutingError(
            f"Live HostQueue fence_token mismatch for {injection.lease_id!r}: "
            f"receipt={injection.fence_token} vs live={live_fence_raw!r}.",
            error_code="FENCE_MISMATCH",
            remediation="Acquire a fresh lease; do not reuse stale fence tokens.",
        )

    live_phys_raw = lease_row.get("allowed_phy_ids")
    if not isinstance(live_phys_raw, (list, tuple)) or any(type(phy) is not int for phy in live_phys_raw):
        raise OffloadRoutingError(
            f"Live HostQueue lease {injection.lease_id!r} lacks valid allowed_phy_ids.",
            error_code="FENCE_MISMATCH",
        )
    live_phys = tuple(sorted(live_phys_raw))
    if live_phys != tuple(sorted(injection.allowed_phy_ids)):
        raise OffloadRoutingError(
            f"Live HostQueue allowed_phy_ids mismatch for {injection.lease_id!r}: "
            f"receipt={injection.allowed_phy_ids} vs live={live_phys}.",
            error_code="FENCE_MISMATCH",
            remediation="Devices were reassigned; acquire a fresh lease.",
        )

    now_ts = time.time() if now is None else float(now)
    live_exp = _parse_expires_at_epoch(lease_row.get("expires_at"), error_code="LEASE_EXPIRY_UNCONFIRMED")
    if live_exp <= now_ts:
        raise OffloadRoutingError(
            f"Live HostQueue lease {injection.lease_id!r} has already expired (expires_at={lease_row.get('expires_at')!r}).",
            error_code="LEASE_EXPIRED",
            remediation="Acquire a fresh lease via `mindie-agent lease acquire`.",
        )
    return lease_row


def build_subreaper_lease_attachment(
    lease: LeaseEnvInjection | LeaseReceipt,
    *,
    host_state_dir: str = DEFAULT_HOST_STATE_DIR,
    allow_external_busy: bool = False,
) -> dict[str, Any]:
    """Build wire lease_attachment dict for remote subreaper_daemon pre-fork anchor gating."""
    if isinstance(lease, LeaseReceipt):
        lease_id = lease.lease_id
        coordination_epoch = lease.coordination_epoch
        fence_token = lease.fence_token
        phy_ids = list(lease.allowed_phy_ids)
        ext_busy = allow_external_busy or (lease.mode == "shared")
    else:
        lease_id = lease.lease_id
        coordination_epoch = lease.coordination_epoch
        fence_token = lease.fence_token
        phy_ids = list(lease.allowed_phy_ids)
        ext_busy = allow_external_busy
    return {
        "host_queue_script": remote_script_path(host_state_dir),
        "db_path": remote_db_path(host_state_dir),
        "host_state_dir": host_state_dir,
        "lease_id": lease_id,
        "coordination_epoch": coordination_epoch,
        "fence_token": int(fence_token),
        "allowed_phy_ids": phy_ids,
        "expected_phy_ids": list(phy_ids),
        "protocol_version": HOST_QUEUE_PROTOCOL_VERSION,
        "heartbeat_interval_s": int(DEFAULT_HEARTBEAT_INTERVAL_S),
        "allow_external_busy": bool(ext_busy),
        "stop_grace_s": STOP_GRACE_S,
        "stop_drain_s": STOP_DRAIN_S,
    }


def _load_lease_json_file(path: Path) -> Mapping[str, Any]:
    try:
        resolved = path.resolve()
        bounded = safe_read_bounded(resolved, root=resolved.parent, max_bytes=256 * 1024)
    except TimeoutError:
        raise
    except OSError as exc:
        raise OffloadRoutingError(
            f"Unable to read lease receipt file {path}: {exc}",
            error_code="LEASE_FILE_UNREADABLE",
            remediation="Verify the --lease-file path exists and is readable.",
        ) from exc
    if bounded.truncated:
        raise OffloadRoutingError(
            f"Lease receipt file {path} exceeds 256 KiB safety bound",
            error_code="INVALID_LEASE_RECEIPT",
        )
    try:
        parsed = json.loads(bounded.data.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OffloadRoutingError(
            f"Lease receipt file {path} is not valid UTF-8 JSON: {exc}",
            error_code="INVALID_LEASE_RECEIPT",
        ) from exc
    if not isinstance(parsed, Mapping):
        raise OffloadRoutingError(
            f"Lease receipt file {path} must contain a JSON object",
            error_code="INVALID_LEASE_RECEIPT",
        )
    return parsed


def _resolve_requested_jobs(requested_jobs: int | str, cpu_count: int) -> int:
    if requested_jobs == "auto":
        return max(1, min(cpu_count, MAX_AUTO_POOL_WORKERS))
    if type(requested_jobs) is not int or requested_jobs < 1:
        raise OffloadRoutingError(
            f"requested_jobs must be a positive integer, got {requested_jobs!r}",
            error_code="INVALID_JOBS",
        )
    return requested_jobs


def _requested_worker_count(policy: OffloadPolicy, cpu_count: int) -> int:
    requested = _resolve_requested_jobs(policy.requested_jobs, cpu_count)
    if policy.command_domain == "workflow" and policy.command_name.strip().lower() == "model-ceiling":
        # Each serialized cell owns a candidate pool that caps itself by its task count.
        return max(1, min(requested, cpu_count, MAX_AUTO_POOL_WORKERS))
    return max(1, min(requested, policy.work_units, MAX_AUTO_POOL_WORKERS))


def _size_remote_workers(
    policy: OffloadPolicy, cpu_count: int, available_ram_gib: float | None
) -> tuple[int, bool]:
    available = _observed_ram_gib(available_ram_gib)
    if available is None or (policy.requested_jobs == "auto" and cpu_count <= 0):
        raise _target_capacity_unavailable(policy.target)
    unclamped = _requested_worker_count(policy, cpu_count)
    usable_gib = max(0.0, available - policy.reserve_ram_gib)
    resolved = min(unclamped, int(usable_gib // policy.per_worker_ram_gib))
    return resolved, resolved < unclamped


def _find_explicit_candidate(
    target: str,
    candidates: Sequence[RemoteHostCandidate],
) -> RemoteHostCandidate | None:
    target_norm = target.strip().lower()
    for cand in candidates:
        if target_norm in (cand.host_id.lower(), cand.ssh_host.lower(), f"{cand.ssh_host.lower()}:{cand.ssh_port}"):
            return cand
    return None


def _explicit_destination(
    target: str, candidates: Sequence[RemoteHostCandidate],
) -> tuple[RemoteHostCandidate | None, str, str | None]:
    """Size against the registered machine, preserving the transport's host/container override."""
    host, _, container = target.strip().partition("/")
    candidate = _find_explicit_candidate(host, candidates)
    host_only = False
    if candidate is None and host.endswith("-host"):
        candidate = _find_explicit_candidate(host.removesuffix("-host"), candidates)
        host_only = True
    if container or host_only or candidate is None:
        return candidate, target.strip(), container or None
    return candidate, candidate.host_id, candidate.container_name


def _remote_workdir_for(policy: OffloadPolicy, run_id: str | None) -> str | None:
    if policy.command_domain == "sim":
        suffix = (run_id or uuid.uuid4().hex[:8]).strip()
        return f"{_SHM_PREFIX}{suffix}"
    if policy.command_domain == "workflow":
        suffix = (run_id or uuid.uuid4().hex[:8]).strip()
        return f"{_WORKFLOW_SHM_PREFIX}{suffix}"
    return None


def _format_auto_offload_notice(selected: RemoteHostCandidate) -> str:
    return (
        f"Auto-offloaded to {selected.host_id} "
        f"({selected.cpu_cores}C/{selected.ram_gib:.0f}G, CPU-only); "
        "pass --target local to run locally"
    )


def _is_small_local_machine(probe: LocalProbeSnapshot) -> bool:
    return (
        probe.total_ram_gib <= SMALL_LOCAL_RAM_GIB
        or probe.cpu_count <= SMALL_LOCAL_CORES
        or not probe.c11_ready
    )


def _is_heavy_multi_cell_workload(policy: OffloadPolicy) -> bool:
    cmd = policy.command_name.strip().lower()
    if policy.tier is WorkloadTier.T2:
        return True
    if cmd == "model-ceiling" and policy.work_units >= 2:
        return True
    return cmd in _HEAVY_MULTI_CELL_COMMANDS and policy.work_units >= REMOTE_FIRST_WORK_UNIT_THRESHOLD


def resolve_heavy_guard_fast_flag(
    command_domain: str,
    command_name: str,
    *,
    supported_flags: Collection[str] | None = None,
) -> str | None:
    """Return a fast/analytical remediation flag ONLY when actually exposed by the route contract."""
    domain_norm = command_domain.strip().lower()
    cmd_norm = command_name.strip().lower()
    if supported_flags is not None:
        exposed = {str(flag).strip() for flag in supported_flags if str(flag).strip()}
        for candidate in _FAST_MODE_CANDIDATE_FLAGS:
            if candidate in exposed:
                return candidate
        return None
    contract_flags = _EXPOSED_FAST_MODE_FLAGS.get((domain_norm, cmd_norm), ())
    for candidate in _FAST_MODE_CANDIDATE_FLAGS:
        if candidate in contract_flags:
            return candidate
    return None


def _raise_heavy_local_workload_guard(
    policy: OffloadPolicy,
    probe: LocalProbeSnapshot,
    *,
    supported_flags: Collection[str] | None = None,
    diagnostic_warnings: Sequence[str] = (),
) -> None:
    est_workers = max(1, min(policy.work_units, probe.cpu_count, 4))
    est_ram_gib = round(policy.reserve_ram_gib + est_workers * policy.per_worker_ram_gib, 1)
    sec_per_unit = 12.0 if not probe.c11_ready else 2.5
    est_wall_s = int(max(10, round((policy.work_units * sec_per_unit) / est_workers)))
    c11_label = "ready" if probe.c11_ready else "unavailable"
    fast_flag = resolve_heavy_guard_fast_flag(
        policy.command_domain,
        policy.command_name,
        supported_flags=supported_flags,
    )
    cmd_prefix = (
        f"mindie workflow {policy.command_name}"
        if policy.command_domain == "workflow"
        else f"mindie {policy.command_domain} {policy.command_name}"
    )
    diag_suffix = (
        f" Registry/probe diagnostics: {'; '.join(diagnostic_warnings)}."
        if diagnostic_warnings
        else ""
    )
    repairs: list[InputRepairHint] = [
        InputRepairHint(
            field="target",
            problem="No eligible remote Linux/Ascend offload host available for heavy multi-cell workload",
            expected="Configured reachable remote Linux/Ascend host alias",
            suggestion="Register or repair a remote Linux/Ascend host for automatic CPU-only offload.",
            example="mindie host add <alias>",
        ),
    ]
    if fast_flag is not None:
        message = (
            f"Heavy local workload guard tripped for `{policy.command_domain} {policy.command_name}` "
            f"({policy.work_units} work unit(s); estimated ~{est_ram_gib:.1f} GiB peak RAM, "
            f"~{est_wall_s}s on local {probe.cpu_count}C/{probe.total_ram_gib:.1f}G, C11 {c11_label}) "
            "with no eligible remote Linux/Ascend offload host available. Choose one of 3 options: "
            "(1) register a remote server via `mindie host add <alias>`, "
            f"(2) run a fast estimate via `{fast_flag}`, or "
            "(3) pass `--force-local` to run locally with RAM-clamped workers and a hard timeout."
            f"{diag_suffix}"
        )
        remediation = (
            f"1) `mindie host add <alias>` (CPU-only offload, 0 NPU lease); "
            f"2) `{cmd_prefix} {fast_flag}`; "
            f"3) `{cmd_prefix} --force-local` (RAM-clamped workers + hard timeout)."
        )
        repairs.append(
            InputRepairHint(
                field="fast_mode",
                problem="Full multi-cell simulation is heavy on a small local machine",
                expected=fast_flag,
                suggestion=f"Pass `{fast_flag}` for instant local analytical estimation.",
                example=f"{cmd_prefix} {fast_flag}",
            )
        )
    else:
        message = (
            f"Heavy local workload guard tripped for `{policy.command_domain} {policy.command_name}` "
            f"({policy.work_units} work unit(s); estimated ~{est_ram_gib:.1f} GiB peak RAM, "
            f"~{est_wall_s}s on local {probe.cpu_count}C/{probe.total_ram_gib:.1f}G, C11 {c11_label}) "
            "with no eligible remote Linux/Ascend offload host available. Choose one of 2 options: "
            "(1) register a remote server via `mindie host add <alias>`, or "
            "(2) pass `--force-local` (or reduce batch/work_units) to run locally with RAM-clamped workers and a hard timeout."
            f"{diag_suffix}"
        )
        remediation = (
            f"1) `mindie host add <alias>` (CPU-only offload, 0 NPU lease); "
            f"2) `{cmd_prefix} --force-local` (RAM-clamped workers + hard timeout, or reduce batch/work_units)."
        )
    repairs.append(
        InputRepairHint(
            field="force_local",
            problem="Explicit opt-in required before running heavy multi-cell jobs on a small local host",
            expected="--force-local",
            suggestion="Pass --force-local to run locally with RAM-clamped workers and a hard timeout.",
            example=f"{cmd_prefix} --force-local",
        )
    )
    if diagnostic_warnings:
        remediation = f"Resolve registry/probe diagnostics ({'; '.join(diagnostic_warnings)}); {remediation}"
        repairs.append(
            InputRepairHint(
                field="machines_registry",
                problem="; ".join(diagnostic_warnings),
                expected="Valid, readable ~/.mindie/machines.json and probe cache",
                suggestion="Inspect and repair ~/.mindie/machines.json or rerun `mindie host probe`.",
                example="mindie host list --json",
            )
        )
    raise OffloadRoutingError(
        message,
        error_code="HEAVY_LOCAL_WORKLOAD_GUARD",
        remediation=remediation,
        exit_code=ExitCode.USAGE_ERROR,
        input_repair=tuple(repairs),
    )


def _route_local_with_ram_breaker(
    policy: OffloadPolicy,
    probe: LocalProbeSnapshot,
    candidates: Sequence[RemoteHostCandidate],
    ram_checker: Callable[..., LocalRamCheckResult],
    reasons: list[str],
    warnings: list[str],
) -> OffloadDecision:
    min_required_gib = policy.per_worker_ram_gib + policy.reserve_ram_gib
    min_required_bytes = int(min_required_gib * _GIB)
    ram_res = ram_checker(min_available_bytes=min_required_bytes)
    avail_gib = ram_res.available_bytes / _GIB
    is_darwin_metric = ram_res.swap_metric_kind == "darwin_dynamic_swap"
    is_commit_metric = not is_darwin_metric and (
        ram_res.swap_metric_kind == "commit_charge"
        or (probe.swap_metric_kind == "commit_charge" and ram_res.swap_total_bytes <= 0)
    )
    darwin_pressure = None
    if is_darwin_metric:
        vm_pressure_level = ram_res.vm_pressure_level
        eff_pressure_pct = ram_res.swap_used_pct
        if probe.swap_metric_kind == "darwin_dynamic_swap":
            vm_pressure_level = max(vm_pressure_level, probe.vm_pressure_level)
            eff_pressure_pct = max(eff_pressure_pct, probe.swap_used_pct)
        darwin_pressure = darwin_memory_pressure_reason(
            vm_pressure_level, eff_pressure_pct, SWAP_CIRCUIT_BREAKER_PCT,
        )
        pressure_tripped = darwin_pressure is not None
    elif is_commit_metric:
        ram_pressure_pct = ram_res.commit_used_pct if ram_res.commit_total_bytes > 0 else 0.0
        probe_pressure_pct = probe.commit_used_pct if probe.commit_total_gib > 0 else 0.0
        eff_pressure_pct = max(ram_pressure_pct, probe_pressure_pct)
        pressure_tripped = bool(
            ram_res.swap_saturated
            or (ram_res.commit_total_bytes > 0 and ram_res.commit_used_pct >= SWAP_CIRCUIT_BREAKER_PCT)
            or (probe.commit_total_gib > 0 and probe.commit_used_pct >= SWAP_CIRCUIT_BREAKER_PCT)
        )
    else:
        ram_pressure_pct = ram_res.swap_used_pct if ram_res.swap_total_bytes > 0 else 0.0
        probe_pressure_pct = probe.swap_used_pct if probe.swap_total_gib > 0 else 0.0
        eff_pressure_pct = max(ram_pressure_pct, probe_pressure_pct)
        pressure_tripped = bool(
            ram_res.swap_saturated
            or (ram_res.swap_total_bytes > 0 and ram_res.swap_used_pct >= SWAP_CIRCUIT_BREAKER_PCT)
            or (probe.swap_total_gib > 0 and probe.swap_used_pct >= SWAP_CIRCUIT_BREAKER_PCT)
        )
    ram_short = avail_gib < min_required_gib

    if not ram_res.ok or pressure_tripped:
        min_remote_avail = max(policy.low_ram_gib_threshold, min_required_gib)
        best_remote, _ = select_cpu_offload_host(
            candidates,
            min_cores=policy.min_remote_cores,
            min_ram_gib=policy.min_remote_ram_gib,
            local_cores=probe.cpu_count,
            local_ram_gib=probe.total_ram_gib,
            min_available_ram_gib=min_remote_avail,
        )
        rec_target = best_remote.host_id if best_remote is not None else None
        problem_parts: list[str] = []
        if ram_short or not pressure_tripped:
            problem_parts.append(
                f"Local available RAM {avail_gib:.2f} GiB is below circuit-breaker minimum "
                f"{min_required_gib:.2f} GiB ({policy.per_worker_ram_gib:.1f}G/worker + "
                f"{policy.reserve_ram_gib:.1f}G reserve)"
            )
        if pressure_tripped:
            if darwin_pressure is not None:
                problem_parts.append(darwin_pressure)
            elif is_commit_metric:
                problem_parts.append(
                    f"Local Windows commit charge {eff_pressure_pct:.1f}% >= "
                    f"{SWAP_CIRCUIT_BREAKER_PCT:.0f}% saturation ceiling"
                )
            else:
                problem_parts.append(
                    f"Local swap utilization {eff_pressure_pct:.1f}% >= "
                    f"{SWAP_CIRCUIT_BREAKER_PCT:.0f}% saturation ceiling"
                )
        if warnings and rec_target is None:
            problem_parts.append(f"Registry/probe diagnostics: {'; '.join(warnings)}")
        problem_text = "; ".join(problem_parts)
        metric_expected = (
            f"macOS kernel memory pressure NORMAL and swap < {SWAP_CIRCUIT_BREAKER_PCT:.0f}% of physical RAM"
            if is_darwin_metric
            else f"{'commit charge' if is_commit_metric else 'swap'} < {SWAP_CIRCUIT_BREAKER_PCT:.0f}%"
        )
        hint = InputRepairHint(
            field="target",
            problem=problem_text,
            expected=(
                f">= {min_required_gib:.2f} GiB local RAM and {metric_expected}, "
                "or remote --target host"
            ),
            suggestion=(
                f"Offload to remote host via --target {rec_target}"
                if rec_target
                else "Register a Linux offload host via `mindie host add <alias>` or reduce work_units / requested_jobs."
            ),
            example=(
                f"mindie {policy.command_domain} {policy.command_name} --target {rec_target}"
                if rec_target
                else f"mindie {policy.command_domain} {policy.command_name} --target auto"
            ),
        )
        rec_suffix = f" Recommended: --target {rec_target}." if rec_target else ""
        if pressure_tripped:
            breaker_label = "RAM/commit" if is_commit_metric else "RAM/swap"
            trip_msg = f"Local {breaker_label} circuit breaker tripped: {problem_text}.{rec_suffix}"
        else:
            trip_msg = (
                f"Local RAM circuit breaker tripped: available {avail_gib:.2f} GiB < "
                f"required {min_required_gib:.2f} GiB.{rec_suffix}"
            )
            if warnings and rec_target is None:
                trip_msg = f"{trip_msg} Registry/probe diagnostics: {'; '.join(warnings)}."
        raise LocalRamCircuitBreakerError(
            trip_msg,
            available_gib=round(avail_gib, 3),
            required_gib=round(min_required_gib, 3),
            recommended_target=rec_target,
            swap_used_pct=0.0 if is_commit_metric else round(eff_pressure_pct, 2),
            swap_saturated=pressure_tripped,
            metric_kind="commit_charge" if is_commit_metric else ram_res.swap_metric_kind,
            commit_used_pct=round(eff_pressure_pct, 2) if is_commit_metric else 0.0,
            input_repair=(hint,),
        )

    usable_gib = max(0.0, avail_gib - policy.reserve_ram_gib)
    ram_cap = max(1, int(usable_gib // policy.per_worker_ram_gib))
    unclamped = _requested_worker_count(policy, probe.cpu_count)
    resolved_jobs = max(1, min(unclamped, ram_cap))
    ram_clamped = resolved_jobs < unclamped

    severity: DoctorSeverity = "warn" if warnings else "ok"
    if ram_clamped:
        warnings.append(
            f"local_ram_clamped_workers:{unclamped}->{resolved_jobs} "
            f"(avail={avail_gib:.2f}GiB, ram_cap={ram_cap})"
        )
        severity = "warn"
    if not probe.c11_ready:
        warnings.append("c11_unavailable_local_fallback")
        severity = "warn"

    return OffloadDecision(
        tier=policy.tier,
        location="local",
        target_host=None,
        target_container=None,
        resolved_jobs=resolved_jobs,
        ram_clamped=ram_clamped,
        remote_workdir=None,
        use_subreaper_background=False,
        lease_injection=None,
        severity=severity,
        reasons=tuple(reasons),
        warnings=tuple(warnings),
    )


def require_remote_t3_target(policy: OffloadPolicy) -> None:
    if policy.target.strip() == "local" or policy.force_local:
        raise OffloadRoutingError(
            "T3 NPU execution requires a remote target.",
            error_code="T3_LOCAL_TARGET_FORBIDDEN",
            remediation="Pass `--target auto` or an eligible remote host alias.",
        )


def _target_capacity_unavailable(target: str) -> OffloadRoutingError:
    return OffloadRoutingError(
        f"Remote target {target!r} has no confirmed capacity for worker sizing.",
        error_code="TARGET_CAPACITY_UNAVAILABLE",
        remediation="Register the target and refresh its CPU and available RAM with `mindie host probe`.",
        exit_code=ExitCode.PRECONDITION_DENIED,
    )


def route_workload(
    policy: OffloadPolicy,
    *,
    local_probe: LocalProbeSnapshot | None = None,
    machines: (
        MachinesRegistry
        | Sequence[MachineRecord | RemoteHostCandidate | Mapping[str, Any]]
        | Mapping[str, Any]
        | None
    ) = None,
    probe_snapshot: ProbeSnapshotInput = None,
    lease_receipt: LeaseReceipt | Mapping[str, Any] | str | Path | None = None,
    ram_checker: Callable[..., LocalRamCheckResult] = check_local_ram_circuit_breaker,
    run_id: str | None = None,
    host_queue_client: HostQueueClient | None = None,
    lease_validator: Callable[[LeaseEnvInjection], Mapping[str, Any]] | None = None,
    now: float | None = None,
) -> OffloadDecision:
    """Deterministic T0-T3 placement decision tree with 5-layer smart auto-offload.

    [Cohesive-Pipeline] Implements T0/T3 direct routing, Tier-A/Tier-B relative remote selection,
    remote-first heavy CPU auto-offload, local RAM+swap/commit circuit breaker, and small-host guard.
    """
    # 1. T0: always local instant (0 SSH RTT, never touches RAM circuit breaker).
    if policy.tier is WorkloadTier.T0:
        return OffloadDecision(
            tier=WorkloadTier.T0,
            location="local",
            target_host=None,
            target_container=None,
            resolved_jobs=1,
            ram_clamped=False,
            remote_workdir=None,
            use_subreaper_background=False,
            lease_injection=None,
            severity="ok",
            reasons=("tier_t0_local_instant",),
        )

    # 2. T3: mandatory remote background via subreaper_daemon + mindie-lease-receipt/1.
    if policy.tier is WorkloadTier.T3:
        require_remote_t3_target(policy)
        if lease_receipt is None:
            raise OffloadRoutingError(
                "T3 NPU workload requires a valid mindie-lease-receipt/1 via --lease-file",
                error_code="MISSING_LEASE_RECEIPT",
                remediation="Acquire an NPU lease via `mindie lease acquire` first.",
                exit_code=ExitCode.USAGE_ERROR,
                input_repair=(
                    InputRepairHint(
                        field="lease_file",
                        problem="Missing required mindie-lease-receipt/1 for T3 NPU job",
                        expected="Path or JSON conforming to mindie-lease-receipt/1",
                        suggestion="Acquire a lease and pass --lease-file <path>.",
                        example="mindie profiler capture --lease-file lease.json ...",
                    ),
                ),
            )
        injection = parse_lease_receipt(lease_receipt, now=now)
        if host_queue_client is not None or lease_validator is not None:
            validate_active_lease(
                injection,
                host_queue_client=host_queue_client,
                lease_validator=lease_validator,
                now=now,
            )
        return OffloadDecision(
            tier=WorkloadTier.T3,
            location="remote",
            target_host=injection.host,
            target_container=injection.container,
            resolved_jobs=1,
            ram_clamped=False,
            remote_workdir=None,
            use_subreaper_background=True,
            lease_injection=injection,
            severity="ok",
            reasons=("tier_t3_remote_npu_lease",),
        )

    # Resolve the task before the auto router can consider local execution or other hosts.
    target = resolve_task_target(policy.target, force_local=policy.force_local)
    if target is not None and target != policy.target:
        policy = replace(policy, target=target)

    diag_warnings: tuple[str, ...]
    observed = _fresh_probe_map(probe_snapshot, time.time() if now is None else now)
    if machines is None or isinstance(machines, MachinesRegistry):
        candidates, diag_warnings = _load_default_candidates_with_diagnostics(
            now=now, registry=machines, live_probes=observed,
        )
    else:
        candidates = machines_to_candidates(machines, probe_snapshot=observed)
        diag_warnings = ()

    # 3. Zero-Raw-Pull (profiler T2): strictly in-place on remote artifact host.
    if policy.requires_zero_raw_pull:
        if policy.target == "local" or policy.force_local:
            raise OffloadRoutingError(
                "Zero-Raw-Pull forbids pulling raw profiler directories or forcing local execution.",
                error_code="ZERO_RAW_PULL_VIOLATION",
                remediation="Specify the remote artifact host via --target <host>.",
                exit_code=ExitCode.USAGE_ERROR,
                input_repair=(
                    InputRepairHint(
                        field="target",
                        problem="Local execution forbidden for remote Zero-Raw-Pull artifacts",
                        expected="Remote host alias/address owning the profiling directory",
                        suggestion="Run in-place on the remote host with --target <host>.",
                        example="mindie profiler analyze --target asc-01 --remote-root /data/prof --step-window 1:5",
                    ),
                ),
            )
        if policy.target != "auto":
            matched, target_host, container = _explicit_destination(policy.target, candidates)
            if matched is not None and matched.reachable is False:
                raise OffloadRoutingError(
                    f"Explicit remote target {matched.host_id!r} is marked unreachable.",
                    error_code="TARGET_HOST_UNREACHABLE",
                    remediation="Verify SSH connectivity, choose another --target <host>, or rerun `mindie host probe`.",
                    exit_code=ExitCode.RUNTIME_ERROR,
                )
        else:
            reachable = [c for c in candidates if c.reachable is not False]
            if not reachable:
                diag_text = (
                    f" Registry/probe diagnostics: {'; '.join(diag_warnings)}." if diag_warnings else ""
                )
                raise OffloadRoutingError(
                    f"Zero-Raw-Pull requires a resolved remote artifact host.{diag_text}",
                    error_code="ZERO_RAW_PULL_HOST_MISSING",
                    remediation=(
                        f"Resolve registry/probe diagnostics ({'; '.join(diag_warnings)}); "
                        "pass --target <host> or configure the host via `mindie host add <alias>`."
                        if diag_warnings
                        else "Pass --target <host> or configure the host via `mindie host add <alias>`."
                    ),
                    exit_code=ExitCode.USAGE_ERROR,
                )
            reachable.sort(key=lambda c: c.host_id)
            target_host = reachable[0].host_id
            container = reachable[0].container_name

        return OffloadDecision(
            tier=policy.tier,
            location="remote",
            target_host=target_host,
            target_container=container,
            resolved_jobs=1,
            ram_clamped=False,
            remote_workdir=None,
            use_subreaper_background=False,
            lease_injection=None,
            severity="warn" if diag_warnings else "ok",
            reasons=("tier_t2_zero_raw_pull_in_place",),
            warnings=diag_warnings,
        )

    # 4. Explicit remote host target (requires genuine remote execution; never silently local).
    target_clean = (policy.target or "").strip()
    if not target_clean:
        raise OffloadRoutingError(
            "Target host must be 'auto', 'local', or a non-empty remote host identifier.",
            error_code="INVALID_TARGET",
            remediation="Pass --target auto, --target local, or --target <host>.",
            exit_code=ExitCode.USAGE_ERROR,
        )
    if target_clean not in ("auto", "local"):
        if policy.force_local:
            raise OffloadRoutingError(
                f"Conflicting routing flags: explicit remote target {target_clean!r} "
                "cannot be combined with --force-local.",
                error_code="CONFLICTING_TARGET_FLAGS",
                remediation="Remove --force-local to run remotely, or pass --target local.",
                exit_code=ExitCode.USAGE_ERROR,
            )
        record = machines.get(target_clean) if isinstance(machines, MachinesRegistry) else None
        matched, target_host, container = _explicit_destination(
            record.alias if record is not None else target_clean, candidates,
        )
        if matched is not None and matched.reachable is False:
            raise OffloadRoutingError(
                f"Explicit remote target {matched.host_id!r} is marked unreachable.",
                error_code="TARGET_HOST_UNREACHABLE",
                remediation="Verify SSH connectivity, choose another --target <host>, or pass --target local.",
                exit_code=ExitCode.RUNTIME_ERROR,
            )
        if matched is None:
            raise _target_capacity_unavailable(target_clean)
        needs_probe = _observed_ram_gib(matched.available_ram_gib) is None or (
            policy.requested_jobs == "auto" and matched.cpu_cores <= 0
        )
        if needs_probe and (machines is None or isinstance(machines, MachinesRegistry)):
            try:
                fleet = probe_hosts(matched.host_id, registry=machines, refresh=True)
            except TimeoutError:
                raise
            except (MachinesRegistryError, OSError, ValueError) as exc:
                raise _target_capacity_unavailable(target_clean) from exc
            live = _normalize_probe_snapshot(fleet).get(matched.host_id)
            if live is None:
                raise _target_capacity_unavailable(target_clean)
            matched = _apply_probe_result_to_candidate(matched, live)
            if matched.reachable is False:
                raise _target_capacity_unavailable(target_clean)
        resolved_jobs, ram_clamped = _size_remote_workers(policy, matched.cpu_cores, matched.available_ram_gib)
        if resolved_jobs == 0:
            raise OffloadRoutingError(
                f"Remote target {target_host!r} has insufficient available RAM for one worker.",
                error_code="TARGET_HOST_INSUFFICIENT_RAM",
                remediation="Free RAM on the target or select another remote host.",
            )
        return OffloadDecision(
            tier=policy.tier,
            location="remote",
            target_host=target_host,
            target_container=container,
            resolved_jobs=resolved_jobs,
            ram_clamped=ram_clamped,
            remote_workdir=_remote_workdir_for(policy, run_id),
            use_subreaper_background=False,
            lease_injection=None,
            severity="warn" if diag_warnings else "ok",
            reasons=("explicit_remote_target",),
            warnings=diag_warnings,
        )

    probe = local_probe if local_probe is not None else probe_local_environment(compile_accel=False)

    # 5. Explicit --target local or --force-local -> mandatory RAM + swap/commit circuit breaker.
    if target_clean == "local" or policy.force_local:
        local_reasons = [
            "explicit_local_target"
            if target_clean == "local"
            else ("t2_force_local" if policy.tier is WorkloadTier.T2 else "t1_force_local")
        ]
        return _route_local_with_ram_breaker(
            policy,
            probe,
            candidates,
            ram_checker,
            local_reasons,
            list(diag_warnings),
        )

    min_remote_avail = max(
        policy.low_ram_gib_threshold,
        policy.per_worker_ram_gib + policy.reserve_ram_gib,
    )

    # 6. Auto placement for T2 (heavy CPU batch) vs T1 (remote-first for heavy / pressured jobs).
    if policy.tier is WorkloadTier.T2:
        selected, info_notes = select_cpu_offload_host(
            candidates,
            min_cores=policy.min_remote_cores,
            min_ram_gib=policy.min_remote_ram_gib,
            local_cores=probe.cpu_count,
            local_ram_gib=probe.total_ram_gib,
            min_available_ram_gib=min_remote_avail,
        )
        resolved_jobs, ram_clamped = (
            _size_remote_workers(policy, selected.cpu_cores, selected.available_ram_gib)
            if selected is not None else (0, False)
        )
        if selected is not None and resolved_jobs > 0:
            return OffloadDecision(
                tier=WorkloadTier.T2,
                location="remote",
                target_host=selected.host_id,
                target_container=selected.container_name,
                resolved_jobs=resolved_jobs,
                ram_clamped=ram_clamped,
                remote_workdir=_remote_workdir_for(policy, run_id),
                use_subreaper_background=False,
                lease_injection=None,
                severity="warn" if diag_warnings else ("info" if info_notes else "ok"),
                reasons=("tier_t2_auto_remote_cpu_offload", *info_notes),
                warnings=diag_warnings,
                notice=_format_auto_offload_notice(selected),
            )
        if _is_small_local_machine(probe):
            _raise_heavy_local_workload_guard(policy, probe, diagnostic_warnings=diag_warnings)
        diag_text = (
            f" Registry/probe diagnostics: {'; '.join(diag_warnings)}." if diag_warnings else ""
        )
        t2_repairs: list[InputRepairHint] = [
            InputRepairHint(
                field="target",
                problem="No eligible remote CPU offload host configured for T2 heavy batch",
                expected="Configured reachable remote Linux host or explicit --force-local",
                suggestion="Register a host via `mindie host add <alias>` or add --force-local after verifying local RAM.",
                example=f"mindie {policy.command_domain} {policy.command_name} --force-local",
            ),
        ]
        if diag_warnings:
            t2_repairs.append(
                InputRepairHint(
                    field="machines_registry",
                    problem="; ".join(diag_warnings),
                    expected="Valid, readable ~/.mindie/machines.json and probe cache",
                    suggestion="Inspect and repair ~/.mindie/machines.json or rerun `mindie host probe`.",
                    example="mindie host list --json",
                )
            )
        raise OffloadRoutingError(
            "T2 heavy batch has no eligible remote Linux CPU host in ~/.mindie/machines.json "
            f"and --force-local was not set.{diag_text}",
            error_code="T2_NO_REMOTE_HOST",
            remediation=(
                f"Resolve registry/probe diagnostics ({'; '.join(diag_warnings)}); "
                "add a remote Linux/Ascend host via `mindie host add <alias>`, pass --target <host>, "
                "or explicitly opt in with --force-local."
                if diag_warnings
                else "Add a remote Linux/Ascend host via `mindie host add <alias>`, pass --target <host>, "
                "or explicitly opt in with --force-local."
            ),
            exit_code=ExitCode.USAGE_ERROR,
            input_repair=tuple(t2_repairs),
        )

    # T1 auto placement: remote-first when heavy workload OR local RAM/swap/commit/CPU/C11 pressure exists.
    cmd_norm = policy.command_name.strip().lower()
    offload_reasons: list[str] = []
    if not probe.c11_ready:
        offload_reasons.append("local_c11_accel_inactive")
    if probe.cpu_count <= policy.low_core_threshold:
        offload_reasons.append(f"local_cpu_cores_le_{policy.low_core_threshold}")
    if probe.available_ram_gib < policy.low_ram_gib_threshold:
        offload_reasons.append(f"local_available_ram_lt_{policy.low_ram_gib_threshold:.0f}g")
    if probe.available_ram_gib < LOW_AVAIL_RAM_AUTO_OFFLOAD_GIB:
        offload_reasons.append("local_available_ram_lt_4g")
    if probe.swap_metric_kind == "commit_charge":
        if probe.commit_total_gib > 0 and probe.commit_used_pct >= SWAP_AUTO_OFFLOAD_PCT:
            offload_reasons.append("local_commit_ge_75pct")
    elif probe.swap_metric_kind == "darwin_dynamic_swap":
        if darwin_memory_pressure_reason(probe.vm_pressure_level, probe.swap_used_pct, SWAP_AUTO_OFFLOAD_PCT):
            offload_reasons.append("local_darwin_memory_pressure")
    elif probe.swap_used_pct >= SWAP_AUTO_OFFLOAD_PCT:
        offload_reasons.append("local_swap_ge_75pct")
    min_worker_budget_gib = policy.per_worker_ram_gib + policy.reserve_ram_gib
    if probe.available_ram_gib < min_worker_budget_gib:
        offload_reasons.append("local_available_ram_below_worker_budget")
    if policy.work_units >= REMOTE_FIRST_WORK_UNIT_THRESHOLD:
        offload_reasons.append(f"work_units_ge_{REMOTE_FIRST_WORK_UNIT_THRESHOLD}")
    if cmd_norm in _HEAVY_CPU_COMMANDS:
        offload_reasons.append(f"heavy_cpu_command:{cmd_norm}")

    if not offload_reasons:
        usable_gib = max(0.0, probe.available_ram_gib - policy.reserve_ram_gib)
        ram_cap = max(1, int(usable_gib // policy.per_worker_ram_gib))
        unclamped = _requested_worker_count(policy, probe.cpu_count)
        resolved_jobs = max(1, min(unclamped, ram_cap))
        return OffloadDecision(
            tier=WorkloadTier.T1,
            location="local",
            target_host=None,
            target_container=None,
            resolved_jobs=resolved_jobs,
            ram_clamped=resolved_jobs < unclamped,
            remote_workdir=None,
            use_subreaper_background=False,
            lease_injection=None,
            severity="warn" if diag_warnings else "ok",
            reasons=("tier_t1_local_c11_ready",),
            warnings=diag_warnings,
        )

    selected, info_notes = select_cpu_offload_host(
        candidates,
        min_cores=policy.min_remote_cores,
        min_ram_gib=policy.min_remote_ram_gib,
        local_cores=probe.cpu_count,
        local_ram_gib=probe.total_ram_gib,
        min_available_ram_gib=min_remote_avail,
    )
    resolved_jobs, ram_clamped = (
        _size_remote_workers(policy, selected.cpu_cores, selected.available_ram_gib)
        if selected is not None else (0, False)
    )
    if selected is not None and resolved_jobs > 0:
        return OffloadDecision(
            tier=WorkloadTier.T1,
            location="remote",
            target_host=selected.host_id,
            target_container=selected.container_name,
            resolved_jobs=resolved_jobs,
            ram_clamped=ram_clamped,
            remote_workdir=_remote_workdir_for(policy, run_id),
            use_subreaper_background=False,
            lease_injection=None,
            severity="warn" if diag_warnings else ("info" if info_notes else "ok"),
            reasons=("tier_t1_auto_remote_cpu_offload", *offload_reasons, *info_notes),
            warnings=diag_warnings,
            notice=_format_auto_offload_notice(selected),
        )

    # No remote host available: enforce Heavy Local Workload Guard on small hosts for multi-cell jobs.
    if _is_small_local_machine(probe) and _is_heavy_multi_cell_workload(policy):
        _raise_heavy_local_workload_guard(policy, probe, diagnostic_warnings=diag_warnings)

    # Offline T1 fallback -> mandatory one-shot local RAM + swap/commit circuit breaker.
    return _route_local_with_ram_breaker(
        policy,
        probe,
        candidates,
        ram_checker,
        ["tier_t1_offline_local_fallback", *offload_reasons],
        list(diag_warnings),
    )


class _SimDoctorAdvisor(Protocol):
    def doctor_report(self, *, compile_accel: bool) -> Mapping[str, Any]: ...


def run_fixed_sim_doctor_report(
    advisor_module: _SimDoctorAdvisor,
    *,
    compile_accel: bool = False,
    work_units: int = 1,
) -> Mapping[str, Any]:
    """Use Sim's public readiness entry point and require its execution evidence."""
    if work_units < 1:
        raise OffloadRoutingError("work_units must be >= 1.", error_code="INVALID_WORK_UNITS")
    report = advisor_module.doctor_report(compile_accel=compile_accel)
    env = report.get("runtime_environment") if isinstance(report, Mapping) else None
    if not isinstance(env, Mapping):
        raise OffloadRoutingError("Sim did not return runtime readiness.", error_code="SIM_READINESS_UNCONFIRMED")
    if env.get("native_smoke_reason") == "c11_library_unavailable" and env.get("library_reason") == "unavailable":
        raise OffloadRoutingError("Sim did not confirm the C11 library state.", error_code="SIM_READINESS_UNCONFIRMED")
    _read_execution_evidence(env)
    return report


def _probe_remote_hosts_bounded(
    machines: (
        MachinesRegistry
        | Sequence[MachineRecord | RemoteHostCandidate | Mapping[str, Any]]
        | Mapping[str, Any]
        | None
    ),
    remote_probe_fn: Callable[[Sequence[RemoteHostCandidate], float], Sequence[tuple[str, str]]] | None,
) -> tuple[tuple[str, str], ...]:
    diag_warnings: tuple[str, ...]
    if machines is None:
        candidates, diag_warnings = _load_default_candidates_with_diagnostics()
    else:
        candidates = machines_to_candidates(machines)
        diag_warnings = ()
    if not candidates:
        if diag_warnings:
            return tuple(("_registry", f"error:{w}") for w in diag_warnings)
        return ()
    if remote_probe_fn is not None:
        return tuple((str(h), str(s)) for h, s in remote_probe_fn(candidates, PROBE_GLOBAL_DEADLINE_S))
    try:
        registry = machines if isinstance(machines, MachinesRegistry) else load_machines()
        snap = probe_hosts(registry=registry, timeout_s=PROBE_GLOBAL_DEADLINE_S)
    except TimeoutError:
        raise
    except Exception as exc:
        return (("_fleet", f"probe_error:{type(exc).__name__}"),)
    summary: list[tuple[str, str]] = []
    for h in snap.hosts:
        if h.reachable:
            npus = len(h.devices)
            summary.append((h.alias, f"ok:npus={npus}:latency_ms={h.latency_ms}"))
        else:
            err = h.error_code or "unreachable"
            summary.append((h.alias, f"error:{err}"))
    return tuple(summary)


def collect_doctor_readiness(
    *,
    compile_accel: bool = False,
    work_units: int = 1,
    include_remote: bool = False,
    local_probe: LocalProbeSnapshot | None = None,
    sim_runtime_advisor: _SimDoctorAdvisor | None = None,
    profiler_version_override: str | None = None,
    profiler_sim_decoupled_override: bool | None = None,
    machines: (
        MachinesRegistry
        | Sequence[MachineRecord | RemoteHostCandidate | Mapping[str, Any]]
        | Mapping[str, Any]
        | None
    ) = None,
    remote_probe_fn: Callable[[Sequence[RemoteHostCandidate], float], Sequence[tuple[str, str]]] | None = None,
) -> DoctorReadinessReport:
    """Aggregate verified local and optional remote readiness for the doctor report."""
    if work_units < 1:
        raise OffloadRoutingError(
            f"work_units must be >= 1, got {work_units}",
            error_code="INVALID_WORK_UNITS",
        )

    fixed = (
        run_fixed_sim_doctor_report(sim_runtime_advisor, compile_accel=compile_accel, work_units=work_units)
        if sim_runtime_advisor is not None else None
    )
    if local_probe is not None:
        base_probe = local_probe
    elif fixed is not None:
        base_probe = _local_probe_snapshot(_installed_package_version("mindie-sim"), fixed)
    else:
        base_probe = probe_local_environment(compile_accel=compile_accel)

    c11_avail = base_probe.c11_accel_available
    c11_active = base_probe.c11_accel_active
    abi_ver = base_probe.c11_abi_version
    compiler_avail = base_probe.compiler_available
    compiler_name = base_probe.compiler_name
    cpu_count = base_probe.cpu_count
    total_ram_gib = base_probe.total_ram_gib
    avail_ram_gib = base_probe.available_ram_gib
    sim_ver = base_probe.sim_version
    prof_ver = (
        profiler_version_override if profiler_version_override is not None else base_probe.profiler_version
    )
    prof_decoupled = (
        profiler_sim_decoupled_override
        if profiler_sim_decoupled_override is not None
        else base_probe.profiler_sim_decoupled
    )
    raw_backend = base_probe.execution_backend
    heavy_threshold = HEAVY_WORK_UNIT_THRESHOLD
    recommended_workers = max(1, min(cpu_count, MAX_AUTO_POOL_WORKERS))
    reasons: list[str] = []
    warnings: list[str] = []

    if fixed is not None:
        env = fixed["runtime_environment"]
        advisory = fixed["agent_offload_guidance"]
        c11_avail, c11_active, raw_backend, abi_ver = _read_execution_evidence(env)
        if "compiler_available" in env:
            compiler_avail = bool(env["compiler_available"])
        raw_compiler = env.get("compiler_name") or env.get("compiler")
        if raw_compiler:
            compiler_name = str(raw_compiler)
        if env.get("host_cpu_count"):
            cpu_count = max(1, int(env["host_cpu_count"]))
        if env.get("host_total_ram_gib") is not None:
            total_ram_gib = float(env["host_total_ram_gib"])
        if env.get("host_available_ram_gib") is not None:
            avail_ram_gib = float(env["host_available_ram_gib"])
        recommended_workers = max(1, int(fixed.get("recommended_auto_workers", recommended_workers)))
        heavy_threshold = int(fixed.get("heavy_batch_offload_threshold", HEAVY_WORK_UNIT_THRESHOLD))
        for item in advisory.get("reasons", ()):
            if item and str(item) not in reasons:
                reasons.append(str(item))
        for item in advisory.get("warnings", ()):
            if item and str(item) not in warnings:
                warnings.append(str(item))

    execution_backend = _normalize_execution_backend(raw_backend, c11_active=c11_active)
    if c11_active and (not c11_avail or type(abi_ver) is not int or abi_ver <= 0):
        raise OffloadRoutingError("Native Sim readiness lacks ABI evidence.", error_code="SIM_READINESS_UNCONFIRMED")

    if not c11_active:
        if "c11_accel_unavailable" not in reasons:
            reasons.append("c11_accel_unavailable")
        if not compiler_avail and "c_compiler_unavailable" not in reasons:
            reasons.append("c_compiler_unavailable")
    if cpu_count <= 4 and "low_cpu_cores" not in reasons:
        reasons.append("low_cpu_cores")
    if avail_ram_gib < 8.0 and "low_available_ram" not in reasons:
        reasons.append("low_available_ram")
    if work_units >= heavy_threshold and "heavy_work_units" not in reasons:
        reasons.append("heavy_work_units")
    if not prof_decoupled:
        warnings.append("profiler_hard_depends_on_sim")

    # Enforce SIM-11 postconditions strictly:
    local_healthy_c11 = (
        c11_active and cpu_count > 4 and avail_ram_gib >= 8.0 and work_units < heavy_threshold
    )
    if local_healthy_c11:
        offload_recommended = False
        severity: DoctorSeverity = "warn" if warnings else "ok"
        reasons = []
    else:
        offload_recommended = True
        if not reasons:
            reasons.append("offload_recommended_by_policy")
        severity = "warn" if (not c11_active or warnings) else "info"

    remote_summary = _probe_remote_hosts_bounded(machines, remote_probe_fn) if include_remote else ()
    ok = bool(c11_avail and c11_active and prof_decoupled)

    return DoctorReadinessReport(
        schema_version="mindie-doctor-readiness/1",
        ok=ok,
        execution_backend=execution_backend,
        c11_accel_available=c11_avail,
        c11_accel_active=c11_active,
        c11_abi_version=abi_ver if abi_ver is not None else 0,  # No C11 ABI applies to confirmed Python.
        compiler_available=compiler_avail,
        compiler_name=compiler_name,
        host_cpu_count=cpu_count,
        host_total_ram_gib=round(total_ram_gib, 3),
        host_available_ram_gib=round(avail_ram_gib, 3),
        recommended_auto_workers=recommended_workers,
        offload_recommended=offload_recommended,
        heavy_batch_offload_threshold=heavy_threshold,
        severity=severity,
        reasons=tuple(reasons),
        warnings=tuple(warnings),
        sim_version=sim_ver,
        profiler_version=prof_ver,
        profiler_sim_decoupled=prof_decoupled,
        remote_probe_summary=remote_summary,
    )
