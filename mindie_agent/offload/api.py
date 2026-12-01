# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Frozen public contracts for T0-T3 compute offload, Wheel sync, and doctor readiness.

[Invariants] Zero runtime I/O, zero upward imports; all boundary DTOs are
@dataclass(frozen=True, slots=True) + StrEnum/Literal with fail-fast __post_init__ checks.
[Timeouts & Locks] Pure type declarations only.
[Side-Effect Policy] None.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from mindie_agent.coord.api import LeaseReceipt
from mindie_agent.core.api import DegradedReason, OutcomeState, SpillPointer

ALLOWED_PHY_IDS_CLI_COMMANDS: frozenset[str] = frozenset(
    {"fabric-probe", "bench:abi", "bench:sku", "bench:subgraph"}
)

ExecutionBackend = Literal["c11", "c11_accel", "c11_accel+python", "python_fallback", "python"]
TargetSelector = Literal["auto", "local"] | str
DoctorSeverity = Literal["ok", "info", "warn", "error"]
SyncMode = Literal["already_compatible", "wheel_installed", "source_tree_fallback", "skipped_local"]


class WorkloadTier(StrEnum):
    """Four deterministic compute/data placement tiers."""

    T0 = "T0"  # Local instant CPU (<1s, <100 MiB, 0 SSH RTT, KB-scale metadata)
    T1 = "T1"  # Local C11-first (0.5s-30s, <=512 MiB); auto-offload to stronger Linux /dev/shm host
    T2 = "T2"  # Mandatory remote heavy CPU (sim) OR in-place Zero-Raw-Pull (profiler <=512 MiB)
    T3 = "T3"  # Mandatory remote exclusive/Gang NPU background job via subreaper + LeaseReceipt


@dataclass(frozen=True, slots=True)
class OffloadPolicy:
    """Declarative routing thresholds and safety guards for a single command invocation."""

    tier: WorkloadTier
    command_domain: Literal["sim", "profiler", "exp", "doctor", "workflow"]
    command_name: str
    target: str = "auto"  # "auto" | "local" | "<host_id_or_alias>"
    force_local: bool = False
    work_units: int = 1
    requested_jobs: int | Literal["auto"] = "auto"
    per_worker_ram_gib: float = 1.5
    reserve_ram_gib: float = 2.0
    low_core_threshold: int = 4
    low_ram_gib_threshold: float = 8.0
    heavy_work_unit_threshold: int = 8
    min_remote_cores: int = 32
    min_remote_ram_gib: float = 64.0
    requires_c11: bool = False
    requires_zero_raw_pull: bool = False
    requires_npu_lease: bool = False
    max_return_bytes: int = 35_840  # <=35 KiB hard guard for T2 Zero-Raw-Pull
    outer_timeout_s: float = 280.0

    def __post_init__(self) -> None:
        if self.work_units < 1:
            raise ValueError("work_units must be >= 1")
        if self.tier is WorkloadTier.T3 and not self.requires_npu_lease:
            raise ValueError("T3 workloads must set requires_npu_lease=True")
        if self.command_domain == "sim" and (
            self.tier is WorkloadTier.T3 or self.requires_npu_lease
        ):
            raise ValueError("sim is permanently forbidden from T3 / NPU leases (CPU-only simulation)")
        if self.requires_zero_raw_pull and self.force_local and self.target not in ("local",):
            raise ValueError("Zero-Raw-Pull remote artifact analysis cannot be forced locally")


@dataclass(frozen=True, slots=True)
class LeaseEnvInjection:
    """Derived CLI flags and environment variables injected from mindie-lease-receipt/1."""

    lease_id: str
    fence_token: int
    coordination_epoch: str
    host: str
    container: str | None
    allowed_phy_ids: tuple[int, ...]
    ascend_rt_visible_devices: str
    master_addr: str | None = None
    master_port: int | None = None
    nnodes: int = 1
    node_rank: int = 0
    nproc_per_node: int = 1
    local_rank: int | None = None
    exit_hook_timeout_ms: int = 5000

    def cli_flags(self, command_key: str | None = None) -> tuple[str, ...]:
        """Return gated CLI flags (`--allowed-phy-ids` only for explicit allowlisted commands; NEVER `--fence-token`)."""
        if command_key in ALLOWED_PHY_IDS_CLI_COMMANDS and self.allowed_phy_ids:
            return (
                "--allowed-phy-ids",
                ",".join(str(phy) for phy in self.allowed_phy_ids),
            )
        return ()

    def env_overrides(self) -> tuple[tuple[str, str], ...]:
        """Return immutable env key-value pairs for remote container execution (always env-first)."""
        pairs: list[tuple[str, str]] = [
            ("ASCEND_RT_VISIBLE_DEVICES", self.ascend_rt_visible_devices),
            ("MINDIE_LEASE_ID", self.lease_id),
            ("MINDIE_FENCE_TOKEN", str(self.fence_token)),
            ("MINDIE_COORDINATION_EPOCH", self.coordination_epoch),
        ]
        if self.local_rank is not None:
            pairs.append(("LOCAL_RANK", str(self.local_rank)))
        if self.master_addr:
            pairs.append(("MASTER_ADDR", self.master_addr))
        if self.master_port is not None:
            pairs.append(("MASTER_PORT", str(self.master_port)))
        if self.nnodes > 1:
            pairs.append(("NNODES", str(self.nnodes)))
            pairs.append(("NODE_RANK", str(self.node_rank)))
        return tuple(pairs)


@dataclass(frozen=True, slots=True)
class OffloadDecision:
    """Deterministic routing outcome produced by offload.router.route_workload()."""

    tier: WorkloadTier
    location: Literal["local", "remote"]
    target_host: str | None  # None when location == "local"
    target_container: str | None
    resolved_jobs: int
    ram_clamped: bool
    remote_workdir: str | None  # e.g. "/dev/shm/mindie-sim-<id>" for T1/T2 sim
    use_subreaper_background: bool
    lease_injection: LeaseEnvInjection | None
    severity: DoctorSeverity
    reasons: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)
    notice: str | None = None

    def __post_init__(self) -> None:
        if self.resolved_jobs < 1:
            raise ValueError("resolved_jobs must be >= 1")
        if self.location == "remote" and not self.target_host:
            raise ValueError("remote offload decision requires target_host")
        if self.location == "local" and self.target_host is not None:
            raise ValueError("local decision must have target_host=None")
        if self.tier is WorkloadTier.T3 and (
            self.location != "remote"
            or not self.use_subreaper_background
            or self.lease_injection is None
        ):
            raise ValueError("T3 decision must be remote background with LeaseEnvInjection")


SyncPackageName = Literal["mindie-sim", "mindie-profiler", "mindie-agent"]


@dataclass(frozen=True, slots=True)
class WheelSyncReceipt:
    """Audit receipt for remote pure-Python Wheel sync or offline full-tree staging."""

    package_name: SyncPackageName
    mode: SyncMode
    target_host: str
    target_container: str | None
    required_specifier: str
    installed_version: str
    wheel_sha256: str | None
    remote_pythonpath: str | None  # Non-None only in offline source_tree_fallback
    import_smoke_passed: bool
    elapsed_ms: int
    remote_python_bin: str | None = None


@dataclass(frozen=True, slots=True)
class OffloadReceipt:
    """Final execution receipt for a T0-T3 routed invocation."""

    decision: OffloadDecision
    outcome: OutcomeState
    exit_code: int
    returned_bytes: int
    peak_rss_mib: float | None
    elapsed_ms: int
    remote_job_id: str | None = None
    wheel_sync: WheelSyncReceipt | None = None
    shm_cleaned: bool | None = None  # True/False for T1/T2 /dev/shm runs, None otherwise
    stdout_json_path: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    receipt_warning: str | None = None
    stdout_text: str | None = None
    stderr_tail: str | None = None
    parsed_json: Mapping[str, Any] | None = None
    spill: SpillPointer | None = None
    lease_receipt: LeaseReceipt | None = None
    child_trace_json: str | None = None
    degraded: bool = False
    degraded_reasons: tuple[DegradedReason, ...] = ()


@dataclass(frozen=True, slots=True)
class DoctorReadinessReport:
    """Unified read-only readiness snapshot for `mindie-agent doctor --json`."""

    schema_version: Literal["mindie-doctor-readiness/1"] = "mindie-doctor-readiness/1"
    ok: bool = True
    execution_backend: ExecutionBackend = "c11"
    c11_accel_available: bool = False
    c11_accel_active: bool = False
    c11_abi_version: int = 2
    compiler_available: bool = False
    compiler_name: str | None = None
    host_cpu_count: int = 1
    host_total_ram_gib: float = 0.0
    host_available_ram_gib: float = 0.0
    recommended_auto_workers: int = 1
    offload_recommended: bool = False
    heavy_batch_offload_threshold: int = 8
    severity: DoctorSeverity = "ok"
    reasons: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)
    sim_version: str | None = None
    profiler_version: str | None = None
    profiler_sim_decoupled: bool = True
    remote_probe_summary: tuple[tuple[str, str], ...] = field(default_factory=tuple)


def __getattr__(name: str) -> Any:
    if name == "execute_with_auto_lease":
        return getattr(importlib.import_module("mindie_agent.offload.executor"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
