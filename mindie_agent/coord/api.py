# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Frozen contracts, immutable models, and protocol constants for mindie_agent.coord.

[Invariants] Zero runtime I/O, zero upward imports (never imports upper subsystems).
[Timeouts & Locks] Pure data definitions; default TTL/deadline constants anchored here as SSOT.
[Side-Effect Policy] Pure module; serialization helpers perform zero filesystem or network I/O.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from mindie_agent.core.redact import is_ip_literal as is_ip_literal

_IPV4_SUBSTR_RE = re.compile(
    r"(?<![0-9])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![0-9])"
)


def _contains_ip_literal(value: str) -> bool:
    cleaned = value.strip()
    if not cleaned:
        return False
    if is_ip_literal(cleaned):
        return True
    return bool(_IPV4_SUBSTR_RE.search(cleaned))


def public_canonical_host_id(alias: str, ssh_host: str, ssh_port: int = 22) -> str:
    """Derive deterministic public host ID from alias or hashed IP (never leaks raw IPv4/IPv6)."""
    port = int(ssh_port)
    alias_clean = alias.strip().lower()
    host_clean = ssh_host.strip().lower().strip("[]")
    if alias_clean and not _contains_ip_literal(alias_clean):
        return f"alias:{alias_clean}:{port}"
    if _contains_ip_literal(host_clean):
        digest = hashlib.sha256(f"{host_clean}:{port}".encode()).hexdigest()[:12]
        return f"host:{digest}:{port}"
    if host_clean:
        return f"{host_clean}:{port}"
    digest = hashlib.sha256(f"{alias_clean}:{port}".encode()).hexdigest()[:12]
    return f"host:{digest}:{port}"


def redact_canonical_host_id(canonical_host_id: str, *, alias: str = "") -> str:
    """Normalize a possibly raw `host:port` canonical_host_id into a leak-free public ID."""
    raw = canonical_host_id.strip()
    if not raw:
        return public_canonical_host_id(alias, "", 22)
    low = raw.lower()
    if (low.startswith("alias:") or low.startswith("host:")) and not _IPV4_SUBSTR_RE.search(low):
        return raw
    # Bare IPv6 literal without port brackets
    if is_ip_literal(raw):
        return public_canonical_host_id(alias, raw, 22)
    host_part = raw
    port = 22
    if raw.startswith("[") and "]" in raw:
        end_idx = raw.index("]")
        host_part = raw[1:end_idx]
        rest = raw[end_idx + 1 :]
        if rest.startswith(":") and rest[1:].isdigit():
            port = int(rest[1:])
    elif ":" in raw:
        cand_host, cand_port = raw.rsplit(":", 1)
        if cand_port.isdigit():
            host_part = cand_host
            port = int(cand_port)
    return public_canonical_host_id(alias, host_part, port)

# ---------------------------------------------------------------------------
# Protocol & Policy SSOT Constants (CI-verified against docs & CLI help)
# ---------------------------------------------------------------------------
MACHINES_SCHEMA_VERSION: Literal["mindie-machines/2"] = "mindie-machines/2"
LEASE_RECEIPT_SCHEMA_VERSION: Literal["mindie-lease-receipt/1"] = "mindie-lease-receipt/1"

HOST_QUEUE_PROTOCOL_VERSION: int = 2
HOST_QUEUE_SCHEMA_VERSION: int = 1
DEFAULT_HOST_STATE_DIR: str = "/var/tmp/mindie-coord/v2"

SERVICE_PORT_MIN: int = 30000
SERVICE_PORT_MAX: int = 45999
COMPAT_SSHD_PORT_MIN: int = 46000
COMPAT_SSHD_PORT_MAX: int = 46999

EXCLUSIVE_HBM_BUSY_MB: int = 4096
EXCLUSIVE_AICORE_BUSY_PCT: int = 5
A5_STATIC_FIRMWARE_HBM_MB_APPROX: int = 4800  # ~4.7 GiB informational baseline; never subtracted

DEFAULT_QUEUE_TTL_S: float = 3600.0
DEFAULT_HEARTBEAT_TTL_S: float = 120.0
MAX_HEARTBEAT_TTL_S: float = 600.0
DEFAULT_HEARTBEAT_INTERVAL_S: float = 30.0
DEFAULT_ESTIMATED_DURATION_S: float = 3600.0
AGING_QUANTUM_S: float = 120.0
GANG_RESERVATION_TTL_S: float = 60.0

DEFAULT_MAX_COMPILE_SLOTS: int = 4
COMPILE_MEMORY_PER_WORKER_MB: int = 2048
STOP_GRACE_S: int = 10
STOP_DRAIN_S: int = 15  # Invariant: STOP_DRAIN_S >= STOP_GRACE_S + 3

PROBE_MAX_CONCURRENCY: int = 8
PROBE_GLOBAL_DEADLINE_S: float = 15.0
PROBE_PER_HOST_TIMEOUT_S: float = 12.0
PROBE_HBM_FALLBACK_BUDGET_S: float = 4.0
PROBE_CACHE_TTL_S: float = 30.0
OUTPUT_SPILL_THRESHOLD_BYTES: int = 16384

RESERVED_ENV_KEYS: frozenset[str] = frozenset(
    {
        "ASCEND_RT_VISIBLE_DEVICES",
        "MINDIE_SERVICE_PORT",
        "MINDIE_PYTHON",
    }
)
RESERVED_ENV_PREFIXES: tuple[str, ...] = ("REMOTE_DEV_JOB_",)


def validate_user_env(extra_env: Mapping[str, str]) -> tuple[tuple[str, str], ...]:
    """Reject caller attempts to override reserved Ascend/MindIE isolation variables.

    Raises ValueError (mapped to CLI exit code 2) on any key matching RESERVED_ENV_KEYS
    or RESERVED_ENV_PREFIXES.
    """
    validated: list[tuple[str, str]] = []
    for raw_key, raw_val in extra_env.items():
        key = str(raw_key)
        if key in RESERVED_ENV_KEYS or any(key.startswith(pref) for pref in RESERVED_ENV_PREFIXES):
            raise ValueError(
                f"Reserved environment variable {key!r} cannot be overridden by caller; "
                "isolation variables are owned exclusively by MindIE HostQueue."
            )
        validated.append((key, str(raw_val)))
    return tuple(validated)

# ---------------------------------------------------------------------------
# Strict Enumerated Literal Types
# ---------------------------------------------------------------------------
ChipFamily = Literal["A2", "A3", "A5", "310P", "unknown"]
ContainerMode = Literal["docker_exec", "ssh"]
LeaseMode = Literal["exclusive", "shared", "compile", "gang"]
HostQueueLeaseMode = Literal["exclusive", "shared", "compile"]
LeaseState = Literal["queued", "active", "released", "expired", "orphaned_busy"]
SubmissionState = Literal["not_sent", "confirmed", "uncertain"]
TopologyStrategy = Literal[
    "same_npu_dual_die",
    "intra_node_hccs",
    "disaggregated_pd_pair",
    "multi_node_roce",
]
FrameworkName = Literal["vllm-ascend", "mindie", "mindie-sd", "xllm", "generic"]


# ---------------------------------------------------------------------------
# 1. Machine Registry & Hardware Summary Contracts (mindie-machines/2)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class MountSpec:
    path: str
    avail_gb: float
    total_gb: float = 0.0
    fstype: str = ""
    weight_candidate: bool = False


@dataclass(frozen=True, slots=True)
class ContainerBinding:
    mode: ContainerMode
    name: str
    image: str
    python: str | None = None
    privileged: bool = True
    ssh_port: int | None = None  # Only populated when mode == "ssh" (--with-sshd)
    container_id: str | None = None  # Optional 64-hex pinned ID snapshot

    def __post_init__(self) -> None:
        if self.mode == "docker_exec" and self.ssh_port is not None:
            raise ValueError("docker_exec container binding must not carry ssh_port")
        if self.mode == "ssh" and (self.ssh_port is None or self.ssh_port <= 0):
            raise ValueError("ssh container binding requires positive ssh_port")


@dataclass(frozen=True, slots=True)
class HardwareSummary:
    machine_type: ChipFamily
    soc_name: str
    npu_count: int
    die_count: int
    hbm_per_die_mb: int
    cpu_cores: int | None = None
    memory_total_mb: int | None = None
    memory_avail_mb: int | None = None


@dataclass(frozen=True, slots=True)
class MachineRecord:
    alias: str
    ssh_host: str
    ssh_port: int = 22
    ssh_user: str = "root"
    auth_ref: str | None = None
    machine_type: ChipFamily = "unknown"
    soc_name: str = ""
    hardware: HardwareSummary | None = None
    mounts: tuple[MountSpec, ...] = ()
    container: ContainerBinding | None = None
    tags: tuple[str, ...] = ()
    updated_at: str = ""
    identity_file: str | None = None
    extra_fields: tuple[tuple[str, Any], ...] = ()
    cann_version: str | None = None
    driver_ready: bool | None = None
    local_images: tuple[str, ...] = ()
    topology_preset_hint: str | None = None

    @property
    def canonical_host_id(self) -> str:
        """Deterministic globally-ordered public lock key (never leaks raw IPv4/IPv6 literals)."""
        return public_canonical_host_id(self.alias, self.ssh_host, self.ssh_port)


# ---------------------------------------------------------------------------
# 2. Unique npu_smi_parser SSOT & Fleet Probe Contracts
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class NpuProcessInfo:
    pid: int
    process_name: str
    memory_mb: int
    uid: int | None = None
    user: str | None = None
    container_id: str | None = None
    state: str = ""  # Linux /proc/<pid>/stat state char (e.g. 'R', 'S', 'D')
    wchan: str = ""  # /proc/<pid>/wchan kernel wait channel
    is_uninterruptible_io: bool = False  # True when state == 'D' (NFS/disk hang indicator)


@dataclass(frozen=True, slots=True)
class NpuDeviceState:
    npu_id: int  # Physical card/package index reported by npu-smi
    chip_id: int  # Chip index within card (0 on A2/A5/310P; 0 or 1 on A3)
    phy_id: int  # Globally addressable ASCEND_RT_VISIBLE_DEVICES ID
    package_id: int  # Physical card grouping (phy_id // 2 on A3; phy_id on A2/A5)
    chip_family: ChipFamily
    soc_name: str
    health: str  # "OK" / "Warning" / "Alarm" / "Unknown"
    temp_c: int | None
    power_w: float | None
    thermal_throttle: bool  # Derived natively from temp_c/health/power anomaly
    aicore_util_pct: int | None
    hbm_used_mb: int
    hbm_total_mb: int
    vram_free_observed: bool  # False => fail-closed busy=True
    hbm_probe_error: str | None  # Populated when HBM 0/0 fallback failed/timed out
    processes: tuple[NpuProcessInfo, ...]
    busy_exclusive: bool  # Unified SSOT busy decision for exclusive leases
    foreign_pids: tuple[int, ...]  # PIDs observed on this Phy-ID

    @property
    def hbm_free_mb(self) -> int:
        if not self.vram_free_observed or self.hbm_total_mb <= 0:
            return 0
        return max(0, self.hbm_total_mb - self.hbm_used_mb)

    @property
    def is_healthy(self) -> bool:
        """Return True unless npu-smi reports a hard-unusable fault (Critical/Fault/Error/Offline/Fail)."""
        return self.health.strip().lower() not in ("critical", "fault", "error", "offline", "fail")

    @property
    def health_tier(self) -> int:
        """Admission preference tier: 0=OK, 1=Warning, 2=Alarm/other non-fatal, 3=hard-unusable."""
        norm = self.health.strip().lower()
        if norm == "ok":
            return 0
        if norm == "warning":
            return 1
        if norm in ("critical", "fault", "error", "offline", "fail"):
            return 3
        return 2

    @property
    def health_warning(self) -> str | None:
        """Non-blocking operator warning for Alarm/Warning dies; None for OK or hard-unusable."""
        norm = self.health.strip().lower()
        if norm in ("alarm", "warning"):
            return f"device {self.phy_id} reports Health={self.health.strip()}; usable in most cases, verify if workload fails"
        return None

    def can_admit_shared(self, requested_per_die_hbm_mb: int) -> bool:
        """Unified SSOT admission check for --shared / allow_external_busy mode."""
        if not self.is_healthy or self.hbm_probe_error is not None or not self.vram_free_observed:
            return False
        return self.hbm_free_mb >= max(0, requested_per_die_hbm_mb)


@dataclass(frozen=True, slots=True)
class RunningContainer:
    container_id: str
    name: str
    image: str
    status: str


@dataclass(frozen=True, slots=True)
class HostProbeResult:
    alias: str
    canonical_host_id: str
    reachable: bool
    probed_at: str
    latency_ms: int
    hardware: HardwareSummary | None = None
    devices: tuple[NpuDeviceState, ...] = ()
    containers: tuple[str, ...] = ()
    docker_exit_code: int | None = None
    docker_stderr: str = ""
    docker_error_code: Literal["container_list_failed"] | None = None
    scoped_phy_ids: tuple[int, ...] = ()
    mounts: tuple[MountSpec, ...] = ()
    load_avg: tuple[float, float, float] | None = None
    top_cpu_processes: tuple[str, ...] = ()
    hbm_fallback_invoked: bool = False
    error_code: str | None = None
    error_message: str | None = None
    cann_version: str | None = None
    driver_ready: bool | None = None
    local_images: tuple[str, ...] = ()
    topology_preset_hint: str | None = None
    cpu_cores: int | None = None
    memory_total_mb: int | None = None
    memory_avail_mb: int | None = None


@dataclass(frozen=True, slots=True)
class FleetProbeSnapshot:
    probed_at: str
    from_cache: bool
    cache_age_s: float
    deadline_exceeded: bool
    hosts: tuple[HostProbeResult, ...]


@dataclass(frozen=True, slots=True)
class CapacityRecommendation:
    alias: str
    canonical_host_id: str
    chip_family: ChipFamily
    recommended_phy_ids: tuple[int, ...]
    ascend_rt_visible_devices: str
    min_free_hbm_mb: int
    is_contiguous_pow2: bool
    is_dual_die_aligned: bool
    score: float
    shortfall_reason: str | None = None


# ---------------------------------------------------------------------------
# 3. HostQueue Lease, Compile, Gang & Continuation Contracts
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ProcessAnchor:
    host_pid: int
    start_ticks: int
    boot_id: str
    lock_path: str | None = None  # Mandatory under hidepid=2; never unlinked


@dataclass(frozen=True, slots=True)
class CompileBudget:
    slots: int
    jobs_per_slot: int
    memory_limit_mb: int
    cpu_quota_cores: float = 0.0

    @property
    def max_jobs(self) -> int:
        return max(1, self.slots * self.jobs_per_slot)


@dataclass(frozen=True, slots=True)
class LeaseRequest:
    host_alias: str
    owner: str
    mode: HostQueueLeaseMode = "exclusive"
    requested_count: int = 1
    requested_devices: tuple[int, ...] = ()
    per_die_hbm_mb: int = 0
    service_port_count: int = 0
    requested_ports: tuple[int, ...] = ()
    allow_external_busy: bool = False
    compile_slots: int = 0
    priority: int = 0
    queue_ttl_s: float = DEFAULT_QUEUE_TTL_S
    heartbeat_ttl_s: float = DEFAULT_HEARTBEAT_TTL_S
    estimated_duration_s: float = DEFAULT_ESTIMATED_DURATION_S
    expected_epoch: str = "auto"  # "auto" enables 1-RTT cold submit-acquire
    wait_s: float = 0.0
    allow_queue: bool = True
    container_name: str | None = None
    gang_id: str | None = None

    def __post_init__(self) -> None:
        if self.mode == "compile":
            if self.requested_count != 0 or self.requested_devices:
                raise ValueError(
                    "compile lease must have requested_count=0 and no requested_devices"
                )
            if self.compile_slots <= 0:
                raise ValueError("compile lease requires compile_slots >= 1")
        else:
            if self.requested_count <= 0 and not self.requested_devices:
                raise ValueError(
                    "NPU lease requires requested_count >= 1 or non-empty requested_devices"
                )
            if self.mode == "shared" and not self.allow_external_busy:
                raise ValueError("shared lease requires allow_external_busy=True")
        for port in self.requested_ports:
            if not (SERVICE_PORT_MIN <= port <= SERVICE_PORT_MAX):
                raise ValueError(
                    f"service port {port} outside [{SERVICE_PORT_MIN}, {SERVICE_PORT_MAX}]"
                )
        for field_name, val in (
            ("heartbeat_ttl_s", self.heartbeat_ttl_s),
            ("queue_ttl_s", self.queue_ttl_s),
            ("estimated_duration_s", self.estimated_duration_s),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{field_name} must be a finite number > 0, got {val!r}")
        if self.heartbeat_ttl_s > MAX_HEARTBEAT_TTL_S:
            raise ValueError(
                f"heartbeat_ttl_s must be <= {MAX_HEARTBEAT_TTL_S:g}s (got {self.heartbeat_ttl_s!r}); "
                "use `mindie-agent lease run` for automatic heartbeat and auto-release"
            )
        if (
            isinstance(self.wait_s, bool)
            or not isinstance(self.wait_s, (int, float))
            or not math.isfinite(self.wait_s)
            or self.wait_s < 0.0
        ):
            raise ValueError(f"wait_s must be a finite number >= 0, got {self.wait_s!r}")


@dataclass(frozen=True, slots=True)
class GangTopologyInfo:
    master_addr: str
    master_port: int
    nnodes: int
    node_rank: int
    nproc_per_node: int


@dataclass(frozen=True, slots=True)
class LeaseNodeReceipt:
    host: str
    host_alias: str
    container: str | None
    canonical_host_id: str
    node_rank: int
    nproc_per_node: int
    role: str  # "worker" | "prefill" | "decode"
    lease_id: str
    coordination_epoch: str
    fence_token: int
    allowed_phy_ids: tuple[int, ...]
    ascend_rt_visible_devices: str
    service_ports: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class ContinuationRoute:
    action: Literal[
        "retry_safe", "inspect_remote", "reclaim_or_wait", "manual_ssh_escape", "fix_config"
    ]
    allow_blind_resubmit: bool  # MUST be False whenever resources_released != True
    lease_id: str | None
    job_id: str | None
    resources_released: bool | None  # None when submission_state == "uncertain"
    submission_state: SubmissionState
    native_escape_cmd: str  # Directly runnable native ssh / remote-dev command
    remediation: str
    unreleased_leases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LeaseBusyEvidence:
    ports: bool
    anchor: bool
    hw: bool


@dataclass(frozen=True, slots=True)
class LeaseReceipt:
    """Strict mindie-lease-receipt/1 contract consumed by profiler T3 & sim/offload."""

    schema_version: Literal["mindie-lease-receipt/1"]
    lease_id: str
    mode: LeaseMode
    state: LeaseState
    owner: str
    host: str
    host_alias: str
    container: str | None
    canonical_host_id: str
    coordination_epoch: str
    fence_token: int
    allowed_phy_ids: tuple[int, ...]
    ascend_rt_visible_devices: str
    service_ports: tuple[int, ...]
    compile_budget: CompileBudget | None
    master_addr: str | None
    master_port: int | None
    nnodes: int
    node_rank: int
    gang: GangTopologyInfo | None
    nodes: tuple[LeaseNodeReceipt, ...]
    expires_at: str
    submission_state: SubmissionState
    resources_released: bool
    receipt_unconfirmed: bool = False
    receipt_warning: str | None = None
    next: ContinuationRoute | None = None
    bound: bool = True
    health_warnings: tuple[str, ...] = ()
    busy_evidence: LeaseBusyEvidence | None = None
    last_heartbeat_at: float | None = None

    def to_receipt_dict(self) -> dict[str, object]:
        """Serialize to canonical mindie-lease-receipt/1 JSON object."""
        raw = asdict(self)
        raw["allowed_phy_ids"] = list(self.allowed_phy_ids)
        raw["service_ports"] = list(self.service_ports)
        raw["health_warnings"] = list(self.health_warnings)
        raw["nodes"] = [
            {
                **asdict(n),
                "allowed_phy_ids": list(n.allowed_phy_ids),
                "service_ports": list(n.service_ports),
            }
            for n in self.nodes
        ]
        if self.next is not None:
            raw["next"]["unreleased_leases"] = list(self.next.unreleased_leases)
        return raw


@dataclass(frozen=True, slots=True)
class GangLeaseSpec:
    hosts: tuple[str, ...]
    total_count: int
    topology: TopologyStrategy = "multi_node_roce"
    prefill_count: int = 0  # Used when topology == "disaggregated_pd_pair"
    decode_count: int = 0  # Used when topology == "disaggregated_pd_pair"
    per_die_hbm_mb: int = 0
    service_port_per_node: int = 1
    owner: str = ""
    reservation_ttl_s: float = GANG_RESERVATION_TTL_S
    heartbeat_ttl_s: float = DEFAULT_HEARTBEAT_TTL_S
    estimated_duration_s: float = DEFAULT_ESTIMATED_DURATION_S
    min_cpu_cores: int | None = None
    min_memory_mb: int | None = None

    def __post_init__(self) -> None:
        for field_name, val in (
            ("reservation_ttl_s", self.reservation_ttl_s),
            ("heartbeat_ttl_s", self.heartbeat_ttl_s),
            ("estimated_duration_s", self.estimated_duration_s),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{field_name} must be a finite number > 0, got {val!r}")
        for field_name, val in (
            ("reservation_ttl_s", self.reservation_ttl_s),
            ("heartbeat_ttl_s", self.heartbeat_ttl_s),
        ):
            if val > MAX_HEARTBEAT_TTL_S:
                raise ValueError(
                    f"{field_name} must be <= {MAX_HEARTBEAT_TTL_S:g}s (got {val!r}); "
                    "use `mindie-agent lease run` for automatic heartbeat and auto-release"
                )


@dataclass(frozen=True, slots=True)
class CompileLeaseSpec:
    host_alias: str
    command: tuple[str, ...]
    slots: int = 1
    owner: str = ""
    cwd: str | None = None
    user_max_jobs: int | None = None  # Clamped via min(user_max_jobs, slots * jobs_per_slot)
    extra_env: Mapping[str, str] = field(default_factory=dict)
    wait_s: float = 0.0
    allow_queue: bool = True
    estimated_duration_s: float = DEFAULT_ESTIMATED_DURATION_S
    use_container: bool = True
    container_override: str | None = None


# ---------------------------------------------------------------------------
# 4. Container Provisioning & Fast Reuse Contracts
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ContainerProvisionSpec:
    host_alias: str
    image: str  # Explicit tag/digest or "local-latest"; bare ":latest"/"auto" banned
    name: str | None = None  # Defaults to f"mindie-{owner}"
    mode: ContainerMode = "docker_exec"  # Default: zero sshd, zero 46000 port
    with_sshd: bool = False  # Explicit legacy opt-in => forces mode="ssh"
    framework: FrameworkName = "generic"
    shm_size: str = "500g"
    privileged: bool = True
    device_ids: tuple[int, ...] = ()  # Optional explicit --device /dev/davinci<k>
    ccache_host_dir: str | None = None  # Defaults to /var/tmp/mindie-ccache/<user>
    fresh_cache: bool = False  # Clears reusable compile caches when True
    device_test: bool = False  # Default False: zero-NPU metadata smoke only
    extra_mounts: tuple[str, ...] = ()
    owner: str = ""
    bind: bool = True

    def __post_init__(self) -> None:
        if self.with_sshd and self.mode != "ssh":
            raise ValueError("with_sshd=True requires mode='ssh'")
        if not self.with_sshd and self.mode == "ssh":
            raise ValueError("mode='ssh' requires explicit with_sshd=True")


@dataclass(frozen=True, slots=True)
class ContainerProvisionReceipt:
    host_alias: str
    container_name: str
    container_id: str  # 64-hex pinned Docker container ID
    mode: ContainerMode
    image: str
    machine_type: ChipFamily
    reused: bool
    fast_reuse_ms: int | None
    python_path: str
    ssh_port: int | None
    ccache_dir: str
    compile_cache_root: str
    pip_constraint_file: str
    smoke_verified: bool
    timeout_recovered_after_payload: bool = False
    receipt_unconfirmed: bool = False
    receipt_warning: str | None = None
    next: ContinuationRoute | None = None
    bound: bool = True
