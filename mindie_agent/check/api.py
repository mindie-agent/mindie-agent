# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Frozen public data contracts for mindie_agent.check (zero-NPU preflight).

[Invariants] Zero runtime I/O, zero torch/torch_npu imports; all boundary DTOs are
@dataclass(frozen=True, slots=True) + Literal.
[Timeouts & Locks] Pure type declarations only.
[Side-Effect Policy] None.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class FabricPortProbe:
    """Local TCP bind evidence. A failed probe cannot establish that a port is free."""

    port_pair: tuple[int, int]
    occupied_ports: tuple[int, ...]
    unverified_ports: tuple[int, ...]


PreflightSeverity = Literal["error", "warning", "info"]
TensorRole = Literal["routed_expert", "shared_expert", "attention", "lm_head_or_embed", "other"]
HardwareArch = Literal["A2", "A3", "A5", "A6", "310P"]
HardwareArchSource = Literal["explicit", "machines_json", "local_probe"]
QuantizationFamily = Literal["float", "int8", "fp8", "mixed"]


@dataclass(frozen=True, slots=True)
class PreflightIssue:
    """Structured preflight finding shared by `check checkpoint` and `check env`."""

    code: str
    severity: PreflightSeverity
    detail: str
    remediation: str
    env_keys: tuple[str, ...] = ()
    affected_shards: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TensorRoleBreakdown:
    """Per-role tensor byte accounting from 8B safetensors headers."""

    role: TensorRole
    tensor_count: int
    total_bytes: int
    dtypes: tuple[tuple[str, int], ...]  # (dtype_name, bytes)
    per_die_bytes: int  # Sharded by tp/ep rule


@dataclass(frozen=True, slots=True)
class CheckpointPreflightReport:
    """Result of `mindie-agent check checkpoint` (`mindie-checkpoint-preflight/1`)."""

    schema: Literal["mindie-checkpoint-preflight/1"]
    valid: bool
    target: str | None  # None when local; target alias/addr when remote
    model_dir: str
    executed_remotely: bool
    elapsed_ms: int
    tp_size: int
    ep_size: int
    per_die_hbm_gb: float | None
    shard_count: int
    missing_shards: tuple[str, ...]
    truncated_shards: tuple[str, ...]
    declared_quantization: str | None
    total_weight_bytes: int
    estimated_per_die_weight_bytes: int
    weight_totals_complete: bool
    structurally_valid: bool
    fits_hbm: bool | None
    hbm_weight_limit_bytes: int | None
    total_weight_gib: float
    estimated_per_die_weight_gib: float
    head_dim: int | None
    head_dim_elem_bytes: int | None
    ub_32b_aligned: bool | None
    role_breakdown: tuple[TensorRoleBreakdown, ...]
    issues: tuple[PreflightIssue, ...]
    hardware_arch: HardwareArch | None = None
    hardware_arch_source: HardwareArchSource | None = None
    quantization_family: QuantizationFamily = "float"
    quantization_schemes: tuple[str, ...] = ()
    hardware_compatible: bool | None = None


@dataclass(frozen=True, slots=True)
class StaleShmEntry:
    """Read-only stale `/dev/shm/hccl*` hygiene observation (`COOC-30`)."""

    path: str
    size_bytes: int
    age_seconds: int
    stale_candidate: bool
    deletion_authorized: Literal[False] = False
    suggested_cleanup_cmd: str = ""


@dataclass(frozen=True, slots=True)
class InstalledPackageInfo:
    """Zero-import package inventory entry from importlib.metadata."""

    name: str
    version: str
    location: str | None = None
    editable: bool = False
    git_head: str | None = None


@dataclass(frozen=True, slots=True)
class StackInventory:
    """Fast zero-import Ascend Python/CANN/compiler toolchain inventory."""

    python_executable: str
    python_version: str
    packages: tuple[InstalledPackageInfo, ...] = ()
    toolchains: tuple[tuple[str, str], ...] = ()  # (binary_name, resolved_path)
    pip_index_url: str | None = None  # sanitized (no userinfo/query)
    custom_opp_vendors: tuple[str, ...] = ()


NetworkEndpointRole = Literal[
    "git_upstream",
    "git_mirror",
    "model_hub",
    "model_mirror",
    "pip_index",
    "proxy",
]
NetworkEndpointStatus = Literal[
    "ok",
    "timeout",
    "dns_failed",
    "refused",
    "proxy_auth_required",
    "via_proxy",
    "unreachable",
    "skipped",
]


@dataclass(frozen=True, slots=True)
class NetworkEndpointProbe:
    """Single bounded endpoint reachability observation."""

    name: str
    role: NetworkEndpointRole
    host: str
    port: int
    reachable: bool
    status: NetworkEndpointStatus
    latency_ms: int | None = None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class NetworkProbeReport:
    """Bounded parallel reachability probe for code, model hub, and pip mirrors."""

    offline: bool
    elapsed_ms: int
    proxy_env: tuple[str, ...] = ()
    endpoints: tuple[NetworkEndpointProbe, ...] = ()
    recommended_mirrors: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class HostEnvProbe:
    """Sanitized single-RTT Ascend host/container readiness probe."""

    is_container: bool
    cann_home: str | None
    cann_version: str | None
    cann_env_sourced: bool
    driver_version: str | None
    davinci_devices: tuple[str, ...]
    visible_devices_env: str | None
    shm_total_mb: int | None
    shm_free_mb: int | None
    ulimit_nofile_soft: int | None
    ulimit_memlock_kb: int | None  # None = unlimited
    rootinfo_present: bool | None = None
    ascend_950_topo_present: bool = False
    fabric_active_net_layers: tuple[int, ...] = ()
    fabric_clos_net_layers: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class EnvCheckReport:
    """Result of `mindie-agent check env` (`mindie-env-preflight/1`)."""

    schema: Literal["mindie-env-preflight/1"]
    valid: bool
    status: Literal["ok", "warning", "invalid"]
    framework: Literal["vllm-ascend"]
    target: str | None
    executed_remotely: bool
    pid_inspected: int | None
    elapsed_ms: int
    conflicts: tuple[PreflightIssue, ...]  # severity == "error"
    warnings: tuple[PreflightIssue, ...]  # severity == "warning"
    recommended_env: tuple[tuple[str, str], ...]
    stale_hccl_shm: tuple[StaleShmEntry, ...] = ()
    shm_entries_scanned: int = 0
    shm_truncated: bool = False
    deletion_authorized: Literal[False] = False
    host_probe: HostEnvProbe | None = None
    stack_inventory: StackInventory | None = None
    network_probe: NetworkProbeReport | None = None


@dataclass(frozen=True, slots=True)
class PreflightCombinedReport:
    """Combined 1-shot preflight report (`mindie-preflight/1`) for `check preflight`."""

    schema: Literal["mindie-preflight/1"]
    valid: bool
    target: str | None
    env: EnvCheckReport
    checkpoint: CheckpointPreflightReport | None = None


@dataclass(frozen=True, slots=True)
class CommObservation:
    """One read-only communication preflight observation."""

    item: Literal["rank", "rendezvous", "nic", "hccl_env", "shm", "devices", "topology", "connectivity"]
    status: Literal["checked", "unavailable", "skipped"]
    evidence: tuple[str, ...]
    issue: PreflightIssue | None = None


@dataclass(frozen=True, slots=True)
class CommCheckReport:
    """Configuration and host evidence for communication readiness."""

    schema: Literal["mindie-comm-preflight/1"]
    status: Literal["ready", "incomplete", "invalid"]
    target: str | None
    executed_remotely: bool
    pid_inspected: int | None
    observations: tuple[CommObservation, ...]
