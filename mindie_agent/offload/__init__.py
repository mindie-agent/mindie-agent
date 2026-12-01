# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Lightweight PEP 562 lazy facade for T0-T3 compute offload routing, Wheel sync, and doctor readiness.

[Invariants] Zero runtime I/O or subprocess side effects on import; strictly acyclic downward deps.
[Timeouts & Locks] Pure lazy re-export facade.
[Side-Effect Policy] Zero side effects on import.
"""

from __future__ import annotations

import importlib

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Frozen api.py contracts
    "ALLOWED_PHY_IDS_CLI_COMMANDS": ("mindie_agent.offload.api", "ALLOWED_PHY_IDS_CLI_COMMANDS"),
    "DoctorReadinessReport": ("mindie_agent.offload.api", "DoctorReadinessReport"),
    "DoctorSeverity": ("mindie_agent.offload.api", "DoctorSeverity"),
    "ExecutionBackend": ("mindie_agent.offload.api", "ExecutionBackend"),
    "LeaseEnvInjection": ("mindie_agent.offload.api", "LeaseEnvInjection"),
    "OffloadDecision": ("mindie_agent.offload.api", "OffloadDecision"),
    "OffloadPolicy": ("mindie_agent.offload.api", "OffloadPolicy"),
    "OffloadReceipt": ("mindie_agent.offload.api", "OffloadReceipt"),
    "SyncMode": ("mindie_agent.offload.api", "SyncMode"),
    "SyncPackageName": ("mindie_agent.offload.api", "SyncPackageName"),
    "TargetSelector": ("mindie_agent.offload.api", "TargetSelector"),
    "WheelSyncReceipt": ("mindie_agent.offload.api", "WheelSyncReceipt"),
    "WorkloadTier": ("mindie_agent.offload.api", "WorkloadTier"),
    # Router exports
    "HEAVY_WORK_UNIT_THRESHOLD": ("mindie_agent.offload.router", "HEAVY_WORK_UNIT_THRESHOLD"),
    "MAX_AUTO_POOL_WORKERS": ("mindie_agent.offload.router", "MAX_AUTO_POOL_WORKERS"),
    "LocalProbeSnapshot": ("mindie_agent.offload.router", "LocalProbeSnapshot"),
    "LocalRamCircuitBreakerError": ("mindie_agent.offload.router", "LocalRamCircuitBreakerError"),
    "OffloadRoutingError": ("mindie_agent.offload.router", "OffloadRoutingError"),
    "RemoteHostCandidate": ("mindie_agent.offload.router", "RemoteHostCandidate"),
    "collect_doctor_readiness": ("mindie_agent.offload.router", "collect_doctor_readiness"),
    "machines_to_candidates": ("mindie_agent.offload.router", "machines_to_candidates"),
    "parse_lease_receipt": ("mindie_agent.offload.router", "parse_lease_receipt"),
    "probe_local_environment": ("mindie_agent.offload.router", "probe_local_environment"),
    "route_workload": ("mindie_agent.offload.router", "route_workload"),
    "run_fixed_sim_doctor_report": ("mindie_agent.offload.router", "run_fixed_sim_doctor_report"),
    "select_cpu_offload_host": ("mindie_agent.offload.router", "select_cpu_offload_host"),
    # Executor exports
    "PROFILER_SMOKE_MODULES": ("mindie_agent.offload.executor", "PROFILER_SMOKE_MODULES"),
    "RAW_TRACE_FORBIDDEN_PATTERNS": ("mindie_agent.offload.executor", "RAW_TRACE_FORBIDDEN_PATTERNS"),
    "SIM_SMOKE_MODULES": ("mindie_agent.offload.executor", "SIM_SMOKE_MODULES"),
    "RemoteExecResult": ("mindie_agent.offload.executor", "RemoteExecResult"),
    "RemotePythonProbe": ("mindie_agent.offload.executor", "RemotePythonProbe"),
    "WheelSyncError": ("mindie_agent.offload.executor", "WheelSyncError"),
    "ZeroRawPullError": ("mindie_agent.offload.executor", "ZeroRawPullError"),
    "build_full_package_tarball": ("mindie_agent.offload.executor", "build_full_package_tarball"),
    "build_isolated_smoke_command": ("mindie_agent.offload.executor", "build_isolated_smoke_command"),
    "build_pure_python_wheel": ("mindie_agent.offload.executor", "build_pure_python_wheel"),
    "build_shm_wrapped_command": ("mindie_agent.offload.executor", "build_shm_wrapped_command"),
    "build_t3_exit_hook": ("mindie_agent.offload.executor", "build_t3_exit_hook"),
    "build_t3_start_spec": ("mindie_agent.offload.executor", "build_t3_start_spec"),
    "discover_remote_python": ("mindie_agent.offload.executor", "discover_remote_python"),
    "enforce_zero_raw_pull_guard": ("mindie_agent.offload.executor", "enforce_zero_raw_pull_guard"),
    "execute_offloaded": ("mindie_agent.offload.executor", "execute_offloaded"),
    "execute_with_auto_lease": ("mindie_agent.offload.executor", "execute_with_auto_lease"),
    "parse_shm_cleaned_sentinel": ("mindie_agent.offload.executor", "parse_shm_cleaned_sentinel"),
    "submit_t3_background_job": ("mindie_agent.offload.executor", "submit_t3_background_job"),
    "sync_remote_package": ("mindie_agent.offload.executor", "sync_remote_package"),
    "validate_zero_raw_pull_transfer": ("mindie_agent.offload.executor", "validate_zero_raw_pull_transfer"),
}

__all__: tuple[str, ...] = tuple(sorted(_LAZY_EXPORTS))


def __getattr__(name: str) -> object:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        return getattr(importlib.import_module(mod_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
