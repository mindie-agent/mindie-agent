# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-NPU checkpoint and environment preflight checks.

[Role] Pure PEP 562 lazy public export facade for `mindie_agent.check` (`PERF-009`).
[Invariants]
- Strictly zero `torch` / `torch_npu` imports and zero eager submodule imports on bare package import.
[Timeouts & Locks] None.
[Side-Effect Policy] Lazy submodule import only when an explicit exported attribute is accessed.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # api.py
    "CheckpointPreflightReport": ("mindie_agent.check.api", "CheckpointPreflightReport"),
    "EnvCheckReport": ("mindie_agent.check.api", "EnvCheckReport"),
    "HostEnvProbe": ("mindie_agent.check.api", "HostEnvProbe"),
    "PreflightCombinedReport": ("mindie_agent.check.api", "PreflightCombinedReport"),
    "PreflightIssue": ("mindie_agent.check.api", "PreflightIssue"),
    "PreflightSeverity": ("mindie_agent.check.api", "PreflightSeverity"),
    "StaleShmEntry": ("mindie_agent.check.api", "StaleShmEntry"),
    "TensorRole": ("mindie_agent.check.api", "TensorRole"),
    "TensorRoleBreakdown": ("mindie_agent.check.api", "TensorRoleBreakdown"),
    # checkpoint.py
    "check_checkpoint": ("mindie_agent.check.checkpoint", "check_checkpoint"),
    "classify_tensor_role": ("mindie_agent.check.checkpoint", "classify_tensor_role"),
    "parse_target_and_path": ("mindie_agent.check.checkpoint", "parse_target_and_path"),
    # cli.py
    "cmd_checkpoint": ("mindie_agent.check.cli", "cmd_checkpoint"),
    "cmd_env": ("mindie_agent.check.cli", "cmd_env"),
    "cmd_preflight": ("mindie_agent.check.cli", "cmd_preflight"),
    # env_check.py
    "ENV_VALIDATORS": ("mindie_agent.check.env_check", "ENV_VALIDATORS"),
    "check_env": ("mindie_agent.check.env_check", "check_env"),
    "filter_allowed_env": ("mindie_agent.check.env_check", "filter_allowed_env"),
    "read_proc_environ": ("mindie_agent.check.env_check", "read_proc_environ"),
    "validate_vllm_ascend_runtime_env": (
        "mindie_agent.check.env_check",
        "validate_vllm_ascend_runtime_env",
    ),
    # hccl_shm.py
    "HcclShmScanError": ("mindie_agent.check.hccl_shm", "HcclShmScanError"),
    "HcclShmScanResult": ("mindie_agent.check.hccl_shm", "HcclShmScanResult"),
    "inspect_stale_hccl_shm": ("mindie_agent.check.hccl_shm", "inspect_stale_hccl_shm"),
}

__all__: tuple[str, ...] = tuple(sorted(_LAZY_EXPORTS))


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    module = importlib.import_module(mod_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
