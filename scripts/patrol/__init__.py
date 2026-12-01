# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Modular MindIE-Agent v0.2.0 live patrol engine package (`scripts/patrol/`).

[Invariants]
- Enforces mandatory physical `oracle_fn` on every registered case (`M01..M30`, `S01..S20`, `C01..C08`).
- Supports all 8 hosts (`codex`, `dsh`, `cc`, `oc`, `kimi`, `omp`, `agy`, `wb`) via `DriverRegistry`
  with locked backend model routing and zero host `$HOME` pollution.
- Supports the locked 3-client fleet topology (`work-mini`, `4090`, `lenovo`) with zero secret leakage.
[Timeouts & Locks] Delegated to `core.PatrolScheduler`, `core.RamCircuitBreaker`, and `core._run_cmd`.
[Side-Effect Policy] Package import is strictly pure and side-effect-free.
"""

from __future__ import annotations

from .cases_chaos import CHAOS_CASE_IDS, CHAOS_CASE_REGISTRY, CHAOS_CASE_SPECS, run_chaos_case
from .cases_minimal import (
    MINIMAL_CASE_IDS,
    MINIMAL_CASE_REGISTRY,
    MINIMAL_CASE_SPECS,
    run_minimal_case,
)
from .cases_system import SYSTEM_CASE_IDS, SYSTEM_CASE_REGISTRY, SYSTEM_CASE_SPECS, run_system_case
from .core import (
    ALL_HOST_IDS,
    GUI_HOST_IDS,
    HEADLESS_HOST_IDS,
    SCHEMA_VERSION,
    CaseRegistry,
    CaseResult,
    CaseSpec,
    ConcurrencyClass,
    DefectRecord,
    GroupWorkspace,
    HostId,
    McpStdioClient,
    OracleVerdict,
    PatrolConfig,
    PatrolEnvironment,
    PatrolScheduler,
    RamCircuitBreaker,
    sanitize_text,
)
from .drivers import (
    DEFAULT_DRIVER_REGISTRY,
    GROUP_PROFILES,
    ClaudeCodeDriver,
    CodexDriver,
    DriverLaunchSpec,
    DriverRegistry,
    DshDriver,
    GuiChallenge,
    GuiManualCheckAdapter,
    HarnessDriver,
    KimiDriver,
    OmpDriver,
    OpencodeDriver,
    assert_model_hard_lock,
    get_driver,
)
from .fleet import (
    DEFAULT_FLEET_NODES,
    VALID_FLEET_ALIASES,
    FleetNodeConfig,
    build_fleet_ssh_argv,
    get_fleet_node,
    list_fleet_nodes,
    merge_fleet_dashboard,
    render_fleet_markdown,
)

__all__ = (
    "ALL_HOST_IDS",
    "CHAOS_CASE_IDS",
    "CHAOS_CASE_REGISTRY",
    "CHAOS_CASE_SPECS",
    "DEFAULT_DRIVER_REGISTRY",
    "DEFAULT_FLEET_NODES",
    "GROUP_PROFILES",
    "GUI_HOST_IDS",
    "HEADLESS_HOST_IDS",
    "MINIMAL_CASE_IDS",
    "MINIMAL_CASE_REGISTRY",
    "MINIMAL_CASE_SPECS",
    "SCHEMA_VERSION",
    "SYSTEM_CASE_IDS",
    "SYSTEM_CASE_REGISTRY",
    "SYSTEM_CASE_SPECS",
    "VALID_FLEET_ALIASES",
    "CaseRegistry",
    "CaseResult",
    "CaseSpec",
    "ClaudeCodeDriver",
    "CodexDriver",
    "ConcurrencyClass",
    "DefectRecord",
    "DriverLaunchSpec",
    "DriverRegistry",
    "DshDriver",
    "FleetNodeConfig",
    "GroupWorkspace",
    "GuiChallenge",
    "GuiManualCheckAdapter",
    "HarnessDriver",
    "HostId",
    "KimiDriver",
    "McpStdioClient",
    "OmpDriver",
    "OpencodeDriver",
    "OracleVerdict",
    "PatrolConfig",
    "PatrolEnvironment",
    "PatrolScheduler",
    "RamCircuitBreaker",
    "assert_model_hard_lock",
    "build_fleet_ssh_argv",
    "get_driver",
    "get_fleet_node",
    "list_fleet_nodes",
    "merge_fleet_dashboard",
    "render_fleet_markdown",
    "run_chaos_case",
    "run_minimal_case",
    "run_system_case",
    "sanitize_text",
)
