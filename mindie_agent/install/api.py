# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Frozen contracts and 8-host HostInstaller Protocol for mindie_agent.install.

[Invariants] Zero runtime I/O, zero upward imports; all boundary DTOs are
@dataclass(frozen=True, slots=True) + Literal.
[Timeouts & Locks] Pure type and Protocol declarations only.
[Side-Effect Policy] None.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from mindie_agent.core.api import Deadline, OutcomeState

HostId = Literal["codex", "cc", "agy", "dsh", "kimi", "wb", "oc", "omp", "zcode"]
ALL_HOST_IDS: tuple[HostId, ...] = ("codex", "cc", "agy", "dsh", "kimi", "wb", "oc", "omp", "zcode")


@dataclass(frozen=True, slots=True)
class HostDetection:
    host_id: HostId
    installed: bool
    binary_path: Path | None  # 已过滤 WindowsApps 0B 假桩与 WSL2 MZ/PE
    config_dir: Path | None
    detected_version: str | None  # 纯本地文件读取（0 网络，汇总 <10ms）
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class HostInstallPlan:
    host_id: HostId
    target_paths: tuple[Path, ...]
    mcp_command: tuple[str, ...]  # 必指向 <MINDIE_DATA_HOME>/current/mindie_shim.py + --host <id>
    hooks_count: int  # 仅 codex=1 (3s Interrupt)，其余 7 端严格 == 0
    skill_path: Path | None
    actions: tuple[str, ...]  # 可审计的精确写/注册动作描述（--dry-run 原样返回）
    missing_binary: str | None = None


@dataclass(frozen=True, slots=True)
class HostInstallReceipt:
    host_id: HostId
    outcome: OutcomeState
    written_paths: tuple[Path, ...]
    verified: bool
    message: str
    receipt_unconfirmed: bool = False
    receipt_warning: str | None = None
    native_discovery: Literal["verified", "unverified"] = "unverified"
    skipped: bool = False


@dataclass(frozen=True, slots=True)
class HostHealthItem:
    host_id: HostId
    status: Literal["healthy", "not_installed", "misconfigured", "stale_pointer"]
    details: str
    remediation: str | None = None
    unregistered_profiles: tuple[str, ...] = ()
    native_discovery: Literal["verified", "unverified"] = "unverified"


class HostInstaller(Protocol):
    """8 端统一宿主注册驱动协议（--dry-run 仅调用 detect + plan，严格 0 盘写 <30ms）。"""

    @property
    def host_id(self) -> HostId: ...

    def detect(self) -> HostDetection: ...

    def plan(
        self,
        detection: HostDetection,
        *,
        shim_path: Path,
        signed_python: Path,
        surface: Literal["all", "remote", "kb"] = "all",
    ) -> HostInstallPlan: ...

    def apply(
        self,
        plan: HostInstallPlan,
        *,
        deadline: Deadline,
    ) -> HostInstallReceipt: ...

    def verify_readonly(self, detection: HostDetection) -> HostHealthItem: ...
