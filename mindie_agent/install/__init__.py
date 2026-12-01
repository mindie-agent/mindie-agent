# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""8-host registration drivers, SSOT plugin compiler, atomic updater, and install CLI.

[Role] Lightweight PEP 562 lazy facade for `mindie_agent.install` exporting frozen API types,
8-host drivers, SSOT plugin generator, installer/updater/doctor orchestration, and CLI handlers
without eager heavy imports on package load.
[Invariants] Importing `mindie_agent.install` never eagerly imports PyYAML, packaging, or torch.
[Timeouts & Locks] None.
[Side-Effect Policy] Zero side effects on import.
"""

from __future__ import annotations

import importlib

DEFAULT_CHANNEL_URL: str = (
    "https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/release-channel.json"
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ALL_HOST_IDS": ("mindie_agent.install.api", "ALL_HOST_IDS"),
    "HOST_INSTALLERS": ("mindie_agent.install.hosts", "HOST_INSTALLERS"),
    "CompileReport": ("mindie_agent.install.plugins_gen", "CompileReport"),
    "HostDetection": ("mindie_agent.install.api", "HostDetection"),
    "HostHealthItem": ("mindie_agent.install.api", "HostHealthItem"),
    "HostId": ("mindie_agent.install.api", "HostId"),
    "HostInstallPlan": ("mindie_agent.install.api", "HostInstallPlan"),
    "HostInstallReceipt": ("mindie_agent.install.api", "HostInstallReceipt"),
    "HostInstaller": ("mindie_agent.install.api", "HostInstaller"),
    "HostPluginSpec": ("mindie_agent.install.plugins_gen", "HostPluginSpec"),
    "InstallOptions": ("mindie_agent.install.installer", "InstallOptions"),
    "InstallPlan": ("mindie_agent.install.installer", "InstallPlan"),
    "InstallReceipt": ("mindie_agent.install.installer", "InstallReceipt"),
    "PluginsSsot": ("mindie_agent.install.plugins_gen", "PluginsSsot"),
    "UninstallOptions": ("mindie_agent.install.installer", "UninstallOptions"),
    "UninstallReceipt": ("mindie_agent.install.installer", "UninstallReceipt"),
    "apply_hosts_only": ("mindie_agent.install.installer", "apply_hosts_only"),
    "compile_all_plugins": ("mindie_agent.install.plugins_gen", "compile_all_plugins"),
    "compile_host_plugin": ("mindie_agent.install.plugins_gen", "compile_host_plugin"),
    "get_host_installer": ("mindie_agent.install.hosts", "get_host_installer"),
    "get_host_installers": ("mindie_agent.install.hosts", "get_host_installers"),
    "install_mindie_agent": ("mindie_agent.install.installer", "install_mindie_agent"),
    "load_host_installers": ("mindie_agent.install.installer", "load_host_installers"),
    "load_ssot": ("mindie_agent.install.plugins_gen", "load_ssot"),
    "plan_install": ("mindie_agent.install.installer", "plan_install"),
    "render_skill_md": ("mindie_agent.install.plugins_gen", "render_skill_md"),
    "run_doctor": ("mindie_agent.install.doctor", "run_doctor"),
    "run_doctor_checks": ("mindie_agent.install.doctor", "run_doctor_checks"),
    "run_install": ("mindie_agent.install.cli", "run_install"),
    "run_sharing": ("mindie_agent.install.cli", "run_sharing"),
    "run_uninstall_cli": ("mindie_agent.install.cli", "run_uninstall_cli"),
    "run_update": ("mindie_agent.install.cli", "run_update"),
    "uninstall_mindie_agent": ("mindie_agent.install.installer", "uninstall_mindie_agent"),
}

__all__: tuple[str, ...] = tuple(sorted(("DEFAULT_CHANNEL_URL", *_LAZY_EXPORTS)))


def __getattr__(name: str) -> object:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        return getattr(importlib.import_module(mod_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
