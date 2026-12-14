# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit hardware prerequisites shared by simulator's native kernel probes."""

from __future__ import annotations

from typing import Literal

import pytest
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import ResolvedHardwareEnv


def require_live_arch(device_name: str, arch: Literal["A3", "A5"]) -> ResolvedHardwareEnv:
    """Resolve the actual device before entering architecture-specific ABIs."""
    hardware = resolve_hardware_env(device_name)
    if hardware.soc_arch != arch:
        pytest.skip(f"requires {arch} hardware, assigned {device_name}")
    return hardware
