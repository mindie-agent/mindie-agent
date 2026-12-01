# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure lexical handling of Ascend runtime environment values."""

import ipaddress
import re
from typing import Literal

HcclMode = Literal["aicpu", "aiv", "ccu", "ccu_sched", "ccu_ms", "unspecified"]
_ENV_KEY = re.compile(r"(?:HCCL|VLLM)_[A-Z0-9_]+")
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def parse_ascend_env_assignments(text: str) -> dict[str, str]:
    """Parse one assignment per line, accepting optional export and outer quotes."""
    env: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.strip().removeprefix("export ").partition("=")
        key = key.strip()
        if not sep or not _ENV_KEY.fullmatch(key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] in "\"'" and value[-1] == value[0]:
            value = value[1:-1]
        env[key] = value
    return env


def is_truthy(value: str | None, *, truthy: frozenset[str] = _TRUTHY) -> bool:
    return (value or "").strip().casefold() in truthy


def is_loopback_value(value: str | None) -> bool:
    token = (value or "").strip().casefold()
    if token in {"lo", "lo0", "localhost"}:
        return True
    try:
        return ipaddress.ip_address(token).is_loopback
    except ValueError:
        return False


def classify_hccl_mode(value: str | None) -> HcclMode:
    """Classify an expansion mode without choosing defaults for a device family."""
    token = re.sub(r"[\s_-]+", "_", (value or "").strip().casefold())
    if "aicpu" in token or "ai_cpu" in token:
        return "aicpu"
    if "aiv" in token or "vector" in token:
        return "aiv"
    if token == "ccu_sched":
        return "ccu_sched"
    if token == "ccu_ms":
        return "ccu_ms"
    if token == "ccu":
        return "ccu"
    return "unspecified"
