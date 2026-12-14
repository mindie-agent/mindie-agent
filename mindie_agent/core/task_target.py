# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve a coordinator's task-scoped compute host without probing the fleet."""

from __future__ import annotations

import os
import re

from .cli_kit import InputPayloadError

TASK_TARGET_ENV = "MINDIE_TASK_TARGET"


def task_target() -> str | None:
    """An unset or cleared variable leaves the command's original placement in force."""
    raw = os.environ.get(TASK_TARGET_ENV)
    if not raw:
        return None
    alias = raw.strip()
    host = alias.partition("/")[0]
    if host in {"local", "auto", "default"} or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?", alias,
    ):
        raise InputPayloadError(
            f"{TASK_TARGET_ENV} requires a remote host alias or alias/container.",
            error_code="INVALID_TASK_TARGET",
            remediation="Set the task's registered compute host or clear the variable on the remote worker.",
        )
    return alias


def resolve_task_target(target: str | None, *, force_local: bool = False) -> str | None:
    """Use the task host for implicit placement. An explicit remote override wins."""
    bound = task_target()
    if bound is None:
        return target
    requested = target.strip() if target is not None else "auto"
    if force_local or requested == "local":
        raise InputPayloadError(
            f"Local execution conflicts with {TASK_TARGET_ENV}={bound}.",
            error_code="TASK_TARGET_LOCAL_FORBIDDEN",
            remediation="Omit the local override or choose another remote host with --target.",
        )
    if not requested:
        raise InputPayloadError(
            "Provide a nonempty target.", error_code="INVALID_TASK_TARGET",
            remediation="Omit --target to use the task host.",
        )
    return bound if requested in {"auto", "default"} else requested
