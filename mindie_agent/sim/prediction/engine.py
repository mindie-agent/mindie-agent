# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unique public Engine/Event/Resource surface.

[Role] Re-export the one runtime.engine implementation and its typed records.
[Invariants] No duplicate implementation, no old-executor fallback and no
  alternate state root lives here.
[Timeouts & Locks] None.
[Side-Effect Policy] Import only.
"""
from __future__ import annotations

from .runtime.engine import (
    Allocation, Engine, Event, ExecutionError, Resource, unit_rates,
)
from .runtime.contracts import *  # noqa: F401,F403
from .runtime import __all__ as _runtime_all

__all__ = [
    "Allocation", "Engine", "Event", "ExecutionError", "Resource", "unit_rates",
    *_runtime_all,
]
