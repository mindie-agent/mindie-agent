# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Built-in ``diffusion-native`` runtime stack plugin.

[Role] Export ``DiffusionNativeStackAdapter``, ``DiffusionWorkloadConfig``,
  and its manifest path.
[Invariants] Zero imports from ``export/``, ``compose/``, or ``stacks.registry``.
[Timeouts & Locks] Pure module re-export; no I/O or locks.
[Side-Effect Policy] None.
"""
from __future__ import annotations

from .adapter import (
    DiffusionNativeStackAdapter,
    DiffusionWorkloadConfig,
    MANIFEST_PATH,
)

__all__ = [
    "DiffusionNativeStackAdapter",
    "DiffusionWorkloadConfig",
    "MANIFEST_PATH",
]
