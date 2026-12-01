# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit failure types for public extension discovery and dispatch.

[Role] Keep discovery, compatibility and provider-resolution failures actionable,
  and report an unmodeled capability as a structured, replayable gap instead of
  a bare string or a silent approximation.
[Invariants] Extension/gap errors are ordinary modeling-input errors; callers may
  catch ``ModelingError`` and still distinguish the concrete reason string and,
  for ``CapabilityGap``, the affected results plus the minimal replay input.
[Timeouts & Locks] Pure value type; no I/O or locks.
[Side-Effect Policy] No side effects.
"""
from __future__ import annotations

from mindie_agent.sim.schema.common import (
    GAP_KINDS as GAP_KINDS,
)
from mindie_agent.sim.schema.common import (
    GAP_SCHEMA as GAP_SCHEMA,
)
from mindie_agent.sim.schema.common import (
    CapabilityGap as CapabilityGap,
)
from mindie_agent.sim.schema.common import (
    ExtensionError as ExtensionError,
)
from mindie_agent.sim.schema.common import (
    UnmodeledCapabilityError as UnmodeledCapabilityError,
)

__all__ = ["CapabilityGap", "ExtensionError", "GAP_KINDS", "GAP_SCHEMA",
           "UnmodeledCapabilityError"]
