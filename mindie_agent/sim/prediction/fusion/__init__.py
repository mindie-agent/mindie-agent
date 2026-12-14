# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Operator fusion feasibility, UB residency, SSA graph rewriting and prefetch leases.

[Role] Group typed fusion graphs, control-boundary preservation, prefetch lease
  materialization, and replay pool bindings natively on ``LogicalOpNode``.
[Invariants] Conserves external tensor edges, control ordering, and physical work.
[Timeouts & Locks] Pure in-memory analysis; no locks.
[Side-Effect Policy] Read-only graph analysis and immutable SSA rewriting.
"""
from __future__ import annotations

from mindie_agent.sim.prediction.fusion.control_rewrite import (
    apply_incoming_controls_logical as apply_incoming_controls_logical,
)
from mindie_agent.sim.prediction.fusion.control_rewrite import (
    external_control_names_logical as external_control_names_logical,
)
from mindie_agent.sim.prediction.fusion.control_rewrite import (
    external_declared_control_names_logical as external_declared_control_names_logical,
)
from mindie_agent.sim.prediction.fusion.control_rewrite import (
    incoming_boundary_controls_logical as incoming_boundary_controls_logical,
)
from mindie_agent.sim.prediction.fusion.graph import (
    TypedGraph as TypedGraph,
)

__all__ = (
    "TypedGraph",
    "apply_incoming_controls_logical",
    "external_control_names_logical",
    "external_declared_control_names_logical",
    "incoming_boundary_controls_logical",
)
