# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Internal SSA primitive parameter, inference, and contract assembly subpackage.

[Role] Partition parameter contracts, pure shape/layout transfer rules, and pure
  ``LogicalOpNode`` contract assembly behind ``mindie_agent.sim.prediction.ssa_builder``.
[Invariants] Strict acyclic DAG: ``params`` -> ``infer`` -> ``assemble`` ->
  ``ssa_builder``. Public callers import from ``ssa_builder``.
[Timeouts & Locks] Pure metadata package; no I/O or locks.
[Side-Effect Policy] No module-level mutable state.
"""
from __future__ import annotations
