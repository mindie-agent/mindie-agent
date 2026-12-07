# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exact resource-choice and dependent-event lower bounds.

[Role] Expose the canonical IR certificate through the optimization API and
  delegate exact bound solving and verification to ``sim.rewrite.dual_cert``.
[Invariants] One replica-preserving normalization covers all placements keyed
  strictly by ``(replica, op_id)``. Checkers mirror Lean Int/Nat and never
  synthesize phantom cross-replica chains or zero-rate ``sort_topk`` modes.
[Timeouts & Locks] Finite Bland pivots and DAG traversal; no locks or external
  solvers.
[Side-Effect Policy] Read-only analysis with no runtime replay or device access.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from mindie_agent.sim.ir.ceiling_ir import (
    BoundScope,
    DagEdge,
    DualBoundCertificate,
    EventDagSpec,
    FarkasCertificate,
)
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.rewrite.dual_cert import (
    BINARY64_ULP_SHIFT,
    BOUND_SCOPES,
    C11_ULP_GUARD_FACTOR,
    ENDPOINT_ROUND_GUARD_NS,
    NS_PER_MS,
    DualSubgradientReport,
    EpochAccount,
    ResourceChoiceProgram,
    build_dual_inputs_from_scenario,
    build_global_pre_lowering_inputs,
    check_farkas_dual,
    check_optimality_certificate,
    compute_global_compulsory_lower_bound_ns,
    eval_checked_path,
    inward_floor_ns,
    solve_checked_critical_path,
    solve_dual_lower_bound,
    solve_farkas_dual,
    solve_global_pre_lowering_bound,
    verify_epoch_trace,
)
from mindie_agent.sim.rewrite.dual_cert import (
    _atomic_ops as _atomic_ops,
)
from mindie_agent.sim.rewrite.dual_cert import (
    _machine as _machine,
)
from mindie_agent.sim.rewrite.dual_cert import (
    _op_contract_key as _op_contract_key,
)
from mindie_agent.sim.rewrite.dual_cert import (
    _unique_ops as _unique_ops,
)
from mindie_agent.sim.schema.step import NS_PER_SECOND

if TYPE_CHECKING:
    from mindie_agent.sim.ir.bindings import ResolvedHardwareEnv
    from mindie_agent.sim.rewrite.apply import ResolvedScenario

__all__ = (
    "BoundScope",
    "BOUND_SCOPES",
    "ResourceChoiceProgram",
    "FarkasCertificate",
    "EpochAccount",
    "DagEdge",
    "EventDagSpec",
    "DualBoundCertificate",
    "OptimalityCertificate",
    "DualSubgradientReport",
    "BINARY64_ULP_SHIFT",
    "C11_ULP_GUARD_FACTOR",
    "ENDPOINT_ROUND_GUARD_NS",
    "NS_PER_MS",
    "NS_PER_SECOND",
    "check_farkas_dual",
    "eval_checked_path",
    "check_optimality_certificate",
    "verify_epoch_trace",
    "inward_floor_ns",
    "solve_farkas_dual",
    "solve_checked_critical_path",
    "certify_lower_bound",
    "certify_global_pre_lowering_bound",
    "build_dual_inputs_from_scenario",
    "build_global_pre_lowering_inputs",
    "solve_global_pre_lowering_bound",
    "compute_global_compulsory_lower_bound_ns",
)


OptimalityCertificate = DualBoundCertificate


def certify_lower_bound(
    prog: ResourceChoiceProgram, dag: EventDagSpec,
) -> tuple[OptimalityCertificate, DualSubgradientReport]:
    """Solve and independently check a formal primal-dual lower-bound certificate."""
    return solve_dual_lower_bound(prog, dag)


def certify_global_pre_lowering_bound(
    scenario: ResolvedScenario,
    *,
    primitive_table: PrimitiveTable,
    rate_mode: str = "engine_ceiling",
    hardware_env: ResolvedHardwareEnv | None = None,
) -> tuple[OptimalityCertificate, DualSubgradientReport]:
    """Solve and independently check a pre-lowering ``L_global`` lower-bound certificate."""
    return solve_global_pre_lowering_bound(
        scenario,
        primitive_table=primitive_table,
        rate_mode=rate_mode,
        hardware_env=hardware_env,
    )
