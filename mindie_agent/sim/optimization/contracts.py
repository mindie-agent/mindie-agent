# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Contracts shared by constructive search and lower-bound assembly.

[Role] Carry semantic work, memory obligations and physically bound kernel specs.
[Invariants] Work and tensor ranges belong to explicit physical scopes. Hardware
  primitive rate capacities belong exclusively to ``mindie_sim/primitives/schema.py:PrimitiveTable``.
[Timeouts & Locks] Value construction and finite lookups take no locks.
[Side-Effect Policy] Immutable records with no I/O or runtime initialization.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import ClassVar, Literal, TypeAlias

from mindie_agent.sim.ir.logical_graph import ElimWitness, SuperKernelRegionSpec
from mindie_agent.sim.schema.json_wire import (
    PlainJsonValue,
    normalize_json_object,
    plain_json_object,
)
from mindie_agent.sim.templates.contracts import (
    BilinearContractionSpec,
    CatlassKernelSpec,
    DslKernelSpec,
    EdgeRouteBinding,
    EvgVisitorNode,
    FusedRegionSummary,
    FuseRegionSpec,
    MegaKernelFeasibilityProof,
    SemanticWorkItem,
    TensorRangeObligation,
)

__all__ = (
    "TensorRangeObligation", "SemanticWorkItem", "EvgVisitorNode",
    "CatlassKernelSpec", "DslKernelSpec", "EdgeRouteBinding", "FuseRegionSpec",
    "FusedRegionSummary", "BilinearContractionSpec", "MegaKernelFeasibilityProof",
    "ElimWitness", "SuperKernelRegionSpec", "OptimizationProposal", "TieredOptimizationLadder",
)

OptimizationTier = Literal[
    "l1_deployment_runtime", "l2_graph_redundancy_tradeoffs", "l3_local_vector_fusion",
    "l4_cross_unit_cv_mc2_fusion", "l5_ultimate_mega_kernel",
]
EngineeringCostTier = Literal["zero_custom_kernel", "graph_level_zero_custom_kernel", "low", "medium_high", "high"]
OPTIMIZATION_TIERS: tuple[OptimizationTier, ...] = (
    "l1_deployment_runtime", "l2_graph_redundancy_tradeoffs", "l3_local_vector_fusion",
    "l4_cross_unit_cv_mc2_fusion", "l5_ultimate_mega_kernel",
)
ENGINEERING_COST_TIERS: tuple[EngineeringCostTier, ...] = (
    "zero_custom_kernel", "graph_level_zero_custom_kernel", "low", "medium_high", "high",
)


@dataclass(frozen=True, slots=True)
class OptimizationProposal:
    proposal_id: str
    tier: OptimizationTier
    category: str
    engineering_cost_tier: EngineeringCostTier
    title: str
    target_block: str
    replaces_op_ids: tuple[str, ...]
    resulting_kernel_count: int
    saved_kernel_launches: int
    eliminated_hbm_bytes: int
    compute_vs_memory_delta: Literal["none", "recompute_saves_hbm", "cache_saves_compute"]
    delta_flops: int
    delta_hbm_bytes: int
    before_exposed_ms: float
    after_exposed_ms: float
    l_star_ms: float
    incremental_gain_ms: float
    incremental_gain_pct: float
    roi_rank: int
    status: Literal["committed", "retained_parent", "rejected", "unsupported", "unsearched"]
    feasibility: MegaKernelFeasibilityProof | None


def _proposal_priority(proposal: OptimizationProposal) -> tuple[int, float, str]:
    return OPTIMIZATION_TIERS.index(proposal.tier), -proposal.incremental_gain_ms, proposal.proposal_id


_OptimizationWireValue: TypeAlias = (
    str | bool | int | float | None | tuple["_OptimizationWireValue", ...] | dict[str, "_OptimizationWireValue"]
)


def _optimization_wire_dict(
    fields: list[tuple[str, _OptimizationWireValue]],
) -> dict[str, _OptimizationWireValue]:
    return dict(fields)


@dataclass(frozen=True, slots=True)
class _TieredOptimizationLadderFields:
    schema: ClassVar[str] = "mindie-sim.tiered-optimization-ladder/1"
    problem_digest: str
    root_certificate_digest: str
    baseline_step_ms: float
    l1_step_ms: float
    l2_step_ms: float
    l3_step_ms: float
    l4_step_ms: float
    l5_step_ms: float
    hardware_l_star_ms: float
    proposals: tuple[OptimizationProposal, ...]


@dataclass(frozen=True, slots=True, init=False)
class TieredOptimizationLadder(_TieredOptimizationLadderFields):
    def __init__(
        self,
        problem_digest: str,
        root_certificate_digest: str,
        baseline_step_ms: float,
        l1_step_ms: float,
        l2_step_ms: float,
        l3_step_ms: float,
        l4_step_ms: float,
        l5_step_ms: float,
        hardware_l_star_ms: float,
        proposals: tuple[OptimizationProposal, ...],
    ) -> None:
        if not (
            baseline_step_ms >= l1_step_ms >= l2_step_ms >= l3_step_ms >= l4_step_ms
            >= l5_step_ms >= hardware_l_star_ms > 0 and baseline_step_ms < float("inf")
        ):
            raise ValueError("tiered_optimization_ladder_nonmonotonic")
        ordered = sorted(proposals, key=_proposal_priority)
        _TieredOptimizationLadderFields.__init__(
            self, problem_digest, root_certificate_digest, baseline_step_ms, l1_step_ms, l2_step_ms,
            l3_step_ms, l4_step_ms, l5_step_ms, hardware_l_star_ms, tuple(ordered),
        )

    def to_dict(self) -> dict[str, PlainJsonValue]:
        values = asdict(self, dict_factory=_optimization_wire_dict)
        values["schema"] = self.schema
        return plain_json_object(normalize_json_object(values))
