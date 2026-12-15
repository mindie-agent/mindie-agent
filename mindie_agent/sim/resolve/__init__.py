# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Public L2 static/dynamic resolution API for clean-sheet MindIE-Sim.

[Role] Export ``resolve_scenario``, ``resolve_step``, ``compute_resident_memory``,
  ``ResolvedScenario``, ``ResolvedStep``, ``ResidentMemoryReceipt``, and the
  underlying declarative stack rule and solver contracts.
[Invariants] Strictly L2; depends only on L0 (``spec/``, ``ir/``, non-deleted
  ``schema/``) and L1 (``catalog/``, ``backends/``, ``primitives/``).
[Timeouts & Locks] None.
[Side-Effect Policy] Pure re-exports.
"""
from __future__ import annotations

from .contracts import (
    DeploymentRoleKind,
    SolvedDiffusionPlan,
    SolvedServingPolicy,
)
from .memory import ResidentMemoryReceipt, compute_resident_memory
from .scenario import (
    CapacityEnvelope,
    HardwarePrimitivesBinding,
    ResolvedScenario,
    WeightLayoutSummary,
    resolve_scenario,
)
from .stack_rules import (
    ADMISSION_CONSTRAINT_RULES,
    PROVIDER_CAPABILITY_RULES,
    STACK_PROFILE_RULES,
    TRAIT_IMPLEMENTATION_RULES,
    VLLM_ASCEND_NIGHTLY_PROFILE,
    VLLM_ASCEND_RC1_PROFILE,
    AdmissionConstraintRule,
    ArchFamilyId,
    ProviderCapabilityRule,
    StackProfileRule,
    StackTrackId,
    TraitImplementationRule,
    classify_stack_track,
    lookup_provider_rule,
    lookup_trait_rules,
    resolve_stack_profile,
)
from .stack_solvers import (
    ModelStructuralTraits,
    SolvedBlockGeometry,
    SolvedCapturePlan,
    SolvedMoeCommPlan,
    SolvedParallelTopology,
    SolvedQuantBinding,
    SolvedSpeculationGeometry,
    extract_model_traits,
    select_capture_bucket,
    solve_block_geometry,
    solve_capture_plan,
    solve_moe_comm_and_overlap,
    solve_parallel_topology,
    solve_quant_binding,
    solve_speculation_geometry,
)
from .step import ResolvedStep, StepPhaseKind, resolve_step

__all__ = [
    "ADMISSION_CONSTRAINT_RULES",
    "PROVIDER_CAPABILITY_RULES",
    "STACK_PROFILE_RULES",
    "TRAIT_IMPLEMENTATION_RULES",
    "VLLM_ASCEND_NIGHTLY_PROFILE",
    "VLLM_ASCEND_RC1_PROFILE",
    "AdmissionConstraintRule",
    "ArchFamilyId",
    "CapacityEnvelope",
    "DeploymentRoleKind",
    "HardwarePrimitivesBinding",
    "ModelStructuralTraits",
    "ProviderCapabilityRule",
    "ResidentMemoryReceipt",
    "ResolvedScenario",
    "ResolvedStep",
    "SolvedBlockGeometry",
    "SolvedCapturePlan",
    "SolvedDiffusionPlan",
    "SolvedMoeCommPlan",
    "SolvedParallelTopology",
    "SolvedQuantBinding",
    "SolvedServingPolicy",
    "SolvedSpeculationGeometry",
    "StackProfileRule",
    "StackTrackId",
    "StepPhaseKind",
    "TraitImplementationRule",
    "WeightLayoutSummary",
    "classify_stack_track",
    "compute_resident_memory",
    "extract_model_traits",
    "lookup_provider_rule",
    "lookup_trait_rules",
    "resolve_scenario",
    "resolve_stack_profile",
    "resolve_step",
    "select_capture_bucket",
    "solve_block_geometry",
    "solve_capture_plan",
    "solve_moe_comm_and_overlap",
    "solve_parallel_topology",
    "solve_quant_binding",
    "solve_speculation_geometry",
]
