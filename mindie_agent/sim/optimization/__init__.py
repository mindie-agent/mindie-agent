# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Constructive optimization, co-design, and certified lower bounds for MindIE Sim.

[Role] Publish the optimization inputs, certificates, co-design triggers,
  solvers, catalog replay helpers, and Layer-1 formula/template contracts.
[Invariants] Strictly downward imports (optimization -> rewrite/templates/
  prediction/backends/schema); zero imports from the retired
  ``kernel_synthesis`` tombstone.
[Timeouts & Locks] No import-time replay or locks.
[Side-Effect Policy] Re-exports only.
"""
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.rewrite.catalog_replay import (
    bind_catalog_recipe,
    replay_catalog_binding,
    streamk_crossing_partials,
)
from mindie_agent.sim.schema.step import (
    compute_acceptance_tail_closure,
    resolve_barrier_predecessors,
)

from .abi_attribution import (
    UNRESOLVED_LADDER_TAIL_REGION_ID,
    AttributionStepKind,
    StageTransitionProvenance,
    TelescopeStepProtocol,
    WitnessAttributionStep,
    attribute_ladder_witness_gains,
    attribute_witness_gains,
    build_abi_query_key_for_boundary,
    classify_abi_query,
    compute_unmapped_global_residual_ns,
    verify_attribution_conservation,
)
from .codesign import (
    MacroWallTrigger,
    collect_codesign_opportunities,
    evaluate_macro_wall_trigger,
)
from .contracts import (
    BilinearContractionSpec,
    CatlassKernelSpec,
    DslKernelSpec,
    EdgeRouteBinding,
    EvgVisitorNode,
    FusedRegionSummary,
    FuseRegionSpec,
    SemanticWorkItem,
    TensorRangeObligation,
)
from .dual_bound import (
    BINARY64_ULP_SHIFT,
    BOUND_SCOPES,
    C11_ULP_GUARD_FACTOR,
    ENDPOINT_ROUND_GUARD_NS,
    BoundScope,
    DagEdge,
    DualSubgradientReport,
    EpochAccount,
    EventDagSpec,
    FarkasCertificate,
    OptimalityCertificate,
    ResourceChoiceProgram,
    build_dual_inputs_from_scenario,
    build_global_pre_lowering_inputs,
    certify_global_pre_lowering_bound,
    certify_lower_bound,
    check_farkas_dual,
    check_optimality_certificate,
    compute_global_compulsory_lower_bound_ns,
    eval_checked_path,
    inward_floor_ns,
    solve_checked_critical_path,
    solve_farkas_dual,
    verify_epoch_trace,
)
from .framework_solver import (
    CandidateSearchStats,
    CoreLatticePoint,
    FrameworkSolveResult,
    generate_gcd_core_lattice,
    solve_framework,
)
from .fusion_witness import (
    FORWARD_WITNESS_FAMILIES,
    PREVIOUS_EDIT_REF,
    WITNESS_FAMILY_ATTENTION_MLA_SPARSE,
    WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM,
    WITNESS_FAMILY_MOE_BLOCK,
    WITNESS_FAMILY_NORM_QUANT_EPILOGUE,
    WITNESS_FAMILY_SIBLING_PROJECTION,
    FlashMlaScoreSlotCheck,
    ForwardWitnessResult,
    GroupedGemmTailSplitLegality,
    LinearAttnWyStateCheck,
    WitnessCandidate,
    WitnessRejection,
    append_witness_operations,
    check_grouped_gemm_tail_split_legality,
    evaluate_forward_witnesses,
    generate_forward_witness_candidates,
    recompute_witness_memory_receipt,
    register_witness_family,
    validate_flash_mla_score_slot_sync,
    validate_fuse_region_hardware_legality,
    validate_linear_attn_wy_and_state_equivalence,
    validate_megamoe_hardware_contract,
)
from .ladder import (
    FIVE_LEVEL_REPORT_SCHEMA,
    UNIFIED_REGION_STAGES,
    FiveLevelLadderMetrics,
    FiveLevelReport,
    FiveLevelWaterfall,
    LooMarginalImpact,
    OrderedTelescopeStep,
    RegionWallAttribution,
    UnifiedRegionSolveResult,
    partition_step_wall_ns,
    solve_five_level_ladder,
    solve_target_step_receipt,
    solve_unified_regions,
)

ServiceGrantObserver = CanonicalOriginSpine.ServiceGrantObserver
attribute_engine_exposure = CanonicalOriginSpine.attribute_engine_exposure
DualTierLoweringReceipt = CanonicalOriginSpine.DualTierLoweringReceipt
FormulaKernelEvaluation = CanonicalOriginSpine.FormulaKernelEvaluation
FormulaKernelSpec = CanonicalOriginSpine.FormulaKernelSpec
FormulaTensorSpec = CanonicalOriginSpine.FormulaTensorSpec
KernelSynthesisSpec = CanonicalOriginSpine.KernelSynthesisSpec
PipeStageSpec = CanonicalOriginSpine.PipeStageSpec
TierLoweringOutcome = CanonicalOriginSpine.TierLoweringOutcome
UbAdmissionReceipt = CanonicalOriginSpine.UbAdmissionReceipt
FusedPipelineRecipe = CanonicalOriginSpine.FusedPipelineRecipe
evaluate_formula_kernel = CanonicalOriginSpine.evaluate_formula_kernel
resolve_tilelang_dual_tier_bounds = CanonicalOriginSpine.resolve_tilelang_dual_tier_bounds
simulate_formula_kernel = CanonicalOriginSpine.simulate_formula_kernel
solve_formula_sram = CanonicalOriginSpine.solve_formula_sram

__all__ = (
    "UNRESOLVED_LADDER_TAIL_REGION_ID",
    "AttributionStepKind",
    "StageTransitionProvenance",
    "TelescopeStepProtocol",
    "WitnessAttributionStep",
    "attribute_ladder_witness_gains",
    "attribute_witness_gains",
    "build_abi_query_key_for_boundary",
    "classify_abi_query",
    "compute_unmapped_global_residual_ns",
    "verify_attribution_conservation",
    "compute_acceptance_tail_closure",
    "resolve_barrier_predecessors",
    "MacroWallTrigger",
    "collect_codesign_opportunities",
    "evaluate_macro_wall_trigger",
    "ServiceGrantObserver",
    "attribute_engine_exposure",
    "BilinearContractionSpec",
    "CatlassKernelSpec",
    "DslKernelSpec",
    "EdgeRouteBinding",
    "EvgVisitorNode",
    "FuseRegionSpec",
    "FusedRegionSummary",
    "SemanticWorkItem",
    "TensorRangeObligation",
    "BINARY64_ULP_SHIFT",
    "BOUND_SCOPES",
    "C11_ULP_GUARD_FACTOR",
    "ENDPOINT_ROUND_GUARD_NS",
    "BoundScope",
    "DagEdge",
    "DualSubgradientReport",
    "EpochAccount",
    "EventDagSpec",
    "FarkasCertificate",
    "OptimalityCertificate",
    "ResourceChoiceProgram",
    "build_dual_inputs_from_scenario",
    "build_global_pre_lowering_inputs",
    "certify_global_pre_lowering_bound",
    "certify_lower_bound",
    "check_farkas_dual",
    "check_optimality_certificate",
    "compute_global_compulsory_lower_bound_ns",
    "eval_checked_path",
    "inward_floor_ns",
    "solve_checked_critical_path",
    "solve_farkas_dual",
    "verify_epoch_trace",
    "CandidateSearchStats",
    "CoreLatticePoint",
    "FrameworkSolveResult",
    "generate_gcd_core_lattice",
    "solve_framework",
    "FORWARD_WITNESS_FAMILIES",
    "PREVIOUS_EDIT_REF",
    "WITNESS_FAMILY_ATTENTION_MLA_SPARSE",
    "WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM",
    "WITNESS_FAMILY_MOE_BLOCK",
    "WITNESS_FAMILY_NORM_QUANT_EPILOGUE",
    "WITNESS_FAMILY_SIBLING_PROJECTION",
    "FlashMlaScoreSlotCheck",
    "ForwardWitnessResult",
    "GroupedGemmTailSplitLegality",
    "LinearAttnWyStateCheck",
    "WitnessCandidate",
    "WitnessRejection",
    "append_witness_operations",
    "check_grouped_gemm_tail_split_legality",
    "evaluate_forward_witnesses",
    "generate_forward_witness_candidates",
    "recompute_witness_memory_receipt",
    "register_witness_family",
    "validate_flash_mla_score_slot_sync",
    "validate_fuse_region_hardware_legality",
    "validate_linear_attn_wy_and_state_equivalence",
    "validate_megamoe_hardware_contract",
    "FIVE_LEVEL_REPORT_SCHEMA",
    "UNIFIED_REGION_STAGES",
    "FiveLevelLadderMetrics",
    "FiveLevelReport",
    "FiveLevelWaterfall",
    "LooMarginalImpact",
    "OrderedTelescopeStep",
    "RegionWallAttribution",
    "UnifiedRegionSolveResult",
    "partition_step_wall_ns",
    "solve_five_level_ladder",
    "solve_target_step_receipt",
    "solve_unified_regions",
    "bind_catalog_recipe",
    "replay_catalog_binding",
    "streamk_crossing_partials",
    "DualTierLoweringReceipt",
    "FormulaKernelEvaluation",
    "FormulaKernelSpec",
    "FormulaTensorSpec",
    "FusedPipelineRecipe",
    "KernelSynthesisSpec",
    "PipeStageSpec",
    "TierLoweringOutcome",
    "UbAdmissionReceipt",
    "evaluate_formula_kernel",
    "resolve_tilelang_dual_tier_bounds",
    "simulate_formula_kernel",
    "solve_formula_sram",
)
