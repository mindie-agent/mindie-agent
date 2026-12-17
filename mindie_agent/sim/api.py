# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Clean-slate Sim Tier-2 programmatic backend and SDK API surface.

[Role] Publish typed programmatic backend, solver, modeling, onboarding,
  observation, workload, cache/lowering, and read-only export entry points
  above the detached backend boundary while keeping ``mindie_agent.sim``
  top-level imports lazy and cold-start free.
[Invariants] Pure typed re-exports; zero hardware access or filesystem writes
  at import time.
[Timeouts & Locks] None.
[Side-Effect Policy] Pure declarations.
"""
from __future__ import annotations

from mindie_agent.sim.agent.expert import (
    OperatorFormulaOperand as OperatorFormulaOperand,
)
from mindie_agent.sim.agent.expert import (
    OperatorFormulaReport as OperatorFormulaReport,
)
from mindie_agent.sim.agent.expert import (
    OperatorFormulaSpec as OperatorFormulaSpec,
)
from mindie_agent.sim.agent.expert import (
    clear_extensions as clear_extensions,
)
from mindie_agent.sim.agent.expert import (
    evaluate_operator_formula as evaluate_operator_formula,
)
from mindie_agent.sim.agent.expert import (
    get_extension as get_extension,
)
from mindie_agent.sim.agent.expert import (
    list_extensions as list_extensions,
)
from mindie_agent.sim.agent.expert import (
    register_extension as register_extension,
)
from mindie_agent.sim.agent.expert import (
    simulate_single_operator as simulate_single_operator,
)
from mindie_agent.sim.agent.expert import (
    unregister_extension as unregister_extension,
)
from mindie_agent.sim.agent.intervene import graph as intervene_graph
from mindie_agent.sim.agent.intervene import physical as intervene_physical
from mindie_agent.sim.catalog.attention_common import (
    active_dcp_degree as active_dcp_degree,
)
from mindie_agent.sim.catalog.attention_common import (
    store_dcp_degree as store_dcp_degree,
)
from mindie_agent.sim.dfx_trace import emit_sentinel as emit_sentinel
from mindie_agent.sim.dfx_trace import record_phase as record_phase
from mindie_agent.sim.export import build_bench_plan as build_bench_plan
from mindie_agent.sim.export import export_comparison_xlsx as export_comparison_xlsx
from mindie_agent.sim.export import export_msprof_trace as export_msprof_trace
from mindie_agent.sim.export import export_operator_matrix as export_operator_matrix
from mindie_agent.sim.export import publish_artifact_set as publish_artifact_set
from mindie_agent.sim.export.bundle import (
    project_sealed_winner as project_sealed_winner,
)
from mindie_agent.sim.export.html_report import (
    export_html_workbench as export_html_workbench,
)
from mindie_agent.sim.frontend.attn_gqa import (
    SharedKvSource as SharedKvSource,
)
from mindie_agent.sim.frontend.common import (
    emit_embedding_node as emit_embedding_node,
)
from mindie_agent.sim.frontend.common import (
    emit_final_norm_and_lm_head as emit_final_norm_and_lm_head,
)
from mindie_agent.sim.frontend.diffusion import (
    DenoiserStageSchedule as DenoiserStageSchedule,
)
from mindie_agent.sim.frontend.diffusion import (
    DenoiserStepPlan as DenoiserStepPlan,
)
from mindie_agent.sim.frontend.diffusion import (
    VisionEncoderGeometry as VisionEncoderGeometry,
)
from mindie_agent.sim.frontend.diffusion import (
    build_diffusion_graph as build_diffusion_graph,
)
from mindie_agent.sim.frontend.diffusion import (
    build_dit_denoiser_graph as build_dit_denoiser_graph,
)
from mindie_agent.sim.frontend.diffusion import (
    build_vision_encoder_graph as build_vision_encoder_graph,
)
from mindie_agent.sim.frontend.diffusion import (
    compile_diffusion_step as compile_diffusion_step,
)
from mindie_agent.sim.frontend.diffusion import (
    plan_denoiser_schedule as plan_denoiser_schedule,
)
from mindie_agent.sim.frontend.diffusion import (
    resolve_vision_geometry as resolve_vision_geometry,
)
from mindie_agent.sim.frontend.driver import (
    register_diffusion_capsule as register_diffusion_capsule,
)
from mindie_agent.sim.frontend.norm_residual import (
    build_post_norm_residual_ops as build_post_norm_residual_ops,
)
from mindie_agent.sim.frontend.norm_residual import (
    build_pre_norm_ops as build_pre_norm_ops,
)
from mindie_agent.sim.frontend.norm_residual import (
    canonicalize_norm_residual_graph as canonicalize_norm_residual_graph,
)
from mindie_agent.sim.frontend.speculation import (
    emit_conv_with_verify_transaction as emit_conv_with_verify_transaction,
)
from mindie_agent.sim.frontend.speculation import (
    emit_kv_cache_with_verify_transaction as emit_kv_cache_with_verify_transaction,
)
from mindie_agent.sim.frontend.speculation import (
    should_emit_kv_verify_transaction as should_emit_kv_verify_transaction,
)
from mindie_agent.sim.frontend.spmd import (
    emit_dp_to_ep_dispatch as emit_dp_to_ep_dispatch,
)
from mindie_agent.sim.frontend.spmd import (
    emit_ep_to_dp_combine as emit_ep_to_dp_combine,
)
from mindie_agent.sim.frontend.spmd import (
    emit_pp_boundary as emit_pp_boundary,
)
from mindie_agent.sim.frontend.spmd import (
    emit_scoped_tp_boundary as emit_scoped_tp_boundary,
)
from mindie_agent.sim.frontend.spmd import (
    emit_spmd_close_sp as emit_spmd_close_sp,
)
from mindie_agent.sim.frontend.spmd import (
    emit_spmd_entry_scatter as emit_spmd_entry_scatter,
)
from mindie_agent.sim.frontend.spmd import (
    emit_spmd_post_attn as emit_spmd_post_attn,
)
from mindie_agent.sim.frontend.spmd import (
    emit_spmd_post_ffn as emit_spmd_post_ffn,
)
from mindie_agent.sim.frontend.spmd import (
    emit_spmd_pre_attn as emit_spmd_pre_attn,
)
from mindie_agent.sim.frontend.spmd import (
    emit_spmd_pre_ffn as emit_spmd_pre_ffn,
)
from mindie_agent.sim.frontend.spmd import (
    plan_spmd_sharding as plan_spmd_sharding,
)
from mindie_agent.sim.hub.spine import CanonicalOriginSpine as CanonicalOriginSpine
from mindie_agent.sim.ir.algebraic_traits import (
    AlgebraicOpTraits as AlgebraicOpTraits,
)
from mindie_agent.sim.ir.algebraic_traits import OpRef as OpRef
from mindie_agent.sim.ir.algebraic_traits import PortRef as PortRef
from mindie_agent.sim.ir.conservation import (
    verify_state_and_event_invariants as verify_state_and_event_invariants,
)
from mindie_agent.sim.ir.modeling_contracts import (
    MegaKernelFeasibilityProof as MegaKernelFeasibilityProof,
)
from mindie_agent.sim.ir.modeling_contracts import ModelingReport as ModelingReport
from mindie_agent.sim.ir.step_plan import StepPlan as StepPlan
from mindie_agent.sim.modeling import (
    ContractionStage,
    FormulaCubeMode,
    FormulaKernelEvaluation,
    FormulaKernelSpec,
    FormulaLinkTier,
    FormulaPipe,
    FormulaPrecision,
    FormulaStage,
    FormulaTensorSpec,
    RooflineRegime,
    RooflineScorecard,
    RooflineTier,
    RooflineVerdict,
    VectorKind,
    VectorStage,
    build_formula_kernel_from_math,
    build_modeling_report,
    evaluate_formula_kernel,
    score_measured_kernel,
)
from mindie_agent.sim.modeling.comparison import compare_plans as compare_plans
from mindie_agent.sim.modeling.static_gamma import (
    GammaPreparation as GammaPreparation,
)
from mindie_agent.sim.modeling.static_gamma import (
    StaticGammaCandidate as StaticGammaCandidate,
)
from mindie_agent.sim.modeling.static_gamma import (
    build_static_gamma_candidate as build_static_gamma_candidate,
)
from mindie_agent.sim.observations.acquisition import (
    acquire_coordinator_host_queue_lease as acquire_coordinator_host_queue_lease,
)
from mindie_agent.sim.observations.bench_packets import build_packets as build_packets
from mindie_agent.sim.observations.bench_packets import (
    load_calibrated_fabric_profile as load_calibrated_fabric_profile,
)
from mindie_agent.sim.observations.multilevel import (
    score_vertical_drilldown as score_vertical_drilldown,
)
from mindie_agent.sim.observations.scoreboard import (
    native_comparison_scoreboard as native_comparison_scoreboard,
)
from mindie_agent.sim.observations.subgraph_parity import (
    SubgraphParityChecker as SubgraphParityChecker,
)
from mindie_agent.sim.onboarding import (
    run_operator_onboarding as run_operator_onboarding,
)
from mindie_agent.sim.onboarding import run_sku_onboarding as run_sku_onboarding
from mindie_agent.sim.prediction.api import run_cohort as run_cohort
from mindie_agent.sim.prediction.api import run_service_replay as run_service_replay
from mindie_agent.sim.prediction.api import simulate_service as simulate_service
from mindie_agent.sim.prediction.cache_execution import (
    CacheAccessBinding as CacheAccessBinding,
)
from mindie_agent.sim.prediction.cache_execution import (
    CacheAccessOperation as CacheAccessOperation,
)
from mindie_agent.sim.prediction.cache_execution import (
    CacheAccessRequest as CacheAccessRequest,
)
from mindie_agent.sim.prediction.cache_execution import (
    CacheExecution as CacheExecution,
)
from mindie_agent.sim.prediction.cache_path import (
    CacheAccessGeometry as CacheAccessGeometry,
)
from mindie_agent.sim.prediction.cache_path import (
    CacheAccessProgram as CacheAccessProgram,
)
from mindie_agent.sim.prediction.cache_path import CacheGeometry as CacheGeometry
from mindie_agent.sim.prediction.cache_path import CachePolicy as CachePolicy
from mindie_agent.sim.prediction.cache_path import CacheState as CacheState
from mindie_agent.sim.prediction.cache_path import (
    cache_work_stages as cache_work_stages,
)
from mindie_agent.sim.prediction.cache_path import (
    commit_speculative_tree as commit_speculative_tree,
)
from mindie_agent.sim.prediction.cache_representation import (
    CacheLowering as CacheLowering,
)
from mindie_agent.sim.prediction.feedforward import (
    bind_moe_transport_logical as bind_moe_transport_logical,
)
from mindie_agent.sim.prediction.lowering import LogicalBuilder as LogicalBuilder
from mindie_agent.sim.prediction.lowering import (
    build_gemm_logical as build_gemm_logical,
)
from mindie_agent.sim.prediction.memory_accounting import (
    compute_memory_quant_ledger as compute_memory_quant_ledger,
)
from mindie_agent.sim.prediction.memory_accounting import (
    evaluate_hbm_admissibility as evaluate_hbm_admissibility,
)
from mindie_agent.sim.prediction.memory_traffic import (
    plan_attention_traffic as plan_attention_traffic,
)
from mindie_agent.sim.prediction.memory_traffic import (
    seal_model_traffic as seal_model_traffic,
)
from mindie_agent.sim.prediction.prefix_reads import (
    plan_prefix_reads as plan_prefix_reads,
)
from mindie_agent.sim.prediction.program.primitive_lowering import (
    lower_primitive as lower_primitive,
)
from mindie_agent.sim.prediction.structure_types import (
    DenoiserPlan as DenoiserPlan,
)
from mindie_agent.sim.prediction.structure_types import (
    LogicalModelProgram as LogicalModelProgram,
)
from mindie_agent.sim.prediction.values.rewrite import (
    set_input_ports_logical as set_input_ports_logical,
)
from mindie_agent.sim.reporting import prepare_msprof_trace as prepare_msprof_trace
from mindie_agent.sim.reporting import (
    read_export_observation as read_export_observation,
)
from mindie_agent.sim.reporting import (
    resolve_dual_track_bounds as resolve_dual_track_bounds,
)
from mindie_agent.sim.resolve.stack_rules import (
    lookup_admission_rule as lookup_admission_rule,
)
from mindie_agent.sim.resolve.stack_rules import (
    lookup_comm_rules as lookup_comm_rules,
)
from mindie_agent.sim.resolve.stack_rules import (
    lookup_structural_family_rule as lookup_structural_family_rule,
)
from mindie_agent.sim.resolve.stack_solvers import (
    JointOffloadAndEplbConstraints as JointOffloadAndEplbConstraints,
)
from mindie_agent.sim.resolve.stack_solvers import (
    classify_structural_family as classify_structural_family,
)
from mindie_agent.sim.resolve.stack_solvers import (
    mega_moe_model_eligible as mega_moe_model_eligible,
)
from mindie_agent.sim.schema.runtime_contracts import Case as Case
from mindie_agent.sim.schema.runtime_contracts import Software as Software
from mindie_agent.sim.schema.scenario_contracts import (
    DualTrackBoundSummary as DualTrackBoundSummary,
)
from mindie_agent.sim.schema.scenario_contracts import (
    ResolvedLayerGeometry as ResolvedLayerGeometry,
)
from mindie_agent.sim.schema.scenario_contracts import (
    resolve_layer_geometry as resolve_layer_geometry,
)
from mindie_agent.sim.schema.step import StepRequest as StepRequest
from mindie_agent.sim.sku_comparison import compare_skus as compare_skus
from mindie_agent.sim.solve import solve_deployment as solve_deployment
from mindie_agent.sim.workload.dataset_loader import (
    load_builtin_workload_profile as load_builtin_workload_profile,
)
from mindie_agent.sim.workload.dataset_loader import (
    load_user_workload_dataset as load_user_workload_dataset,
)
from mindie_agent.sim.workload.viability import (
    evaluate_feature_production_viability as evaluate_feature_production_viability,
)

__all__ = (
    "AlgebraicOpTraits",
    "CacheAccessBinding",
    "CacheAccessGeometry",
    "CacheAccessOperation",
    "CacheAccessProgram",
    "CacheAccessRequest",
    "CacheExecution",
    "CacheGeometry",
    "CacheLowering",
    "CachePolicy",
    "CacheState",
    "CanonicalOriginSpine",
    "Case",
    "ContractionStage",
    "DenoiserPlan",
    "DenoiserStageSchedule",
    "DenoiserStepPlan",
    "DualTrackBoundSummary",
    "FormulaCubeMode",
    "FormulaKernelEvaluation",
    "FormulaKernelSpec",
    "FormulaLinkTier",
    "FormulaPipe",
    "FormulaPrecision",
    "FormulaStage",
    "FormulaTensorSpec",
    "GammaPreparation",
    "JointOffloadAndEplbConstraints",
    "LogicalBuilder",
    "LogicalModelProgram",
    "MegaKernelFeasibilityProof",
    "ModelingReport",
    "OpRef",
    "OperatorFormulaOperand",
    "OperatorFormulaReport",
    "OperatorFormulaSpec",
    "PortRef",
    "ResolvedLayerGeometry",
    "RooflineRegime",
    "RooflineScorecard",
    "RooflineTier",
    "RooflineVerdict",
    "SharedKvSource",
    "Software",
    "StaticGammaCandidate",
    "StepPlan",
    "StepRequest",
    "SubgraphParityChecker",
    "VectorKind",
    "VectorStage",
    "VisionEncoderGeometry",
    "acquire_coordinator_host_queue_lease",
    "active_dcp_degree",
    "bind_moe_transport_logical",
    "build_bench_plan",
    "build_diffusion_graph",
    "build_dit_denoiser_graph",
    "build_formula_kernel_from_math",
    "build_gemm_logical",
    "build_modeling_report",
    "build_packets",
    "build_post_norm_residual_ops",
    "build_pre_norm_ops",
    "build_static_gamma_candidate",
    "build_vision_encoder_graph",
    "cache_work_stages",
    "canonicalize_norm_residual_graph",
    "classify_structural_family",
    "clear_extensions",
    "commit_speculative_tree",
    "compare_plans",
    "compare_skus",
    "compile_diffusion_step",
    "compute_memory_quant_ledger",
    "emit_conv_with_verify_transaction",
    "emit_dp_to_ep_dispatch",
    "emit_embedding_node",
    "emit_ep_to_dp_combine",
    "emit_final_norm_and_lm_head",
    "emit_kv_cache_with_verify_transaction",
    "emit_pp_boundary",
    "emit_scoped_tp_boundary",
    "emit_sentinel",
    "emit_spmd_close_sp",
    "emit_spmd_entry_scatter",
    "emit_spmd_post_attn",
    "emit_spmd_post_ffn",
    "emit_spmd_pre_attn",
    "emit_spmd_pre_ffn",
    "evaluate_feature_production_viability",
    "evaluate_formula_kernel",
    "evaluate_hbm_admissibility",
    "evaluate_operator_formula",
    "export_comparison_xlsx",
    "export_html_workbench",
    "export_msprof_trace",
    "export_operator_matrix",
    "get_extension",
    "intervene_graph",
    "intervene_physical",
    "list_extensions",
    "load_builtin_workload_profile",
    "load_calibrated_fabric_profile",
    "load_user_workload_dataset",
    "lookup_admission_rule",
    "lookup_comm_rules",
    "lookup_structural_family_rule",
    "lower_primitive",
    "mega_moe_model_eligible",
    "native_comparison_scoreboard",
    "plan_attention_traffic",
    "plan_denoiser_schedule",
    "plan_prefix_reads",
    "plan_spmd_sharding",
    "prepare_msprof_trace",
    "project_sealed_winner",
    "publish_artifact_set",
    "read_export_observation",
    "record_phase",
    "register_diffusion_capsule",
    "register_extension",
    "resolve_dual_track_bounds",
    "resolve_layer_geometry",
    "resolve_vision_geometry",
    "run_cohort",
    "run_operator_onboarding",
    "run_service_replay",
    "run_sku_onboarding",
    "score_measured_kernel",
    "score_vertical_drilldown",
    "seal_model_traffic",
    "set_input_ports_logical",
    "should_emit_kv_verify_transaction",
    "simulate_service",
    "simulate_single_operator",
    "solve_deployment",
    "store_dcp_degree",
    "unregister_extension",
    "verify_state_and_event_invariants",
)
