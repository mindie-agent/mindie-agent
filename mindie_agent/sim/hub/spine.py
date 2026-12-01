# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical step compiler and evaluator for the simulator hub."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import wraps
from typing import Literal, ParamSpec, TypeVar

from mindie_agent.sim.catalog.draft import optional_draft_spec
from mindie_agent.sim.catalog.speculative_state import resolve_speculative_proposals
from mindie_agent.sim.compose.bindings import binding_origin
from mindie_agent.sim.compose.runtime import bind_prefill_cache_store, resolve_step_contracts
from mindie_agent.sim.ir.feature_plan import (
    DiffusionFeatureConfig,
    ResolvedFeaturePlan,
    ServingAndOffloadFeatureConfig,
    SpeculativeRecurrentFeatureConfig,
)
from mindie_agent.sim.ir.hub_contracts import (
    AbiCapabilityResolver,
    CannAbiSnapshot,
    LeafFamilyRegistry,
    ResolvedCheckpointQuant,
    ResolvedHardwareEnv,
    StackBindingPolicy,
    StepEvaluator,
)
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    ParallelTopology,
    SpeculativeContract,
)
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt, ReceiptScope
from mindie_agent.sim.ir.physical_plan import (
    PersistentBufferSpec,
    PhysicalKernelOp,
    PhysicalKernelPlan,
    PhysicalTensorLayout,
)
from mindie_agent.sim.prediction.body_defaults import TargetGraphSet, consume_target_declaration
from mindie_agent.sim.prediction.body_defaults import (
    consume_target_declaration as engine_consume_target_declaration,
)
from mindie_agent.sim.prediction.capacity import (
    Memory as engine_Memory,
)
from mindie_agent.sim.prediction.capacity.ledger import (
    recover_ssm_snapshot_ring_breakdown as engine_recover_ssm_snapshot_ring_breakdown,
)
from mindie_agent.sim.prediction.collectives.band_plan import (
    build_band_collective_plan_from_reshard as engine_build_band_collective_plan_from_reshard,
)
from mindie_agent.sim.prediction.collectives.band_plan import (
    publish_evaluated_transport_receipt as engine_publish_evaluated_transport_receipt,
)
from mindie_agent.sim.prediction.collectives.ports import (
    VALID_HOST_DIRECTIONS as engine_VALID_HOST_DIRECTIONS,
)
from mindie_agent.sim.prediction.collectives.ports import (
    RootComplexKey as engine_RootComplexKey,
)
from mindie_agent.sim.prediction.collectives.ports import (
    host_transfer_demand as engine_host_transfer_demand,
)
from mindie_agent.sim.prediction.collectives.ring_pairwise import (
    OneShotCollective as engine_OneShotCollective,
)
from mindie_agent.sim.prediction.collectives.ring_pairwise import (
    PairwiseCollective as engine_PairwiseCollective,
)
from mindie_agent.sim.prediction.collectives.ring_pairwise import (
    RingCollective as engine_RingCollective,
)
from mindie_agent.sim.prediction.collectives.topology import (
    Topology as engine_Topology,
)
from mindie_agent.sim.prediction.disaggregated.handoff import (
    _TOKEN_ADDITIVE_COMPONENTS as engine_TOKEN_ADDITIVE_COMPONENTS,
)
from mindie_agent.sim.prediction.disaggregated.handoff import (
    _CohortStageTopology as engine_CohortStageTopology,
)
from mindie_agent.sim.prediction.disaggregated.handoff import (
    _union_interval_length as engine_union_interval_length,
)
from mindie_agent.sim.prediction.disaggregated.handoff import (
    compute_pd_handoff_plan as engine_compute_pd_handoff_plan,
)
from mindie_agent.sim.prediction.disaggregated.handoff import (
    resolve_and_validate_pd_connector as engine_resolve_and_validate_pd_connector,
)
from mindie_agent.sim.prediction.evaluation import (
    ACTIVE_DEADLINE_MONO as engine_ACTIVE_DEADLINE_MONO,
)
from mindie_agent.sim.prediction.evaluation import ACTIVE_PRIMITIVE_TABLE
from mindie_agent.sim.prediction.evaluation import (
    EvaluationContext as engine_EvaluationContext,
)
from mindie_agent.sim.prediction.evaluation import (
    check_active_deadline as engine_check_active_deadline,
)
from mindie_agent.sim.prediction.execution.dispatch import (
    cohorts as engine_resolve_cohorts,
)
from mindie_agent.sim.prediction.execution.layer_runs import (
    _body_layer_key as engine_body_layer_key,
)
from mindie_agent.sim.prediction.execution.layer_runs import (
    _is_diff_op_safe_to_price_isolated as engine_can_price_isolated,
)
from mindie_agent.sim.prediction.execution.layer_runs import (
    _is_target_body_op as engine_is_target_body_op,
)
from mindie_agent.sim.prediction.execution.layer_runs import (
    discover_layer_cohorts as engine_discover_layer_cohorts,
)
from mindie_agent.sim.prediction.execution.layer_runs import (
    execute_native_cohort_graph as engine_replay_native_cohort,
)
from mindie_agent.sim.prediction.execution.operator_replay import (
    operator_costs as engine_replay_operator_costs,
)
from mindie_agent.sim.prediction.execution.runner import (
    EAGER_MOE_DISPATCH_RECIPES as engine_EAGER_MOE_DISPATCH_RECIPES,
)
from mindie_agent.sim.prediction.execution.split_barrier import (
    DEFAULT_SPLIT_DTYPE_BYTES as engine_DEFAULT_SPLIT_DTYPE_BYTES,
)
from mindie_agent.sim.prediction.execution.weight_prefetch import (
    PrefetchDecision as engine_PrefetchDecision,
)
from mindie_agent.sim.prediction.execution.weight_prefetch import (
    residency_peak as engine_residency_peak,
)
from mindie_agent.sim.prediction.frontend.ports import (
    bind_contraction_operands as engine_bind_contraction_operands,
)
from mindie_agent.sim.prediction.frontend.ports import (
    build_semantic_regions as engine_build_semantic_regions,
)
from mindie_agent.sim.prediction.frontend.ports import (
    project_directed_transport_obligations as engine_project_directed_transport_obligations,
)
from mindie_agent.sim.prediction.frontend.ports import (
    project_rank_reshard_actions as engine_project_rank_reshard_actions,
)
from mindie_agent.sim.prediction.fusion.bridge import (
    CanonicalPlan as engine_CanonicalPlan,
)
from mindie_agent.sim.prediction.fusion.bridge import (
    HardwareProfile as engine_HardwareProfile,
)
from mindie_agent.sim.prediction.fusion.bridge import (
    add_prefetch as engine_add_prefetch,
)
from mindie_agent.sim.prediction.fusion.bridge import (
    apply_prefetch_rewrite as engine_apply_prefetch_rewrite,
)
from mindie_agent.sim.prediction.fusion.bridge import (
    settle_prefetch_rewrite as engine_settle_prefetch_rewrite,
)
from mindie_agent.sim.prediction.fusion.control_rewrite import (
    apply_incoming_controls as engine_apply_incoming_controls,
)
from mindie_agent.sim.prediction.fusion.control_rewrite import (
    rewritten_control_metadata as engine_rewritten_control_metadata,
)
from mindie_agent.sim.prediction.fusion.pool import (
    PrefetchPoolProgram as engine_PrefetchPoolProgram,
)
from mindie_agent.sim.prediction.fusion.pool import (
    register_recipe as engine_register_recipe,
)
from mindie_agent.sim.prediction.fusion.pool import (
    units_for_pool as engine_units_for_pool,
)
from mindie_agent.sim.prediction.graph_analysis import (
    graph_costs as engine_evaluate_graph_costs,
)
from mindie_agent.sim.prediction.mechanism import OperatorPlan as engine_OperatorPlan
from mindie_agent.sim.prediction.mechanism import PlannedRecipe as engine_PlannedRecipe
from mindie_agent.sim.prediction.network.analysis import (
    _fast_operator_and_graph_reports as engine_fast_operator_and_graph_reports,
)
from mindie_agent.sim.prediction.network.analysis import (
    _lower_and_run_graph as engine_lower_and_run_graph,
)
from mindie_agent.sim.prediction.network.analysis import (
    analyze_network_efficiency as engine_analyze_network_efficiency,
)
from mindie_agent.sim.prediction.network.attribution import (
    evaluate_fixed_plan as engine_evaluate_fixed_plan,
)
from mindie_agent.sim.prediction.network.attribution import (
    prepare_fixed_plan as engine_prepare_fixed_plan,
)
from mindie_agent.sim.prediction.network.capacity_window import (
    _vram_max_sequences_per_dp as engine_vram_max_sequences_per_dp,
)
from mindie_agent.sim.prediction.network.capacity_window import (
    capacity_window as engine_capacity_window,
)
from mindie_agent.sim.prediction.network.metrics import (
    compare_feature_tracks as engine_compare_feature_tracks,
)
from mindie_agent.sim.prediction.network.peaks import (
    _resolve_speculative_tokens as engine_resolve_speculative_tokens,
)
from mindie_agent.sim.prediction.network.peaks import (
    occurrence_transport_bound_ms as engine_occurrence_transport_bound_ms,
)
from mindie_agent.sim.prediction.network.peaks import (
    step_transport_bound_ms as engine_step_transport_bound_ms,
)
from mindie_agent.sim.prediction.network.sla import (
    DEFAULT_SLA_SCENARIOS as engine_DEFAULT_SLA_SCENARIOS,
)
from mindie_agent.sim.prediction.network.sla import (
    _cohort_hw_signature as engine_cohort_hardware_signature,
)
from mindie_agent.sim.prediction.network.sla import (
    _distinct_eval_cohorts as engine_distinct_eval_cohorts,
)
from mindie_agent.sim.prediction.network.sla import (
    _SLASizingRun as engine_SLASizingRun,
)
from mindie_agent.sim.prediction.network.sla import solve_sla_sizing as engine_solve_sla_sizing
from mindie_agent.sim.prediction.network.unmodeled_gate import (
    assert_timing_supported as engine_assert_timing_supported,
)
from mindie_agent.sim.prediction.offload.policy import (
    _DEFAULT_SSD_BANDWIDTH_UTILIZATION as engine_DEFAULT_SSD_BANDWIDTH_UTILIZATION,
)
from mindie_agent.sim.prediction.offload.policy import (
    _DEFAULT_SSD_LATENCY_US as engine_DEFAULT_SSD_LATENCY_US,
)
from mindie_agent.sim.prediction.operator_analysis import (
    operator_costs as engine_replay_operator_cost_report,
)
from mindie_agent.sim.prediction.operator_analysis import (
    physical_id as engine_physical_id,
)
from mindie_agent.sim.prediction.operator_analysis import (
    target_graphs as engine_lower_target_graphs,
)
from mindie_agent.sim.prediction.operators.grouped_moe.common import (
    MX_DTYPES as engine_MX_DTYPES,
)
from mindie_agent.sim.prediction.operators.grouped_moe.expected_grouped import (
    ExpectedGroupedMatmul as engine_ExpectedGroupedMatmul,
)
from mindie_agent.sim.prediction.operators.grouped_moe.quant_grouped_schedule import (
    QuantGroupedTiling as engine_QuantGroupedTiling,
)
from mindie_agent.sim.prediction.operators.grouped_moe.quant_grouped_schedule import (
    plan_quant_grouped as engine_plan_quant_grouped,
)
from mindie_agent.sim.prediction.operators.kda.family_kda_projection import (
    _resolve_kda_f_quant as engine_resolve_kda_f_quant,
)
from mindie_agent.sim.prediction.operators.kda.family_kda_projection import (
    _validate as engine_validate,
)
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    ABI_OPERATIONS as engine_ABI_OPERATIONS,
)
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    CANN_GDN_ABI as engine_CANN_GDN_ABI,
)
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    DEFAULT_KEY_TILE as engine_DEFAULT_KEY_TILE,
)
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    DEFAULT_VALUE_TILE as engine_DEFAULT_VALUE_TILE,
)
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    DIAG_BLOCK_WIDTH as engine_DIAG_BLOCK_WIDTH,
)
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    FP32_BYTES as engine_FP32_BYTES,
)
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    NATIVE_CHUNK_GDN_ABIS as engine_NATIVE_CHUNK_GDN_ABIS,
)
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    NATIVE_GDN_ABIS as engine_NATIVE_GDN_ABIS,
)
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    RECOVER_SSM_FAMILIES as engine_RECOVER_SSM_FAMILIES,
)
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    SYNC_SCRATCH_BYTES as engine_SYNC_SCRATCH_BYTES,
)
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    LinearAttentionContract as engine_LinearAttentionContract,
)
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    WyChunkWork as engine_WyChunkWork,
)
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    analyze_state_residency as engine_analyze_state_residency,
)
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    build_recover_ssm_commit as engine_build_recover_ssm_commit,
)
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    build_recover_ssm_verify as engine_build_recover_ssm_verify,
)
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    check_linear_attn_physical_feasibility as engine_check_linear_attn_physical_feasibility,
)
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    compute_wy_chunk_work as engine_compute_wy_chunk_work,
)
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    project_native_gdn_ports as engine_project_native_gdn_ports,
)
from mindie_agent.sim.prediction.operators.linear_attention.gdn_domain import (
    GDN_CHUNK32_TOKENS as engine_GDN_CHUNK32_TOKENS,
)
from mindie_agent.sim.prediction.operators.linear_attention.gdn_domain import (
    GDN_CHUNK64_TOKENS as engine_GDN_CHUNK64_TOKENS,
)
from mindie_agent.sim.prediction.operators.linear_attention.gdn_domain import (
    GDN_HEAD_DIM_K as engine_GDN_HEAD_DIM_K,
)
from mindie_agent.sim.prediction.operators.linear_attention.gdn_domain import (
    can_run_gdn_chunk32 as engine_can_run_gdn_chunk32,
)
from mindie_agent.sim.prediction.operators.linear_attention.gdn_domain import (
    can_run_gdn_chunk64 as engine_can_run_gdn_chunk64,
)
from mindie_agent.sim.prediction.operators.linear_attention.gdn_recurrent import (
    MIN_WY_SPECULATIVE_TOKENS as engine_MIN_WY_SPECULATIVE_TOKENS,
)
from mindie_agent.sim.prediction.operators.matrix.matrix_epilogue import (
    MatrixEpilogue as engine_MatrixEpilogue,
)
from mindie_agent.sim.prediction.operators.mc2.megamoe import (
    _gmm2_in_dim as engine_gmm2_in_dim,
)
from mindie_agent.sim.prediction.operators.mc2.megamoe import (
    _mx_row_bytes as engine_mx_row_bytes,
)
from mindie_agent.sim.prediction.operators.mc2.megamoe import (
    canonical_megamoe_activation as engine_canonical_megamoe_activation,
)
from mindie_agent.sim.prediction.operators.mc2.megamoe import (
    check_megamoe_physical_feasibility as engine_check_megamoe_physical_feasibility,
)
from mindie_agent.sim.prediction.operators.moe_transport.moe_callers import (
    RoutingPolicy as engine_RoutingPolicy,
)
from mindie_agent.sim.prediction.operators.moe_transport.moe_transport_exchange import (
    project_native_dispatch_ports as engine_project_native_dispatch_ports,
)
from mindie_agent.sim.prediction.operators.paged_mla.common import (
    DENSE_MAX_PHYSICAL_HEADS as engine_DENSE_MAX_PHYSICAL_HEADS,
)
from mindie_agent.sim.prediction.operators.paged_mla.common import (
    DSL_FLASH_ABI as engine_DSL_FLASH_ABI,
)
from mindie_agent.sim.prediction.operators.paged_mla.common import (
    DSL_MQS_ABI as engine_DSL_MQS_ABI,
)
from mindie_agent.sim.prediction.operators.paged_mla.common import (
    FIA_ABI as engine_FIA_ABI,
)
from mindie_agent.sim.prediction.operators.paged_mla.common import (
    FLASH_ABI as engine_FLASH_ABI,
)
from mindie_agent.sim.prediction.operators.paged_mla.common import (
    MQS_ABI as engine_MQS_ABI,
)
from mindie_agent.sim.prediction.operators.paged_mla.common import (
    MQS_ABIS as engine_MQS_ABIS,
)
from mindie_agent.sim.prediction.operators.paged_mla.common import (
    resolve_paged_mla_native_abi as engine_resolve_paged_mla_native_abi,
)
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla import (
    BUFFERS as engine_BUFFERS,
)
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla import (
    FIA_MLA_REQUIRED_RELEASE_STAGES as engine_FIA_MLA_REQUIRED_RELEASE_STAGES,
)
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla import (
    FIA_MLA_REQUIRED_SCORE_SLOTS as engine_FIA_MLA_REQUIRED_SCORE_SLOTS,
)
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla import (
    FLASH_BUFFERS as engine_FLASH_BUFFERS,
)
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla import (
    FLASH_HEAD_TILE as engine_FLASH_HEAD_TILE,
)
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla import (
    FLASH_KEY_TILE as engine_FLASH_KEY_TILE,
)
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla import (
    FLASH_MLA_RELEASE_STAGES as engine_FLASH_MLA_RELEASE_STAGES,
)
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla import (
    FLASH_MLA_REQUIRED_SCORE_SLOTS as engine_FLASH_MLA_REQUIRED_SCORE_SLOTS,
)
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla import (
    HEAD_TILE as engine_HEAD_TILE,
)
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla import (
    KEY_TILE as engine_KEY_TILE,
)
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla import (
    PagedMlaSyncContract as engine_PagedMlaSyncContract,
)
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla import (
    check_flash_mla_physical_feasibility as engine_check_flash_mla_physical_feasibility,
)
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla import (
    resolve_paged_mla_sync_contract as engine_resolve_paged_mla_sync_contract,
)
from mindie_agent.sim.prediction.operators.recipe_book import recipe_book_from_mapping
from mindie_agent.sim.prediction.operators.recipe_book import (
    recipe_book_from_mapping as engine_recipe_book_from_mapping,
)
from mindie_agent.sim.prediction.program import (
    KernelProgram as engine_KernelProgram,
)
from mindie_agent.sim.prediction.program import (
    Program as engine_Program,
)
from mindie_agent.sim.prediction.program import (
    RecipeBook as engine_RecipeBook,
)
from mindie_agent.sim.prediction.program.physical_key import (
    physical_key as engine_physical_key,
)
from mindie_agent.sim.prediction.program.primitives import (
    PrimitiveStore as engine_PrimitiveStore,
)
from mindie_agent.sim.prediction.program.stages import (
    Stage as engine_Stage,
)
from mindie_agent.sim.prediction.projections import (
    _representation as engine_projection_representation,
)
from mindie_agent.sim.prediction.results import (
    resolve_operator_kernel_binding as engine_resolve_operator_kernel_binding,
)
from mindie_agent.sim.prediction.rewrite import RewritePipeline, RewriteRule, RewrittenStep
from mindie_agent.sim.prediction.runtime.accel_tables import (
    MAX_L as engine_MAX_L,
)
from mindie_agent.sim.prediction.runtime.accel_tables import (
    MAX_R as engine_MAX_R,
)
from mindie_agent.sim.prediction.runtime.accel_tables import (
    MAX_T as engine_MAX_T,
)
from mindie_agent.sim.prediction.runtime.accel_tables import (
    MAX_U as engine_MAX_U,
)
from mindie_agent.sim.prediction.runtime.dp_cohort_dedup import (
    _ops_symmetric as engine_ops_symmetric,
)
from mindie_agent.sim.prediction.runtime.exposed_observer import (
    ObservedInterval as engine_ObservedInterval,
)
from mindie_agent.sim.prediction.runtime.exposed_observer import (
    ServiceGrantObserver as engine_ServiceGrantObserver,
)
from mindie_agent.sim.prediction.runtime.exposed_observer import (
    attribute_engine_exposure as engine_attribute_engine_exposure,
)
from mindie_agent.sim.prediction.runtime.exposed_observer import (
    attribute_stream0_intervals as engine_attribute_stream0_intervals,
)
from mindie_agent.sim.prediction.runtime.leaf_lowering import (
    LoweredLeafProgram,
    NativePeerBinder,
    lower_leaf_program,
)
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun as engine_AddressRun,
)
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRunPlan as engine_AddressRunPlan,
)
from mindie_agent.sim.prediction.runtime.memory_physics import (
    DirectionalAccessRecord as engine_DirectionalAccessRecord,
)
from mindie_agent.sim.prediction.runtime.memory_physics import (
    SectorCoverage as engine_SectorCoverage,
)
from mindie_agent.sim.prediction.runtime.memory_physics import (
    _merge_byte_intervals as engine_merge_byte_intervals,
)
from mindie_agent.sim.prediction.runtime.tile_solver import (
    AIC_POOLS as engine_AIC_POOLS,
)
from mindie_agent.sim.prediction.runtime.tile_solver import (
    AIV_POOLS as engine_AIV_POOLS,
)
from mindie_agent.sim.prediction.runtime.tile_solver import (
    ALGORITHM_LADDER_RANK as engine_ALGORITHM_LADDER_RANK,
)
from mindie_agent.sim.prediction.runtime.tile_solver import (
    DEFAULT_POOL_GRANULE_BYTES as engine_DEFAULT_POOL_GRANULE_BYTES,
)
from mindie_agent.sim.prediction.runtime.tile_solver import (
    LiveBufferSpec as engine_LiveBufferSpec,
)
from mindie_agent.sim.prediction.runtime.tile_solver import (
    OwnerPoolPeak as engine_OwnerPoolPeak,
)
from mindie_agent.sim.prediction.runtime.tile_solver import (
    TileCandidate as engine_TileCandidate,
)
from mindie_agent.sim.prediction.runtime.tile_solver import (
    TileInfeasibleError as engine_TileInfeasibleError,
)
from mindie_agent.sim.prediction.runtime.tile_solver import (
    TilePipelineSpec as engine_TilePipelineSpec,
)
from mindie_agent.sim.prediction.runtime.tile_solver import (
    TileShape as engine_TileShape,
)
from mindie_agent.sim.prediction.runtime.tile_solver import (
    _pool_peak_bytes as engine_tile_pool_peak_bytes,
)
from mindie_agent.sim.prediction.runtime.tile_solver import (
    solve as engine_solve_tile_pipeline,
)
from mindie_agent.sim.prediction.sharding.local_tp import (
    local_tp_spans_dp as engine_local_tp_spans_dp,
)
from mindie_agent.sim.prediction.sharding.local_tp import (
    rank_zero_graph_reuse as engine_rank_zero_graph_reuse,
)
from mindie_agent.sim.prediction.sharding.local_tp import (
    validate_local_projection_tp as engine_validate_local_projection_tp,
)
from mindie_agent.sim.prediction.sharding.sequence_parallel import (
    select as engine_select_sequence_parallel,
)
from mindie_agent.sim.prediction.spine import (
    PreparedStep as engine_PreparedStep,
)
from mindie_agent.sim.prediction.spine import (
    _parse_occurrence as engine_parse_occurrence,
)
from mindie_agent.sim.prediction.spine import (
    _wave_breakdown_from_report as engine_wave_breakdown_from_report,
)
from mindie_agent.sim.prediction.spine import (
    _work_items as engine_operator_work_items,
)
from mindie_agent.sim.prediction.spine import (
    clear_evaluation_memos as engine_clear_evaluation_memos,
)
from mindie_agent.sim.prediction.spine import default_spine
from mindie_agent.sim.prediction.spine import (
    pack_step_transport_obligations as engine_pack_step_transport_obligations,
)
from mindie_agent.sim.prediction.spine import (
    resolve_step_transport_obligations as engine_resolve_step_transport_obligations,
)
from mindie_agent.sim.prediction.streams import (
    bind_stream_owners as engine_bind_stream_owners,
)
from mindie_agent.sim.prediction.streams import (
    lower_stream_edges as engine_lower_stream_edges,
)
from mindie_agent.sim.prediction.streams import (
    proportional_coupled_placement as engine_proportional_coupled_placement,
)
from mindie_agent.sim.prediction.structure import (
    memoize_normalized_case as engine_memoize_normalized_case,
)
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.prediction.structure import (
    parse_case as engine_parse_case,
)
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.prediction.transforms import apply_resource_fusion
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import Work as engine_Work
from mindie_agent.sim.schema.scenario import ScenarioContract
from mindie_agent.sim.schema.stack import RuntimeQuantPlan, StackLoweringPlan
from mindie_agent.sim.schema.step import LoweringRequest, ResolvedBase, StepRequest
from mindie_agent.sim.templates import (
    PeriodicCatlassProgram as engine_PeriodicCatlassProgram,
)
from mindie_agent.sim.templates import (
    StreamingCatlassProgram as engine_StreamingCatlassProgram,
)
from mindie_agent.sim.templates.catlass_catalog import (
    CatlassProblem as engine_CatlassProblem,
)
from mindie_agent.sim.templates.catlass_catalog import (
    build_catlass_problem_from_op as engine_build_catlass_problem_from_op,
)
from mindie_agent.sim.templates.catlass_catalog import (
    dtype_name as engine_dtype_name,
)
from mindie_agent.sim.templates.catlass_catalog import (
    matrix_problem as engine_matrix_problem,
)
from mindie_agent.sim.templates.catlass_catalog import (
    streamk_partition as engine_streamk_partition,
)
from mindie_agent.sim.templates.contracts import (
    BilinearContractionSpec as engine_BilinearContractionSpec,
)
from mindie_agent.sim.templates.contracts import (
    CatlassKernelSpec as engine_CatlassKernelSpec,
)
from mindie_agent.sim.templates.contracts import (
    DslKernelSpec as engine_DslKernelSpec,
)
from mindie_agent.sim.templates.contracts import (
    DualTierLoweringReceipt as engine_DualTierLoweringReceipt,
)
from mindie_agent.sim.templates.contracts import (
    EdgeRouteBinding as engine_EdgeRouteBinding,
)
from mindie_agent.sim.templates.contracts import (
    EvgVisitorNode as engine_EvgVisitorNode,
)
from mindie_agent.sim.templates.contracts import (
    FormulaKernelEvaluation as engine_FormulaKernelEvaluation,
)
from mindie_agent.sim.templates.contracts import (
    FormulaKernelSpec as engine_FormulaKernelSpec,
)
from mindie_agent.sim.templates.contracts import (
    FormulaTensorSpec as engine_FormulaTensorSpec,
)
from mindie_agent.sim.templates.contracts import (
    FusedRegionSummary as engine_FusedRegionSummary,
)
from mindie_agent.sim.templates.contracts import (
    FuseRegionSpec as engine_FuseRegionSpec,
)
from mindie_agent.sim.templates.contracts import (
    KernelSynthesisSpec as engine_KernelSynthesisSpec,
)
from mindie_agent.sim.templates.contracts import (
    PipeStageSpec as engine_PipeStageSpec,
)
from mindie_agent.sim.templates.contracts import (
    SemanticWorkItem as engine_SemanticWorkItem,
)
from mindie_agent.sim.templates.contracts import (
    TemplateLoweringResult as engine_TemplateLoweringResult,
)
from mindie_agent.sim.templates.contracts import (
    TensorRangeObligation as engine_TensorRangeObligation,
)
from mindie_agent.sim.templates.contracts import (
    TierLoweringOutcome as engine_TierLoweringOutcome,
)
from mindie_agent.sim.templates.contracts import (
    UbAdmissionReceipt as engine_UbAdmissionReceipt,
)
from mindie_agent.sim.templates.contracts import (
    _external_reads as engine_external_reads,
)
from mindie_agent.sim.templates.contracts import (
    _obligation_runs as engine_obligation_runs,
)
from mindie_agent.sim.templates.contracts import (
    _partition_runs as engine_partition_runs,
)
from mindie_agent.sim.templates.contracts import (
    _record_produced as engine_record_produced,
)
from mindie_agent.sim.templates.contracts import (
    _union_obligations as engine_union_obligations,
)
from mindie_agent.sim.templates.contracts import (
    ceil_div as engine_ceil_div,
)
from mindie_agent.sim.templates.contracts import (
    compose_step_obligations as engine_compose_step_obligations,
)
from mindie_agent.sim.templates.dsl_catalog import (
    ATTN_RES as engine_ATTN_RES,
)
from mindie_agent.sim.templates.dsl_catalog import (
    COMMIT_KDA as engine_COMMIT_KDA,
)
from mindie_agent.sim.templates.dsl_catalog import (
    DSL_KERNEL_IDS as engine_DSL_KERNEL_IDS,
)
from mindie_agent.sim.templates.dsl_catalog import (
    FLASH_KDA as engine_FLASH_KDA,
)
from mindie_agent.sim.templates.dsl_catalog import (
    KDA_AIC_CORE_LIMIT as engine_KDA_AIC_CORE_LIMIT,
)
from mindie_agent.sim.templates.dsl_catalog import (
    KDA_CHUNK as engine_KDA_CHUNK,
)
from mindie_agent.sim.templates.dsl_catalog import (
    KDA_HEAD_DIM as engine_KDA_HEAD_DIM,
)
from mindie_agent.sim.templates.dsl_catalog import (
    MEGA_AIC_QUOTAS as engine_MEGA_AIC_QUOTAS,
)
from mindie_agent.sim.templates.dsl_catalog import (
    MEGA_KDA as engine_MEGA_KDA,
)
from mindie_agent.sim.templates.dsl_catalog import (
    MLA_KV_LORA_DIM as engine_MLA_KV_LORA_DIM,
)
from mindie_agent.sim.templates.dsl_catalog import (
    MLA_PROLOG as engine_MLA_PROLOG,
)
from mindie_agent.sim.templates.dsl_catalog import (
    MQSMLA as engine_MQSMLA,
)
from mindie_agent.sim.templates.dsl_catalog import (
    QSLI as engine_QSLI,
)
from mindie_agent.sim.templates.dsl_catalog import (
    QSLI_MAX_CUBE_WORKERS as engine_QSLI_MAX_CUBE_WORKERS,
)
from mindie_agent.sim.templates.dsl_catalog import (
    CommitRecurrentKdaProblem as engine_CommitRecurrentKdaProblem,
)
from mindie_agent.sim.templates.dsl_catalog import (
    FlashKdaProblem as engine_FlashKdaProblem,
)
from mindie_agent.sim.templates.dsl_catalog import (
    MegaRecurrentKdaProblem as engine_MegaRecurrentKdaProblem,
)
from mindie_agent.sim.templates.dsl_catalog import (
    build_commit_recurrent_kda_problem_from_region as engine_build_commit_recurrent_kda_problem_from_region,
)
from mindie_agent.sim.templates.dsl_catalog import (
    build_flash_kda_problem_from_region as engine_build_flash_kda_problem_from_region,
)
from mindie_agent.sim.templates.dsl_catalog import (
    build_mega_recurrent_kda_problem_from_region as engine_build_mega_recurrent_kda_problem_from_region,
)
from mindie_agent.sim.templates.dsl_catalog import (
    build_mla_prolog_problem_from_region as engine_build_mla_prolog_problem_from_region,
)
from mindie_agent.sim.templates.dsl_catalog import (
    build_mqsmla_problem_from_region as engine_build_mqsmla_problem_from_region,
)
from mindie_agent.sim.templates.dsl_catalog import (
    build_qsli_problem_from_region as engine_build_qsli_problem_from_region,
)
from mindie_agent.sim.templates.dsl_catalog import (
    resolve_step_request_views as engine_resolve_step_request_views,
)
from mindie_agent.sim.templates.fuse_region import (
    FusedPipelineRecipe as engine_FusedPipelineRecipe,
)
from mindie_agent.sim.templates.fuse_region import (
    compile_fuse_region as engine_compile_fuse_region,
)
from mindie_agent.sim.templates.fuse_region import (
    evaluate_formula_kernel as engine_evaluate_formula_kernel,
)
from mindie_agent.sim.templates.fuse_region import (
    resolve_tilelang_dual_tier_bounds as engine_resolve_tilelang_dual_tier_bounds,
)
from mindie_agent.sim.templates.fuse_region import (
    simulate_formula_kernel as engine_simulate_formula_kernel,
)
from mindie_agent.sim.templates.fuse_region import (
    solve_formula_sram as engine_solve_formula_sram,
)
from mindie_agent.sim.templates.fuse_region import (
    validate_live_buffer_owners as engine_validate_live_buffer_owners,
)
from mindie_agent.sim.templates.registry import (
    builtin_template_catalog as engine_builtin_template_catalog,
)

from .abi_resolver import DefaultAbiCapabilityResolver, _release, load_cann_abi_snapshot
from .evaluator import evaluate_plan, leaf_native_binder, leaf_occurrence
from .feature_resolver import FeatureMechanismResolver, FeatureRequestOptions
from .hardware_env import resolve_hardware_env, resolve_runtime_env_semantics
from .leaf_registry import DefaultLeafFamilyRegistry
from .lowering import compile_plan, logical_nodes
from .quant_resolver import resolve_cache_state_abi, resolve_checkpoint_weight_quant

DeploymentRole = Literal["colocated", "pd_prefill", "pd_decode"]


@dataclass(frozen=True, slots=True)
class ResolvedStepEnvironment:
    hardware: ResolvedHardwareEnv
    checkpoint_quant: ResolvedCheckpointQuant
    stack_policy: StackBindingPolicy
    abi_snapshot: CannAbiSnapshot
    scenario: ScenarioContract
    quant_plan: RuntimeQuantPlan
    lowering_plan: StackLoweringPlan
    feature_plan: ResolvedFeaturePlan


@dataclass(frozen=True, slots=True)
class _LogicalExecution:
    base: ResolvedBase
    graphs: TargetGraphSet
    environment: ResolvedStepEnvironment


@dataclass(frozen=True, slots=True)
class _ResourceFusion:
    case: Case
    feature_plan: ResolvedFeaturePlan
    name: str = "resource_fusion"

    def apply(self, ops, base, /):
        return apply_resource_fusion(ops, self.case.runtime, feature_plan=self.feature_plan)


@dataclass(frozen=True, slots=True)
class _PhysicalExecution:
    logical: LogicalModelGraph
    rewritten: RewrittenStep
    case: Case


def _phase(request: StepRequest):
    return "denoise" if request.phase == "denoise_step" else request.phase


def _normalize_step_request(request: StepRequest) -> StepRequest:
    if request.phase in {"denoise", "denoise_step"}:
        context = 0 if request.context is None else request.context
        return replace(request, phase="denoise_step", context=context)
    return request


def _speculative(case, request, graph_requests, feature_plan):
    runtime = case.runtime
    views = [view for group in graph_requests.values() for view in group
             if view.phase == "decode" and not view.padding]
    proposal = max((view.draft_proposal_tokens for view in views), default=0)
    method = feature_plan.speculative.method
    if method == "none":
        method = "mtp"
    if not proposal:
        return SpeculativeContract("none", 0, 1.0)
    if method not in {"mtp", "eagle3", "dflash", "dspark", "ngram", "dflash2"}:
        raise ModelingError(f"unsupported_speculative_method:{method}")
    draft_kind = "dspark" if method == "dflash" else method
    draft = optional_draft_spec(case.model, draft_kind) if method != "ngram" else None
    accepted = min(1 + proposal, max(1.0, runtime.mtp_acceptance_length))
    if request.requests and views:
        accepted = sum(view.draft_advanced_tokens or 1 + view.draft_accepted_tokens for view in views) / len(views)
    source = dict(draft.source) if draft is not None else {}
    recurrent = feature_plan.speculative
    return SpeculativeContract(
        method, proposal, accepted, source.get("checkpoint_repo"),
        mrv2_aligned_ssm_copy=recurrent.mrv2_enabled and recurrent.mamba_cache_mode == "align",
    )


def _caller_pin(value):
    if isinstance(value, Mapping):
        return value.get("implementation")
    return value


def _stack_policy(case, request, scenario, lowering):
    pins = tuple((selector, pin)
                 for selector, value in case.runtime.kernels.get("lowerings", {}).items()
                 if binding_origin(case.runtime, "lowerings", selector) == "caller"
                 and (pin := _caller_pin(value)))
    bindings = tuple((binding.selector, binding.recipe_id) for binding in lowering.recipe_bindings
                     if binding.phase is None or binding.phase == request.phase)
    return StackBindingPolicy(scenario.stack_id, _phase(request), scenario.deployment_mode, pins, bindings)


def _parallel_topology(parallel, sp, partition):
    return ParallelTopology(parallel.tp, parallel.dp, parallel.ep, parallel.pp, sp,
                            parallel.pcp, parallel.dcp, expert_tp=parallel.etp,
                            external_dp=parallel.external_dp, pp_layer_partition=partition)


def _feature_request(case, scenario, request):
    metadata = dict(case.runtime.metadata)
    ingress = metadata.get("single_spine", {}).get("contract_inputs", {}).get("requested_options", {})
    options = dict(scenario.stack_options.requested_mechanisms) | dict(ingress)
    prefix = bool(options.get("enable_prefix_caching"))
    count = resolve_speculative_proposals(case.runtime, phase=request.phase)
    method = dict(case.runtime.metadata).get("spec_method") or ("mtp" if count else "none")
    method = {"eagle": "eagle3", "ngram_gpu": "ngram"}.get(method, method)
    diffusion = None
    if request.phase == "denoise_step":
        config = {**dict(case.model.metadata).get("dit_config", {}), **dict(options.get("diffusion_options") or ())}
        diffusion = DiffusionFeatureConfig(
            infer_steps=config.get("infer_steps", 50), ulysses_degree=config.get("ulysses_degree", 1),
            ring_degree=config.get("ring_degree", 1), cfg_parallel=config.get("cfg_parallel", 1) > 1,
            cfg_branches=config.get("cfg_branches", 2),
            dit_cache_method={"no_cache": "none"}.get(config.get("dit_cache_method"), config.get("dit_cache_method", "none")),
            teacache_rel_l1_thresh=config.get("teacache_rel_l1_thresh", 0.0),
            teacache_warmup_steps=config.get("teacache_warmup_steps", 0),
            sparse_attention_op={"no_sparse": "none"}.get(
                config.get("sparse_attention_method"), config.get("sparse_attention_method", "none")),
            sparse_attention_block_size=config.get("sparse_attention_block_size") or 0,
            sparse_attention_keep_blocks=config.get("sparse_attention_keep_blocks") or 0,
        )
    return FeatureRequestOptions(
        feature_track=scenario.stack_options.track,
        optimizations=frozenset(options.get("optimizations") or ()),
        exclude_optimizations=frozenset(options.get("exclude_optimizations") or ()),
        sp=options.get("sp"), enable_mlapo=options.get("enable_mlapo"),
        enable_fused_mc2=options.get("enable_fused_mc2"),
        speculative=SpeculativeRecurrentFeatureConfig(
            method=method, num_speculative_tokens=count,
            recover_ssm_enabled=bool(count and case.runtime.recover_ssm),
            mamba_cache_dtype=str(options.get("mamba_cache_dtype") or "auto"),
            mamba_ssm_cache_dtype=str(options.get("mamba_ssm_cache_dtype") or "auto"),
            mamba_cache_mode=options.get("mamba_cache_mode") or ("align" if prefix else "none"),
            gdn_internal_prefill_checkpoints=bool(options.get("gdn_internal_prefill_checkpoints")),
            use_eagle_block_drop=bool(options.get("use_eagle_block_drop")),
            num_hash_lookahead_tokens=int(options.get("num_hash_lookahead_tokens") or 0),
        ),
        serving=ServingAndOffloadFeatureConfig(enable_prefix_caching=prefix,
                                               use_ubatching=bool(options.get("use_ubatching"))),
        diffusion=diffusion,
    )


def _bind_diffusion_features(case: Case, features: DiffusionFeatureConfig) -> Case:
    metadata = dict(case.runtime.metadata)
    spine = metadata["single_spine"]
    contracts = spine["contract_inputs"]
    requested = contracts["requested_options"]
    options = {
        **dict(requested.get("diffusion_options") or ()),
        "infer_steps": features.infer_steps,
        "ulysses_degree": features.ulysses_degree,
        "ring_degree": features.ring_degree,
        "cfg_branches": features.cfg_branches,
        "cfg_parallel": features.cfg_branches if features.cfg_parallel else 1,
        "dit_cache_method": "no_cache" if features.dit_cache_method == "none" else features.dit_cache_method,
        "teacache_rel_l1_thresh": features.teacache_rel_l1_thresh,
        "teacache_warmup_steps": features.teacache_warmup_steps,
        "sparse_attention_method": "no_sparse" if features.sparse_attention_op == "none" else "block_sparse",
        "sparse_attention_block_size": features.sparse_attention_block_size,
        "sparse_attention_keep_blocks": features.sparse_attention_keep_blocks,
    }
    # Composed cases can explicitly declare a CFG degree smaller than the branch count.
    declared = dict(case.model.metadata)["dit_config"] | dict(requested.get("diffusion_options") or ())
    if features.cfg_parallel and declared.get("cfg_parallel", 1) > 1:
        options["cfg_parallel"] = declared["cfg_parallel"]
    metadata["single_spine"] = {**spine, "contract_inputs": {
        **contracts, "requested_options": {**requested, "diffusion_options": options},
    }}
    return replace(case, runtime=replace(case.runtime, metadata=tuple(metadata.items())))


def _checkpoint_buffers(case: Case, quant_plan: RuntimeQuantPlan) -> tuple[PersistentBufferSpec, ...]:
    topology = Topology(case.machine, case.runtime.parallel)
    return tuple(
        PersistentBufferSpec(
            abi.producer_key, plane.plane_id, rank,
            PhysicalTensorLayout(
                plane.plane_id, plane.logical_shape, plane.physical_shape, plane.layout,
                plane.dtype, plane.bytes_per_unit, plane.bytes_per_unit,
            ),
        )
        for abi in quant_plan.recurrent_state_abi
        for plane in abi.planes
        if plane.plane_id == "gdn_prefill_checkpoint_workspace"
        for replica in range(case.runtime.parallel.dp)
        for rank in topology.ranks(replica, abi.placement.pp_stage)
    )


_P = ParamSpec("_P")
_R = TypeVar("_R")


class CanonicalOriginSpine(StepEvaluator):
    """Own the execution bindings for the immutable graphs and plans it emits."""

    ACTIVE_DEADLINE_MONO = engine_ACTIVE_DEADLINE_MONO
    CanonicalPlan = engine_CanonicalPlan
    CohortStageTopology = engine_CohortStageTopology
    DEFAULT_SLA_SCENARIOS = engine_DEFAULT_SLA_SCENARIOS
    DEFAULT_SPLIT_DTYPE_BYTES = engine_DEFAULT_SPLIT_DTYPE_BYTES
    EAGER_MOE_DISPATCH_RECIPES = engine_EAGER_MOE_DISPATCH_RECIPES
    EvaluationContext = engine_EvaluationContext
    HardwareProfile = engine_HardwareProfile
    Memory = engine_Memory
    OneShotCollective = engine_OneShotCollective
    OperatorPlan = engine_OperatorPlan
    PairwiseCollective = engine_PairwiseCollective
    PlannedRecipe = engine_PlannedRecipe
    PrefetchDecision = engine_PrefetchDecision
    PrefetchPoolProgram = engine_PrefetchPoolProgram
    PreparedStep = engine_PreparedStep
    PrimitiveStore = engine_PrimitiveStore
    RingCollective = engine_RingCollective
    RootComplexKey = engine_RootComplexKey
    SLASizingRun = engine_SLASizingRun
    TOKEN_ADDITIVE_COMPONENTS = engine_TOKEN_ADDITIVE_COMPONENTS
    Topology = engine_Topology
    VALID_HOST_DIRECTIONS = engine_VALID_HOST_DIRECTIONS
    Work = engine_Work
    _DEFAULT_SSD_BANDWIDTH_UTILIZATION = engine_DEFAULT_SSD_BANDWIDTH_UTILIZATION
    _DEFAULT_SSD_LATENCY_US = engine_DEFAULT_SSD_LATENCY_US
    add_prefetch = staticmethod(engine_add_prefetch)
    analyze_network_efficiency = staticmethod(engine_analyze_network_efficiency)
    apply_incoming_controls = staticmethod(engine_apply_incoming_controls)
    apply_prefetch_rewrite = staticmethod(engine_apply_prefetch_rewrite)
    assert_timing_supported = staticmethod(engine_assert_timing_supported)
    bind_contraction_operands = staticmethod(engine_bind_contraction_operands)
    bind_stream_owners = staticmethod(engine_bind_stream_owners)
    body_layer_key = staticmethod(engine_body_layer_key)
    build_band_collective_plan_from_reshard = staticmethod(engine_build_band_collective_plan_from_reshard)
    build_semantic_regions = staticmethod(engine_build_semantic_regions)
    can_price_isolated = staticmethod(engine_can_price_isolated)
    capacity_window = staticmethod(engine_capacity_window)
    check_active_deadline = staticmethod(engine_check_active_deadline)
    clear_evaluation_memos = staticmethod(engine_clear_evaluation_memos)
    cohort_hardware_signature = staticmethod(engine_cohort_hardware_signature)
    compare_feature_tracks = staticmethod(engine_compare_feature_tracks)
    compute_pd_handoff_plan = staticmethod(engine_compute_pd_handoff_plan)
    consume_target_declaration = staticmethod(engine_consume_target_declaration)
    discover_layer_cohorts = staticmethod(engine_discover_layer_cohorts)
    distinct_eval_cohorts = staticmethod(engine_distinct_eval_cohorts)
    evaluate_fixed_plan = staticmethod(engine_evaluate_fixed_plan)
    evaluate_graph_costs = staticmethod(engine_evaluate_graph_costs)
    fast_operator_and_graph_reports = staticmethod(engine_fast_operator_and_graph_reports)
    host_transfer_demand = staticmethod(engine_host_transfer_demand)
    is_target_body_op = staticmethod(engine_is_target_body_op)
    local_tp_spans_dp = staticmethod(engine_local_tp_spans_dp)
    lower_and_run_graph = staticmethod(engine_lower_and_run_graph)
    lower_stream_edges = staticmethod(engine_lower_stream_edges)
    lower_target_graphs = staticmethod(engine_lower_target_graphs)
    memoize_normalized_case = staticmethod(engine_memoize_normalized_case)
    occurrence_transport_bound_ms = staticmethod(engine_occurrence_transport_bound_ms)
    operator_work_items = staticmethod(engine_operator_work_items)
    pack_step_transport_obligations = staticmethod(engine_pack_step_transport_obligations)
    parse_case = staticmethod(engine_parse_case)
    parse_occurrence = staticmethod(engine_parse_occurrence)
    physical_id = staticmethod(engine_physical_id)
    physical_key = staticmethod(engine_physical_key)
    prepare_fixed_plan = staticmethod(engine_prepare_fixed_plan)
    project_directed_transport_obligations = staticmethod(engine_project_directed_transport_obligations)
    project_rank_reshard_actions = staticmethod(engine_project_rank_reshard_actions)
    projection_representation = staticmethod(engine_projection_representation)
    proportional_coupled_placement = staticmethod(engine_proportional_coupled_placement)
    publish_evaluated_transport_receipt = staticmethod(engine_publish_evaluated_transport_receipt)
    rank_zero_graph_reuse = staticmethod(engine_rank_zero_graph_reuse)
    recover_ssm_snapshot_ring_breakdown = staticmethod(engine_recover_ssm_snapshot_ring_breakdown)
    register_recipe = staticmethod(engine_register_recipe)
    replay_native_cohort = staticmethod(engine_replay_native_cohort)
    replay_operator_cost_report = staticmethod(engine_replay_operator_cost_report)
    replay_operator_costs = staticmethod(engine_replay_operator_costs)
    residency_peak = staticmethod(engine_residency_peak)
    resolve_and_validate_pd_connector = staticmethod(engine_resolve_and_validate_pd_connector)
    resolve_cohorts = staticmethod(engine_resolve_cohorts)
    resolve_operator_kernel_binding = staticmethod(engine_resolve_operator_kernel_binding)
    resolve_speculative_tokens = staticmethod(engine_resolve_speculative_tokens)
    resolve_step_transport_obligations = staticmethod(engine_resolve_step_transport_obligations)
    rewritten_control_metadata = staticmethod(engine_rewritten_control_metadata)
    select_sequence_parallel = staticmethod(engine_select_sequence_parallel)
    settle_prefetch_rewrite = staticmethod(engine_settle_prefetch_rewrite)
    step_transport_bound_ms = staticmethod(engine_step_transport_bound_ms)
    union_interval_length = staticmethod(engine_union_interval_length)
    units_for_pool = staticmethod(engine_units_for_pool)
    validate_local_projection_tp = staticmethod(engine_validate_local_projection_tp)
    vram_max_sequences_per_dp = staticmethod(engine_vram_max_sequences_per_dp)
    wave_breakdown_from_report = staticmethod(engine_wave_breakdown_from_report)

    ABI_OPERATIONS = engine_ABI_OPERATIONS
    AIC_POOLS = engine_AIC_POOLS
    AIV_POOLS = engine_AIV_POOLS
    ALGORITHM_LADDER_RANK = engine_ALGORITHM_LADDER_RANK
    ATTN_RES = engine_ATTN_RES
    AddressRun = engine_AddressRun
    AddressRunPlan = engine_AddressRunPlan
    BUFFERS = engine_BUFFERS
    BilinearContractionSpec = engine_BilinearContractionSpec
    CANN_GDN_ABI = engine_CANN_GDN_ABI
    COMMIT_KDA = engine_COMMIT_KDA
    CatlassKernelSpec = engine_CatlassKernelSpec
    CatlassProblem = engine_CatlassProblem
    CommitRecurrentKdaProblem = engine_CommitRecurrentKdaProblem
    DEFAULT_KEY_TILE = engine_DEFAULT_KEY_TILE
    DEFAULT_POOL_GRANULE_BYTES = engine_DEFAULT_POOL_GRANULE_BYTES
    DEFAULT_VALUE_TILE = engine_DEFAULT_VALUE_TILE
    DENSE_MAX_PHYSICAL_HEADS = engine_DENSE_MAX_PHYSICAL_HEADS
    DIAG_BLOCK_WIDTH = engine_DIAG_BLOCK_WIDTH
    DSL_FLASH_ABI = engine_DSL_FLASH_ABI
    DSL_KERNEL_IDS = engine_DSL_KERNEL_IDS
    DSL_MQS_ABI = engine_DSL_MQS_ABI
    DirectionalAccessRecord = engine_DirectionalAccessRecord
    DslKernelSpec = engine_DslKernelSpec
    DualTierLoweringReceipt = engine_DualTierLoweringReceipt
    EdgeRouteBinding = engine_EdgeRouteBinding
    EvgVisitorNode = engine_EvgVisitorNode
    ExpectedGroupedMatmul = engine_ExpectedGroupedMatmul
    FIA_ABI = engine_FIA_ABI
    FIA_MLA_REQUIRED_RELEASE_STAGES = engine_FIA_MLA_REQUIRED_RELEASE_STAGES
    FIA_MLA_REQUIRED_SCORE_SLOTS = engine_FIA_MLA_REQUIRED_SCORE_SLOTS
    FLASH_ABI = engine_FLASH_ABI
    FLASH_BUFFERS = engine_FLASH_BUFFERS
    FLASH_HEAD_TILE = engine_FLASH_HEAD_TILE
    FLASH_KDA = engine_FLASH_KDA
    FLASH_KEY_TILE = engine_FLASH_KEY_TILE
    FLASH_MLA_RELEASE_STAGES = engine_FLASH_MLA_RELEASE_STAGES
    FLASH_MLA_REQUIRED_SCORE_SLOTS = engine_FLASH_MLA_REQUIRED_SCORE_SLOTS
    FP32_BYTES = engine_FP32_BYTES
    FlashKdaProblem = engine_FlashKdaProblem
    FormulaKernelEvaluation = engine_FormulaKernelEvaluation
    FormulaKernelSpec = engine_FormulaKernelSpec
    FormulaTensorSpec = engine_FormulaTensorSpec
    FuseRegionSpec = engine_FuseRegionSpec
    FusedPipelineRecipe = engine_FusedPipelineRecipe
    FusedRegionSummary = engine_FusedRegionSummary
    GDN_CHUNK32_TOKENS = engine_GDN_CHUNK32_TOKENS
    GDN_CHUNK64_TOKENS = engine_GDN_CHUNK64_TOKENS
    GDN_HEAD_DIM_K = engine_GDN_HEAD_DIM_K
    HEAD_TILE = engine_HEAD_TILE
    KDA_AIC_CORE_LIMIT = engine_KDA_AIC_CORE_LIMIT
    KDA_CHUNK = engine_KDA_CHUNK
    KDA_HEAD_DIM = engine_KDA_HEAD_DIM
    KEY_TILE = engine_KEY_TILE
    KernelProgram = engine_KernelProgram
    KernelSynthesisSpec = engine_KernelSynthesisSpec
    LinearAttentionContract = engine_LinearAttentionContract
    LiveBufferSpec = engine_LiveBufferSpec
    MAX_L = engine_MAX_L
    MAX_R = engine_MAX_R
    MAX_T = engine_MAX_T
    MAX_U = engine_MAX_U
    MEGA_AIC_QUOTAS = engine_MEGA_AIC_QUOTAS
    MEGA_KDA = engine_MEGA_KDA
    MIN_WY_SPECULATIVE_TOKENS = engine_MIN_WY_SPECULATIVE_TOKENS
    MLA_KV_LORA_DIM = engine_MLA_KV_LORA_DIM
    MLA_PROLOG = engine_MLA_PROLOG
    MQSMLA = engine_MQSMLA
    MQS_ABI = engine_MQS_ABI
    MQS_ABIS = engine_MQS_ABIS
    MX_DTYPES = engine_MX_DTYPES
    MatrixEpilogue = engine_MatrixEpilogue
    MegaRecurrentKdaProblem = engine_MegaRecurrentKdaProblem
    NATIVE_CHUNK_GDN_ABIS = engine_NATIVE_CHUNK_GDN_ABIS
    NATIVE_GDN_ABIS = engine_NATIVE_GDN_ABIS
    ObservedInterval = engine_ObservedInterval
    OwnerPoolPeak = engine_OwnerPoolPeak
    PagedMlaSyncContract = engine_PagedMlaSyncContract
    PipeStageSpec = engine_PipeStageSpec
    Program = engine_Program
    QSLI = engine_QSLI
    QSLI_MAX_CUBE_WORKERS = engine_QSLI_MAX_CUBE_WORKERS
    QuantGroupedTiling = engine_QuantGroupedTiling
    RECOVER_SSM_FAMILIES = engine_RECOVER_SSM_FAMILIES
    RecipeBook = engine_RecipeBook
    RoutingPolicy = engine_RoutingPolicy
    SYNC_SCRATCH_BYTES = engine_SYNC_SCRATCH_BYTES
    SectorCoverage = engine_SectorCoverage
    SemanticWorkItem = engine_SemanticWorkItem
    ServiceGrantObserver = engine_ServiceGrantObserver
    Stage = engine_Stage
    TemplateLoweringResult = engine_TemplateLoweringResult
    TensorRangeObligation = engine_TensorRangeObligation
    TierLoweringOutcome = engine_TierLoweringOutcome
    TileCandidate = engine_TileCandidate
    TileInfeasibleError = engine_TileInfeasibleError
    TilePipelineSpec = engine_TilePipelineSpec
    TileShape = engine_TileShape
    UbAdmissionReceipt = engine_UbAdmissionReceipt
    WyChunkWork = engine_WyChunkWork
    _PeriodicCatlassProgram = engine_PeriodicCatlassProgram
    _StreamingCatlassProgram = engine_StreamingCatlassProgram
    _external_reads = staticmethod(engine_external_reads)
    _gmm2_in_dim = staticmethod(engine_gmm2_in_dim)
    _merge_byte_intervals = staticmethod(engine_merge_byte_intervals)
    _mx_row_bytes = staticmethod(engine_mx_row_bytes)
    _obligation_runs = staticmethod(engine_obligation_runs)
    _ops_symmetric = staticmethod(engine_ops_symmetric)
    _partition_runs = engine_partition_runs
    _record_produced = staticmethod(engine_record_produced)
    _resolve_kda_f_quant = staticmethod(engine_resolve_kda_f_quant)
    _union_obligations = staticmethod(engine_union_obligations)
    _validate = staticmethod(engine_validate)
    analyze_state_residency = staticmethod(engine_analyze_state_residency)
    attribute_engine_exposure = staticmethod(engine_attribute_engine_exposure)
    attribute_stream0_intervals = staticmethod(engine_attribute_stream0_intervals)
    build_catlass_problem_from_op = staticmethod(engine_build_catlass_problem_from_op)
    build_commit_recurrent_kda_problem_from_region = staticmethod(engine_build_commit_recurrent_kda_problem_from_region)
    build_flash_kda_problem_from_region = staticmethod(engine_build_flash_kda_problem_from_region)
    build_mega_recurrent_kda_problem_from_region = staticmethod(engine_build_mega_recurrent_kda_problem_from_region)
    build_mla_prolog_problem_from_region = staticmethod(engine_build_mla_prolog_problem_from_region)
    build_mqsmla_problem_from_region = staticmethod(engine_build_mqsmla_problem_from_region)
    build_qsli_problem_from_region = staticmethod(engine_build_qsli_problem_from_region)
    build_recover_ssm_commit = staticmethod(engine_build_recover_ssm_commit)
    build_recover_ssm_verify = staticmethod(engine_build_recover_ssm_verify)
    builtin_template_catalog = staticmethod(engine_builtin_template_catalog)
    can_run_gdn_chunk32 = staticmethod(engine_can_run_gdn_chunk32)
    can_run_gdn_chunk64 = staticmethod(engine_can_run_gdn_chunk64)
    canonical_megamoe_activation = staticmethod(engine_canonical_megamoe_activation)
    ceil_div = staticmethod(engine_ceil_div)
    check_flash_mla_physical_feasibility = staticmethod(engine_check_flash_mla_physical_feasibility)
    check_linear_attn_physical_feasibility = staticmethod(engine_check_linear_attn_physical_feasibility)
    check_megamoe_physical_feasibility = staticmethod(engine_check_megamoe_physical_feasibility)
    compile_fuse_region = staticmethod(engine_compile_fuse_region)
    compose_step_obligations = staticmethod(engine_compose_step_obligations)
    compute_wy_chunk_work = staticmethod(engine_compute_wy_chunk_work)
    dtype_name = staticmethod(engine_dtype_name)
    evaluate_formula_kernel = staticmethod(engine_evaluate_formula_kernel)
    matrix_problem = staticmethod(engine_matrix_problem)
    plan_quant_grouped = staticmethod(engine_plan_quant_grouped)
    project_native_dispatch_ports = staticmethod(engine_project_native_dispatch_ports)
    project_native_gdn_ports = staticmethod(engine_project_native_gdn_ports)
    recipe_book_from_mapping = staticmethod(engine_recipe_book_from_mapping)
    resolve_paged_mla_native_abi = staticmethod(engine_resolve_paged_mla_native_abi)
    resolve_paged_mla_sync_contract = staticmethod(engine_resolve_paged_mla_sync_contract)
    resolve_step_request_views = staticmethod(engine_resolve_step_request_views)
    resolve_tilelang_dual_tier_bounds = staticmethod(engine_resolve_tilelang_dual_tier_bounds)
    simulate_formula_kernel = engine_simulate_formula_kernel
    solve_formula_sram = staticmethod(engine_solve_formula_sram)
    solve_tile_pipeline = staticmethod(engine_solve_tile_pipeline)
    streamk_partition = staticmethod(engine_streamk_partition)
    tile_pool_peak_bytes = engine_tile_pool_peak_bytes
    validate_live_buffer_owners = staticmethod(engine_validate_live_buffer_owners)

    @staticmethod
    def primitive_table_for_call() -> PrimitiveTable | None:
        return ACTIVE_PRIMITIVE_TABLE.get()

    @staticmethod
    def with_primitive_table(solve: Callable[_P, _R]) -> Callable[_P, _R]:
        """Bind a sealed table for one solver invocation."""
        @wraps(solve)
        def run(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            table = kwargs.get("primitive_table")
            if table is None:
                return solve(*args, **kwargs)
            token = ACTIVE_PRIMITIVE_TABLE.set(table)
            try:
                return solve(*args, **kwargs)
            finally:
                ACTIVE_PRIMITIVE_TABLE.reset(token)

        return run

    @staticmethod
    def evaluate_with_primitive_table(
        operation: Callable[[object], _R], task: object, table: PrimitiveTable,
    ) -> _R:
        token = ACTIVE_PRIMITIVE_TABLE.set(table)
        try:
            return operation(task)
        finally:
            ACTIVE_PRIMITIVE_TABLE.reset(token)

    def __init__(self, case, *, abi_snapshot=None, resource_fusion=True,
                 primitives=None, primitive_table: PrimitiveTable | None = None,
                 leaf_registry: LeafFamilyRegistry | None = None,
                 feature_options: FeatureRequestOptions | None = None,
                 bind_native_peer: NativePeerBinder | None = None):
        self.case = parse_case(case)
        self.abi_snapshot = abi_snapshot
        self.resource_fusion = resource_fusion
        self.primitives = primitives
        self.leaf_registry = leaf_registry if leaf_registry is not None else DefaultLeafFamilyRegistry()
        self.feature_options = feature_options
        self.bind_native_peer = bind_native_peer
        self.primitive_table = primitive_table if primitive_table is not None else self.primitive_table_for_call()
        self._prediction = default_spine()
        self._logical: dict[str, _LogicalExecution] = {}
        self._physical: dict[str, _PhysicalExecution] = {}

    @staticmethod
    def _evaluate_sla_step(case: Case, request: StepRequest) -> EvaluatedOriginReceipt:
        spine = CanonicalOriginSpine(case)
        environment = spine.resolve_environment(request)
        graph = spine.build_logical_graph(request, environment)
        physical = spine.compile_physical_plan(graph, environment.hardware)
        return spine.evaluate(physical, request.scope)

    @staticmethod
    def solve_sla_sizing(case, *, arrival_rps=None, **options):
        return engine_solve_sla_sizing(
            case, arrival_rps=arrival_rps, evaluate_step=CanonicalOriginSpine._evaluate_sla_step, **options,
        )

    def lower(
        self, case: Case, request: LoweringRequest, /, *,
        scenario_contract: ScenarioContract, runtime_quant_plan: RuntimeQuantPlan,
        stack_lowering_plan: StackLoweringPlan,
    ) -> engine_PreparedStep:
        """Compile a rewrite or sweep step under the resolved stack contracts."""
        return default_spine().lower(
            case, request, scenario_contract=scenario_contract,
            runtime_quant_plan=runtime_quant_plan, stack_lowering_plan=stack_lowering_plan,
        )

    def resolve_environment(self, request: StepRequest) -> ResolvedStepEnvironment:
        request = _normalize_step_request(request)
        case = self.case
        runtime = case.runtime
        scenario, quant_plan, lowering = resolve_step_contracts(case, request)
        runtime_env = resolve_runtime_env_semantics(runtime, case.machine.arch_family)
        if self.abi_snapshot is not None:
            runtime_env = replace(runtime_env, cann_version=_release(self.abi_snapshot), installed_providers=frozenset(
                entry.optional_provider_pkg for entry in self.abi_snapshot.entries if entry.optional_provider_pkg))
        hardware = resolve_hardware_env(
            case.machine, usable_hbm_ratio=runtime.gpu_memory_utilization,
            primitive_table=self.primitive_table, runtime_env=runtime_env,
        )
        snapshot = self.abi_snapshot or load_cann_abi_snapshot(
            hardware.soc_arch, runtime_env.cann_version, installed_providers=runtime_env.installed_providers,
        )
        policy = _stack_policy(case, request, scenario, lowering)
        parallel = _parallel_topology(runtime.parallel, "sequence_parallel" in runtime.kernels,
                                      runtime_env.pp_layer_partition)
        weights = resolve_checkpoint_weight_quant(case.model, hw=hardware, runtime_quant=case.model.quant)
        requested = _feature_request(case, scenario, request)
        feature_options = self.feature_options or requested
        if requested.diffusion is not None and feature_options.diffusion is None:
            feature_options = replace(feature_options, diffusion=requested.diffusion)
        feature_plan = FeatureMechanismResolver().resolve(
            hw=hardware, weight_quant=weights, abi_snapshot=snapshot, stack_policy=policy,
            request=feature_options,
            model=case.model, topology=parallel,
        )
        cache = resolve_cache_state_abi(case.model, weight_quant=weights, feature_plan=feature_plan,
                                        hw=hardware, cache_quant=case.model.quant, parallel=runtime.parallel)
        post_load = weights.post_load_weight_abi
        if post_load is not None and post_load.role == "engram_table":
            post_load = replace(post_load, host_offloaded=cache.engram_residency in {"host_uva", "host_pinned"})
        quant = ResolvedCheckpointQuant(weights.model_id, weights.curated_checkpoint_id, weights.layer_bindings,
                                        cache, post_load)
        return ResolvedStepEnvironment(hardware, quant, policy, snapshot, scenario, quant_plan, lowering, feature_plan)

    def build_logical_graph(self, request: StepRequest, environment: ResolvedStepEnvironment) -> LogicalModelGraph:
        request = _normalize_step_request(request)
        if request.phase == "decode" and request.scope == "model" and not request.requests and request.tokens == 1:
            count = resolve_speculative_proposals(self.case.runtime, phase=request.phase)
            request = replace(request, tokens=1 + count)
        cache = environment.checkpoint_quant.cache_state_abi
        case = bind_prefill_cache_store(self.case, cache)
        if request.phase == "denoise_step" and environment.feature_plan.diffusion is not None:
            case = _bind_diffusion_features(case, environment.feature_plan.diffusion)
        base = self._prediction.prepare_base(
            case, LoweringRequest(step=request), scenario_contract=environment.scenario,
            runtime_quant_plan=environment.quant_plan, stack_lowering_plan=environment.lowering_plan,
        )
        runtime = base.case.runtime
        if request.phase == "decode" and runtime.decode_cudagraph_capture_request_sizes:
            verify_width = max((max(view.q_len, 1 + view.draft_proposal_tokens)
                                for view in request.requests if view.phase == "decode" and not view.padding),
                               default=1 + resolve_speculative_proposals(runtime, phase=request.phase))
            capture_keys = tuple(size * verify_width for size in runtime.decode_cudagraph_capture_request_sizes)
            base = replace(base, case=replace(base.case, runtime=replace(runtime, graph_capture_keys=capture_keys)))
        graphs = self._prediction.rewrite.build_step_graphs(base)
        parallel = base.case.runtime.parallel
        phase = _phase(request)
        batch = sum(len(views) for views in graphs.request_views.values())
        logical = LogicalModelGraph(
            base.case.model.name, environment.checkpoint_quant,
            _parallel_topology(parallel, environment.feature_plan.parallel.sp_enabled,
                               environment.hardware.runtime_env.pp_layer_partition),
            phase, environment.stack_policy.role, batch,
            request.tokens, request.context, _speculative(base.case, request, graphs.request_views, environment.feature_plan),
            tuple((replica, tuple(logical_nodes(ops, phase, cache)))
                  for replica, ops in sorted(graphs.items())),
        )
        self._logical[logical.logical_graph_sha256] = _LogicalExecution(base, graphs, environment)
        return logical

    def compile_physical_plan(
        self, logical_graph: LogicalModelGraph, hw: ResolvedHardwareEnv,
        abi_resolver: AbiCapabilityResolver | None = None,
        *,
        rewrite_plan: tuple[RewriteRule, ...] = (),
    ) -> PhysicalKernelPlan:
        execution = self._logical[logical_graph.logical_graph_sha256]
        environment = execution.environment
        case = consume_target_declaration(execution.base.case, execution.graphs)
        fusion = self.resource_fusion and environment.feature_plan.fusions.resource_fusion
        rules = (*self._prediction.rewrite.rules, *rewrite_plan)
        if fusion:
            rules = (_ResourceFusion(case, environment.feature_plan), *rules)
        pipeline = RewritePipeline(rules)
        rewritten = pipeline.rewrite_step_graphs(
            execution.base, execution.graphs, resource_fusion=False,
        )
        recipes = recipe_book_from_mapping(case.runtime.kernels)
        rewritten = replace(rewritten, executable=tuple(
            replace(entry, ops=recipes.expand(entry.ops)) for entry in rewritten.executable
        ))
        plan = compile_plan(
            logical_graph, rewritten, case, hw, environment.stack_policy,
            environment.abi_snapshot, abi_resolver or DefaultAbiCapabilityResolver(),
            resource_fusion=fusion,
            rewrite_names=tuple(rule.name for rule in pipeline.rules), feature_plan=environment.feature_plan,
        )
        if logical_graph.checkpoint_quant.cache_state_abi.gdn_prefill_checkpoint_enabled:
            plan = replace(plan, persistent_buffers=(*plan.persistent_buffers, *_checkpoint_buffers(case, environment.quant_plan)))
        self._physical[plan.physical_plan_sha256] = _PhysicalExecution(logical_graph, rewritten, case)
        return plan

    def lower_kernel(
        self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv, registry: LeafFamilyRegistry | None = None, *,
        bind_native_peer: NativePeerBinder | None = None,
    ) -> LoweredLeafProgram:
        """Compile an occurrence through its registered typed physics leaf."""
        registry = registry if registry is not None else self.leaf_registry
        op = leaf_occurrence(op, registry)
        descriptor = registry.lookup(op)
        abi = op.abi_binding
        if (descriptor.family_name != op.family or op.spec.kind not in descriptor.supported_spec_kinds
                or abi.implementation_id not in descriptor.owned_implementation_ids):
            raise ModelingError(f"leaf_descriptor_binding_mismatch:{op.occurrence_key}")
        if not abi.active_feature_flags <= descriptor.declared_feature_flags:
            raise ModelingError(f"leaf_feature_ownership_mismatch:{op.occurrence_key}")
        program = descriptor.kernel.build_program(op, hw)
        if (program.occurrence_key, program.family, program.implementation_id) != (
            op.occurrence_key, op.family, abi.implementation_id,
        ):
            raise ModelingError(f"leaf_program_binding_mismatch:{op.occurrence_key}")
        service = program.bind_vector_service(dict(hw.vector_peaks_tflops))
        binder = bind_native_peer or self.bind_native_peer
        if binder is None and service.execution_kind == "native_peer":
            binder = leaf_native_binder(service)
        lowered = lower_leaf_program(service, hw, bind_native_peer=binder)
        return replace(lowered, source=program) if service is not program else lowered

    def evaluate(self, physical_plan: PhysicalKernelPlan, scope: ReceiptScope) -> EvaluatedOriginReceipt:
        step = self._physical[physical_plan.physical_plan_sha256]
        return evaluate_plan(
            physical_plan, step.logical, step.case, step.rewritten, scope,
            primitives=self.primitives, primitive_table=self.primitive_table,
            registry=self.leaf_registry, lower=self.lower_kernel,
        )
