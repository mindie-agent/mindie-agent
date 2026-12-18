# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Single authoritative compilation and evaluation spine for MindIE-Sim.

[Role]
  Compile a composed inference scenario into an immutable StepPlan, bind hardware
  and ABI contracts, run causal execution on the shared Engine, and publish the
  sealed OriginReceipt consumed by solvers, exporters, and reconcilers.
[Invariants]
  Every evaluation path shares one compilation and replay pipeline with exact
  work conservation, monotonic timestamps, and zero hidden fallback tracks.
[Timeouts & Locks]
  Bounded in-process compilation and simulation; respects caller budget stops
  without acquiring global mutable locks.
[Side-Effect Policy]
  Pure in-memory evaluation; writes no files and acquires no NPU device context.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import wraps
from graphlib import TopologicalSorter
from math import ceil, prod
from pathlib import Path
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Literal,
    Never,
    ParamSpec,
    Protocol,
    TypeAlias,
    TypeGuard,
    TypeVar,
    Unpack,
)

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_signatures import DEFAULT_ABI_REGISTRY
from mindie_agent.contracts.stage_e_admission import (
    CertificationScope,
    FiveTupleKey,
    ProvenanceTier,
    SimulationAdmissionMode,
    StackReleasePin,
)
from mindie_agent.core.memo_scope import memoized_operation
from mindie_agent.sim.catalog.draft import optional_draft_spec
from mindie_agent.sim.catalog.engram import engram_transfer_mode
from mindie_agent.sim.catalog.model_validation import validate_plane1_executable_model
from mindie_agent.sim.catalog.obligation_deriver import (
    ObligationDerivationContext,
    bind_logical_boundary,
    derive_source_ledger,
)
from mindie_agent.sim.catalog.paired_sfa import paired_sfa_pool_regions
from mindie_agent.sim.catalog.speculative_state import (
    Qwen4ExpLengthSyncPlan,
    resolve_qwen4_exp_sync_plan,
    resolve_speculative_proposals,
)
from mindie_agent.sim.feature_mechanisms import (
    DEFAULT_WATERFALL_CONTEXT,
    DEFAULT_WATERFALL_SEQUENCES,
)
from mindie_agent.sim.hub.lowering.contraction_operands import (
    bind_contraction_operands_logical as engine_bind_contraction_operands,
)
from mindie_agent.sim.hub.lowering.semantics import has_int8_indexer_ports, native_norm_kind
from mindie_agent.sim.hub.lowering.ssa_ops import (
    bind_iteration_cache_pool_logical,
    swiglu_boundary_logical,
)
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    LayerQuantBinding,
    NodeId,
    OccurrenceKey,
    PortName,
    ResolvedAbiCapability,
    ResourceKey,
    canonical_sha256,
    parse_dtype_code,
    state_input_node_id,
)
from mindie_agent.sim.ir.cache_abi import CacheStateABI
from mindie_agent.sim.ir.conservation import (
    FullComponentStepBoundary,
    LayerSliceBoundary,
    SourceObligationLedger,
    StepBoundary,
    SyntheticMicroGraphBoundary,
    VerifiedLogicalProgram,
    admit_logical_graph,
)
from mindie_agent.sim.ir.domain_types import (
    AbiPinBinding,
    AxisName,
    KernelId,
    ModelKey,
    SealedStackState,
    StackBindingEntry,
    SymbolName,
    stack_revision_text,
)
from mindie_agent.sim.ir.feature_plan import (
    CaptureSegmentKey,
    DiffusionFeatureConfig,
    EngineFeatureEssenceIR,
    KvPoolStorageLayout,
    MicrobatchSchedulePolicy,
    ResolvedFeaturePlan,
    ResolvedMoeComm,
    ServingAndOffloadFeatureConfig,
    SpeculativeDraftMode,
    SpeculativeExecutionPolicy,
    SpeculativeRecurrentFeatureConfig,
    StepPhase,
    parse_mamba_cache_dtype,
)
from mindie_agent.sim.ir.graph_rewriter import PortRef
from mindie_agent.sim.ir.hub_contracts import (
    NO_FEATURE_PLAN,
    CacheDtypeBinding,
    CannAbiSnapshot,
    LeafFamilyRegistry,
    ResolvedCheckpointQuant,
    ResolvedHardwareEnv,
    StackBindingPolicy,
    StepEvaluator,
)
from mindie_agent.sim.ir.leaf_linkage import CaptureEligibility, StreamWaitHandle
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import KdaCallerAbi
from mindie_agent.sim.ir.linear_sharding import PerLinearShardingPolicy
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    LogicalOpNode,
    LogicalPublishedOutput,
    LogicalStateEffect,
    ParallelTopology,
    SpeculativeContract,
    TensorSpec,
    logical_boundary_sha256,
)
from mindie_agent.sim.ir.memory_ledger import OffloadPolicySpec, ResidentMemoryLedger
from mindie_agent.sim.ir.op_contracts import (
    FusedExpertTransportGeometry,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    LogicalMatrixGeometry,
    LogicalOpAttributes,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_enums import parse_kernel_family
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
from mindie_agent.sim.ir.op_semantics import (
    AttentionSemantics,
    LinearSemantics,
    NormPointwiseSemantics,
    SpeculationSamplingSemantics,
    VectorSemantics,
)
from mindie_agent.sim.ir.origin_receipt import CohortIterationPlan as CohortIterationPlan
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt, ReceiptScope, RequestCommit
from mindie_agent.sim.ir.origin_receipt import IterationEvents as IterationEvents
from mindie_agent.sim.ir.origin_receipt import MemoryBindings as MemoryBindings
from mindie_agent.sim.ir.physical_plan import (
    PersistentBufferSpec,
    PhysicalCaptureDeclaration,
    PhysicalKernelOp,
    PhysicalKernelPlan,
    PhysicalRegionMembership,
    PhysicalReplayContext,
    PhysicalTensorLayout,
    ReplayRequestView,
    SealedExecutionEnvelope,
)
from mindie_agent.sim.ir.stack_protocol import project_stack_state
from mindie_agent.sim.ir.total_values import (
    EMPTY_SLOT,
    JsonNull,
    JsonValue,
    LookupResult,
    Metric,
    Slot,
)
from mindie_agent.sim.prediction import fusion_regions as fr
from mindie_agent.sim.prediction.binding_provenance import binding_origin
from mindie_agent.sim.prediction.capacity import (
    Memory as engine_Memory,
)
from mindie_agent.sim.prediction.capacity.ledger import StartupMemoryProfile
from mindie_agent.sim.prediction.capacity.ledger import (
    recover_ssm_snapshot_ring_breakdown as engine_recover_ssm_snapshot_ring_breakdown,
)
from mindie_agent.sim.prediction.collectives.band_plan import (
    build_band_collective_plan_from_reshard as engine_build_band_collective_plan_from_reshard,
)
from mindie_agent.sim.prediction.collectives.band_plan import (
    publish_evaluated_transport_receipt as engine_publish_evaluated_transport_receipt,
)
from mindie_agent.sim.prediction.collectives.directed_obligations import (
    project_directed_transport_obligations_logical as engine_project_directed_transport_obligations,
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
from mindie_agent.sim.prediction.engine import Engine, Event, Resource
from mindie_agent.sim.prediction.evaluation import (
    ACTIVE_PRIMITIVE_TABLE,
    EvaluationContext,
    ExecutionProgramSelection,
    ReportValue,
    context_for,
)
from mindie_agent.sim.prediction.evaluation import (
    check_active_deadline as engine_check_active_deadline,
)
from mindie_agent.sim.prediction.evaluation import (
    overlay_implementation_programs as engine_overlay_implementation_programs,
)
from mindie_agent.sim.prediction.execution.dispatch import (
    _IterationLowerer,
    _Lower,
)
from mindie_agent.sim.prediction.execution.dispatch import (
    cohorts as engine_resolve_cohorts,
)
from mindie_agent.sim.prediction.execution.layer_runs import (
    body_layer_key_logical as engine_body_layer_key,
)
from mindie_agent.sim.prediction.execution.layer_runs import (
    discover_layer_cohorts as engine_discover_layer_cohorts,
)
from mindie_agent.sim.prediction.execution.layer_runs import (
    execute_native_cohort_graph_logical as engine_replay_native_cohort,
)
from mindie_agent.sim.prediction.execution.layer_runs import (
    is_diff_node_safe_to_price_isolated_logical as engine_can_price_isolated,
)
from mindie_agent.sim.prediction.execution.layer_runs import (
    is_target_body_node_logical as engine_is_target_body_op,
)
from mindie_agent.sim.prediction.execution.operator_replay import (
    operator_costs as engine_replay_operator_costs,
)
from mindie_agent.sim.prediction.execution.weight_prefetch import (
    PrefetchDecision as engine_PrefetchDecision,
)
from mindie_agent.sim.prediction.execution.weight_prefetch import (
    residency_peak as engine_residency_peak,
)
from mindie_agent.sim.prediction.fusion.bridge import (
    HardwareProfile as engine_HardwareProfile,
)
from mindie_agent.sim.prediction.fusion.bridge import (
    LogicalPrefetchPlan as engine_LogicalPrefetchPlan,
)
from mindie_agent.sim.prediction.fusion.bridge import (
    add_prefetch_logical as engine_add_prefetch_logical,
)
from mindie_agent.sim.prediction.fusion.control_rewrite import (
    apply_incoming_controls_logical as engine_apply_incoming_controls_logical,
)
from mindie_agent.sim.prediction.fusion.pool import (
    PrefetchPoolProgram as engine_PrefetchPoolProgram,
)
from mindie_agent.sim.prediction.fusion.pool import (
    ReplayProgramBook as engine_ReplayProgramBook,
)
from mindie_agent.sim.prediction.fusion.pool import (
    units_for_pool as engine_units_for_pool,
)
from mindie_agent.sim.prediction.graph_analysis import (
    graph_costs as engine_evaluate_graph_costs,
)
from mindie_agent.sim.prediction.mechanism import OperatorPlan as engine_OperatorPlan
from mindie_agent.sim.prediction.mechanism import PlannedRecipe as engine_PlannedRecipe
from mindie_agent.sim.prediction.network.capacity_window import (
    _vram_max_sequences_per_dp as engine_vram_max_sequences_per_dp,
)
from mindie_agent.sim.prediction.network.capacity_window import (
    capacity_window as engine_capacity_window,
)
from mindie_agent.sim.prediction.network.peaks import (
    occurrence_transport_bound_ms as engine_occurrence_transport_bound_ms,
)
from mindie_agent.sim.prediction.network.peaks import (
    required_speculative_tokens as engine_resolve_speculative_tokens,
)
from mindie_agent.sim.prediction.network.peaks import (
    step_transport_bound_ms as engine_step_transport_bound_ms,
)
from mindie_agent.sim.prediction.network.sla import (
    DEFAULT_SLA_SCENARIOS as engine_DEFAULT_SLA_SCENARIOS,
)
from mindie_agent.sim.prediction.network.sla import (
    SlaSizingOptions,
    SlaSizingReport,
)
from mindie_agent.sim.prediction.network.sla import (
    _cohort_hw_signature as engine_cohort_hardware_signature,
)
from mindie_agent.sim.prediction.network.sla import (
    _distinct_eval_cohorts as engine_distinct_eval_cohorts,
)
from mindie_agent.sim.prediction.network.sla import (
    solve_sla_sizing as engine_solve_sla_sizing,
)
from mindie_agent.sim.prediction.network.unmodeled_gate import (
    assert_timing_supported as engine_assert_timing_supported,
)
from mindie_agent.sim.prediction.operator_analysis import (
    implicit_analysis_views,
    register_replica_lowerer,
)
from mindie_agent.sim.prediction.operator_analysis import (
    physical_id as engine_physical_id,
)
from mindie_agent.sim.prediction.operator_analysis import (
    target_graphs as engine_lower_target_graphs,
)
from mindie_agent.sim.prediction.program.binding import Recipe
from mindie_agent.sim.prediction.program.physical_key import (
    physical_key as engine_physical_key,
)
from mindie_agent.sim.prediction.program.primitives import (
    PrimitiveStore as engine_PrimitiveStore,
)
from mindie_agent.sim.prediction.projections import (
    _representation as engine_projection_representation,
)
from mindie_agent.sim.prediction.results import _TransportValue, resolve_operator_kernel_binding
from mindie_agent.sim.prediction.results import (
    resolve_operator_kernel_binding as engine_resolve_operator_kernel_binding,
)
from mindie_agent.sim.prediction.rewrite import RewritePipeline, RewriteRule, RewrittenStep
from mindie_agent.sim.prediction.runtime.host_submission import (
    StarsDescriptorQueue,
    SubmissionPolicy,
    framework_dispatch_proxy_ms,
)
from mindie_agent.sim.prediction.runtime.leaf_lowering import (
    LeafResourceBinding,
    LoweredLeafProgram,
    NativePeerBinder,
    lower_leaf_program,
)
from mindie_agent.sim.prediction.runtime.memory_physics import HbmBusSpec
from mindie_agent.sim.prediction.semantic_regions import (
    build_semantic_regions_logical as engine_build_semantic_regions_logical,
)
from mindie_agent.sim.prediction.sharding.context_parallel import lower_channel_allreduce
from mindie_agent.sim.prediction.sharding.local_tp import (
    _effective_factor_logical,
    _role_logical,
    local_projection_policy,
    lower_local_projection_tp_cohort_logical,
    vocab_tp_width,
)
from mindie_agent.sim.prediction.sharding.local_tp import (
    local_tp_spans_dp as engine_local_tp_spans_dp,
)
from mindie_agent.sim.prediction.sharding.local_tp import (
    validate_local_projection_tp as engine_validate_local_projection_tp,
)
from mindie_agent.sim.prediction.sharding.ports_projection import (
    project_rank_reshard_actions_logical as engine_project_rank_reshard_actions,
)
from mindie_agent.sim.prediction.sharding.sequence_parallel import lower_pipeline_selections
from mindie_agent.sim.prediction.spine import (
    PreparedStep as engine_PreparedStep,
)
from mindie_agent.sim.prediction.spine import _extract_prepared_semantic_regions, default_spine
from mindie_agent.sim.prediction.spine import (
    _wave_breakdown_from_report as engine_wave_breakdown_from_report,
)
from mindie_agent.sim.prediction.spine import (
    _work_items as engine_operator_work_items,
)
from mindie_agent.sim.prediction.spine import (
    clear_evaluation_memos as engine_clear_evaluation_memos,
)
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
from mindie_agent.sim.prediction.structure import normalize_case
from mindie_agent.sim.prediction.structure import (
    parse_case as engine_parse_case,
)
from mindie_agent.sim.prediction.structure_types import (
    consume_target_declaration as engine_consume_target_declaration,
)
from mindie_agent.sim.prediction.superkernel_fusion import apply_superkernel_scope_fusion
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.prediction.transforms import (
    apply_resource_fusion_logical,
)
from mindie_agent.sim.primitives.loader import bind_stars_primitive_table
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.resolve.deployment import Deployment, read_case_contract
from mindie_agent.sim.resolve.stack_rules import DEFAULT_STACK_ID
from mindie_agent.sim.schema.abi import AbiQueryKey
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_codec import (
    FrozenJsonMapping,
    FrozenJsonValue,
)
from mindie_agent.sim.schema.json_wire import (
    encode_json,
    project_json,
)
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import CacheRegionFormatSpec, LayerSequence
from mindie_agent.sim.schema.operators import (
    KernelBinding,
    operator_choice,
)
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.parallel import ReshardAction
from mindie_agent.sim.schema.physical_mechanisms import MAIN_STREAM
from mindie_agent.sim.schema.runtime_contracts import (
    Case,
    DiffusionRequestedOptions,
    FeatureTrackReportSpec,
    SingleSpineContractReceipt,
    SpineRequestedOptions,
    reject_diagnostic_case,
)
from mindie_agent.sim.schema.scenario_contracts import ExecutionStage, ScenarioContract
from mindie_agent.sim.schema.stack_contracts import (
    AdmissionDecision,
    ManifestBinding,
    RuntimeQuantPlan,
    StackLoweringPlan,
    StackValue,
    compute_model_checkpoint_fingerprint,
    evaluate_five_tuple_admission,
    load_five_tuple_ledger,
    stack_runtime_policy,
)
from mindie_agent.sim.schema.step import (
    NS_PER_MS,
    FusedPipelineDescriptor,
    LayerCohortPlan,
    LoweringRequest,
    OpOccurrence,
    OriginStepEvaluation,
    OriginStepRow,
    ResolvedBase,
    StepRequest,
    Tier,
    WorkItem,
    WorkUnit,
    coerce_stream,
    resolve_arch_family_tag,
)
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

from ..prediction.operators.mc2.leaf import native_mc2_quant_mode
from .abi_resolver import (
    AbiCompileKey,
    SourceLogicalAbi,
    _release,
    load_cann_abi_snapshot,
)
from .abi_resolver import (
    DefaultAbiCapabilityResolver as DefaultAbiCapabilityResolver,
)
from .evaluator import (
    _EMPTY_CAPTURE,
    CaptureGroup,
    L2ReadTemplates,
    PeriodicLeafLowering,
    ReplayKey,
    TransportShapeMemo,
    _AccelStatusObserver,
    _admit_output_ports,
    _bind_fabric,
    _bind_l2_reads,
    _capture_group,
    _capture_occurrences,
    _cohort_engine,
    _cold_read_floor,
    _companion_logical_node,
    _cube_service_hardware,
    _directed_cuts,
    _dispatch_terms,
    _event_producers,
    _graph_task_updates,
    _iter_rank_logical_nodes,
    _l1_backend_overheads,
    _l2_residency_view,
    _node_wire_bytes,
    _ns,
    _op_capture_declarations,
    _port_backing,
    _RankSource,
    _reject_diagnostic_input,
    _replica_replay_sources,
    _resource,
    _SerialL2WaveLimit,
    _stream_completion_dependencies,
    _SubmittedIteration,
    _typed_dependencies,
    _typed_engine_spec,
    _uses_serial_prefill_residency,
    _validate_plan_admission,
    _validate_receipt_plan,
    _with_launch_floor,
    evaluate_recorded_plan,
    event_time,
    lower_physical_kernel,
    map_leaf_stages,
    physical_request_views,
    replay_declarations,
    replay_primitive_table,
    replay_resident_phases,
    submit_iteration_plan,
)
from .evaluator import evaluate_physical_plan as evaluate_physical_plan
from .feature_resolver import FeatureMechanismResolver, FeatureRequestOptions
from .graph_rewrite import (
    _NIGHTLY_MOE_NORM_FAMILIES,
    _NIGHTLY_SK_DAV_BY_ARCH,
    _P253_STACK_REVISIONS,
    apply_release_track_isolation_logical,
    bind_capture_regions_logical,
    expand_source_calls_logical,
    rewritten_control_edges,
)
from .graph_rewrite import rewritten_control_metadata as engine_rewritten_control_metadata
from .hardware_env import resolve_hardware_env, resolve_runtime_env_semantics
from .leaf_registry import DefaultLeafFamilyRegistry
from .lowering import (
    PlanAbiResolver,
    companion_parent_id,
    compile_logical_program,
    logical_program_nodes,
    seal_execution,
    seal_request_view,
)
from .quant_resolver import resolve_cache_state_abi, resolve_checkpoint_weight_quant
from .roofline import US_PER_MS, fixpipe_rate

DeploymentRole = Literal["colocated", "pd_prefill", "pd_decode"]
_ServingLowerer: TypeAlias = _Lower | _IterationLowerer


class _ProgramCompilerHook(Protocol):
    def __call__(
        self,
        spine: CanonicalOriginSpine,
        request: StepRequest,
        environment: ResolvedStepEnvironment,
        deployment: Deployment,
        *,
        boundary: _SourceBoundary | None = None,
        iterations: tuple[tuple[int, IterationPlan], ...] = (),
    ) -> tuple[VerifiedLogicalProgram, Mapping[int, tuple[RequestView, ...]]]: ...


@dataclass(slots=True)
class _RegisteredStepHooks:
    compile_program: _ProgramCompilerHook | None = None
    serving_lowerer: _ServingLowerer | None = None


_REGISTERED_STEP_HOOKS = _RegisteredStepHooks()


@dataclass(frozen=True, slots=True)
class ResolvedStepEnvironment:
    hardware: ResolvedHardwareEnv
    checkpoint_quant: ResolvedCheckpointQuant
    stack_policy: StackBindingPolicy
    abi_snapshot: CannAbiSnapshot
    stack_state: SealedStackState
    execution_stage: Slot[ExecutionStage]
    scenario_digest: str
    quant_plan_digest: str
    lowering_plan_digest: str
    feature_plan: ResolvedFeaturePlan
    requested_essence: Override[EngineFeatureEssenceIR] = Override()
    qwen4_exp_length_sync: Slot[Qwen4ExpLengthSyncPlan] = EMPTY_SLOT
    cache_state_abis: tuple[CacheStateABI, ...] = ()
    runtime_quant_plan: Slot[RuntimeQuantPlan] = EMPTY_SLOT


class _CompileAbiResolver:
    """Reuse identical ABI bindings across replicas and layers of one physical plan."""

    def __init__(self, resolver: DefaultAbiCapabilityResolver) -> None:
        self._resolver = resolver
        self._bindings: dict[tuple[AbiCompileKey, str, Slot[AbiQueryKey]], ResolvedAbiCapability] = {}

    def resolve_abi(
        self, *, logical_op: LogicalOpNode, hw: ResolvedHardwareEnv, cann_abi_snapshot: CannAbiSnapshot,
        stack_policy: StackBindingPolicy, quant_binding: LayerQuantBinding, requested_layout: str,
        feature_plan: Slot[ResolvedFeaturePlan] = NO_FEATURE_PLAN, abi_query: Slot[AbiQueryKey] = EMPTY_SLOT,
        manifest_bindings: tuple[ManifestBinding, ...] = (),
    ) -> ResolvedAbiCapability:
        if logical_op.semantic_kind == "pp_p2p" and (
            logical_op.sharding.collective == Slot.of("recv")
            or (
                logical_op.execution.transport.present
                and logical_op.execution.transport.value.collective.present
                and logical_op.execution.transport.value.collective.value.collective_op == Slot.of("recv")
            )
        ):
            return ResolvedAbiCapability(
                "hcom_receive_", "HcclRecv", True, Slot(), "hccl", "auto_default", Slot(),
                upstream_source_ref="cann/hccl/send_recv",
            )
        key_op = logical_op
        if key_op.logical_attrs.source_views and any(sv.producer.present for sv in key_op.logical_attrs.source_views):
            norm_views = tuple(replace(sv, producer=EMPTY_SLOT) if sv.producer.present else sv for sv in key_op.logical_attrs.source_views)
            key_op = replace(key_op, logical_attrs=replace(key_op.logical_attrs, source_views=norm_views))
        key = (self._resolver.compile_key(key_op, quant_binding, stack_policy, feature_plan), requested_layout, abi_query)
        if (binding := self._bindings.get(key)) is None:
            if logical_op.execution.moe.ffn_role == Slot.of("route_normalize") and abi_query.present:
                query = abi_query.value
                (output,) = query.outputs
                scores = replace(output, role="x1", quant_mode="none")
                division = DEFAULT_ABI_REGISTRY.resolve(name="RealDiv")
                if division is None:
                    raise ModelingError("route_normalize_division_signature_unavailable")
                logical_op = replace(logical_op, semantic_kind="elementwise")
                abi_query = Slot.of(replace(query, abi_id=division.abi_id, operands=(scores, replace(scores, role="x2", shape=(*scores.shape[:-1], 1))), outputs=(replace(output, role="y"),)))
            binding = self._bindings[key] = self._resolver.resolve_abi(
                logical_op=logical_op, hw=hw, cann_abi_snapshot=cann_abi_snapshot, stack_policy=stack_policy,
                quant_binding=quant_binding, requested_layout=requested_layout, feature_plan=feature_plan,
                abi_query=abi_query, manifest_bindings=manifest_bindings,
            )
        return binding


class _IterationAbiResolver(DefaultAbiCapabilityResolver):
    """Bind serving graph ports that represent scheduler boundaries or aliases."""

    def resolve_abi(
        self, *, logical_op: LogicalOpNode, hw: ResolvedHardwareEnv, cann_abi_snapshot: CannAbiSnapshot,
        stack_policy: StackBindingPolicy, quant_binding: LayerQuantBinding, requested_layout: str,
        feature_plan: Slot[ResolvedFeaturePlan] = NO_FEATURE_PLAN, abi_query: Slot[AbiQueryKey] = EMPTY_SLOT,
        manifest_bindings: tuple[ManifestBinding, ...] = (),
    ) -> ResolvedAbiCapability:
        query, attrs = (abi_query.value if abi_query.present else None), logical_op.logical_attrs
        if logical_op.semantic_kind == "pp_p2p" and attrs.destination_stage.present:
            is_recv = logical_op.sharding.collective == Slot.of("recv") or (
                logical_op.execution.transport.present
                and logical_op.execution.transport.value.collective.present
                and logical_op.execution.transport.value.collective.value.collective_op == Slot.of("recv")
            )
            if is_recv:
                return ResolvedAbiCapability("hcom_receive_", "HcclRecv", True, Slot(), "hccl", "auto_default", Slot(), upstream_source_ref="cann/hccl/send_recv")
            return ResolvedAbiCapability("hcom_send_", "HcclSend", True, Slot(), "hccl", "auto_default", Slot(), upstream_source_ref="cann/hccl/send_recv")
        if logical_op.semantic_kind == "moe_gating_topk" and query is not None and tuple(p.role for p in query.outputs) == ("output", "weights", "ids"):
            scores, weights, indices = query.outputs
            shape = (*weights.shape[:-1], query.top_k)
            if feature_plan.present and feature_plan.value.moe.force_eplb_mode != "off" and len(query.operands) == 1 and query.operands[0].role == "output":
                logits, = query.operands
                query = replace(query, operands=(replace(logits, role="x", quant_mode="dense"),), outputs=(replace(weights, role="y", shape=shape), replace(indices, role="expert_idx", shape=shape), replace(scores, role="out", dtype="fp32", shape=logits.shape)))
            else:
                query = replace(query, outputs=(replace(weights, shape=shape), replace(indices, shape=shape)))
        if (rows := attrs.iteration_attention_join_rows.value_or(0)) and query is not None:
            activation, *other = query.operands
            if activation.role == "x1" and query.outputs[0].shape[0] == rows:
                query = replace(query, operands=(replace(activation, shape=(rows, *activation.shape[1:])), *other))
        return super().resolve_abi(
            logical_op=logical_op, hw=hw, cann_abi_snapshot=cann_abi_snapshot, stack_policy=stack_policy,
            quant_binding=quant_binding, requested_layout=requested_layout, feature_plan=feature_plan,
            abi_query=Slot.of(query) if query is not None else Slot(), manifest_bindings=manifest_bindings,
        )


_POST_GRAPH_EAGER_FAMILIES = frozenset({"logits", "sampling", "acceptance"})
_POST_GRAPH_EAGER_ABIS = frozenset({"_prepare_commit_plan_kernel", "_commit_gdn_state_kernel", "_commit_gdn_state_grouped_kernel", "hcom_send_", "sendAicpuKernel", "hcom_receive_", "receiveAicpuKernel"})
_ENGRAM_STAGING_FAMILIES = frozenset({"engram_ids", "engram_query", "engram_rh2d"})
_ENGRAM_STAGING_ABIS = frozenset({"_engram_req_index_kernel", "_hash_ids_kernel", "_engram_host_uva_gather_dequant_kernel"})
_LOCAL_TP_PAD_SYMBOL = SymbolName("PadV3")


def _supports_multimodal_inputs(model: ModelSpec) -> bool:
    facts = dict(model.catalog_facts)
    archs = facts.get("architectures")
    return model.vision.present or facts.get("vision_declared") is True or (
        isinstance(archs, (list, tuple)) and any(isinstance(n, str) and n.endswith("ForConditionalGeneration") for n in archs)
    )


def _is_eager_capture_boundary(
    kernel: PhysicalKernelOp, op: LogicalOpNode | None, *,
    mm_inputs: bool, eager_final_norm: bool, engram_host_eager: bool,
) -> bool:
    abi_id = kernel.abi_binding.abi_id
    if op is not None and op.execution.recurrent.state_contract.text_or("") in {"commit_plan", "conv_compact", "commit"}:
        return True
    if abi_id in _POST_GRAPH_EAGER_ABIS:
        return True
    if kernel.family == "aicpu_comm" or abi_id == "_lookup":
        return False
    if engram_host_eager and abi_id in _ENGRAM_STAGING_ABIS:
        return True
    if op is None:
        return False
    low = op.execution.lowering
    family = low.semantic_family.value.value if low.semantic_family.present else op.semantic_kind
    layer, capture = op.layer_idx, fr.node_capture(op)
    if engram_host_eager and family in _ENGRAM_STAGING_FAMILIES:
        return True
    if kernel.family == "cast" or capture.producer_scope == "draft" or layer >= 0:
        return False
    if (
        op.semantic_kind == "tensor_materialization"
        and low.native_kind == Slot.of(_LOCAL_TP_PAD_SYMBOL)
        and op.logical_attrs.elements.present
    ):
        return False
    lr_txt = low.linear_role.value.value if low.linear_role.present else ""
    pr_txt = op.logical_attrs.projection_role.value.value if op.logical_attrs.projection_role.present else ""
    ga_txt = op.sharding.group_axis.value.value if op.sharding.group_axis.present else ""
    out_dt = op.logical_outputs[0].dtype if op.logical_outputs else None
    is_logits_comm = (
        lr_txt == "logits"
        or pr_txt == "logits"
        or op.published_call_output_port == Slot.of("logits")
        or (
            ga_txt == "local_tp"
            and (
                (op.semantic_kind == "allgather" and out_dt is not None and out_dt != DTypeCode.INT32)
                or (op.semantic_kind == "alltoall" and op.sharding.local_tp_applied.value_or(False))
            )
        )
    )
    is_embed_pre = (
        family == "embedding"
        or op.execution.token_work.embedding_role == Slot.of("vocab")
        or op.execution.pointwise.vocab_mask.value_or(False)
        or (op.semantic_kind == "allreduce" and ga_txt == "tp")
        or (
            ga_txt == "local_tp"
            and (
                (op.semantic_kind == "allgather" and out_dt == DTypeCode.INT32)
                or op.semantic_kind == "reduce_scatter"
            )
        )
    )
    return (
        family in _POST_GRAPH_EAGER_FAMILIES
        or (
            op.role != "draft"
            and (
                family == "tensor_select"
                or is_logits_comm
                or (eager_final_norm and not op.execution.pointwise.hc_mult.present and op.semantic_kind in {"rmsnorm", "add_rmsnorm"})
                or (mm_inputs and is_embed_pre)
            )
        )
    )


def _capture_parent_id(op: PhysicalKernelOp) -> str:
    parent_id = companion_parent_id(op)
    op_id = op.occurrence_key[-1]
    if parent_id != op_id:
        return parent_id
    if len(op.source_logical_ids) == 1:
        return op.source_logical_ids[0]
    return op_id


def _attach_companion_capture_declarations(
    declarations: dict[ReplayKey, PhysicalCaptureDeclaration], kernels_by_rank: tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...],
) -> set[ReplayKey]:
    keys: set[ReplayKey] = set()
    for _, ops in kernels_by_rank:
        for op in ops:
            replica, _, _, op_id = op.occurrence_key
            keys.add((replica, op_id))
            if (replica, op_id) in declarations:
                continue
            if (parent_id := _capture_parent_id(op)) != op_id and (parent := declarations.get((replica, parent_id))) is not None:
                declarations[replica, op_id] = replace(parent, requires_mutable_task_update=EMPTY_SLOT, requires_d2h_sync=EMPTY_SLOT, host_sync=EMPTY_SLOT)
    return keys


def _logical_capture_declarations(
    nodes_by_rank: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...],
    kernels_by_rank: tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...],
) -> tuple[tuple[ReplayKey, PhysicalCaptureDeclaration], ...]:
    declarations = _op_capture_declarations(nodes_by_rank)
    _attach_companion_capture_declarations(declarations, kernels_by_rank)
    return tuple(sorted(declarations.items()))


_SEND_ROW_CEIL_EPS = 1e-12


def _normalize_directed_cut_node(node: LogicalOpNode) -> LogicalOpNode:
    outs = node.logical_outputs
    if not (outs and outs[0].shape):
        return node
    out0 = outs[0]
    send_rows, send_dtype = 0, out0.dtype
    if node.semantic_kind in {"alltoall", "alltoallv"} and node.ports.output_layout.present and node.execution.token_work.source_rows.present:
        send_rows = ceil(node.execution.token_work.source_rows.value - _SEND_ROW_CEIL_EPS)
    elif node.semantic_kind == "mc2_protocol" and node.execution.transport.present and node.execution.transport.value.mc2_phase.present:
        mp = node.execution.transport.value.mc2_phase.value
        if mp.kind == Slot.of("dispatch"):
            if node.execution.moe.moe_transport_kind == Slot.of("arch22_mc2_v2") and mp.source_tokens.present:
                send_rows = ceil(mp.source_tokens.value - _SEND_ROW_CEIL_EPS)
            elif node.execution.token_work.source_rows.present:
                send_rows = ceil(node.execution.token_work.source_rows.value - _SEND_ROW_CEIL_EPS)
            if dt_txt := mp.input_dtype.text_or("") or mp.dtype.text_or(""):
                send_dtype = parse_dtype_code(dt_txt)
    eff_shape = (send_rows, *out0.shape[1:]) if send_rows > 0 else out0.shape
    if eff_shape == out0.shape and send_dtype == out0.dtype:
        return node
    send_bytes = int(round(prod(eff_shape) * dtype_bytes(send_dtype.value)))
    return replace(node, logical_outputs=(replace(out0, shape=eff_shape, dtype=send_dtype, logical_bytes=send_bytes), *outs[1:]))


def _physical_replay_bindings(
    case: Case, executable: _RankSource, kernels_by_rank: tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...],
    declarations: dict[ReplayKey, PhysicalCaptureDeclaration],
) -> tuple[tuple[tuple[ReplayKey, PhysicalCaptureDeclaration], ...], tuple[tuple[ReplayKey, float], ...]]:
    keys = _attach_companion_capture_declarations(declarations, kernels_by_rank)
    topo = Slot.of(Topology(case.machine, case.runtime.parallel))
    cuts_in = tuple((r, tuple(_normalize_directed_cut_node(n) for n in ns)) for r, ns in _iter_rank_logical_nodes(executable))
    return tuple(sorted(declarations.items())), tuple(sorted(_directed_cuts(topo, cuts_in, keys).items()))


def _empty_request_views() -> Mapping[int, tuple[RequestView, ...]]:
    return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class ResolvedInvocation:
    """Explicit single-graph source program and lowering inputs for one invocation."""

    program: VerifiedLogicalProgram
    base: ResolvedBase
    environment: ResolvedStepEnvironment
    resolved_deployment_sha256: str
    request: StepRequest
    request_views: Mapping[int, tuple[RequestView, ...]] = field(default_factory=_empty_request_views)

    @property
    def logical_graph(self) -> LogicalModelGraph:
        return self.program.graph


@dataclass(frozen=True, slots=True)
class CompiledInvocation:
    physical_plan: PhysicalKernelPlan
    case: Case
    logical_nodes: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...] = ()


_SourceBoundary: TypeAlias = StepBoundary | FullComponentStepBoundary | LayerSliceBoundary | SyntheticMicroGraphBoundary


def _bind_iteration_nodes_logical(nodes: tuple[LogicalOpNode, ...], views: tuple[RequestView, ...]) -> tuple[LogicalOpNode, ...]:
    """Resolve sampling/commit aliases and request-local attention geometry in pure SSA."""
    phases = {view.request_id: view.phase for view in views}
    out_specs = {n.op_id: n.logical_outputs for n in nodes}
    aliases: dict[str, tuple[str, ...]] = {}
    publications: dict[str, PortName] = {}
    bound: list[LogicalOpNode] = []
    for node in nodes:
        data = tuple(dict.fromkeys((p for d in node.data_deps for a in (aliases.get(d),) for p in ((d,) if a is None else a)), True))
        ctrl = tuple(dict.fromkeys((p for d in node.control_deps for a in (aliases.get(d),) for p in ((d,) if a is None else a)), True))
        if node.semantic_kind in {"sampling", "token_commit"}:
            aliases[node.op_id] = data
            port = node.ports.published_call_output.value if node.ports.published_call_output.present else (PortName(node.published_call_output_port.value) if node.published_call_output_port.present else None)
            if port is not None:
                publications.update((producer, port) for producer in data)
            continue
        ports, edges = node.ports, node.ports.control_edges
        if edges.present and any(edge.predecessor.value in aliases for edge in edges.value):
            ports = replace(ports, control_edges=Slot.of(rewritten_control_edges(edges.value, aliases)))
        role = node.role
        if node.semantic_kind in {"attention", "gqa", "mla"} and role == "mixed":
            req_phases = {phases[req] for req in node.requests if req in phases}
            if len(req_phases) == 1 and (single := next(iter(req_phases))) in {"prefill", "decode"}:
                role = "prefill" if single == "prefill" else "decode"
        l_inputs, prods = node.logical_inputs, node.input_producers
        if any(p in aliases for _, p, _ in prods):
            in_list, p_list = list(l_inputs), []
            for i, p, pn in prods:
                tgt = aliases[p][0] if p in aliases and aliases[p] else p
                if tgt != p and (outs := out_specs.get(tgt)):
                    spec = next((s for s in outs if s.name == pn), outs[0])
                    if 0 <= i < len(in_list):
                        in_list[i] = spec
                    p_list.append((i, tgt, spec.name))
                else:
                    p_list.append((i, tgt, pn))
            l_inputs, prods = tuple(in_list), tuple(p_list)
        if data != node.data_deps or ctrl != node.control_deps or ports is not node.ports or role != node.role or prods != node.input_producers or l_inputs != node.logical_inputs:
            node = replace(node, logical_inputs=l_inputs, data_deps=data, control_deps=ctrl, ports=ports, role=role, input_producers=prods)
        bound.append(node)
    if not publications:
        return tuple(bound)
    return tuple(
        replace(n, published_call_output_port=Slot.of(publications[n.op_id].value), ports=replace(n.ports, published_call_output=Slot.of(publications[n.op_id])))
        if n.op_id in publications else n for n in bound
    )


def _strip_expert_rank_contracts(sharding: OpShardingContract, execution: OpExecutionContract) -> tuple[OpShardingContract, OpExecutionContract]:
    moe, lowering = execution.moe, execution.lowering
    if sharding.ep_rank.present:
        sharding = replace(sharding, ep_rank=EMPTY_SLOT)
    if moe.assignment_ledger.present and moe.assignment_ledger.value.basis == "source_force_eplb_masked_integer_counts":
        lowering = replace(lowering, matrix_group_rows=tuple(int(rows > 0) for rows in lowering.matrix_group_rows))
        moe = replace(moe, assignment_ledger=EMPTY_SLOT)
    if moe.routing_price_owner.present:
        moe = replace(moe, routing_price_owner=EMPTY_SLOT)
    return sharding, (replace(execution, moe=moe, lowering=lowering) if moe is not execution.moe or lowering is not execution.lowering else execution)


def _logical_expert_nodes_logical(nodes: tuple[LogicalOpNode, ...]) -> tuple[LogicalOpNode, ...]:
    """Keep expert bank activity in the logical graph and bind exact rows in the physical plan."""
    return tuple(
        node if node.semantic_kind != "grouped_gemm" or node.execution.fusion.fusion_role.present
        else (replace(node, sharding=sh, execution=ex) if sh is not node.sharding or ex is not node.execution else node)
        for node in nodes for sh, ex in (_strip_expert_rank_contracts(node.sharding, node.execution),)
    )


def _assemble_source_attention(graph: LogicalModelGraph) -> LogicalModelGraph:
    """Validate canonical source attention kinds directly on ``LogicalModelGraph``."""
    if graph.parallel.dcp <= 1:
        for rank, nodes in graph.nodes_by_rank:
            for node in nodes:
                if node.semantic_kind == "dcp":
                    raise ModelingError(f"dcp_attention_requires_parallel_group:{rank}:{node.op_id}")
    return graph


def resolve_invocation(case: Case, request: StepRequest, boundary: _SourceBoundary | None = None) -> ResolvedInvocation:
    """Resolve the request, source ledger and lowering inputs before solving."""
    return CanonicalOriginSpine(case).resolve_invocation(request, boundary=boundary)


_ServiceKey = tuple[Hashable, ...]
_ServiceTimes = dict[tuple[int, str], dict[_ServiceKey, float]]
_SerialOccurrence = tuple[int, float, float]


def _serial_service_key(leaf: LoweredLeafProgram) -> _ServiceKey:
    source = leaf.source
    return (
        source.execution_kind, source.stages, source.sync_edges, source.branches, source.tile_waves,
        source.stream_overlap, source.floor, source.hbm_bus_policy, source.use_c11_wave_accel,
        source.memory_delta, source.total_work, source.useful_flops, leaf.buses, leaf.dispatch_ms,
    )


def _replay_serial_services(
    hw: ResolvedHardwareEnv, by_key: Mapping[ReplayKey, PhysicalKernelOp], service_leaves: Mapping[ReplayKey, LoweredLeafProgram], ranks: Mapping[ReplayKey, int], resources: Mapping[str, Resource], cohorts: LayerCohortPlan, declarations: Mapping[ReplayKey, PhysicalCaptureDeclaration], cuts: Mapping[ReplayKey, float], primitive_table: Slot[PrimitiveTable],
    service_times: Slot[_ServiceTimes] = EMPTY_SLOT,
) -> Slot[tuple[dict[ReplayKey, _SerialOccurrence], dict[int, float]]]:
    """Admit L2 exactly, then time each distinct lowered service on its own device stream."""
    envelope = hw.dispatch_envelope
    if (hw.microarch.present and hw.microarch.value.l2_effective_fraction and hw.microarch.value.l2_bytes):
        residency = Slot.of(_l2_residency_view(hw, ranks.values(), primitive_table))
    else:
        residency = EMPTY_SLOT
    input_users = Counter(
        _port_backing(op, port) for op in by_key.values() for port in op.input_ports
        if port.producer_op_id and port.producer_port_name and not port.onchip_ub_resident
    )
    versions: dict[tuple[int, str], int] = {}
    l2_templates: L2ReadTemplates = {}
    templates: dict[int, tuple[int, LoweredLeafProgram]] = {}
    occurrences: dict[ReplayKey, _SerialOccurrence] = {}
    services: dict[tuple[int, int, int, float], list[tuple[_ServiceKey, int]]] = {}
    service_identities: dict[tuple[int, Slot[int], int, int, float], int] = {}
    wait_delays: dict[tuple[int, Slot[int], int, int, float], float] = {}
    positions: Counter[tuple[int, Slot[int]]] = Counter()
    cold_read_ms = _cold_read_floor(hw, primitive_table)
    for key, op in by_key.items():
        leaf = service_leaves[key]
        try:
            source = _bind_l2_reads(op, leaf.source, hw, residency, input_users, l2_templates, versions)
        except _SerialL2WaveLimit:
            return EMPTY_SLOT
        if residency.present and source.hbm_bus_policy != "l2_bypass":
            _admit_output_ports(op, hw, residency.value, input_users, source, versions)
        layer = declarations.get(key, _EMPTY_CAPTURE).layer
        die = ranks[key]
        cohort = cohorts.cohort_by_layer.get(layer.value) if layer.present else None
        cohort_slot = Slot.of(cohort) if cohort is not None else EMPTY_SLOT
        slot = positions[die, layer]
        positions[die, layer] += 1
        cut_us = cuts.get(key, 0.0)
        identity = die, cohort_slot, id(leaf), id(source), cut_us
        if identity not in service_identities:
            if source is not leaf.source:
                leaf = lower_leaf_program(source.bind_vector_service(dict(hw.vector_peaks_tflops)), hw)
                leaf = replace(leaf, source=source)
            overlap = source.stream_overlap
            wait_delays[identity] = leaf.stream_event_ms if overlap.wait_events else 0.0
            source = replace(source, stream_overlap=replace(overlap, wait_events=(), signal_events=()))
            leaf = replace(leaf, source=_with_launch_floor(
                source, envelope, cold_read_ms, primitive_table=primitive_table,
            ))
            if cohort is None:
                sample = len(templates)
            else:
                geometry = _serial_service_key(leaf)
                variants = services.setdefault((die, cohort, slot, cut_us), [])
                matched = next((index for previous, index in variants if previous == geometry), None)
                sample = len(templates) if matched is None else matched
                if matched is None:
                    variants.append((geometry, sample))
            service_identities[identity] = sample
            templates.setdefault(sample, (die, leaf))
        occurrences[key] = service_identities[identity], cut_us, wait_delays[identity]

    if len(templates) == len(by_key):
        return EMPTY_SLOT
    durations: dict[int, float] = {}
    pending: dict[int, tuple[int, LoweredLeafProgram]] = {}
    for service_id, (die, leaf) in templates.items():
        if not service_times.present:
            pending[service_id] = die, leaf
            continue
        cached = service_times.value.setdefault((die, leaf.source.family), {})
        geometry = _serial_service_key(leaf)
        if geometry in cached:
            durations[service_id] = cached[geometry]
        else:
            pending[service_id] = die, leaf
    if not pending:
        return Slot.of((occurrences, durations))
    engine, _, views = _cohort_engine(hw, service_leaves, ranks, resources)
    samples: dict[int, tuple[Event, Event]] = {}
    tails: dict[int, Event] = {}
    try:
        for service_id, (die, leaf) in pending.items():
            name = f"cohort_service:{service_id}"
            previous = tails.get(die)
            start = engine.submit(name, after=() if previous is None else (previous,))
            view = views[die]
            bound = leaf.bind_rank(LeafResourceBinding(view.resources, view.resource_names, view.pool_names))
            done = bound.start(engine, name, start, owner=name, stream_events={})
            samples[service_id] = start, done
            tails[die] = done
        engine_check_active_deadline()
        engine.advance()
        allocated: Mapping[str, float] = engine.allocated
        if any(allocated.values()):
            return EMPTY_SLOT
    finally:
        engine.close()

    for service_id, (start, done) in samples.items():
        duration = durations[service_id] = event_time(done) - event_time(start)
        if service_times.present:
            die, leaf = pending[service_id]
            service_times.value[die, leaf.source.family][_serial_service_key(leaf)] = duration
    return Slot.of((occurrences, durations))


def _serial_cohort_spans(
    plan: PhysicalKernelPlan, case: Case, kernels: tuple[PhysicalKernelOp, ...],
    lower: PeriodicLeafLowering, primitive_table: Slot[PrimitiveTable],
) -> Slot[dict[int, float]]:
    """Factor an independent, serial device stream into reusable service programs.

    [Cohesive-Pipeline] The host can submit ahead of the device. Replay the host and descriptor
    clocks at each occurrence, and run the device Engine only for distinct
    admitted services. Resolve L2 accesses in literal order before sharing a
    service, so a different live working set cannot reuse its earlier timing.
    """
    parallel = case.runtime.parallel
    if parallel.pp != 1:
        return EMPTY_SLOT
    cohorts = engine_discover_layer_cohorts(case)
    if not any(cohort.count > 1 for cohort in cohorts.cohorts):
        return EMPTY_SLOT
    by_key = {(op.occurrence_key[0], op.occurrence_key[-1]): op for op in kernels}
    if len(by_key) != len(kernels):
        return EMPTY_SLOT
    ranks = {key: op.occurrence_key[2] for key, op in by_key.items()}
    rank_by_replica: dict[int, int] = {}
    for key, die in ranks.items():
        if rank_by_replica.setdefault(key[0], die) != die:
            return EMPTY_SLOT
    if len(set(rank_by_replica.values())) != len(rank_by_replica):
        return EMPTY_SLOT
    declarations = dict(plan.capture_declarations)
    hw = _cube_service_hardware(plan.hardware_env)
    modes = {op.capture_mode for op in kernels}
    if len(modes) != 1 or "aclgraph_piecewise" in modes:
        return EMPTY_SLOT
    dependencies = _typed_dependencies(kernels)
    # Live transfers depend on the Engine's allocation versions and service order.
    if hw.microarch.present and not _uses_serial_prefill_residency(plan, kernels, dependencies, hw, set(ranks.values())):
        return EMPTY_SLOT
    resources: dict[str, Resource] = {}
    lowered: dict[ReplayKey, LoweredLeafProgram] = {}
    resource_owners: dict[str, int] = {}
    checked: set[int] = set()
    active_dies = set(ranks.values())
    for key, op in by_key.items():
        bound, leaf = lower.bind(op, hw, resources)
        source = leaf.source
        overlap = source.stream_overlap
        if (source.native_peer.present or any(wait.wait_stage for wait in overlap.wait_events)
                or any(signal.signal_stage for signal in overlap.signal_events)):
            return EMPTY_SLOT
        die = ranks[key]
        group = bound.hccl_group.value if bound.hccl_group.present else None
        if group is not None and len(active_dies.intersection(group.ranks)) > 1:
            return EMPTY_SLOT
        if id(leaf) not in checked:
            checked.add(id(leaf))
            if any(bus.die != die for bus in leaf.buses):
                return EMPTY_SLOT
            if source.total_work.fixpipe_bytes:
                fixpipe_rate(hw, op.occurrence_key)
            for stage, _ in source.stage_runs():
                # Isolated collectives publish directional counters without introducing peer arrivals.
                if ((stage.deliveries and source.family != "collectives")
                        or any(access.die != die for access in stage.hbm_accesses)
                        or any(":" in term.pipe for term in stage.work.extended)
                        or any(":" in placement.pipe for placement in stage.placement)
                        or any(":" in alloc.pool for alloc in stage.allocations)):
                    return EMPTY_SLOT
                for term in stage.work.extended:
                    if (term.fabric.present
                            and resource_owners.setdefault(term.fabric.value.port.engine_resource_name, die) != die):
                        return EMPTY_SLOT
                if any(
                    ":" in cap.pipe_name and (cap.pipe_name not in resource_owners or resource_owners[cap.pipe_name] != die)
                    for cap in stage.caps
                ):
                    return EMPTY_SLOT
        by_key[key], lowered[key] = bound, leaf
    producers = _event_producers(lowered, {})
    if any(ranks[producer] != ranks[key] for key, leaf in lowered.items()
           for wait in leaf.source.stream_overlap.wait_events for producer, _ in (producers[wait.event_id],)):
        return EMPTY_SLOT
    dependencies = _stream_completion_dependencies(dependencies, lowered, producers)
    previous: dict[int, ReplayKey] = {}
    seen: set[ReplayKey] = set()
    for key, parents in dependencies.items():
        die = ranks[key]
        if ((die in previous and previous[die] not in parents)
                or any(parent not in seen for parent in parents if parent in by_key)):
            return EMPTY_SLOT
        previous[die] = key
        seen.add(key)

    service_leaves = lowered.copy()
    _capture_occurrences(by_key, lowered, declarations)
    capture_modes: dict[int, str] = {}
    for key, op in by_key.items():
        if capture_modes.setdefault(key[0], op.capture_mode) != op.capture_mode:
            return EMPTY_SLOT

    cuts = dict(plan.directed_wire_cuts_us)
    replay_dies = {}
    if len(rank_by_replica) > 1:
        replay_dies = _replica_replay_sources(by_key, lowered, declarations, cuts, resources)
        if replay_dies:
            by_key = {key: op for key, op in by_key.items() if ranks[key] == replay_dies[ranks[key]]}
            ranks = {key: ranks[key] for key in by_key}
            service_leaves = {key: service_leaves[key] for key in by_key}

    policy = SubmissionPolicy.from_schedule(plan.execution_envelope.value.runner_schedule.submission)
    envelope = hw.dispatch_envelope.value if hw.dispatch_envelope.present else None
    updates = {} if policy.device_only else _graph_task_updates(tuple(by_key.values()), declarations, lowered)
    update_ms = envelope.mutable_task_update_ms if envelope else 0.0
    services = _replay_serial_services(
        hw, by_key, service_leaves, ranks, resources, cohorts, declarations, cuts, primitive_table,
    )
    if not services.present:
        return EMPTY_SLOT
    occurrences, durations = services.value
    framework_default = Slot.of(framework_dispatch_proxy_ms(hw.dispatch_envelope))
    synchronous = hw.runtime_env.present and hw.runtime_env.value.task_queue_level == 0
    host_times: dict[int, float] = {}
    issue_times: dict[int, float] = {}
    graph_launches: set[CaptureGroup] = set()
    replay_issue_ms = StarsDescriptorQueue.replay_issue_ms(hw.dispatch_envelope, primitive_table)
    complete: dict[int, float] = {}
    update_times: dict[ReplayKey, float] = {}
    for key in by_key:
        op = by_key[key]
        replica = key[0]
        ready = complete.get(replica, 0.0)
        raw = declarations.get(key) or _EMPTY_CAPTURE
        capture_group = _capture_group(op, raw) if op.capture_mode != "eager" else None
        if capture_group is None or capture_group not in graph_launches:
            previous_host = host_times.get(replica)
            framework, host, interval, first = _dispatch_terms(
                op, lowered[key].source, hw.dispatch_envelope, policy, primitive_table,
                burst=previous_host is not None, framework_default=framework_default,
            )
            capture = lowered[key].source.lineage.capture
            host_read = (capture.requires_d2h_sync or capture.blocker_reason == "host_control_flow_sync"
                         or raw.synchronizes_host)
            submitted = max(ready if synchronous or host_read else 0.0, previous_host or 0.0) + framework + host
            if framework or host or host_read:
                host_times[replica] = submitted
            admitted = max(ready, submitted)
            previous_issue = issue_times.get(replica)
            ready = admitted + (max(first, interval) if previous_issue is None or previous_issue < admitted else interval)
            issue_times[replica] = ready
            if capture_group is not None:
                graph_launches.add(capture_group)
            if capture_group is not None and update_ms and capture_group in updates:
                for members in updates[capture_group].values():
                    submitted += update_ms
                    update_times.update(dict.fromkeys(members, submitted))
                host_times[replica] = submitted
        ready = max(ready, update_times.get(key, 0.0))
        if capture_group is not None and replay_issue_ms:
            ready = max(ready, issue_times[replica]) + replay_issue_ms
            issue_times[replica] = ready
        sample, cut_us, wait_ms = occurrences[key]
        complete[replica] = ready + max(wait_ms + durations[sample], cut_us / US_PER_MS)
    if replay_dies:
        replica_by_die = {die: replica for replica, die in rank_by_replica.items()}
        return Slot.of({replica: complete[replica_by_die[replay_dies[die]]] for replica, die in rank_by_replica.items()})
    return Slot.of(complete)


def _phase(request: StepRequest) -> StepPhase:
    return "denoise" if request.phase == "denoise_step" else request.phase


def _normalize_step_request(request: StepRequest) -> StepRequest:
    if request.phase == "denoise_step":
        return replace(request, phase="denoise_step")
    return request


def _stage_e_mode(case: Case, requested: SimulationAdmissionMode, stack_id: str) -> SimulationAdmissionMode:
    reject_diagnostic_case(case)
    if str(requested) == ProvenanceTier.DIAGNOSTIC_UNSEALED:
        raise ModelingError("diagnostic_unsealed_execution_forbidden")
    if not isinstance(requested, SimulationAdmissionMode):
        raise ModelingError(f"five_tuple_invalid_admission_mode:{requested!r}")
    if stack_id == StackReleasePin.IDEAL_TARGET.value:
        return SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    declared_mode = case.runtime.admission.stage_e_admission_mode
    if declared_mode:
        if declared_mode == SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE.value:
            if requested == SimulationAdmissionMode.CERTIFIED_SHIPPING:
                raise ModelingError("stage_e_certified_request_conflicts_with_probe_case")
        elif declared_mode != SimulationAdmissionMode.CERTIFIED_SHIPPING.value:
            raise ModelingError(f"five_tuple_invalid_case_admission_mode:{declared_mode!r}")
    return requested


def _validate_stage_e_model(case: Case, request: StepRequest, stack_id: str, *, vision_boundary: bool) -> None:
    _stage_e_mode(case, request.admission_mode, stack_id)
    if stack_id == StackReleasePin.IDEAL_TARGET.value:
        return
    language_only = case.runtime.stack_context.language_model_only
    has_visual_media = (
        vision_boundary or request.phase == "vision_encode"
        or request.media_tokens_per_sequence.value_or(0) != 0
        or any(view.media_encoded for view in request.requests)
        or any(view.media_encoded for _, views in request.requests_by_replica for view in views)
        or any(item.media_tokens or item.media_encoded for item in case.workload.requests)
    )
    validate_plane1_executable_model(
        case.model, language_model_only=language_only, has_visual_media=has_visual_media, infer_text_scope=True,
        effective_quant_class=_stage_e_model_identity(case)[1],
    )


def _stage_e_model_identity(case: Case) -> tuple[str, str]:
    from mindie_agent.sim.catalog.model_validation import (
        stage_e_quant_class as _stage_e_quant_class,
    )

    fingerprint = compute_model_checkpoint_fingerprint(case.model)
    quant_class = _stage_e_quant_class(case.model)
    adm = case.runtime.admission
    for field_name, declared_val, expected in (
        ("model_checkpoint_fingerprint", adm.model_checkpoint_fingerprint, fingerprint),
        ("effective_quant_class", adm.effective_quant_class, quant_class),
    ):
        if declared_val and declared_val != expected:
            raise ModelingError(f"stage_e_case_identity_mismatch:{field_name}")
    return fingerprint, quant_class


_STAGE_E_DTYPE_ALIASES: Mapping[str, str] = MappingProxyType({
    "int8": "c8", "bfloat16": "bf16", "float16": "fp16", "float32": "fp32", "fp8": "fp8_e4m3",
})


def _stage_e_dtype_alias(token: str) -> str:
    return _STAGE_E_DTYPE_ALIASES.get(token) or token


def _stage_e_precision_class(weight: str, cache: CacheDtypeBinding) -> str:
    kv = (
        "turboquant_4bit_nc"
        if cache.fa_quant_mode in {"turboquant_v4", "turboquant_sfa"}
        else _stage_e_dtype_alias(cache.main_kv_dtype.value)
    )
    index = cache.index_cache_dtype.value.value if cache.index_cache_dtype.present else ""
    parts = [weight]
    if kv and kv != "bf16":
        parts.append(f"kv_{kv}")
    raw_handoff = cache.prefill_kv_handoff_dtype.value.value if cache.prefill_kv_handoff_dtype.present else ""
    handoff = _stage_e_dtype_alias(raw_handoff)
    if handoff and handoff != kv:
        parts.append(f"handoff_{handoff}")
    if index:
        parts.append(f"index_{_stage_e_dtype_alias(index)}")
    return "+".join(parts)


def _stage_e_stack_pin(case: Case, stack_id: str) -> str:
    if stack_id == StackReleasePin.IDEAL_TARGET.value:
        return stack_id
    revision = case.runtime.stack_version
    default_stack = DEFAULT_STACK_ID.replace("-", "_")
    if revision in {"", "shipping"} and stack_id.replace("-", "_") == default_stack:
        revision = StackReleasePin.ASCEND_V0340RC1.value
    cann = resolve_runtime_env_semantics(case.runtime, case.machine.arch_family).cann_version.raw_version
    return f"{revision or stack_id}+{cann}"


def _validate_case_plan(case: Case, request: StepRequest, plan: PhysicalKernelPlan) -> None:
    _reject_diagnostic_input(plan)
    if not plan.execution_envelope.present or not plan.execution_envelope.value.five_tuple_key.present:
        raise ModelingError("stage_e_admission_key_required")
    envelope = plan.execution_envelope.value
    key = envelope.five_tuple_key.value
    if envelope.admission_mode != _stage_e_mode(case, request.admission_mode, plan.stack_id):
        raise ModelingError("stage_e_admission_mode_mismatch")
    fingerprint, weights = _stage_e_model_identity(case)
    hw = Slot.of(plan.hardware_env)
    resolved_weights = resolve_checkpoint_weight_quant(case.model, hw=hw, runtime_quant=case.model.quant)
    cache = resolve_cache_state_abi(case.model, weight_quant=resolved_weights, feature_plan=plan.feature_plan, hw=hw, cache_quant=case.model.quant, parallel=case.runtime.parallel, kv_block_size_tokens=case.runtime.kv_block_size_override)
    if (key.family, key.model_checkpoint_fingerprint, key.effective_quant_class, key.hw_sku, key.stack_pin_and_cann) != (
        case.model.name, fingerprint, _stage_e_precision_class(weights, cache), case.machine.sku or case.machine.name, _stage_e_stack_pin(case, plan.stack_id),
    ):
        raise ModelingError("stage_e_admission_case_mismatch")
    if plan.workload_binding_sha256 != canonical_sha256((Slot.of(_normalize_step_request(request)), plan.requests_by_replica)):
        raise ModelingError("stage_e_admission_workload_mismatch")
    if not request.requests and request.phase in {"prefill", "decode"}:
        effective = _effective_step_request(case, request)
        if plan.replay_context.value.requested_feature_essence:
            case = _bind_case_execution_policy(case, plan.feature_plan.value.essence)
        expected = implicit_analysis_views(case, request.phase, effective.tokens, request.context, request.sequences, request.scope, draft_prepare=request.draft_prepare)
        bound = {replica: tuple(v for v in views if not v.padding) for replica, views in plan.requests_by_replica}
        if bound != {replica: tuple(map(seal_request_view, views)) for replica, views in expected.items()}:
            raise ModelingError("stage_e_admission_workload_mismatch")


def _effective_step_request(case: Case, request: StepRequest) -> StepRequest:
    if request.phase == "decode" and request.scope == "model" and not request.requests and request.tokens == 1:
        return replace(request, tokens=1 + resolve_speculative_proposals(case.runtime, phase=request.phase))
    return request


def _iteration_step_request(cohort: CohortIterationPlan[IterationPlan], admission_mode: SimulationAdmissionMode) -> Slot[StepRequest]:
    _reject_diagnostic_input(cohort)
    plans = cohort.plans_by_replica
    views = tuple(view for _, plan in plans for view in plan.requests)
    if not views:
        return EMPTY_SLOT
    phase: Literal["prefill", "decode"] = "prefill" if any(view.phase == "prefill" for view in views) else "decode"
    return Slot.of(StepRequest(
        phase, tokens=max(v.q_len for v in views), context=max(v.context for v in views), sequences=max(len(p.requests) for _, p in plans),
        scope="model", requests=views, chunk_id=cohort.chunk_id, pp_microbatch_id=cohort.pp_microbatch_id,
        overlap_cohort_id=cohort.overlap_cohort_id, state_version=cohort.state_version,
        workload_profile_sha256=cohort.workload_binding_sha256, admission_mode=admission_mode,
    ))


def _evaluate_stage_e_step(
    case: Case, request: StepRequest, hardware: ResolvedHardwareEnv, stack_id: str, parallel: ParallelTopology,
    cache: CacheDtypeBinding, features: Slot[ResolvedFeaturePlan], views: tuple[RequestView | ReplayRequestView, ...], captures: frozenset[str],
) -> AdmissionDecision:
    mode, pin = _stage_e_mode(case, request.admission_mode, stack_id), _stage_e_stack_pin(case, stack_id)
    if mode == SimulationAdmissionMode.CERTIFIED_SHIPPING and hardware.runtime_env.value.cann_version.raw_version != pin.rpartition("+")[2]:
        raise ModelingError("stage_e_declared_cann_version_mismatch")
    phases = {view.phase for view in views}
    phase: Literal["prefill", "decode", "mixed"] = "prefill" if phases == {"prefill"} or (not phases and request.phase == "prefill") else ("decode" if phases == {"decode"} or (not phases and request.phase == "decode") else "mixed")
    flags = set(features.value.enabled_feature_ids) if features.present else set()
    if request.phase not in {"prefill", "decode"}:
        flags.add(request.phase)
    batch = max(1, len(views))
    contexts = tuple(v.context for v in views) or (request.context,)
    decode = tuple(v.logical_q_len if v.phase == "decode" else 0 for v in views) or (request.tokens if request.phase == "decode" else 0,)
    prefill = tuple(v.logical_q_len for v in views if v.phase == "prefill") or (request.tokens if request.phase == "prefill" and not views else 0,)
    scope = CertificationScope(
        encode_json(project_json(parallel)), phase, "_and_".join(sorted(captures - {"eager"})) or "eager", tuple(sorted(flags)),
        case.model.layers, (batch, batch), (min(contexts), max(contexts)), (min(decode), max(decode)), (min(prefill), max(prefill)),
    )
    fingerprint, weights = _stage_e_model_identity(case)
    key = FiveTupleKey(case.model.name, fingerprint, _stage_e_precision_class(weights, cache), hardware.canonical_sku, pin, scope)
    return evaluate_five_tuple_admission(key, admission_mode=mode, runtime_stack=stack_id, ledger=load_five_tuple_ledger())


def _seal_stage_e_plan(plan: PhysicalKernelPlan, case: Case, request: StepRequest) -> PhysicalKernelPlan:
    ctx = plan.replay_context.value
    decision = _evaluate_stage_e_step(
        case, request, plan.hardware_env, plan.stack_id, ctx.parallel, ctx.checkpoint_quant.cache_state_abi, plan.feature_plan,
        tuple(v for _, g in plan.requests_by_replica for v in g if not v.padding), frozenset(op.capture_mode for _, ops in plan.kernels_by_rank for op in ops),
    )
    return replace(plan, execution_envelope=Slot.of(replace(
        plan.execution_envelope.value, admission_mode=decision.admission_mode, provenance_tier=decision.provenance_tier,
        five_tuple_key=Slot.of(decision.five_tuple_key), scope_sha256=decision.scope_sha256, ledger_sha256=decision.ledger_sha256,
    )))


def _speculative(case: Case, request: StepRequest, graph_requests: Mapping[int, tuple[RequestView, ...]], feature_plan: ResolvedFeaturePlan) -> SpeculativeContract:
    views = [v for g in graph_requests.values() for v in g if v.phase == "decode" and not v.padding]
    if not (proposal := max((v.draft_proposal_tokens for v in views), default=0)):
        return SpeculativeContract("none", 0, 1.0)
    spec_policy = feature_plan.essence.speculative
    method = spec_policy.method if spec_policy.method != "none" else feature_plan.speculative.method
    if method not in {"mtp", "eagle3", "dflash", "dspark", "ngram", "dflash2", "draft_model"}:
        raise ModelingError(f"unsupported_speculative_method:{method}")
    spec_method: Literal["none", "mtp", "eagle3", "dflash", "dflash2", "dspark", "ngram", "draft_model"] = operator_choice(method, ("mtp", "eagle3", "dflash", "dspark", "ngram", "dflash2", "draft_model"))
    draft_mode = spec_policy.draft_mode or feature_plan.speculative.draft_mode
    draft = optional_draft_spec(case.model, "dspark" if draft_mode in ("dspark", "verify", "draft_verify") or spec_method == "dflash" else spec_method) if spec_method != "ngram" else None
    mean = case.runtime.mtp_acceptance_length
    accepted = min(1 + proposal, max(1.0, mean.value)) if mean.present else 0.0
    if (request.requests or not mean.present) and all(not v.draft_proposal_tokens or v.draft_advanced_tokens or v.draft_accepted_tokens for v in views):
        accepted = sum(v.draft_advanced_tokens or 1 + v.draft_accepted_tokens for v in views) / len(views)
    source = dict(draft.source) if draft is not None else {}
    rec = feature_plan.speculative
    return SpeculativeContract(spec_method, proposal, accepted, source["checkpoint_repo"] or "" if "checkpoint_repo" in source else "", mrv2_aligned_ssm_copy=rec.mrv2_enabled and rec.mamba_cache_mode == "align")


def _config_record(raw: StackValue, field: str) -> dict[str, StackValue]:
    if isinstance(raw, (dict, FrozenJsonMapping)):
        return dict(raw.items())
    if raw is JsonNull.NULL or raw is None:
        return {}
    if isinstance(raw, (tuple, list)):
        result: dict[str, StackValue] = {}
        for item in raw:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ModelingError(f"stack_config_record_expected:{field}")
            key, value = item
            if not isinstance(key, str):
                raise ModelingError(f"stack_config_record_expected:{field}")
            result[key] = value
        return result
    raise ModelingError(f"stack_config_record_expected:{field}")


def _config_text(raw: StackValue, field: str, default: str = "") -> str:
    if isinstance(raw, str):
        return raw
    if raw is JsonNull.NULL or raw is None:
        return default
    raise ModelingError(f"stack_config_text_expected:{field}")


def _config_integer(raw: StackValue, field: str, default: int = 0) -> int:
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float) and raw.is_integer():
        return int(raw)
    if raw is JsonNull.NULL or raw is None:
        return default
    raise ModelingError(f"stack_config_integer_expected:{field}")


def _config_number(raw: StackValue, field: str) -> float:
    if isinstance(raw, (int, float)):
        return raw
    if raw is JsonNull.NULL or raw is None:
        return 0.0
    raise ModelingError(f"stack_config_number_expected:{field}")


def _config_names(raw: StackValue, field: str) -> frozenset[str]:
    if raw is JsonNull.NULL or raw is None:
        return frozenset()
    if isinstance(raw, (tuple, list)) and all(isinstance(item, str) for item in raw):
        return frozenset(item for item in raw if isinstance(item, str))
    raise ModelingError(f"stack_config_names_expected:{field}")


def _config_field(options: Mapping[str, StackValue], field: str) -> StackValue:
    return JsonNull.NULL if (raw := options.get(field)) is None else raw


def _caller_pin(value: StackValue) -> str:
    return value if isinstance(value, str) else _config_text(_config_field(_config_record(value, "lowering"), "implementation"), "implementation")


def _stack_policy(case: Case, request: StepRequest, scenario: ScenarioContract, lowering: StackLoweringPlan) -> StackBindingPolicy:
    lowerings = _config_record(_config_field(case.runtime.kernels, "lowerings"), "lowerings")
    pins = tuple(AbiPinBinding(s, KernelId(pin)) for s, v in lowerings.items() if binding_origin(case.runtime, "lowerings", s) == "caller" and (pin := _caller_pin(v)))
    bindings = tuple(StackBindingEntry(b.selector, KernelId(b.recipe_id)) for b in lowering.recipe_bindings if not b.phase.present or b.phase.value == request.phase)
    if (role := scenario.deployment_mode) == "pd_disaggregated":
        raise ModelingError("step_concrete_deployment_role_required")
    return StackBindingPolicy(scenario.stack_id, _phase(request), role, pins, bindings)


def _parallel_topology(case: Case, sp: bool, partition: tuple[int, ...]) -> ParallelTopology:
    parallel = case.runtime.parallel
    placement = case.machine.validate_placement(parallel)
    if parallel.rank_table.present:
        rank_table = parallel.rank_table.value
    else:
        groups: list[tuple[int, ...]] = []
        assigned: set[int] = set()
        for replica in range(parallel.external_dp * parallel.dp):
            for stage in range(parallel.pp):
                for lane, rank in enumerate(placement.stage_ranks(replica, stage)):
                    if rank not in assigned:
                        group = tuple(map(int, placement.ep_group_ranks(replica, stage, lane=lane)))
                        assigned.update(group)
                        groups.append(group)
        rank_table = tuple(groups)
    if not partition:
        lps, rem = divmod(case.model.layers, parallel.pp)
        partition = tuple(lps + (stage < rem) for stage in range(parallel.pp))
    return parallel.resolve_topology(sp=sp, rank_table=rank_table, pp_layer_partition=partition)


_DIFFUSION_FEATURE_KEYS = frozenset({
    "infer_steps", "ulysses_degree", "ring_degree", "cfg_parallel", "cfg_branches",
    "dit_cache_method", "teacache_rel_l1_thresh", "teacache_warmup_steps",
    "sparse_attention_method", "sparse_attention_block_size", "sparse_attention_keep_blocks",
})


def _requested_options_overlay(opts: SpineRequestedOptions) -> dict[str, StackValue]:
    """Extract explicitly declared feature-resolution options from typed ``SpineRequestedOptions``."""
    overlay: dict[str, StackValue] = {}
    if opts.optimizations:
        overlay["optimizations"] = opts.optimizations
    if opts.exclude_optimizations:
        overlay["exclude_optimizations"] = opts.exclude_optimizations
    if opts.sp.present:
        overlay["sp"] = opts.sp.value
    if opts.enable_prefix_caching.present:
        overlay["enable_prefix_caching"] = opts.enable_prefix_caching.value
    if opts.enable_mlapo.present:
        overlay["enable_mlapo"] = opts.enable_mlapo.value
    if opts.enable_fused_mc2.present:
        overlay["enable_fused_mc2"] = opts.enable_fused_mc2.value
    if opts.multistream_overlap_shared_expert.present:
        overlay["multistream_overlap_shared_expert"] = opts.multistream_overlap_shared_expert.value
    if opts.enable_super_kernel.present:
        overlay["enable_super_kernel"] = opts.enable_super_kernel.value
    if opts.mamba_cache_mode:
        overlay["mamba_cache_mode"] = opts.mamba_cache_mode
    if opts.diffusion_options.present:
        d = opts.diffusion_options.value
        diff: dict[str, JsonValue] = {}
        if d.denoise_timesteps.present:
            diff["infer_steps"] = d.denoise_timesteps.value
        if d.cfg_branches.present:
            diff["cfg_branches"] = d.cfg_branches.value
        if d.sparse_attention_op:
            diff["sparse_attention_method"] = d.sparse_attention_op
        if d.block_size.present:
            diff["sparse_attention_block_size"] = d.block_size.value
        if d.step_cache_warmup.present:
            diff["teacache_warmup_steps"] = d.step_cache_warmup.value
        if diff:
            overlay["diffusion_options"] = diff
    return overlay


def _feature_request(case: Case, scenario: ScenarioContract, request: StepRequest) -> FeatureRequestOptions:
    ingress = _requested_options_overlay(case.runtime.spine_contract.value.requested_options) if case.runtime.spine_contract.present else {}
    req_mech = dict(scenario.stack_options.requested_mechanisms)
    options = {**req_mech, **ingress}
    effective = dict(scenario.stack_options.effective_mechanisms)

    def declared(field: str) -> bool:
        value = options.get(field, JsonNull.NULL)
        return value is not JsonNull.NULL and value is not None

    def flag(field: str) -> bool:
        return declared(field) and bool(options[field])

    def option_text(field: str) -> str:
        return _config_text(options.get(field, JsonNull.NULL), field)

    def option_integer(field: str) -> int:
        return _config_integer(options.get(field, JsonNull.NULL), field)

    prefix = flag("enable_prefix_caching")
    count = resolve_speculative_proposals(case.runtime, phase=request.phase)
    raw_essence = _config_field(options, "engine_feature_essence")
    if raw_essence is not JsonNull.NULL and raw_essence is not None:
        if not isinstance(raw_essence, EngineFeatureEssenceIR):
            raise ModelingError("engine_feature_essence_requires_typed_policy")
        essence: EngineFeatureEssenceIR | None = raw_essence
    else:
        essence = case.runtime.engine_feature_essence.value if case.runtime.engine_feature_essence.present else None
    spec_in = case.runtime.speculative_input
    draft_mode: SpeculativeDraftMode = spec_in.draft_mode
    raw_method = spec_in.spec_method.strip().lower()
    if raw_method:
        method = raw_method
    elif draft_mode in ("verify", "draft_verify"):
        method = "dspark"
    elif draft_mode and draft_mode != "none":
        method = draft_mode
    elif case.runtime.dspark.present:
        method = "dspark"
    else:
        method = "none"
    if method == "eagle":
        method = "eagle3"
    elif method == "ngram_gpu":
        method = "ngram"
    kv_pool_storage: KvPoolStorageLayout = case.runtime.execution_overrides.kv_pool_storage or "paged"
    diffusion: Override[DiffusionFeatureConfig] = Override()
    if request.phase == "denoise_step":
        dit = case.model.lowering_hints.dit_config.value if case.model.lowering_hints.dit_config.present else None
        model_dit: dict[str, StackValue] = {} if dit is None else {
            k: v for k, v in (
                ("infer_steps", dit.infer_steps), ("ulysses_degree", dit.ulysses_degree), ("ring_degree", dit.ring_degree),
                ("cfg_parallel", dit.cfg_parallel), ("cfg_branches", dit.cfg_branches),
                ("teacache_warmup_steps", dit.teacache_warmup_steps), ("teacache_rel_l1_thresh", dit.teacache_rel_l1_thresh),
                ("dit_cache_method", dit.dit_cache_method), ("sparse_attention_method", dit.sparse_attention_op),
                ("sparse_attention_block_size", dit.sparse_attention_block_size),
                ("sparse_attention_keep_blocks", dit.sparse_attention_keep_blocks),
            ) if v
        }
        config: dict[str, StackValue] = {
            **model_dit, **{k: v for k, v in req_mech.items() if k in _DIFFUSION_FEATURE_KEYS},
            **_config_record(_config_field(options, "diffusion_options"), "diffusion_options"),
        }

        def diffusion_integer(field: str, default: int = 0) -> int:
            return _config_integer(config.get(field, JsonNull.NULL), field, default)

        cache_method = _config_text(config.get("dit_cache_method", JsonNull.NULL), "dit_cache_method", "none")
        if cache_method == "no_cache":
            cache_method = "none"
        sparse_method = _config_text(config.get("sparse_attention_method", JsonNull.NULL), "sparse_attention_method", "none")
        if sparse_method == "no_sparse":
            sparse_method = "none"
        diffusion = Override.of(DiffusionFeatureConfig(
            infer_steps=diffusion_integer("infer_steps", 50), ulysses_degree=diffusion_integer("ulysses_degree", 1),
            ring_degree=diffusion_integer("ring_degree", 1), cfg_parallel=diffusion_integer("cfg_parallel", 1) > 1,
            cfg_branches=diffusion_integer("cfg_branches", 2),
            dit_cache_method=operator_choice(cache_method, ("none", "teacache", "step_cache", "taylorseer")),
            teacache_rel_l1_thresh=_config_number(config.get("teacache_rel_l1_thresh", JsonNull.NULL), "teacache_rel_l1_thresh"),
            teacache_warmup_steps=diffusion_integer("teacache_warmup_steps"),
            sparse_attention_op=operator_choice(sparse_method, ("none", "block_sparse", "rainfusion", "ada_bsa", "eagle_bsa", "eagle_qbsa")),
            sparse_attention_block_size=diffusion_integer("sparse_attention_block_size"),
            sparse_attention_keep_blocks=diffusion_integer("sparse_attention_keep_blocks"),
        ))
    mc2_downgraded = any(
        name == "enable_fused_mc2" and status == "downgraded" and reason == "megamoe_model_ineligible"
        for name, status, reason in scenario.stack_options.dispositions
    ) and not any(
        name == "enable_fused_mc2" and status == "rejected"
        for name, status, _ in scenario.stack_options.dispositions
    )
    mc2_request = (
        _config_field(effective, "enable_fused_mc2") if mc2_downgraded
        else _config_field(options, "enable_fused_mc2")
    )
    mc2 = _config_integer(mc2_request, "enable_fused_mc2")
    eplb = _config_text(effective.get("force_eplb_mode", JsonNull.NULL), "force_eplb_mode", "off")
    if eplb != "off":
        effective_transport = effective.get("force_eplb_transport", JsonNull.NULL)
        composed_transport = case.runtime.sharding_overrides.force_eplb_transport
        if composed_transport and effective_transport != composed_transport:
            raise ModelingError("force_eplb_stack_transport_mismatch")
    cache_mode = option_text("mamba_cache_mode") or ("align" if prefix else "none")
    mso_field = "multistream_overlap_shared_expert"
    excluded = _config_names(_config_field(options, "exclude_optimizations"), "exclude_optimizations")
    mso: Override[bool] = Override()
    if declared(mso_field):
        # A requested overlap can have been disabled by the selected MC2
        # mode or by the absence of shared experts. Keep the request in
        # the receipt, but execute the resolved disposition.
        resolved_mso = effective.get(mso_field)
        mso = Override.of(resolved_mso if isinstance(resolved_mso, bool) else flag(mso_field))
    elif "shared_expert_multistream_overlap" not in excluded:
        effective_mso = effective.get(mso_field)
        overlap = effective_mso if isinstance(effective_mso, bool) else case.runtime.multistream_overlap_shared_expert
        effective_mc2 = _config_integer(_config_field(effective, "enable_fused_mc2"), "enable_fused_mc2")
        resolved_mc2 = case.runtime.resolved_moe_comm.value.enable_fused_mc2 if case.runtime.resolved_moe_comm.present else 0
        if overlap and not (mc2 or effective_mc2 or resolved_mc2):
            mso = Override.of(True)
    capture_mode = case.runtime.captured_execution_mode or case.runtime.graph_capture_mode
    enable_sk = Override.of(flag("enable_super_kernel") and case.runtime.npugraph_ex_enabled) if declared("enable_super_kernel") else Override()
    return FeatureRequestOptions(
        feature_track=Override.of(scenario.stack_options.track),
        optimizations=_config_names(_config_field(options, "optimizations"), "optimizations"),
        exclude_optimizations=excluded, sp=Override.of(flag("sp")) if declared("sp") else Override(),
        enable_mlapo=Override.of(flag("enable_mlapo")) if declared("enable_mlapo") else Override(),
        enable_fused_mc2=Override.of(operator_choice(mc2, (0, 1, 2, 3))) if mc2_request not in (None, JsonNull.NULL) else Override(),
        multistream_overlap_shared_expert=mso, graph_capture_mode=Override.of(capture_mode),
        enable_super_kernel=enable_sk, force_eplb_mode=operator_choice(eplb, ("off", "sp_mc2", "mc2_tp", "dp_ep")),
        speculative=SpeculativeRecurrentFeatureConfig(
            method=operator_choice(method, ("none", "mtp", "eagle3", "dflash", "dflash2", "ngram", "dspark", "custom", "draft_model")),
            draft_mode=draft_mode, num_speculative_tokens=count, recover_ssm_enabled=bool(count and case.runtime.recover_ssm),
            mamba_cache_dtype=parse_mamba_cache_dtype(option_text("mamba_cache_dtype") or "auto"),
            mamba_ssm_cache_dtype=parse_mamba_cache_dtype(option_text("mamba_ssm_cache_dtype") or "auto"),
            mamba_cache_mode=operator_choice(cache_mode, ("none", "align")),
            gdn_internal_prefill_checkpoints=flag("gdn_internal_prefill_checkpoints"),
            use_eagle_block_drop=flag("use_eagle_block_drop"), num_hash_lookahead_tokens=option_integer("num_hash_lookahead_tokens"),
        ),
        serving=ServingAndOffloadFeatureConfig(
            enable_prefix_caching=prefix, use_ubatching=flag("use_ubatching"), kv_pool_storage=kv_pool_storage,
            offload_policy=OffloadPolicySpec(
                engram_cpu_offload=case.runtime.engram_cpu_offload,
                engram_transfer_mode=engram_transfer_mode(case.model.engram, case.runtime.engram_cpu_offload),
            ),
        ),
        diffusion=diffusion, essence=Override.of(essence) if isinstance(essence, EngineFeatureEssenceIR) else Override(),
    )


_FeaturePlanT = TypeVar("_FeaturePlanT", bound=ResolvedFeaturePlan)


def _seal_essence_policies(feature_plan: _FeaturePlanT, *, requested_essence: bool) -> _FeaturePlanT:
    """Synchronize resolved speculative and KV-storage policies onto feature_plan.essence."""
    essence = feature_plan.essence
    kv_cache = replace(essence.kv_cache, kv_pool_storage=feature_plan.serving.kv_pool_storage) if not requested_essence and feature_plan.serving.kv_pool_storage != essence.kv_cache.kv_pool_storage else essence.kv_cache
    sc, sp = feature_plan.speculative, essence.speculative
    if not requested_essence and sp.method == "none" and (sc.method != "none" or sc.draft_mode or sc.num_speculative_tokens > 0):
        sp = SpeculativeExecutionPolicy(
            method=sc.method, draft_mode=sc.draft_mode, num_speculative_tokens=sc.num_speculative_tokens, acceptance_mode="uniform_geometric",
            use_eagle_block_drop=sc.use_eagle_block_drop, num_hash_lookahead_tokens=sc.num_hash_lookahead_tokens,
            prompt_lookup_min_max=(sc.prompt_lookup_min, sc.prompt_lookup_max), recover_recurrent_state_enabled=sc.recover_ssm_enabled,
            cube_speculative_verify=sc.wy_cube_speculative_verify,
        )
    return feature_plan if kv_cache is essence.kv_cache and sp is essence.speculative else replace(feature_plan, essence=replace(essence, kv_cache=kv_cache, speculative=sp))


def _bind_microbatch_schedule(case: Case, schedule: MicrobatchSchedulePolicy) -> Case:
    return replace(case, runtime=replace(case.runtime, pp_microbatches=schedule.pp_microbatches))


_KDA_PACKED_BF16_COLUMN_ALIGNMENT = 16
_KDA_PACKED_PROJECTION_PORTS = frozenset({"q", "k", "v", "b", "f_a"})
_MATRIX_DIM_RANK = 3
_PAIR_DIM_RANK = 2
_ATTN_4D_RANK = 4
_GQA_DUAL_KV_PLANES = 2
_POOL_KERNEL_SYMBOL = SymbolName("_pool_kernel")
_KEYPOOL_WRITE_SYMBOL = SymbolName("_write_keypool_caches_kernel")
_QSA_STORE_SYMBOL = SymbolName("_store_qsa_rows_kernel")
_PLE_CONV_SYMBOLS = frozenset({SymbolName("_ple_conv_decode_kernel"), SymbolName("_ple_conv_spec_kernel")})
_MLA_PROLOG_NATIVES = frozenset({"MlaPrologV2", cann_symbols.MlaPrologV3, "MlaPrologV3", "MlaPrologV4"})
_EMPTY_MEGAMOE = FusedExpertTransportGeometry()
_BRIDGE_PHASES: tuple[Literal["prefill", "decode", "mixed", "draft", "draft_prefill", "verify", "denoise_step"], ...] = (
    "prefill", "decode", "mixed", "draft", "draft_prefill", "verify", "denoise_step",
)


def _is_packed_kda_bf16_ports(ports: OpPortContract, quant: OpQuantContract) -> bool:
    return (
        len(ports.packed_projection_slices) >= len(_KDA_PACKED_PROJECTION_PORTS)
        and {part.port.value for part in ports.packed_projection_slices} >= _KDA_PACKED_PROJECTION_PORTS
        and (quant.weight_dtype == Slot.of(DTypeCode.BF16) or quant.weight_format == Slot.of(DTypeCode.BF16))
    )


def _bind_packed_kda_allocation_logical(node: LogicalOpNode) -> LogicalOpNode:
    """Pad BF16 packed KDA qkvbfg_a column width in pure SSA using typed port contracts."""
    matrix = node.execution.matrix.value if node.execution.matrix.present else None
    dims = matrix.matrix_shape.value if matrix is not None and matrix.matrix_shape.present else ()
    if len(dims) != _MATRIX_DIM_RANK or not _is_packed_kda_bf16_ports(node.ports, node.quant):
        return node
    rows, columns, reduction = dims
    padding = -columns % _KDA_PACKED_BF16_COLUMN_ALIGNMENT
    if not padding:
        return node
    shape = (rows, columns + padding, reduction)
    weights = padding * reduction * int(dtype_bytes(DTypeCode.BF16.value)) if rows else 0
    q = node.quant
    outs = (
        (replace(node.logical_outputs[0], shape=(rows, shape[1]), logical_bytes=rows * shape[1] * int(dtype_bytes(node.logical_outputs[0].dtype.value))), *node.logical_outputs[1:])
        if node.logical_outputs and len(node.logical_outputs[0].shape) == _PAIR_DIM_RANK else node.logical_outputs
    )
    return replace(
        node, logical_outputs=outs,
        quant=replace(
            q, packed_weight_bytes=Slot.of(q.packed_weight_bytes.value + weights) if q.packed_weight_bytes.present else EMPTY_SLOT,
            weight_payload_bytes=Slot.of(q.weight_payload_bytes.value + weights) if q.weight_payload_bytes.present else EMPTY_SLOT,
        ),
        logical_attrs=replace(node.logical_attrs, matrix_geometry=Slot.of(LogicalMatrixGeometry(*shape))) if node.logical_attrs.matrix_geometry.present else node.logical_attrs,
        execution=replace(node.execution, matrix=Slot.of(replace(matrix, matrix_shape=Slot.of(shape)))) if matrix is not None else node.execution,
    )


def _is_candidate_blocks_ports(ports: OpPortContract, extra_names: tuple[str, ...] = ()) -> bool:
    return "candidate_lengths" in extra_names or any(port.port.value == "candidate_lengths" for port in ports.tensor_outputs)


def _bind_candidate_ports_logical(nodes: tuple[LogicalOpNode, ...]) -> tuple[LogicalOpNode, ...]:
    """Bind fused-topk selection and output ports for candidate_blocks nodes in pure SSA."""
    candidates = tuple(n for n in nodes if _is_candidate_blocks_ports(n.ports, tuple(s.name for s in n.logical_outputs)))
    if not candidates:
        return nodes
    by_id, bound = {n.op_id: n for n in nodes}, {}
    for cand in candidates:
        sel_id, = cand.data_deps
        sel = by_id[sel_id]
        idx = sel.execution.kernels.value.sparse_indexer if sel.execution.kernels.present else EMPTY_SLOT
        if idx.present and idx.value.fused_topk and not idx.value.return_values and sel.quant.selection_output_dtype.present and not sel.ports.tensor_outputs:
            sel_shape = (idx.value.query_tokens, idx.value.topk_items)
            bound[sel_id] = replace(sel, quant=replace(sel.quant, output_dtype=sel.quant.selection_output_dtype), ports=replace(sel.ports, output_shape=Slot.of(sel_shape)))
        if all(p.port.value != "output" for p in cand.ports.tensor_outputs) and cand.ports.output_shape.present:
            bound[cand.op_id] = replace(cand, ports=replace(cand.ports, tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), cand.ports.output_shape), *cand.ports.tensor_outputs)))
    return tuple(b if (b := bound.get(n.op_id)) is not None else n for n in nodes)


def _carried_state_input_ids(views: Sequence[RequestView]) -> set[str]:
    return {state_input_node_id(v.previous_state_publication).value for v in views if not v.padding and v.previous_state_publication}


def _prune_unused_state_inputs_logical(nodes: tuple[LogicalOpNode, ...], views: Sequence[RequestView]) -> tuple[LogicalOpNode, ...]:
    """Drop carried state-input barriers with no consumer in pure SSA using typed request views."""
    carries = _carried_state_input_ids(views)
    state_in = tuple(n for n in nodes if carries and n.semantic_kind == "barrier" and n.layer_idx == -1 and n.data_deps == ("iteration_input",) and n.op_id in carries)
    if not state_in:
        return nodes
    consumed = {dep for n in nodes for dep in (*n.data_deps, *n.control_deps)}
    unused = {n.op_id for n in state_in if n.op_id not in consumed}
    return tuple(n for n in nodes if n.op_id not in unused) if unused else nodes


def _prepare_stage2_rank_nodes_logical(nodes: tuple[LogicalOpNode, ...], views: Sequence[RequestView]) -> tuple[LogicalOpNode, ...]:
    return _prune_unused_state_inputs_logical(_bind_candidate_ports_logical(tuple(_bind_packed_kda_allocation_logical(n) for n in nodes)), views)


def _hydrate_stage2_node_attrs(
    node: LogicalOpNode, cache: CacheDtypeBinding, nk: Slot[SymbolName], p_shape: tuple[int, ...], p_dtype: DTypeCode, jrows: Slot[int],
) -> LogicalOpAttributes:
    ex, quant, shard, ports = node.execution, node.quant, node.sharding, node.ports
    attn, low, moe, pw, rec = ex.attention, ex.lowering, ex.moe, ex.pointwise, ex.recurrent
    ker, cap = (ex.kernels.value if ex.kernels.present else None), (node.capture.value if node.capture.present else None)
    tr, mat = (ex.transport.value if ex.transport.present else None), (ex.matrix.value if ex.matrix.present else None)
    axis = shard.group_axis if shard.group_axis.present else shard.comm_axis
    ag = attn.attention_contract.value.geometry if attn.attention_contract.present else None
    rec_k = ker.recurrent.value if ker is not None and ker.recurrent.present else None
    sem = node.semantics.value if node.semantics.present else None
    a_sem: AttentionSemantics | None = None
    norm_s: NormPointwiseSemantics | None = None
    samp_s: SpeculationSamplingSemantics | None = None
    ta: Slot[bool] = EMPTY_SLOT
    tb: Slot[bool] = EMPTY_SLOT
    match sem:
        case AttentionSemantics() as a_sem:
            pass
        case NormPointwiseSemantics() as norm_s:
            pass
        case SpeculationSamplingSemantics() as samp_s:
            pass
        case LinearSemantics(transpose_a=left, transpose_b=right):
            ta, tb = Slot.of(left), Slot.of(right)
    ntok, lheads, hdim = ex.token_work.tokens, shard.local_heads, attn.head_dim
    if node.semantic_kind == "attention":
        if len(p_shape) == _ATTN_4D_RANK:
            ntok, lheads, hdim = Slot.of(p_shape[0]), Slot.of(p_shape[2]), Slot.of(p_shape[3])
        else:
            qs = next((p.shape.value for p in ports.tensor_inputs if p.shape.present and p.port.value in {"q", "query"}), ())
            if not ntok.present and (r := attn.query_rows.value_or(qs[0] if qs else (ag.query_tokens if ag is not None else (p_shape[0] if p_shape else 0)))) > 0:
                ntok = Slot.of(r)
            if not lheads.present and (h := attn.heads.value_or(a_sem.q_heads_local if a_sem is not None else (qs[-2] if len(qs) >= _MATRIX_DIM_RANK else (ag.num_q_heads if ag is not None else 0)))) > 0:
                lheads = Slot.of(h)
            if not hdim.present and (d := (a_sem.qk_nope_dim + a_sem.qk_rope_dim) if a_sem is not None and (a_sem.qk_nope_dim or a_sem.qk_rope_dim) else (qs[-1] if qs else (ag.head_dim if ag is not None else 0))) > 0:
                hdim = Slot.of(d)
    pc = attn.kv_plane_count
    if (attn.cache_kind.text_or("") in {"index_store", "index_scale_store"} and not pc.present) or (node.semantic_kind in {"cache_store", "kv_store", "kv_compress_epilog"} and not ports.kv_ports and not attn.direct_cache_write.value_or(False) and p_dtype == DTypeCode.BF16):
        pc = Slot.of(1)
    csk: Slot[op_enums.CacheStoreKind] = (
        node.logical_attrs.cache_store_kind if node.logical_attrs.cache_store_kind.present
        else Slot.of("dsa_index_carry") if node.semantic_kind == "view" and attn.cache_kind == Slot.of("index_store") and attn.valid_store_rows == Slot.of(0)
        else Slot.of("keypool_dual") if node.semantic_kind == "cache_store" and nk == Slot.of(_KEYPOOL_WRITE_SYMBOL)
        else Slot.of("gqa_kv") if node.semantic_kind == "cache_store" and attn.cache_kind == Slot.of("gqa") and ({"key", "value"} <= {p.port.value for p in ports.kv_ports} or pc == Slot.of(_GQA_DUAL_KV_PLANES))
        else Slot.of("gqa_key") if node.semantic_kind == "cache_store" and attn.cache_kind == Slot.of("gqa") and {p.port.value for p in ports.kv_ports} == {"key"}
        else Slot.of("gqa_value") if node.semantic_kind == "cache_store" and attn.cache_kind == Slot.of("gqa") and {p.port.value for p in ports.kv_ports} == {"value"}
        else Slot.of("qsa_index_dual") if node.semantic_kind == "kv_cache_write" and nk == Slot.of(_QSA_STORE_SYMBOL)
        else Slot.of("region_summary_dual") if node.semantic_kind == "indexer_quant_cache" and not nk.present and attn.valid_store_rows.present else EMPTY_SLOT
    )
    brole: Slot[op_enums.BarrierRole] = (
        node.logical_attrs.barrier_role if node.logical_attrs.barrier_role.present
        else Slot.of("draft_ready") if node.semantic_kind == "barrier" and node.role == "draft" and (node.published_call_output_port == Slot.of("draft_ready") or ports.published_call_output == Slot.of(PortName("draft_ready")))
        else Slot.of("input_ready") if node.semantic_kind == "barrier" and node.layer_idx == -1 and node.data_deps == ("iteration_input",) else EMPTY_SLOT
    )
    splanes: tuple[op_enums.StateObligationPlane, ...] = ("conv",) if ((ker is not None and ker.compression_pool.present) or low.kernel == Slot.of(_POOL_KERNEL_SYMBOL) or (nk.present and nk.value in _PLE_CONV_SYMBOLS) or (node.semantic_kind == "elementwise" and (ex.fusion.fusion_role == Slot.of("short_convolution") or (rec_k is not None and rec_k.causal_conv.present)))) else ()
    noff = pw.norm_weight_offset if pw.norm_weight_offset.present else (Slot.of(1.0) if node.semantic_kind == "rmsnorm" and pw.hc_mult.value_or(0) and pw.hidden_size.value_or(0) else EMPTY_SLOT)
    variant, cconv = (ag.variant if ag is not None else ""), (rec_k.causal_conv.value if rec_k is not None and rec_k.causal_conv.present else None)
    disp, ncall = (tr.moe_dispatch.value if tr is not None and tr.moe_dispatch.present else None), (low.native_call.value if low.native_call.present else None)
    mm = moe.megamoe_geometry.value_or(_EMPTY_MEGAMOE)
    nv_impl = low.native_implementation.value if low.native_implementation.present else None
    vkind = "transpose_batchmatmul" if nv_impl is not None and (nv_impl.implementation.value_or("") == "TransposeBatchMatMul" or "TransposeBatchMatMul" in nv_impl.native_kinds) else (ports.native_tensor_view.value.port.value if ports.native_tensor_view.present else "")
    abi = SourceLogicalAbi(
        rope_dim=attn.rotary_dim, rotary_dim=attn.rotary_dim, key_dim=rec.dk, value_dim=rec.dv,
        local_k_heads=ker.key_heads if ker is not None else EMPTY_SLOT, local_v_heads=attn.heads,
        state_rows=rec.state_rows if rec.state_rows.present else (Slot.of(cconv.state_rows) if cconv is not None and cconv.state_rows > 0 else EMPTY_SLOT),
        state_history_slots=rec.state_history_slots if rec.state_history_slots.present else (Slot.of(cconv.state_history_slots) if cconv is not None and cconv.state_history_slots > 0 else EMPTY_SLOT),
        kernel_width=rec.kernel_width if rec.kernel_width.present else (Slot.of(cconv.kernel_width) if cconv is not None and cconv.kernel_width > 0 else EMPTY_SLOT),
        noncausal=attn.noncausal, norm_has_weight=pw.norm_has_weight, packed_elements=quant.packed_elements,
        pcp_peer_rows=shard.pcp_peer_rows, correction_bias_elements=moe.correction_bias_elements,
        recurrent_attention_kind=rec.recurrent_attention_kind, moe_transport_kind=moe.moe_transport_kind,
        valid_store_rows=attn.valid_store_rows, region_csa=attn.region_csa,
        norm_parameter_dtype=Slot.of(quant.norm_parameter_dtype.value) if quant.norm_parameter_dtype.present else EMPTY_SLOT,
        graph_active_query_rows=cap.graph_active_query_rows if cap is not None and cap.graph_active_query_rows.present else attn.query_rows,
        graph_captured=cap.graph_captured if cap is not None else EMPTY_SLOT, native_tensor_view_kind=Slot.of(op_enums.parse_attention_view_kind(vkind)) if vkind else EMPTY_SLOT,
        is_mla=Slot.of(ag.mla.present or variant in {"mla_prefill", "mla_decode", "paged_mla", "flash_mla", "dsa_sparse_mla", "mqsmla_v41"}) if ag is not None and variant else (Slot.of(True) if node.semantic_kind == "attention" and attn.kv_lora_rank.value_or(0) > 0 else EMPTY_SLOT),
        mrv2=Slot.of(True) if variant == "flash_mla" else EMPTY_SLOT, native_norm_kind=native_norm_kind(node, nk) if norm_s is not None else EMPTY_SLOT,
        catlass_grouped_gemm=Slot.of(True) if mat is not None and mat.catlass_problem.present else EMPTY_SLOT,
        fuse_swiglu_quant=Slot.of("swiglu" in ex.fusion.fused_members and "quantize" in ex.fusion.fused_members) if ex.fusion.fused_members else EMPTY_SLOT,
        windowed=Slot.of(ag.window_size > 0) if ag is not None else EMPTY_SLOT, max_query_tokens=Slot.of(max((q for q, _ in ag.sequences), default=ag.query_tokens)) if ag is not None else EMPTY_SLOT,
        local_gqa_ratio=Slot.of(ag.num_q_heads // ag.num_kv_heads) if ag is not None and ag.num_kv_heads else EMPTY_SLOT, kv_heads=Slot.of(ag.num_kv_heads) if ag is not None else EMPTY_SLOT,
        kv_lora_rank=attn.kv_lora_rank if attn.kv_lora_rank.present else (Slot.of(ag.prolog.value.kv_lora_rank) if ag is not None and ag.prolog.present else EMPTY_SLOT),
        page_size=attn.page_size if attn.page_size.present else (Slot.of(ag.paged.value.page_size) if ag is not None and ag.paged.present else EMPTY_SLOT),
        pcp=shard.pcp, dcp=shard.dcp_degree, sp=shard.sp if shard.sp.present else (Slot.of(True) if node.semantic_kind == "pad" and shard.sequence_parallel.present and shard.sequence_parallel.value.enabled else EMPTY_SLOT),
        vision_bias_width=ker.vision_bias_width if ker is not None else EMPTY_SLOT, paired_float_sfa=ker.paired_float_sfa if ker is not None else EMPTY_SLOT,
        native_quantize_and_scatter=attn.direct_cache_write, pcp_restore_idx=shard.pcp_restore, candidate_scores_dtype=ker.score_dtype if ker is not None else EMPTY_SLOT,
        dcp_int8_indexer_ports=Slot.of(True) if has_int8_indexer_ports(node, nk) else EMPTY_SLOT,
        norm_has_bias=pw.norm_has_bias, reduction_width=pw.reduction_width, active_requests=ker.native_requests if ker is not None else EMPTY_SLOT,
        token_aligned_rows=ex.token_work.token_aligned_rows, metadata_batch=low.metadata_batch, semantic_family=low.semantic_family, swiglu_boundary=swiglu_boundary_logical(node),
        kernel=Slot.of(low.kernel.value.value) if low.kernel.present else (Slot.of(ncall.native_kinds[0]) if ncall is not None and len(ncall.native_kinds) == 1 else EMPTY_SLOT),
        output_format=quant.output_format, activation_group_size=quant.activation_group_size, linear_method=quant.linear_method,
        graph_physical_query_rows=cap.graph_physical_query_rows if cap is not None else EMPTY_SLOT, value_head_dim=attn.value_head_dim, scale_count=quant.scale_count, moe_comm_method=moe.moe_comm_mode,
        state_dtype=Slot.of(quant.state_dtype.value.value) if quant.state_dtype.present else (Slot.of(rec_k.state_dtype) if rec_k is not None else EMPTY_SLOT),
        comm_stage=Slot.of(op_enums.parse_comm_stage(disp.stage)) if disp is not None else (tr.mc2_phase.value.kind if tr is not None and tr.mc2_phase.present else EMPTY_SLOT),
        kda_caller=Slot.of(KdaCallerAbi.PREPROCESSED_FP32) if ((rec_k is not None and rec_k.kda.present and rec_k.kda.value.caller_variant == KdaCallerAbi.PREPROCESSED_FP32.value) or low.implementation.value_or("").endswith("arch35")) else EMPTY_SLOT,
        dispatch_with_quant=Slot.of(disp.comm_quant_mode > 0) if disp is not None else EMPTY_SLOT, lora=Slot.of(disp.has_lora) if disp is not None else EMPTY_SLOT, mc2_comm_alg=Slot.of(disp.mc2_comm_alg) if disp is not None else EMPTY_SLOT,
    )
    cmode, dmode, ch = quant.comm_quant_mode.value_or(""), quant.dispatch_quant_mode.value_or(""), (ag.channel_quantization if ag is not None else EMPTY_SLOT)
    return replace(
        node.logical_attrs, abi=Slot.of(abi), activation_kind=pw.activation, barrier_role=brole,
        block_size=low.kernel_block_size if low.kernel_block_size.present else (ncall.block_size if ncall is not None else EMPTY_SLOT),
        cache_kind=attn.cache_kind, cache_store_kind=csk, causal=Slot.of(ag.causal) if ag is not None else EMPTY_SLOT,
        comm_dtype=quant.comm_dtype, comm_quant_mode=Slot.of(int(cmode)) if cmode.isdecimal() else (native_mc2_quant_mode(tr.mc2_phase) if tr is not None else EMPTY_SLOT),
        destination_stage=shard.destination_stage, dispatch_quant_mode=Slot.of(int(dmode)) if dmode.isdecimal() else EMPTY_SLOT,
        enable_fused_mc2=moe.fused_mc2_level if moe.fused_mc2_level.present else mm.base.effective_enable_fused_mc2,
        ep=shard.ep if shard.ep.present else mm.base.world_size, fa_quant_mode=Slot.of(op_enums.parse_fa_quant_mode(cache.fa_quant_mode)),
        group_axis=axis, has_bias=pw.bias, head_dim=hdim, hidden_size=pw.hidden_size, hc_mult=pw.hc_mult, has_active_mask=mm.base.use_active_mask,
        kv_dtype=quant.kv_cache_dtype if quant.kv_cache_dtype.present else Slot.of(cache.main_kv_dtype),
        kv_plane_count=pc, kv_pointwise_kind=node.kv_pointwise_kind, linear_role=low.linear_role, local_q_heads=lheads,
        materialization_reason=ports.materialization_reason, projection_role=low.linear_role if axis == Slot.of(AxisName("local_tp")) else EMPTY_SLOT,
        megamoe_geometry_eligible=Slot.of(True) if moe.megamoe_geometry.present else EMPTY_SLOT, native_kind=nk,
        norm_caller_weight_offset=Slot.of(norm_s.gamma_offset) if norm_s is not None else EMPTY_SLOT, norm_weight_dtype=quant.norm_weight_dtype,
        norm_gamma_runtime_format=Slot.of(op_enums.parse_numeric_format(quant.norm_parameter_dtype.value.value)) if quant.norm_parameter_dtype.present else EMPTY_SLOT,
        norm_weight_offset=noff, num_experts=moe.num_experts, num_tokens=ntok, program_kind=low.program_kind, qk_rope_head_dim=attn.rotary_dim,
        prefill_kv_handoff_dtype=cache.prefill_kv_handoff_dtype if node.semantic_kind == "cache_store" and cache.prefill_kv_handoff_dtype.present else EMPTY_SLOT,
        sequence_count=Slot.of(len(ker.sequence_lengths.value)) if ker is not None and ker.packed_gdn_decode_inputs.value_or(False) and ker.sequence_lengths.present else EMPTY_SLOT,
        state_obligation_planes=splanes, vocab_size=ex.token_work.vocab_size, sample_probabilistic=Slot.of(samp_s.consumes_rng) if samp_s is not None else EMPTY_SLOT,
        k=ex.speculation.draft_proposal_tokens if ex.speculation.draft_proposal_tokens.present else (Slot.of(samp_s.num_speculative_tokens) if samp_s is not None else EMPTY_SLOT),
        max_n=ex.speculation.prompt_lookup_max, history_tokens=attn.context_rows, selection_index_read_bytes=attn.selection_index_read_bytes,
        sfa_dcp_active=attn.indexed_attention_geometry.value.sharded_indexer if attn.indexed_attention_geometry.present else EMPTY_SLOT,
        has_kpool_indexer=Slot.of(True) if attn.pool_key_indexer.present or (attn.packed_cache.present and attn.packed_cache.value.region in {"index_pool", "index_pool_scale"}) else EMPTY_SLOT,
        source_views=ports.source_views, transpose_a=ta, transpose_b=tb, reduction_kind=shard.reduce_op, speculative_role=node.speculative_role, top_k=moe.top_k, weight_dtype=quant.weight_dtype,
        is_act_and_mul=Slot.of(True) if mat is not None and mat.mx_quant.present and mat.mx_quant.value.epilogue_activation in {"swiglu", "geglu", "situ"} else EMPTY_SLOT,
        channel_quantization_sha256=Slot.of(canonical_sha256(tuple(p.to_dict() for p in ch.value))) if ch.present else EMPTY_SLOT, iteration_attention_join_rows=jrows,
    )


def _hydrate_stage2_logical_nodes(
    nodes: tuple[LogicalOpNode, ...], phase: StepPhase, cache: CacheDtypeBinding, *,
    model: ModelSpec, bind_iteration_joins: bool = False,
) -> tuple[LogicalOpNode, ...]:
    """Hydrate raw Stage-2 ``Frontend.*_logical`` nodes into Stage-2.5 admitted SSA nodes."""
    del phase
    layers = {layer.index: layer for layer in model.layer_plans}
    barrier_ids = frozenset(n.op_id for n in nodes if n.semantic_kind == "barrier")
    attn_rows: dict[str, int] = {}
    hydrated: list[LogicalOpNode] = []
    for node in nodes:
        if node.logical_attrs.abi.present:
            hydrated.append(node)
            continue
        ctrl_set = barrier_ids | {e.predecessor.value for e in node.ports.control_edges.value_or(())} | set(node.control_deps)
        data = tuple(d for d in node.data_deps if d not in ctrl_set)
        ctrl = tuple(dict.fromkeys((*node.control_deps, *(d for d in node.data_deps if d in ctrl_set)), True))
        if node.semantic_kind != "barrier" and any(p in barrier_ids for _, p, _ in node.input_producers):
            drop = {i for i, p, _ in node.input_producers if p in barrier_ids}
            l_in = tuple(s for i, s in enumerate(node.logical_inputs) if i not in drop)
            kept = {old: new for new, old in enumerate(i for i in range(len(node.logical_inputs)) if i not in drop)}
            in_prods = tuple((kept[i], p, pn) for i, p, pn in node.input_producers if i in kept)
        else:
            l_in, in_prods = node.logical_inputs, node.input_producers
        ex, shard = node.execution, node.sharding
        attn, low, moe, pw, rec = ex.attention, ex.lowering, ex.moe, ex.pointwise, ex.recurrent
        ker = ex.kernels.value if ex.kernels.present else None
        axis = shard.group_axis if shard.group_axis.present else shard.comm_axis
        kind: str = ex.fusion.fusion_role.text_or(node.semantic_kind)
        nk = low.native_kind
        if not nk.present and node.semantic_kind == "elementwise":
            nk = Slot.of(SymbolName("l2norm_fwd")) if rec.batch_chunk_norm.present else (Slot.of(SymbolName("RealDiv")) if moe.ffn_role == Slot.of("route_normalize") else EMPTY_SLOT)
        nk_txt = nk.value.value if nk.present else ""
        ag = attn.attention_contract.value.geometry if attn.attention_contract.present else None
        rec_k = ker.recurrent.value if ker is not None and ker.recurrent.present else None
        sem = node.semantics.value if node.semantics.present else None
        if isinstance(sem, VectorSemantics) and len(sem.terms) == 1 and (sem.situ.present or sem.terms[0].operation == "slice") and low.semantic_family.present:
            kind = low.semantic_family.value.value
        elif rec.state_contract.text_or("") == "state_publish" and rec.recurrent_attention_kind.text_or("") == "gdn":
            kind = "ssm_state_commit"
        elif moe.megamoe_geometry.present:
            kind = "megamoe"
        elif rec_k is not None and rec_k.variant == "recover_ssm_commit":
            kind = "recover_ssm"
        elif (ag is not None and ag.prolog.present) or kind == "mla_prolog_composite" or nk_txt in _MLA_PROLOG_NATIVES:
            kind = "mla_prolog"
        elif kind == "elementwise" and pw.norm_type == Slot.of("rmsnorm") and pw.gate_present.value_or(False):
            kind = "gated_rmsnorm"
        elif kind == "elementwise" and not nk_txt and ((rec_k is not None and rec_k.causal_conv.present) or rec.kernel_width.present):
            kind = "short_convolution"
        elif kind == "attention" and ag is not None and ag.variant in {"paged_mla", "flash_mla"}:
            kind = "paged_mla"
        elif kind == "attention" and (low.program_kind.text_or("") in {"indexed_attention", "latent_attention", "dense_latent_attention_generic"} or (ker is not None and ker.mla_attention_mode.present) or (ag is not None and ag.mla.present)):
            kind = "mla"
        elif kind == "multiply":
            kind = "mul"
        la = layer.attention if (layer := layers.get(node.layer_idx)) is not None else None
        refined: op_enums.KernelFamily = (
            "dcp" if axis == Slot.of(AxisName("dcp")) or (kind == "mla" and shard.dcp_degree.value_or(1) > 1) or kind in {"dcp_attention", "dcp_logsumexp_attention_update"}
            else ("mla" if la == "mla" else "gqa") if kind == "attention"
            else ("kda" if la == "kda" else "gdn") if kind in {"recurrent_vector", "recurrent_scan", "linear_attention"} and la in {"kda", "gdn"}
            else parse_kernel_family(kind)
        )
        p_shape, p_dtype = fr.node_primary_shape(node), fr.node_primary_dtype(node)
        jrows: Slot[int] = EMPTY_SLOT
        if bind_iteration_joins:
            op_rows = p_shape[0] if p_shape else 0
            if node.semantic_kind == "attention":
                attn_rows[node.op_id] = attn.query_rows.value_or(op_rows)
            if node.semantic_kind == "output_projection" and len(data) > 1 and all(d in attn_rows for d in data) and (rsum := sum(attn_rows[d] for d in data)) == op_rows:
                jrows = Slot.of(rsum)
        attrs = _hydrate_stage2_node_attrs(node, cache, nk, p_shape, p_dtype, jrows)
        pub = node.published_call_output_port if node.published_call_output_port.present else (Slot.of(node.ports.published_call_output.value.value) if node.ports.published_call_output.present else EMPTY_SLOT)
        hydrated.append(replace(
            node, semantic_kind=refined, logical_inputs=l_in, data_deps=data, control_deps=ctrl,
            quant_role=low.structure_role.value if low.structure_role.present else node.quant_role, input_producers=in_prods,
            is_component_exit=node.is_component_exit or node.ports.component_exit.value_or(False), published_call_output_port=pub, logical_attrs=attrs,
        ))
    return tuple(hydrated)


def _causal_order_logical(nodes: tuple[LogicalOpNode, ...]) -> tuple[LogicalOpNode, ...]:
    pos = {n.op_id: i for i, n in enumerate(nodes)}
    if all(pos[d] < i for i, n in enumerate(nodes) for d in (*n.data_deps, *n.control_deps, *(e.predecessor.value for e in n.ports.control_edges.value_or(()))) if d in pos):
        return nodes
    by_id = {n.op_id: n for n in nodes}
    deps = {n.op_id: tuple(d for d in (*n.data_deps, *n.control_deps, *(e.predecessor.value for e in n.ports.control_edges.value_or(()))) if d in by_id) for n in nodes}
    return tuple(by_id[k] for k in TopologicalSorter(deps).static_order())


def _canonical_stack_revision(stack_id: str, revision: str) -> str:
    canonical_default = DEFAULT_STACK_ID.replace("-", "_")
    if stack_id.replace("-", "_") == canonical_default and revision.replace("-", "_") in {
        "nightly", f"{canonical_default}@nightly",
    }:
        return StackReleasePin.ASCEND_NIGHTLY.value
    return revision


def _apply_release_track_isolation_logical(
    nodes: tuple[LogicalOpNode, ...], *, soc_arch: str, feature_plan: ResolvedFeaturePlan, stack_revision: str,
) -> tuple[LogicalOpNode, ...]:
    if not any(n.semantic_kind == "event" for n in nodes):
        return apply_release_track_isolation_logical(
            nodes, soc_arch=soc_arch, feature_plan=feature_plan, stack_revision=stack_revision,
        )
    # Keep MSO fork event nodes immediately after their norm producer so nightly
    # stream-0 superkernel entry markers attach to the first non-event op (router)
    # instead of delaying the shared-expert fork event.
    detached: dict[str, list[LogicalOpNode]] = {}
    filtered: list[LogicalOpNode] = []
    idx = 0
    count = len(nodes)
    while idx < count:
        node = nodes[idx]
        filtered.append(node)
        if node.execution.pointwise.hc_role == Slot.of("gate_mix") or node.semantic_kind in _NIGHTLY_MOE_NORM_FAMILIES:
            anchor_id = node.op_id
            seen_ids = {anchor_id}
            nxt = idx + 1
            while nxt < count and nodes[nxt].semantic_kind == "event":
                ev = nodes[nxt]
                deps = (*ev.data_deps, *ev.control_deps)
                if deps and all(d in seen_ids for d in deps):
                    detached.setdefault(anchor_id, []).append(ev)
                    seen_ids.add(ev.op_id)
                    nxt += 1
                else:
                    break
            idx = nxt
            continue
        idx += 1
    rewritten = apply_release_track_isolation_logical(
        tuple(filtered), soc_arch=soc_arch, feature_plan=feature_plan, stack_revision=stack_revision,
    )
    if not detached:
        return rewritten
    restored: list[LogicalOpNode] = []
    for node in rewritten:
        restored.append(node)
        if (events := detached.get(node.op_id)) is not None:
            restored.extend(events)
    return tuple(restored)


_CLEAN_SHEET_FFN_ACTIVATIONS: frozenset[str] = frozenset({"situ", "swiglu", "geglu", "gelu", "silu"})
_CLEAN_SHEET_GATED_ACTIVATIONS: frozenset[str] = frozenset({"situ", "swiglu", "geglu"})
_NORM_KINDS: frozenset[str] = frozenset({"rmsnorm", "rmsnorm_quant", "add_rmsnorm", "add_rmsnorm_quant"})
_ATTN_EXEC_KINDS: frozenset[str] = frozenset({"attention", "mla", "paged_mla", "dsa_sparse_mla"})
_FFN_ACT_KINDS: frozenset[str] = _CLEAN_SHEET_FFN_ACTIVATIONS | frozenset({"act_and_mul"})


def _is_ffn_act_node(node: LogicalOpNode) -> bool:
    return (
        node.semantic_kind in _FFN_ACT_KINDS
        or node.execution.pointwise.activation.text_or("") in _CLEAN_SHEET_FFN_ACTIVATIONS
    )


def _node_consumers(
    consumers_by_id: Mapping[str, tuple[LogicalOpNode, ...]], op_id: str,
) -> tuple[LogicalOpNode, ...]:
    found = consumers_by_id.get(op_id)
    return () if found is None else found


def _reaches_semantic_kind(
    starts: Sequence[LogicalOpNode],
    consumers_by_id: Mapping[str, tuple[LogicalOpNode, ...]],
    targets: frozenset[str],
    *,
    passthrough: frozenset[str] = frozenset({"view", "rotary", "quantize", "cast", "rmsnorm", "rmsnorm_quant", "gemm", "mla_prolog"}),
    max_hops: int = 5,
) -> bool:
    visited: set[str] = set()
    frontier: list[tuple[LogicalOpNode, int]] = [(n, 0) for n in starts]
    while frontier:
        cur, depth = frontier.pop()
        if cur.op_id in visited:
            continue
        visited.add(cur.op_id)
        if cur.semantic_kind in targets:
            return True
        if depth >= max_hops or cur.semantic_kind not in passthrough:
            continue
        for nxt in _node_consumers(consumers_by_id, cur.op_id):
            if nxt.op_id not in visited:
                frontier.append((nxt, depth + 1))
    return False


def _clean_sheet_local_tp_role(
    node: LogicalOpNode,
    *,
    by_id: Mapping[str, LogicalOpNode] = MappingProxyType({}),
    consumers_by_id: Mapping[str, tuple[LogicalOpNode, ...]] = MappingProxyType({}),
) -> tuple[str, Literal["gate_up", "down"] | None, Literal["dense_mlp", "shared_expert"] | None]:
    lr = node.execution.lowering.linear_role.value.value if node.execution.lowering.linear_role.present else ""
    # Parameter selectors name projections. The capsule publishes the
    # logical GQA role, while the partitioner consumes quant categories.
    if lr == "gqa.output":
        return "attn.o", None, None
    if lr == "gqa.qkv":
        return "attn.qkv", None, None
    if lr == "dense_mlp.gate_up":
        return "dense_mlp.gate_up", "gate_up", "dense_mlp"
    if lr == "dense_mlp.down":
        return "dense_mlp.down", "down", "dense_mlp"
    if lr == "shared_expert.gate_up":
        return "shared_expert.gate_up", "gate_up", "shared_expert"
    if lr == "shared_expert.down":
        return "shared_expert.down", "down", "shared_expert"
    if lr:
        return lr, None, None
    cons = _node_consumers(consumers_by_id, node.op_id)
    if any(
        _is_ffn_act_node(c) or (c.semantic_kind == "cast" and any(_is_ffn_act_node(cc) for cc in _node_consumers(consumers_by_id, c.op_id)))
        for c in cons
    ):
        return "dense_mlp.gate_up", "gate_up", "dense_mlp"
    deps = tuple(by_id[d] for d in node.data_deps if d in by_id)
    if any(
        _is_ffn_act_node(p) or (p.semantic_kind in {"quantize", "cast"} and any(_is_ffn_act_node(pp) for pp in (by_id[d] for d in p.data_deps if d in by_id)))
        for p in deps
    ):
        return "dense_mlp.down", "down", "dense_mlp"
    norm_chain = tuple(
        c for c in cons
        if c.semantic_kind in _NORM_KINDS
        or (c.semantic_kind == "view" and any(cc.semantic_kind in _NORM_KINDS for cc in _node_consumers(consumers_by_id, c.op_id)))
    )
    if norm_chain and _reaches_semantic_kind(norm_chain, consumers_by_id, _ATTN_EXEC_KINDS | frozenset({"cache_store", "kv_cache_write", "mla_prolog"})):
        return "mla.q_a", None, None
    if any(
        p.semantic_kind in _NORM_KINDS
        or (p.semantic_kind in {"quantize", "cast"} and any(by_id[d].semantic_kind in _NORM_KINDS for d in p.data_deps if d in by_id))
        for p in deps
    ) and _reaches_semantic_kind(cons, consumers_by_id, _ATTN_EXEC_KINDS, passthrough=frozenset({"view", "rotary", "quantize", "cast", "gemm", "mla_prolog"})):
        return "mla.q_b", None, None
    if any(
        c.semantic_kind in _ATTN_EXEC_KINDS or (c.semantic_kind == "transpose" and _reaches_semantic_kind((c,), consumers_by_id, _ATTN_EXEC_KINDS))
        for c in cons
    ) and any(p.semantic_kind in {"rmsnorm", "rmsnorm_quant", "cache_store"} for p in deps):
        return "mla.kv_b", None, None
    if any(
        p.semantic_kind in _ATTN_EXEC_KINDS
        or p.semantic_kind == "attention_merge"
        or (p.execution.kernels.present and p.execution.kernels.value.dcp_lse_merge.present)
        or (
            p.semantic_kind in {"view", "cast"}
            and any(
                by_id[d].semantic_kind in _ATTN_EXEC_KINDS
                or by_id[d].semantic_kind == "attention_merge"
                or (by_id[d].execution.kernels.present and by_id[d].execution.kernels.value.dcp_lse_merge.present)
                for d in p.data_deps if d in by_id
            )
        )
        for p in deps
    ):
        return "mla.o", None, None
    return "", None, None


def _prepare_local_tp_rank_nodes(
    nodes: tuple[LogicalOpNode, ...], *, case: Case, policy: PerLinearShardingPolicy | None,
) -> tuple[tuple[LogicalOpNode, ...], bool]:
    qspec = case.model.quant.value if case.model.quant.present else None
    is_fp8_block = bool(qspec is not None and qspec.weight_format == "fp8_e4m3" and qspec.weight_block)
    fp8_wt = DTypeCode.FP8_E4M3
    fp8_fmt = op_enums.parse_numeric_format(fp8_wt.value)
    fp8_method: Literal["fp8"] = "fp8"
    by_id: dict[str, LogicalOpNode] = {n.op_id: n for n in nodes}
    consumers_mut: dict[str, list[LogicalOpNode]] = {}
    for n in nodes:
        for d in n.data_deps:
            consumers_mut.setdefault(d, []).append(n)
    consumers_by_id: dict[str, tuple[LogicalOpNode, ...]] = {k: tuple(v) for k, v in consumers_mut.items()}
    out: list[LogicalOpNode] = []
    matched_any = False
    matched_gate_up_ids: set[str] = set()
    for node in nodes:
        if node.semantic_kind == "gemm" and not node.sharding.local_tp_applied.value_or(False):
            cat, ffn_role, ffn_cat = _clean_sheet_local_tp_role(node, by_id=by_id, consumers_by_id=consumers_by_id)
            cand = node
            if cat and (not cand.execution.matrix.present or not cand.execution.matrix.value.quant_category.present):
                mat = cand.execution.matrix.value_or(MatrixExecutionDeclaration())
                cand = replace(cand, execution=replace(cand.execution, matrix=Slot.of(replace(mat, quant_category=Slot.of(ResourceKey(cat))))))
            if ffn_role is not None and ffn_cat is not None and not cand.execution.moe.ffn_role.present:
                cand = replace(
                    cand,
                    execution=replace(cand.execution, moe=replace(cand.execution.moe, ffn_role=Slot.of(ffn_role), ffn_category=Slot.of(ffn_cat))),
                )
            role = _role_logical(cand)
            if role and _effective_factor_logical(cand, role, case.runtime, case.model, policy)[0] > 1:
                matched_any = True
                if cand.execution.moe.ffn_role.text_or("") == "gate_up":
                    matched_gate_up_ids.add(cand.op_id)
                cand = replace(cand, ports=replace(cand.ports, tensor_inputs=(), tensor_outputs=()))
                if (
                    is_fp8_block and qspec is not None and role != "draft_logits" and cand.logical_inputs
                    and cand.quant.weight_dtype.value_or(DTypeCode.BF16) == DTypeCode.BF16
                ):
                    inp = cand.logical_inputs[0]
                    q_id = f"{cand.op_id}_quant"
                    rows, k_dim = inp.shape[0], inp.shape[-1]
                    block_k = qspec.weight_block[1] if qspec.weight_block else 128
                    sc_cols = (k_dim + block_k - 1) // block_k
                    sc_spec = TensorSpec("activation_scales", (rows, sc_cols), DTypeCode.FP32, rows * sc_cols * 4)
                    out_dt = cand.logical_outputs[0].dtype if cand.logical_outputs else DTypeCode.BF16
                    out.append(LogicalOpNode(
                        q_id, "quantize", cand.layer_idx, cand.role,
                        (inp,), (TensorSpec("payload", inp.shape, fp8_wt, rows * k_dim), sc_spec),
                        cand.data_deps, cand.control_deps, "quantize",
                        input_producers=cand.input_producers,
                        ports=OpPortContract(input_bindings=cand.ports.input_bindings),
                        quant=OpQuantContract(
                            input_format=Slot.of(op_enums.parse_numeric_format(inp.dtype.value)),
                            output_format=Slot.of(fp8_fmt),
                            activation_scale_format=Slot.of(DTypeCode.FP32),
                            activation_group_size=Slot.of(block_k),
                            activation_scale_shape=Slot.of((rows, sc_cols)),
                            activation_scale_bytes=Slot.of(float(rows * sc_cols * 4)),
                        ),
                        stage=cand.stage, requests=cand.requests, stream=cand.stream, capture=cand.capture,
                    ))
                    raw_abi = cand.logical_attrs.abi.value if cand.logical_attrs.abi.present else None
                    abi = raw_abi if isinstance(raw_abi, SourceLogicalAbi) else SourceLogicalAbi()
                    cand = replace(
                        cand,
                        logical_inputs=(TensorSpec("payload", inp.shape, fp8_wt, rows * k_dim), sc_spec),
                        data_deps=(q_id,),
                        input_producers=((0, q_id, "payload"), (1, q_id, "activation_scales")),
                        logical_attrs=replace(
                            cand.logical_attrs,
                            weight_dtype=Slot.of(fp8_wt),
                            abi=Slot.of(replace(abi, output_format=Slot.of(out_dt.value), activation_group_size=Slot.of(block_k), linear_method=Slot.of(fp8_method))),
                        ),
                        ports=replace(cand.ports, input_bindings=Slot.of((
                            PortBindingRecord(NodeId(q_id), PortName("payload")),
                            PortBindingRecord(NodeId(q_id), PortName("activation_scales")),
                        ))),
                        quant=replace(
                            cand.quant,
                            weight_dtype=Slot.of(fp8_wt),
                            weight_format=Slot.of(fp8_fmt),
                            compute_dtype=Slot.of(fp8_wt),
                            compute_format=Slot.of(fp8_fmt),
                            input_dtype=EMPTY_SLOT, output_dtype=EMPTY_SLOT,
                            input_format=Slot.of(fp8_fmt),
                            activation_format=Slot.of(fp8_wt),
                            output_format=Slot.of(op_enums.parse_numeric_format(out_dt.value)),
                            weight_layout=Slot.of("NZ"),
                            linear_method=Slot.of(fp8_method),
                            weight_block=Slot.of(qspec.weight_block),
                            scale_format=Slot.of(DTypeCode.FP32),
                            activation_scale_format=Slot.of(DTypeCode.FP32),
                            weight_scale_format=Slot.of(DTypeCode.FP32),
                            activation_group_size=Slot.of(block_k),
                            activation_scale_shape=Slot.of((rows, sc_cols)),
                            activation_scale_bytes=Slot.of(float(rows * sc_cols * 4)),
                        ),
                    )
                node = cand
        elif (
            node.semantic_kind == "cast" and len(node.data_deps) == 1
            and node.data_deps[0] in matched_gate_up_ids
        ):
            matched_gate_up_ids.add(node.op_id)
        elif (
            node.semantic_kind in _CLEAN_SHEET_FFN_ACTIVATIONS
            and not node.execution.moe.ffn_role.present
            and node.data_deps and all(dep in matched_gate_up_ids for dep in node.data_deps)
        ):
            node = replace(
                node,
                execution=replace(node.execution, moe=replace(node.execution.moe, ffn_role=Slot.of("activation"))),
                ports=replace(node.ports, tensor_inputs=(), tensor_outputs=()),
            )
        out.append(node)
    return tuple(out), matched_any


def _scale_rewritten_local_tp_capture(node: LogicalOpNode) -> LogicalOpNode:
    width = node.sharding.local_tp_width.value_or(1)
    if width <= 1:
        return node
    if node.ports.tensor_inputs or node.ports.tensor_outputs:
        node = replace(node, ports=replace(node.ports, tensor_inputs=(), tensor_outputs=()))
    if not node.capture.present:
        return node
    cap = node.capture.value
    active = cap.graph_active_query_rows.value_or(0)
    physical = cap.graph_physical_query_rows.value_or(0)
    if active <= 0 or physical <= 0:
        return node
    in_rows = node.logical_inputs[0].shape[0] if node.logical_inputs and node.logical_inputs[0].shape else 0
    out_rows = node.logical_outputs[0].shape[0] if node.logical_outputs and node.logical_outputs[0].shape else 0
    is_exit_comm = (
        node.semantic_kind in {"reduce_scatter", "allreduce"}
        or (node.semantic_kind == "alltoall" and in_rows > out_rows > 0)
    )
    if is_exit_comm:
        return node
    scaled_active, scaled_physical = Slot.of(active * width), Slot.of(physical * width)
    scaled_cap = replace(cap, graph_active_query_rows=scaled_active, graph_physical_query_rows=scaled_physical)
    attrs = node.logical_attrs
    if (
        attrs.abi.present
        and isinstance(raw_abi := attrs.abi.value, SourceLogicalAbi)
        and (raw_abi.graph_active_query_rows.present or raw_abi.graph_physical_query_rows.present)
    ):
        attrs = replace(
            attrs,
            abi=Slot.of(replace(
                raw_abi,
                graph_active_query_rows=scaled_active if raw_abi.graph_active_query_rows.present else EMPTY_SLOT,
                graph_physical_query_rows=scaled_physical if raw_abi.graph_physical_query_rows.present else EMPTY_SLOT,
            )),
        )
    return replace(node, capture=Slot.of(scaled_cap), logical_attrs=attrs)


def _sync_local_tp_ssa_nodes(
    nodes: tuple[LogicalOpNode, ...], orig_nodes: tuple[LogicalOpNode, ...],
) -> tuple[LogicalOpNode, ...]:
    orig_by_id = {node.op_id: node for node in orig_nodes}
    by_id = {node.op_id: node for node in nodes}
    synced: list[LogicalOpNode] = []
    for node in nodes:
        rewritten_node = orig_by_id.get(node.op_id) != node
        if rewritten_node:
            node = _scale_rewritten_local_tp_capture(node)
        sb = (
            tuple(replace(entry, consumer_op_id=node.op_id) for entry in node.source_bindings)
            if any(entry.consumer_op_id != node.op_id for entry in node.source_bindings)
            else node.source_bindings
        )
        if node.input_producers:
            l_in = list(node.logical_inputs)
            in_prods = list(node.input_producers)
            changed = False
            sync_shape = rewritten_node and node.semantic_kind in _CLEAN_SHEET_GATED_ACTIVATIONS
            for pos, (idx, src, port) in enumerate(node.input_producers):
                prod = by_id.get(src)
                if prod is None:
                    continue
                match = next((o for o in prod.logical_outputs if o.name == port), prod.logical_outputs[0] if prod.logical_outputs else None)
                if match is None:
                    continue
                if match.name != port:
                    in_prods[pos] = (idx, src, match.name)
                    changed = True
                while len(l_in) <= idx:
                    l_in.append(match)
                    changed = True
                if (
                    l_in[idx].name != match.name or l_in[idx].dtype != match.dtype
                    or (sync_shape and l_in[idx].shape != match.shape)
                ):
                    l_in[idx] = replace(
                        l_in[idx],
                        name=match.name,
                        dtype=match.dtype,
                        shape=match.shape if sync_shape else l_in[idx].shape,
                        logical_bytes=match.logical_bytes if sync_shape else l_in[idx].logical_bytes,
                    )
                    changed = True
            if changed or sb is not node.source_bindings:
                node = replace(node, logical_inputs=tuple(l_in), input_producers=tuple(in_prods), source_bindings=sb)
        elif sb is not node.source_bindings:
            node = replace(node, source_bindings=sb)
        synced.append(node)
    return tuple(synced)


def _apply_parallel_sharding_logical(
    nodes_by_rank: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...], *, case: Case,
) -> tuple[tuple[int, tuple[LogicalOpNode, ...]], ...]:
    if case.runtime.parallel.pp > 1:
        nodes_by_rank = tuple((rank, lower_pipeline_selections(ns)) for rank, ns in nodes_by_rank)
    policy = local_projection_policy(case.runtime)
    has_non_vocab = any(
        role not in {"logits", "draft_logits"} and width > 1
        for role, width in case.runtime.parallel.linear_sharding.placements
    )
    if policy is None and not has_non_vocab and vocab_tp_width(case.runtime) == 1:
        return nodes_by_rank
    prepared: dict[int, tuple[LogicalOpNode, ...]] = {}
    matched_any = False
    for replica, ns in nodes_by_rank:
        prep_ns, matched = _prepare_local_tp_rank_nodes(ns, case=case, policy=policy)
        prepared[replica] = prep_ns
        matched_any = matched_any or matched
    if not matched_any:
        return nodes_by_rank
    rewritten = lower_local_projection_tp_cohort_logical(
        prepared, model=case.model, runtime=case.runtime, machine=case.machine, policy=policy,
    )
    return tuple((replica, _sync_local_tp_ssa_nodes(rewritten[replica], ns)) for replica, ns in nodes_by_rank)


def _lower_rank_nodes_logical(
    nodes: tuple[LogicalOpNode, ...], *, case: Case, hw: ResolvedHardwareEnv,
    environment: ResolvedStepEnvironment, resource_fusion: bool,
) -> tuple[LogicalOpNode, ...]:
    """Execute resource fusion, source-call expansion, cache-pool, and track-isolation in one SSA pass."""
    work = _causal_order_logical(apply_resource_fusion_logical(nodes, case.runtime, feature_plan=environment.feature_plan)) if resource_fusion else nodes
    if any(n.source_boundary == "call" for n in work):
        work = expand_source_calls_logical(work)
    work = bind_iteration_cache_pool_logical(work, case.model, environment.cache_state_abis, arch=hw.soc_arch, flat_slab=hw.soc_arch == "A5" and environment.feature_plan.essence.kv_cache.kv_pool_storage == "flat_slab")
    return _apply_release_track_isolation_logical(work, soc_arch=hw.soc_arch, feature_plan=environment.feature_plan, stack_revision=stack_revision_text(environment.stack_state.stack_revision, case.runtime.stack_version))


def _sparse_span_digest(ranks: Iterable[tuple[int, Sequence[LogicalOpNode]]]) -> str:
    return canonical_sha256(tuple(
        (replica, item.op_id, *slots)
        for replica, items in ranks for item in items
        for slots in ((
            item.execution.attention.sparse_mode, item.execution.attention.indexed_attention_geometry,
            item.execution.attention.scorer_geometry, item.execution.attention.lightning_indexer_work,
            item.execution.attention.quant_indexer_work, item.execution.memory.sparse_kv_offload,
            item.ports.topk_ids_producer, item.quant.topk_ids_dtype,
        ),) if any(slot.present for slot in slots)
    ))


def _project_capture_regions_core(
    kernels_by_rank: tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...],
    source_ops: Mapping[tuple[int, str], LogicalOpNode],
    capture: Mapping[tuple[int, str], PhysicalCaptureDeclaration],
    *, model: ModelSpec | None = None, arch_family: str = "",
) -> tuple[tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...], tuple[tuple[OccurrenceKey, CaptureSegmentKey], ...]]:
    mm_inputs = model is not None and _supports_multimodal_inputs(model)
    norm = next((v for k, v in model.catalog_facts if k == "normalization"), None) if model is not None else None
    eager_final_norm = model is not None and (
        any(p.residual_block_size > 0 for p in model.layer_plans)
        or (isinstance(norm, Mapping) and norm.get("norm_weight_offset") == 1.0 and norm.get("norm_multiply_before_output_cast") is True)
    )
    engram_host_eager = arch_family.upper() != "A5"
    segments: list[tuple[OccurrenceKey, CaptureSegmentKey]] = []
    ranks: list[tuple[int, tuple[PhysicalKernelOp, ...]]] = []
    for rank, kernels in kernels_by_rank:
        bound: list[PhysicalKernelOp] = []
        for k in kernels:
            direct_key = (k.occurrence_key[0], k.occurrence_key[-1])
            key = direct_key if direct_key in capture or direct_key in source_ops else (k.occurrence_key[0], _capture_parent_id(k))
            src_op, binding = source_ops.get(key), capture.get(key)
            if src_op is not None and src_op.execution.rewrite.present and src_op.execution.rewrite.value.owner_id.present:
                owner_key = (k.occurrence_key[0], src_op.execution.rewrite.value.owner_id.value.value)
                src_op = LookupResult.find(source_ops, owner_key).value_or(src_op)
            if _is_eager_capture_boundary(k, src_op, mm_inputs=mm_inputs, eager_final_norm=eager_final_norm, engram_host_eager=engram_host_eager):
                if k.capture_mode != "eager":
                    k = replace(k, capture_mode="eager")
            elif binding is not None:
                mode = binding.mode.value_or(k.capture_mode)
                src_cap = fr.node_capture(src_op) if src_op is not None else None
                elig = (
                    Slot.of(CaptureEligibility(True, mode, "aclgraph_replay", requires_mutable_task_update=binding.requires_mutable_task_update.value_or(False)))
                    if mode != "eager" and not k.capture_eligibility.present and binding.graph_captured.value_or(False) and src_cap is not None and src_cap.producer_scope == "draft"
                    else k.capture_eligibility
                )
                if mode != k.capture_mode or elig is not k.capture_eligibility:
                    k = replace(k, capture_mode=mode, capture_eligibility=elig)
                if mode != "eager":
                    segments.append((k.occurrence_key, binding.segment.value))
            bound.append(k)
        ranks.append((rank, tuple(bound)))
    return tuple(ranks), tuple(segments)


def _bind_gate_linear_output(case: Case) -> Case:
    if (case.machine.arch_family.upper() != "A3" or case.model.activation_dtype != "bf16"
            or case.model.cache_policy.cache_allocator != "paired_sfa"
            or not any(layer.residual_block_size and layer.attention == "kda" for layer in case.model.layer_plans)):
        return case
    layers = LayerSequence.from_layers(
        replace(layer, router_dtype="bf16", router_output_dtype="fp32")
        if layer.ffn == "moe" and not layer.router_output_dtype
        else layer for layer in case.model.layer_plans
    )
    return replace(case, model=replace(case.model, layer_plans=layers))


def _bind_default_speculative_companion(case: Case) -> Case:
    """Return case unchanged; clean-sheet ``sim/resolve`` owns companion binding."""
    return case


def _bind_case_execution_policy(case: Case, policy: EngineFeatureEssenceIR) -> Case:
    return replace(case, runtime=replace(_bind_microbatch_schedule(case, policy.microbatch).runtime, engine_feature_essence=Slot.of(policy)))


def _bind_prefill_cache_store(case: Case, abi: CacheDtypeBinding) -> Case:
    """Bind a split producer's local KV store independently of its wire format."""
    if not abi.prefill_kv_handoff_dtype.present:
        return case
    dtype_val = abi.main_kv_dtype.value
    updated_policy = case.model.cache_policy.with_region(
        CacheRegionFormatSpec(region_key="gqa_kv:prefill", dtype=dtype_val),
    )
    return replace(case, model=replace(case.model, cache_policy=updated_policy))


def _bind_cache_runtime(case: Case, cache: CacheDtypeBinding) -> Case:
    case = _bind_prefill_cache_store(case, cache)
    needs_blk = cache.kv_pool_num_blocks.present and cache.kv_block_size_tokens != case.runtime.kv_block_size
    return replace(case, runtime=replace(case.runtime, kv_block_size=cache.kv_block_size_tokens)) if needs_blk else case


def _bind_diffusion_features(case: Case, features: DiffusionFeatureConfig) -> Case:
    rt, model = case.runtime, case.model
    receipt = rt.spine_contract.value if rt.spine_contract.present else SingleSpineContractReceipt()
    req_opts = receipt.requested_options
    prev = req_opts.diffusion_options.value if req_opts.diffusion_options.present else DiffusionRequestedOptions()
    sp_op: Literal["no_sparse", "block_sparse", "rainfusion", "ada_bsa", "eagle_bsa", "eagle_qbsa"] = (
        "no_sparse" if features.sparse_attention_op == "none" else features.sparse_attention_op)
    blk = Slot.of(features.sparse_attention_block_size) if features.sparse_attention_block_size > 0 else prev.block_size
    upd = replace(prev, denoise_timesteps=Slot.of(features.infer_steps), cfg_branches=Slot.of(features.cfg_branches), sparse_attention_op=sp_op,
                  block_size=blk, step_cache_warmup=Slot.of(features.teacache_warmup_steps), step_cache_interval=Slot.of(features.step_cache_interval))
    if model.lowering_hints.dit_config.present:
        dit = model.lowering_hints.dit_config.value
        cfg_p = dit.cfg_parallel if (features.cfg_parallel and dit.cfg_parallel > 1) else (features.cfg_branches if features.cfg_parallel else 1)
        cm: Literal["no_cache", "teacache", "step_cache", "taylorseer"] = (
            "no_cache" if features.dit_cache_method == "none" else features.dit_cache_method)
        u_dit = replace(dit, infer_steps=features.infer_steps, denoise_timesteps=features.infer_steps, ulysses_degree=features.ulysses_degree,
                        ring_degree=features.ring_degree, cfg_branches=features.cfg_branches, cfg_parallel=cfg_p, dit_cache_method=cm,
                        teacache_rel_l1_thresh=features.teacache_rel_l1_thresh, teacache_warmup_steps=features.teacache_warmup_steps,
                        step_cache_interval=features.step_cache_interval, sparse_attention_op=sp_op,
                        sparse_attention_block_size=features.sparse_attention_block_size, sparse_attention_keep_blocks=features.sparse_attention_keep_blocks)
        model = replace(model, lowering_hints=replace(model.lowering_hints, dit_config=Slot.of(u_dit)))
    u_rec = replace(receipt, requested_options=replace(req_opts, diffusion_options=Slot.of(upd)))
    return replace(case, model=model, runtime=replace(rt, spine_contract=Slot.of(u_rec)))


def _prepared_regions(
    step: Slot[RewrittenStep], case: Case, stack_id: str,
) -> tuple[PhysicalRegionMembership, ...]:
    if not step.present:
        return ()
    quant = step.value.base.runtime_quant_plan
    regions = _extract_prepared_semantic_regions(
        step.value, effective_case=case, runtime_quant_plan=quant.value if quant.present else None,
        stack_id=stack_id,
    )
    return tuple(
        PhysicalRegionMembership(
            region.region_id, region.kind, region.scope, region.stage, region.layer,
            region.op_ids, region.entry_op_ids, region.exit_op_ids, replica=region.replica, die=region.die,
        )
        for region in regions
    )


def _resident_capacity(
    case: Case, graph: LogicalModelGraph, plan: PhysicalKernelPlan, views: Mapping[int, tuple[RequestView, ...]],
) -> ResidentMemoryLedger:
    tokens = max((sum(v.logical_q_len + v.draft_proposal_tokens for v in group) for group in views.values()), default=0)
    memory = engine_Memory(case, workspace_tokens=max(1, tokens))
    return memory.resident_memory_ledger(graph, plan, views, scheduled_by_die={})


def _checkpoint_buffers(case: Case, quant_plan: RuntimeQuantPlan) -> tuple[PersistentBufferSpec, ...]:
    return tuple(
        PersistentBufferSpec(abi.producer_key, p.plane_id, rank, PhysicalTensorLayout(p.plane_id, p.logical_shape, p.physical_shape, p.layout, p.dtype, p.bytes_per_unit, p.bytes_per_unit))
        for abi in quant_plan.recurrent_state_abi for p in abi.planes if p.plane_id == "gdn_prefill_checkpoint_workspace"
        for replica in range(case.runtime.parallel.dp) for rank in Topology(case.machine, case.runtime.parallel).ranks(replica, abi.placement.pp_stage)
    )


_P = ParamSpec("_P")
_Task = TypeVar("_Task")
_R = TypeVar("_R")
_CompareArg = TypeVar("_CompareArg")


if TYPE_CHECKING:
    from mindie_agent.sim.feature_mechanisms import _WireValue
    from mindie_agent.sim.prediction.disaggregated.serving import (
        PdReplayOptions,
        _PdPredictionResult,
    )
    from mindie_agent.sim.prediction.execution.leaf_replay import LeafReplayPrograms


def _project_feature_track_report(report: FeatureTrackReportSpec) -> Mapping[str, _WireValue]:
    return {
        "stack": report.stack, "repository": report.repository, "feature_track": report.feature_track, "arch": report.arch,
        "active_mechanisms": [{"id": m.mechanism_id, "mechanism_id": m.mechanism_id, "ref": m.ref, "notes": m.notes} for m in report.active_mechanisms],
        "unmerged_pr_mechanisms": [
            {"id": m.mechanism_id, "mechanism_id": m.mechanism_id, "ref": m.ref, "notes": m.notes} for m in report.unmerged_pr_mechanisms],
        "unimplemented_gaps": [{"mechanism_id": g.mechanism_id, "category": g.category, "summary": g.summary} for g in report.unimplemented_gaps],
    }


def _is_rank_groups(value: FrozenJsonValue) -> TypeGuard[tuple[tuple[int, ...], ...]]:
    return isinstance(value, tuple) and all(isinstance(g, tuple) and all(isinstance(r, int) for r in g) for g in value)


class OriginTransportProjection:
    """Immutable transport reshard/receipt projection bound to a sealed physical plan."""

    __slots__ = ("_plan_sha256", "_reshard_by_caller", "_obs_by_caller")

    def __init__(
        self,
        plan_sha256: str,
        reshard_by_caller: Mapping[tuple[int, str], ReshardAction],
        obs_by_caller: Mapping[tuple[int, str], FrozenJsonMapping],
    ) -> None:
        self._plan_sha256 = plan_sha256
        self._reshard_by_caller = reshard_by_caller
        self._obs_by_caller = obs_by_caller

    @property
    def plan_sha256(self) -> str:
        return self._plan_sha256

    @property
    def reshard_by_caller(self) -> Mapping[tuple[int, str], ReshardAction]:
        return self._reshard_by_caller

    @property
    def obs_by_caller(self) -> Mapping[tuple[int, str], FrozenJsonMapping]:
        return self._obs_by_caller


_TransportRawValue: TypeAlias = (
    "_TransportValue | FrozenJsonValue | Mapping[str, _TransportValue | FrozenJsonValue]"
)


def _freeze_transport_value(
    raw_val: _TransportRawValue, memo: dict[int, tuple[_TransportRawValue, FrozenJsonValue]],
) -> FrozenJsonValue:
    match raw_val:
        case str() | int() | float() | bool() | FrozenJsonMapping():
            return raw_val
        case None | JsonNull.NULL:
            return JsonNull.NULL
        case Mapping():
            vid = id(raw_val)
            if (cached := memo.get(vid)) is not None and cached[0] is raw_val:
                return cached[1]
            frozen_dict: dict[str, FrozenJsonValue] = {}
            for k, item in raw_val.items():
                key_str = k if isinstance(k, str) else str(k)
                frozen_dict[key_str] = (
                    item if isinstance(item, (str, int, float, bool)) else _freeze_transport_value(item, memo)
                )
            frozen_val: FrozenJsonValue = FrozenJsonMapping(frozen_dict)
            memo[vid] = (raw_val, frozen_val)
            return frozen_val
        case _:
            vid = id(raw_val)
            if (cached := memo.get(vid)) is not None and cached[0] is raw_val:
                return cached[1]
            frozen_seq: FrozenJsonValue = tuple(
                item if isinstance(item, (str, int, float, bool)) else _freeze_transport_value(item, memo)
                for item in raw_val
            )
            memo[vid] = (raw_val, frozen_seq)
            return frozen_seq


def project_origin_transport(
    case: Case,
    plan: PhysicalKernelPlan,
    logical_nodes: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...],
    *,
    plan_sha256: str = "",
) -> OriginTransportProjection:
    """Project directed transport reshard actions and receipts once per sealed plan."""
    from mindie_agent.sim.prediction.collectives.directed_obligations import (
        DirectedTransportProjection,
    )
    from mindie_agent.sim.prediction.collectives.protocol import (
        EVALUATED_TRANSPORT_RECEIPT_SCHEMA,
        _build_receipt_invocation_id,
    )
    from mindie_agent.sim.prediction.collectives.topology import Topology
    from mindie_agent.sim.prediction.sharding.ports_projection import (
        COLLECTIVE_FAMILIES as _COLLECTIVE_FAMILIES,
    )

    caller_occurrences = {
        (op.occurrence_key[0], op.occurrence_key[3])
        for _, ops in plan.kernels_by_rank
        for op in ops
    }
    reshard_by_caller: dict[tuple[int, str], ReshardAction] = {}
    obs_by_caller: dict[tuple[int, str], FrozenJsonMapping] = {}
    parallel = case.runtime.parallel
    p_width = max(1, int(parallel.tp) * int(parallel.pcp))
    dies = case.machine.dies
    topo: Topology | None = None
    ep_projections: dict[tuple[Hashable, ...], DirectedTransportProjection] = {}
    ep_canonical: dict[tuple[int, tuple[tuple[int, ...], ...]], int] = {}
    raw_transport_memo: dict[int, tuple[_TransportRawValue, FrozenJsonValue]] = {}

    def freeze_receipt(raw: Mapping[str, _TransportValue | FrozenJsonValue]) -> FrozenJsonMapping:
        result = _freeze_transport_value(raw, raw_transport_memo)
        assert isinstance(result, FrozenJsonMapping)
        return result

    def project_action(node: LogicalOpNode, source_rank: int) -> ReshardAction | None:
        return engine_project_rank_reshard_actions((node,), parallel=parallel, source_rank=source_rank).get(node.op_id)

    def project_transport(node: LogicalOpNode, replica: int) -> tuple[ReshardAction | None, FrozenJsonMapping | None]:
        assert topo is not None
        rec = engine_project_directed_transport_obligations(
            (node,), topology=topo, replica=replica, ep_projections=ep_projections,
        ).get(node.op_id)
        if rec is None:
            return None, None
        raw = rec["receipt"]
        frozen = freeze_receipt(raw) if raw is not None and raw["schema"] == EVALUATED_TRANSPORT_RECEIPT_SCHEMA else None
        return rec["reshard"], frozen

    action_memo = TransportShapeMemo(project_action)
    transport_memo = TransportShapeMemo(project_transport)
    for replica_id, nodes in logical_nodes:
        if not nodes:
            continue
        rep_int = int(replica_id)
        stage_ranks: dict[int, int] = {}
        missing: list[LogicalOpNode] = []
        for node in nodes:
            sf = node.execution.lowering.semantic_family
            fam = sf.value.value if sf.present else node.semantic_kind
            wire = _node_wire_bytes(node)
            is_comm = fam in _COLLECTIVE_FAMILIES or (wire > 0.0 and fam != "barrier")
            if is_comm:
                stg = int(node.stage)
                if stg not in stage_ranks:
                    rank_idx = (rep_int * parallel.pp + stg) * p_width
                    stage_ranks[stg] = int(dies[rank_idx].rank) if 0 <= rank_idx < len(dies) else 0
                caller = rep_int, node.op_id
                act, tid = action_memo.resolve(node, stage_ranks[stg])
                if act is not None and caller in caller_occurrences:
                    reshard_by_caller[caller] = act if tid == node.op_id else replace(act, op_id=node.op_id)
            if case.machine.links and fam != "barrier" and (
                is_comm or fam == "megamoe" or node.execution.moe.megamoe_geometry.present
            ):
                missing.append(node)
        if not missing:
            continue
        if topo is None:
            topo = Topology(case.machine, parallel)
        for node in missing:
            caller = rep_int, node.op_id
            if caller not in caller_occurrences:
                continue
            coord = rep_int
            if (
                not node.execution.moe.megamoe_geometry.present
                and not node.sharding.group_ranks
                and node.sharding.group_axis.present
                and node.sharding.group_axis.value.value == "ep"
            ):
                src_stage = node.sharding.source_stage.value_or(node.stage)
                ep_groups = topo.groups("ep", rep_int, src_stage)
                if ep_groups:
                    coord = ep_canonical.setdefault((src_stage, ep_groups), rep_int)
            (action, obs), tid = transport_memo.resolve(node, coord)
            if action is not None and caller not in reshard_by_caller:
                reshard_by_caller[caller] = action if tid == node.op_id else replace(action, op_id=node.op_id)
            if obs is not None:
                if tid != node.op_id or coord != rep_int:
                    stage, axis = obs["stage"], obs["group_axis"]
                    collective, coset, groups = obs["collective"], obs["coset_id"], obs["groups"]
                    comm_id = obs["communicator_id"] if tid == node.op_id else node.op_id
                    assert isinstance(stage, int) and isinstance(axis, str) and isinstance(comm_id, str)
                    assert isinstance(collective, str) and isinstance(coset, str) and _is_rank_groups(groups)
                    invocation_id = _build_receipt_invocation_id(
                        op_id=node.op_id, replica=rep_int, stage=stage, group_axis=axis,
                        collective=collective, communicator_id=comm_id, coset_id=coset, groups=groups,
                    )
                    obs = FrozenJsonMapping({
                        **obs,
                        "op_id": node.op_id,
                        "replica": rep_int,
                        "communicator_id": comm_id,
                        "invocation_id": invocation_id,
                    })
                obs_by_caller[caller] = obs
    return OriginTransportProjection(
        plan_sha256=plan_sha256 or plan.physical_plan_sha256,
        reshard_by_caller=MappingProxyType(reshard_by_caller),
        obs_by_caller=MappingProxyType(obs_by_caller),
    )


def project_origin_step(
    case: Case, request: StepRequest, environment: ResolvedStepEnvironment | None,
    plan: PhysicalKernelPlan, receipt: EvaluatedOriginReceipt, /, *,
    primitive_table: PrimitiveTable | None,
    logical_nodes: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...] = (),
    scenario_digest: str | None = None, tier: Tier = "mainline", rewrite_digest: str = "",
    pipelines: tuple[FusedPipelineDescriptor, ...] = (),
    transport_projection: Slot[OriginTransportProjection] = EMPTY_SLOT,
) -> OriginStepEvaluation:
    """[Cohesive-Pipeline] Project evaluated occurrences onto the sealed plan structure."""
    _validate_receipt_plan(receipt, plan, request.scope)
    plan_sha = receipt.physical_plan_sha256
    arch_family = resolve_arch_family_tag(case)
    if rewrite_digest and plan.rewrite_plan_digest != rewrite_digest:
        raise ModelingError("origin_evaluation_rewrite_mismatch")
    logical_by_caller = {(rep, node.op_id): node for rep, nodes in logical_nodes for node in nodes}
    kernels = {op.occurrence_key: op for _, ops in plan.kernels_by_rank for op in ops}
    occurrences = {key: OpOccurrence.from_rank_key(key) for key in kernels}
    local_occurrences = {(r, rank, oid): occ for (r, _, rank, oid), occ in occurrences.items()}
    caller_occurrences = {(r, oid): occ for (r, _, _, oid), occ in occurrences.items()}
    projected_transport = (
        transport_projection.value
        if transport_projection.present and transport_projection.value.plan_sha256 == plan_sha
        else project_origin_transport(case, plan, logical_nodes, plan_sha256=plan_sha)
    )
    reshard_by_caller = projected_transport.reshard_by_caller
    obs_by_caller = projected_transport.obs_by_caller
    rows = []
    bindings: dict[ResolvedAbiCapability, Slot[KernelBinding]] = {}
    projected_work: dict[tuple[Hashable, ...], tuple[WorkItem, ...]] = {}
    for ordinal, evaluated in enumerate(receipt.kernels):
        op = kernels[evaluated.occurrence_key]
        replica, _, rank, op_id = evaluated.occurrence_key
        caller = replica, op_id
        abi = op.abi_binding
        output = next(iter(op.outputs or op.inputs), None)
        dtype = output.dtype if output is not None else ""
        issued = evaluated.issued_work.value_or(ResourceWorkTerms())
        work_key = (id(issued), dtype, evaluated.vector_ops, evaluated.hbm_read_bytes, evaluated.hbm_write_bytes,
                    evaluated.link_bytes, evaluated.host_dma_bytes, evaluated.fabric_tier,
                    evaluated.l2_hit_bytes,
                    evaluated.l2_miss_bytes.value if evaluated.l2_miss_bytes.status == "present" else None)
        if (work := projected_work.get(work_key)) is None:
            items = [WorkItem("cube", "flop", value, EMPTY_SLOT if precision is None else Slot.of(precision)) for precision, value in issued.aic_flops]
            issued_items: tuple[tuple[str, WorkUnit, float], ...] = (
                ("vector", "op", evaluated.vector_ops),
                ("hbm", "bytes", evaluated.hbm_total_bytes),
                ("hbm_read", "bytes", evaluated.hbm_read_bytes),
                ("hbm_write", "bytes", evaluated.hbm_write_bytes),
                ("mte2", "bytes", issued.mte2_aic_bytes + issued.mte2_aiv_bytes),
                ("mte3", "bytes", issued.mte3_bytes),
                ("fixpipe", "bytes", issued.fixpipe_bytes),
                ("link", "bytes", evaluated.link_bytes if not evaluated.host_dma_bytes else 0),
            )
            items.extend(WorkItem(name, unit, value, Slot.of(dtype) if dtype else EMPTY_SLOT)
                         for name, unit, value in issued_items if value)
            if evaluated.host_dma_bytes:
                direction = {"host_h2d": "h2d", "host_d2h": "d2h"}.get(evaluated.fabric_tier)
                if direction is None:
                    raise ModelingError(f"origin_host_dma_direction_unresolved:{evaluated.occurrence_key}")
                items.append(WorkItem(direction, "bytes", evaluated.host_dma_bytes))
            if evaluated.l2_miss_bytes.status == "present":
                items.extend((WorkItem("l2_hit", "bytes", evaluated.l2_hit_bytes),
                              WorkItem("l2_miss", "bytes", evaluated.l2_miss_bytes.value)))
            work = projected_work[work_key] = tuple(items)
        shape = output.physical_shape if output is not None else ()
        logical_node = logical_by_caller.get(caller) or _companion_logical_node(
            op, op_id, evaluated.occurrence_key[1], request.phase, shape, dtype, abi.implementation_id,
        )
        if abi not in bindings:
            binding = resolve_operator_kernel_binding(
                logical_node, family=op.family, implementation=abi.implementation_id, arch_family=arch_family, abi=abi,
            )
            bindings[abi] = EMPTY_SLOT if binding is None else Slot.of(binding)
        binding_slot = bindings[abi]
        capture = evaluated.capture_lineage
        captured = capture.value.capture.effective_capture_mode != "eager" if capture.present else None
        if captured is not None:
            node_capture = Slot.of(replace(fr.node_capture(logical_node), graph_captured=Slot.of(captured)))
            logical_node = replace(logical_node, capture=node_capture)
        stream = MAIN_STREAM if op.stream_id == 0 else coerce_stream(Slot.of(f"stream:{op.stream_id}"))
        start_ms = evaluated.start_ns / NS_PER_MS if evaluated.end_ns else evaluated.start_us / US_PER_MS
        end_ms = evaluated.end_ns / NS_PER_MS if evaluated.end_ns else start_ms + evaluated.duration_us / US_PER_MS
        rows.append(OriginStepRow(
            occurrences[evaluated.occurrence_key], ordinal, op.family, abi.implementation_id,
            tuple(src for dep in (*op.data_deps, *op.control_deps) if (src := (local_occurrences.get((replica, rank, dep)) or caller_occurrences.get((replica, dep)))) is not None),
            stream, shape, dtype, work,
            Metric.unobserved(), Metric.present(start_ms), Metric.present(end_ms),
            kernel_binding=binding_slot, recipe=abi.implementation_id,
            transport_obligations=EMPTY_SLOT if (raw_to := obs_by_caller.get(caller)) is None else Slot.of(raw_to),
            reshard_action=EMPTY_SLOT if (raw_ra := reshard_by_caller.get(caller)) is None else Slot.of(raw_ra),
            logical_op=Slot.of(logical_node), evaluated_kernel=evaluated, physical_kernel=op,
        ))
    return OriginStepEvaluation(
        plan_sha, request, tier, receipt.summary.step_span_ns / NS_PER_MS, tuple(rows), pipelines,
        effective_case=Slot.of(case), primitive_table=EMPTY_SLOT if primitive_table is None else Slot.of(primitive_table),
        stack_id=plan.stack_id, execution_stage=environment.execution_stage if environment else EMPTY_SLOT,
        scenario_digest=scenario_digest if scenario_digest is not None else (environment.scenario_digest if environment else ""),
        quant_plan_digest=environment.quant_plan_digest if environment else "",
        lowering_plan_digest=environment.lowering_plan_digest if environment else "",
        deployment_role=environment.stack_policy.role if environment else plan.replay_context.value.role,
        primitive_table_digest=primitive_table.canonical_envelope_sha256() if primitive_table is not None else "",
        evaluated_origin=receipt, physical_plan=plan, applied_rewrite_digest=rewrite_digest,
        admission_mode=receipt.admission_mode, provenance_tier=receipt.provenance_tier,
        five_tuple_key=receipt.five_tuple_key, scope_sha256=receipt.scope_sha256, ledger_sha256=receipt.ledger_sha256,
    )


class CanonicalOriginSpine(StepEvaluator):
    """Compile immutable plans with literal replay under INV-FOLD-FIXEDPOINT."""

    if TYPE_CHECKING:
        ReplayContext: TypeAlias = "EvaluationContext"
    else:
        ReplayContext = EvaluationContext
    ReplayPrograms: TypeAlias = engine_ReplayProgramBook
    ReplayRecipe: TypeAlias = Recipe
    Invocation: TypeAlias = ResolvedInvocation

    DEFAULT_SLA_SCENARIOS = engine_DEFAULT_SLA_SCENARIOS
    HardwareProfile = engine_HardwareProfile
    LogicalPrefetchPlan = engine_LogicalPrefetchPlan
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
    Topology = engine_Topology
    RewrittenStepType = RewrittenStep
    VALID_HOST_DIRECTIONS = engine_VALID_HOST_DIRECTIONS
    add_prefetch_logical = staticmethod(engine_add_prefetch_logical)
    apply_incoming_controls_logical = staticmethod(engine_apply_incoming_controls_logical)
    assert_timing_supported = staticmethod(engine_assert_timing_supported)
    bind_capture_regions_logical = staticmethod(bind_capture_regions_logical)
    bind_contraction_operands = staticmethod(engine_bind_contraction_operands)
    bind_stream_owners = staticmethod(engine_bind_stream_owners)
    body_layer_key = staticmethod(engine_body_layer_key)
    build_band_collective_plan_from_reshard = staticmethod(engine_build_band_collective_plan_from_reshard)
    build_semantic_regions_logical = staticmethod(engine_build_semantic_regions_logical)
    can_price_isolated = staticmethod(engine_can_price_isolated)
    capacity_window = staticmethod(engine_capacity_window)
    check_active_deadline = staticmethod(engine_check_active_deadline)
    evaluate_recorded_plan = staticmethod(evaluate_recorded_plan)
    map_leaf_stages = staticmethod(map_leaf_stages)
    replay_resident_phases = staticmethod(replay_resident_phases)
    clear_evaluation_memos = staticmethod(engine_clear_evaluation_memos)
    cohort_hardware_signature = staticmethod(engine_cohort_hardware_signature)
    consume_target_declaration = staticmethod(engine_consume_target_declaration)
    discover_layer_cohorts = staticmethod(engine_discover_layer_cohorts)
    distinct_eval_cohorts = staticmethod(engine_distinct_eval_cohorts)
    evaluate_graph_costs = staticmethod(engine_evaluate_graph_costs)
    host_transfer_demand = staticmethod(engine_host_transfer_demand)
    is_target_body_op = staticmethod(engine_is_target_body_op)
    local_tp_spans_dp = staticmethod(engine_local_tp_spans_dp)
    lower_stream_edges = staticmethod(engine_lower_stream_edges)
    lower_target_graphs = staticmethod(engine_lower_target_graphs)
    occurrence_transport_bound_ms = staticmethod(engine_occurrence_transport_bound_ms)
    operator_work_items = staticmethod(engine_operator_work_items)
    overlay_implementation_programs = staticmethod(engine_overlay_implementation_programs)
    pack_step_transport_obligations = staticmethod(engine_pack_step_transport_obligations)
    parse_case = staticmethod(engine_parse_case)
    physical_id = staticmethod(engine_physical_id)
    physical_key = staticmethod(engine_physical_key)
    project_directed_transport_obligations = staticmethod(engine_project_directed_transport_obligations)
    project_rank_reshard_actions = staticmethod(engine_project_rank_reshard_actions)
    projection_representation = staticmethod(engine_projection_representation)
    proportional_coupled_placement = staticmethod(engine_proportional_coupled_placement)
    publish_evaluated_transport_receipt = staticmethod(engine_publish_evaluated_transport_receipt)
    recover_ssm_snapshot_ring_breakdown = staticmethod(engine_recover_ssm_snapshot_ring_breakdown)
    replay_native_cohort = staticmethod(engine_replay_native_cohort)
    replay_operator_costs = staticmethod(engine_replay_operator_costs)
    residency_peak = staticmethod(engine_residency_peak)
    resolve_cohorts = staticmethod(engine_resolve_cohorts)
    resolve_operator_kernel_binding = staticmethod(engine_resolve_operator_kernel_binding)
    resolve_speculative_tokens = staticmethod(engine_resolve_speculative_tokens)
    resolve_step_transport_obligations = staticmethod(engine_resolve_step_transport_obligations)
    rewritten_control_metadata = staticmethod(engine_rewritten_control_metadata)
    step_transport_bound_ms = staticmethod(engine_step_transport_bound_ms)
    units_for_pool = staticmethod(engine_units_for_pool)
    validate_local_projection_tp = staticmethod(engine_validate_local_projection_tp)
    vram_max_sequences_per_dp = staticmethod(engine_vram_max_sequences_per_dp)
    wave_breakdown_from_report = staticmethod(engine_wave_breakdown_from_report)

    project_origin_step = staticmethod(project_origin_step)

    @staticmethod
    def register_step_hooks(
        *,
        compile_program: _ProgramCompilerHook | None = None,
        serving_lowerer: _ServingLowerer | None = None,
    ) -> None:
        """Register upper-layer logical program compiler and serving iteration lowerer."""
        if compile_program is not None:
            _REGISTERED_STEP_HOOKS.compile_program = compile_program
        if serving_lowerer is not None:
            _REGISTERED_STEP_HOOKS.serving_lowerer = serving_lowerer
            if isinstance(serving_lowerer, _IterationLowerer):
                from mindie_agent.sim.prediction.disaggregated.serving import (
                    register_serving_lowerer,
                )

                register_serving_lowerer(serving_lowerer)
                register_replica_lowerer(serving_lowerer)

    @staticmethod
    def registered_serving_lowerer() -> _ServingLowerer | None:
        """Return the registered serving iteration lowerer, if any."""
        return _REGISTERED_STEP_HOOKS.serving_lowerer

    @staticmethod
    def primitive_table_for_call() -> Slot[PrimitiveTable]:
        table = ACTIVE_PRIMITIVE_TABLE.get()
        return Slot.of(table) if table is not None else EMPTY_SLOT

    @staticmethod
    def with_primitive_table(solve: Callable[_P, _R]) -> Callable[_P, _R]:
        """Bind a sealed table for one solver invocation."""
        @wraps(solve)
        def run(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            table = kwargs.get("primitive_table")
            if not isinstance(table, PrimitiveTable):
                return solve(*args, **kwargs)
            token = ACTIVE_PRIMITIVE_TABLE.set(table)
            try:
                with bind_stars_primitive_table(Slot.of(table)):
                    return solve(*args, **kwargs)
            finally:
                ACTIVE_PRIMITIVE_TABLE.reset(token)

        return run

    @staticmethod
    def evaluate_with_primitive_table(
        operation: Callable[[_Task], _R], task: _Task, table: PrimitiveTable,
    ) -> _R:
        token = ACTIVE_PRIMITIVE_TABLE.set(table)
        try:
            with bind_stars_primitive_table(Slot.of(table)):
                return operation(task)
        finally:
            ACTIVE_PRIMITIVE_TABLE.reset(token)

    @staticmethod
    def replay_context(
        case: Case, *, primitives: Slot[engine_PrimitiveStore] = EMPTY_SLOT,
        primitive_table: Slot[PrimitiveTable | Literal[False]] = EMPTY_SLOT,
    ) -> EvaluationContext:
        store = primitives.value if primitives.present else None
        return context_for(case, None, primitives=store, primitive_table=primitive_table.value if primitive_table.present else None)

    @staticmethod
    def replay_recipes(
        declarations: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT, *,
        overrides: Mapping[str, Recipe] = MappingProxyType({}),
        case: Slot[Case] = EMPTY_SLOT,
    ) -> ExecutionProgramSelection:
        """Adapt SDK recipe declarations for the standalone execution engine."""
        if case.present:
            return CanonicalOriginSpine.leaf_replay_recipes(case.value, declarations, overrides=overrides)

        from mindie_agent.sim.prediction.evaluation import (
            select_callback_programs,
            select_execution_programs,
        )

        return (select_execution_programs(declarations.value) if declarations.present
                else select_callback_programs(overrides))

    @staticmethod
    def leaf_replay_recipes(
        case: Case, declarations: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT, *,
        overrides: Mapping[str, Recipe] = MappingProxyType({}),
    ) -> LeafReplayPrograms:
        """Bind standalone replay recipes to the case's physical leaves."""
        from mindie_agent.sim.prediction.execution.leaf_replay import LeafReplayPrograms

        return LeafReplayPrograms(CanonicalOriginSpine.replay_recipes(declarations, overrides=overrides), case)

    def __init__(
        self, case: Case | Deployment, *, abi_snapshot: Slot[CannAbiSnapshot] = EMPTY_SLOT,
        resource_fusion: bool = True, calibration_bundle: Slot[str | Path] = EMPTY_SLOT,
        primitive_table: Slot[PrimitiveTable] = EMPTY_SLOT,
        leaf_registry: Slot[LeafFamilyRegistry] = EMPTY_SLOT,
        feature_options: Slot[FeatureRequestOptions] = EMPTY_SLOT,
        bind_native_peer: Slot[NativePeerBinder] = EMPTY_SLOT,
    ) -> None:
        self._scenario: Slot[ScenarioContract] = EMPTY_SLOT
        if isinstance(case, Deployment):
            self._scenario = Slot.of(case.contract)
            case = case.as_case()
        _reject_diagnostic_input(case)
        if "hccl" in case.runtime.kernels:
            raise ModelingError("hccl_runtime_dictionary_requires_typed_collective_protocol")
        if case.runtime.sharding_overrides.quantized_allreduce.present:
            raise ModelingError("quantized_allreduce_requires_typed_feature_request")
        self.case = _bind_default_speculative_companion(normalize_case(case))
        self.abi_snapshot = abi_snapshot
        self.resource_fusion = resource_fusion
        self.calibration_bundle = calibration_bundle
        self.leaf_registry = leaf_registry.value if leaf_registry.present else DefaultLeafFamilyRegistry()
        self.feature_options = feature_options
        self.bind_native_peer = bind_native_peer
        self.primitive_table = primitive_table if primitive_table.present else self.primitive_table_for_call()
        self._prediction = default_spine()

    @classmethod
    def from_deployment(
        cls, deployment: Deployment, primitives: PrimitiveTable, *, resource_fusion: bool = True,
    ) -> CanonicalOriginSpine:
        """Keep already-resolved contracts authoritative for all steps of a deployment."""
        table = Slot.of(primitives) if primitives.sku == deployment.contract.hardware.sku else EMPTY_SLOT
        return cls(deployment, primitive_table=table, resource_fusion=resource_fusion)

    @staticmethod
    def _evaluate_sla_step(case: Case, request: StepRequest) -> EvaluatedOriginReceipt:
        spine = CanonicalOriginSpine(case)
        invocation = spine.resolve_invocation(request)
        physical = spine.compile_physical_plan(invocation.program, invocation)
        return spine.evaluate(physical, request.scope)

    @staticmethod
    def analyze_network_efficiency(
        case: Case, request: StepRequest, *, primitive_table: Slot[PrimitiveTable] = EMPTY_SLOT,
    ) -> tuple[PhysicalKernelPlan, EvaluatedOriginReceipt, tuple[tuple[int, tuple[LogicalOpNode, ...]], ...]]:
        """Evaluate the canonical step for the network efficiency projection."""
        spine = CanonicalOriginSpine(case, primitive_table=primitive_table)
        invocation = spine.resolve_invocation(request)
        compiled = spine.compile_invocation(invocation.program, invocation)
        return compiled.physical_plan, spine.evaluate(compiled.physical_plan), compiled.logical_nodes

    @staticmethod
    def compare_feature_tracks(
        model: _CompareArg, hardware: _CompareArg | str = "a3", *,
        runtime_stack: _CompareArg | None = None,
        phase: str = "decode", tokens: int = 1, context: int = DEFAULT_WATERFALL_CONTEXT,
        sequences: int = DEFAULT_WATERFALL_SEQUENCES, scope: str = "model", ablate_prs: bool = True,
        admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
        **compose_options: _CompareArg,
    ) -> dict[str, _WireValue]:
        """Feature-track waterfall comparison moved above the spine into ``sim/resolve`` and ``sim/frontend``."""
        del model, hardware, runtime_stack, phase, tokens, context, sequences, scope, ablate_prs, admission_mode, compose_options
        raise ModelingError("compare_feature_tracks_requires_sim_resolve_and_frontend")

    @staticmethod
    def solve_sla_sizing(
        case: Case | Mapping[str, JsonValue], *, arrival_rps: Slot[float] = EMPTY_SLOT,
        evaluate_step: Callable[[Case, StepRequest], EvaluatedOriginReceipt] | None = None,
        **options: Unpack[SlaSizingOptions],
    ) -> SlaSizingReport:
        return engine_solve_sla_sizing(
            case, arrival_rps=arrival_rps.value if arrival_rps.present else None,
            evaluate_step=CanonicalOriginSpine._evaluate_sla_step if evaluate_step is None else evaluate_step,
            **options,
        )

    @staticmethod
    def predict_pd(
        case: Mapping[str, ReportValue], **options: Unpack[PdReplayOptions],
    ) -> _PdPredictionResult:
        from mindie_agent.sim.prediction.disaggregated.serving import predict_pd

        if options.get("lower") is None:
            lowerer = _REGISTERED_STEP_HOOKS.serving_lowerer
            if isinstance(lowerer, _IterationLowerer):
                options["lower"] = lowerer
        return predict_pd(case, **options)

    def _compile_iteration(
        self, cohort: CohortIterationPlan[IterationPlan],
        admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
    ) -> Slot[PhysicalKernelPlan]:
        step = _iteration_step_request(cohort, admission_mode)
        if not step.present:
            return EMPTY_SLOT
        invocation = self.resolve_invocation(step.value, iterations=cohort.plans_by_replica)
        resolver = (EMPTY_SLOT if invocation.environment.stack_policy.stack_id == StackReleasePin.IDEAL_TARGET.value
                    else Slot.of(_CompileAbiResolver(_IterationAbiResolver())))
        return Slot.of(self.compile_physical_plan(invocation.program, invocation, resolver))

    def admit_serving_iteration(
        self, plans: Mapping[int, IterationPlan], admission_mode: SimulationAdmissionMode,
    ) -> Slot[AdmissionDecision | SealedExecutionEnvelope]:
        cohort = CohortIterationPlan("serving", 0, tuple(sorted(plans.items())), ())
        if admission_mode is SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE:
            step = _iteration_step_request(cohort, admission_mode)
            if not step.present:
                return EMPTY_SLOT
            from mindie_agent.sim.prediction.graph import GraphPolicy

            req = step.value
            env = self.resolve_environment(req)
            runtime = replace(self.case.runtime, engine_feature_essence=Slot.of(env.feature_plan.essence)) if env.requested_essence.specified else self.case.runtime
            policy = GraphPolicy()
            captures = frozenset(f"aclgraph_{sc}" for p in plans.values() if (sc := policy.select(p.requests, runtime)[1]) != "none")
            return Slot.of(self._admit_step_environment(req, env, req.requests, captures))
        binding = self._compile_iteration(cohort, admission_mode)
        return Slot.of(_validate_plan_admission(binding.value)) if binding.present else EMPTY_SLOT

    def measure_iteration_ms(
        self, cohort: CohortIterationPlan[IterationPlan], *,
        admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
    ) -> float:
        """Measure an independent workload probe on the canonical serving graph."""
        return max(self._measure_iteration_spans(cohort, admission_mode).value.values(), default=0.0)

    def _measure_iteration_spans(
        self, cohort: CohortIterationPlan[IterationPlan], admission_mode: SimulationAdmissionMode,
    ) -> Slot[dict[int, float]]:
        binding = self._compile_iteration(cohort, admission_mode)
        return self._measure_independent(binding.value) if binding.present else Slot.of({})

    def submit_iteration_plan(
        self, clock: Slot[Engine], cohort: CohortIterationPlan[IterationPlan], memory: MemoryBindings,
        participant_events: Mapping[int, Event], predecessor_events: tuple[Event, ...] = (),
        *, admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
    ) -> IterationEvents[Event]:
        """Submit assigned replica views on the serving clock."""
        binding = self._compile_iteration(cohort, admission_mode)
        if not binding.present:
            return IterationEvents((), (), (), ())
        physical = binding.value
        _validate_plan_admission(physical)
        plans = cohort.plans_by_replica
        physical = replace(physical, memory_bindings_sha256=canonical_sha256((physical.memory_bindings_sha256, memory)))
        kernels = tuple(kernel for _, group in physical.kernels_by_rank for kernel in group)
        if not clock.present:
            submitted = self._submit_independent(physical, kernels, primitive_table=self._replay_primitive_table(physical))
            latest: dict[int, Event] = {}
            for (replica, _), event in submitted.completion.items():
                if replica not in latest or event_time(event) > event_time(latest[replica]):
                    latest[replica] = event
            p2p = tuple(
                (kernel.occurrence_key[1], submitted.completion[key])
                for key, kernel in submitted.occurrences.items() if kernel.family == "pp_p2p"
            )
            return IterationEvents(tuple(sorted(latest.items())), (), (), p2p)
        engine, die_map = clock.value, dict(cohort.die_map)
        if len(die_map) != len(cohort.die_map):
            raise ModelingError("cohort_die_map_invalid")
        placement = dict(physical.execution_envelope.value.placement_physics.stage_ranks)
        ranks_by_stage = {k: placement[k] for k in {(r, s) for r, s, _, _ in (k.occurrence_key for k in kernels)}}
        local_ranks = {rank for ranks in ranks_by_stage.values() for rank in ranks}
        namespace = f"{cohort.pool_id}:{cohort.instance_id}:{cohort.state_version}:{cohort.chunk_id}:{cohort.pp_microbatch_id}:{cohort.overlap_cohort_id}:"
        lower = self._bind_iteration_engine(engine, physical, kernels, die_map, local_ranks)
        placed_dies = set(die_map.values())
        releases = {die: f"participant:{die}" for die in participant_events if die in placed_dies}
        handoffs = tuple(event for die, event in participant_events.items() if die not in placed_dies)
        stage_dies = {key: tuple(die_map[rank] for rank in ranks) for key, ranks in ranks_by_stage.items()}
        # _typed_dependencies chains each stream in plan order. Gate its head
        # once, even when the lowering cache visits leaves out of order.
        stream_heads: dict[tuple[int, int, int, int], str] = {}
        if releases:
            for kernel in kernels:
                replica_id, stage_id, rank_id, op_id = kernel.occurrence_key
                stream_heads.setdefault((replica_id, stage_id, die_map[rank_id], kernel.stream_id), op_id)

        def lower_with_participant_wait(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LoweredLeafProgram:
            leaf = lower(op, hw)
            replica, stage, die, identity = op.occurrence_key
            if stream_heads.get((replica, stage, die, op.stream_id)) != identity:
                return leaf
            dies = (die,) if leaf.source.native_peer.present else stage_dies[replica, stage]
            if not any(rank in releases for rank in dies):
                return leaf
            ov = leaf.source.stream_overlap
            waits = tuple(StreamWaitHandle(releases[r], ov.stream_id, ov.stream_domain, wait_kind="host_sync") for r in dies if r in releases)
            return replace(leaf, source=replace(leaf.source, stream_overlap=replace(ov, wait_events=(*ov.wait_events, *waits))))

        submitted = submit_iteration_plan(
            physical, kernels, lower_with_participant_wait, runner_step=False,
            primitive_table=self._replay_primitive_table(physical), engine=Slot.of(engine), die_map=Slot.of(die_map),
            external_events={name: participant_events[die] for die, name in releases.items()},
            predecessor_events=(*predecessor_events, *handoffs), namespace=namespace,
        )
        by_replica: dict[int, list[Event]] = {replica: [] for replica, plan in plans if plan.requests}
        by_die: dict[int, list[Event]] = {}
        transfers: list[tuple[int, Event]] = []
        for key, event in submitted.completion.items():
            kernel = submitted.occurrences[key]
            replica, stage, _, _ = kernel.occurrence_key
            if kernel.family == "pp_p2p":
                transfers.append((stage, event))
            by_replica.setdefault(replica, []).append(event)
            for rank in ranks_by_stage[replica, stage]:
                by_die.setdefault(die_map[rank], []).append(event)
        completions = tuple((r, engine.submit(f"{namespace}replica:{r}:complete", after=ev)) for r, ev in sorted(by_replica.items()))
        by_rep = dict(completions)
        commits = tuple(RequestCommit(v.request_id, by_rep[r]) for r, p in plans for v in p.requests if v.samples and not v.padding)
        ranks = tuple((d, engine.submit(f"{namespace}die:{d}:complete", after=ev)) for d, ev in sorted(by_die.items()))
        return IterationEvents(completions, commits, ranks, tuple(transfers))

    def _submit_independent(
        self, physical: PhysicalKernelPlan, kernels: tuple[PhysicalKernelOp, ...], *,
        primitive_table: Slot[PrimitiveTable],
    ) -> _SubmittedIteration:
        lower = self._physical_leaf_lowerer(physical)
        reuse = type(self) is CanonicalOriginSpine and type(self.leaf_registry) is DefaultLeafFamilyRegistry
        replay_lower: Callable[[PhysicalKernelOp, ResolvedHardwareEnv], LoweredLeafProgram] | PeriodicLeafLowering = (
            PeriodicLeafLowering(lower, self.leaf_registry) if reuse else lower
        )
        submitted = submit_iteration_plan(
            physical, kernels, replay_lower,
            primitive_table=primitive_table, reuse_replay=reuse,
        )
        submitted.engine.advance()
        return submitted

    @memoized_operation
    def measure_step_span_ms(self, step: StepRequest) -> float:
        """Time the full independent step without constructing receipt rows."""
        folded = self._measure_periodic(lambda spine, _, _repeat, _structure: spine._measure_step_spans(step))
        spans = folded if folded.present else self._measure_step_spans(step)
        return _ns(max(spans.value.values(), default=0.0)) / NS_PER_MS

    def _measure_periodic(self, measure: Callable[[CanonicalOriginSpine, Slot[Never], Slot[Never], Slot[Never]], Slot[dict[int, float]]]) -> Slot[dict[int, float]]:
        """INV-FOLD-FIXEDPOINT requires a boundary-state isomorphism witness."""
        return EMPTY_SLOT

    def _measure_step_spans(
        self, step: StepRequest, service_times: Slot[Never] = EMPTY_SLOT,
        repeat: Slot[Never] = EMPTY_SLOT, structure: Slot[Never] = EMPTY_SLOT,
    ) -> Slot[dict[int, float]]:
        invocation = self.resolve_invocation(step)
        return self._measure_independent(self.compile_physical_plan(invocation.program, invocation))

    def _measure_independent(self, physical: PhysicalKernelPlan) -> Slot[dict[int, float]]:
        _validate_plan_admission(physical)
        kernels = tuple(kernel for _, group in physical.kernels_by_rank for kernel in group)
        table = self._replay_primitive_table(physical)
        if (type(self) is CanonicalOriginSpine and type(self.leaf_registry) is DefaultLeafFamilyRegistry
                and not physical.replay_context.value.runner_io
                and not any(any(_l1_backend_overheads(op, physical.hardware_env.dispatch_envelope)) for op in kernels)):
            lower = PeriodicLeafLowering(self._physical_leaf_lowerer(physical), self.leaf_registry)
            measured = _serial_cohort_spans(physical, self.case, kernels, lower, table)
            if measured.present:
                return measured
        submitted = self._submit_independent(physical, kernels, primitive_table=table)
        submitted.engine.close()
        spans: dict[int, float] = {}
        for (replica, _), event in submitted.completion.items():
            spans[replica] = max(spans.get(replica, 0.0), event_time(event))
        return Slot.of(spans)

    def _bind_iteration_engine(
        self, engine: Engine, plan: PhysicalKernelPlan, kernels: tuple[PhysicalKernelOp, ...],
        die_map: Mapping[int, int], local_ranks: set[int],
    ) -> Callable[[PhysicalKernelOp, ResolvedHardwareEnv], LoweredLeafProgram]:
        """Declare the mapped resources on the shared clock before evaluator admission."""
        if len(set(die_map.values())) != len(die_map) or any(type(d) is not int or d < 0 for d in die_map.values()):
            raise ModelingError("cohort_die_map_invalid")

        def mapped(rank: int) -> int:
            if rank not in die_map:
                raise ModelingError(f"cohort_die_map_missing:{rank}")
            return die_map[rank]

        hw = _cube_service_hardware(plan.hardware_env)
        rates, pools, units = _typed_engine_spec(hw, ())
        resources: dict[str, Resource] = {}
        lowered: dict[OccurrenceKey, LoweredLeafProgram] = {}
        lower = self._physical_leaf_lowerer(plan)
        buses: dict[int, HbmBusSpec] = {}
        dies = tuple(sorted(map(mapped, local_ranks)))
        for op in kernels:
            replica, stage, rank, op_id = op.occurrence_key
            group = op.hccl_group.value if op.hccl_group.present else None
            op = replace(op, occurrence_key=(replica, stage, mapped(rank), op_id), hccl_group=Slot.of(replace(group, ranks=tuple(map(mapped, group.ranks)))) if group else Slot.empty())
            leaf = lowered[op.occurrence_key] = lower(op, hw)
            buses.update((bus.die, bus) for bus in _bind_fabric(hw, op, leaf, resources)[1].buses)
        engine.extend(
            (*resources.values(), *(_resource(p, r, hw.microarch, prefix=f"die:{d}:") for d in dies for p, r in rates.items()), *(Resource(f"die:{d}:{p}", 1.0) for d in dies for p in ("framework_dispatch", "host_dispatch"))),
            pools={f"die:{d}:{p}": sz for d in dies for p, sz in pools.items()}, pool_units={f"die:{d}:{p}": c for d in dies for p, c in units.items()},
        )
        for die, bus in buses.items():
            read, write = f"die:{die}:hbm_read", f"die:{die}:hbm_write"
            if read not in engine.resources or write not in engine.resources:
                engine.add_hbm_bus(replace(bus, row_r=read, row_w=write), base=Slot.of(""))
        return lambda op, _: lowered[op.occurrence_key]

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

    def resolve_environment(
        self, request: StepRequest, *, scenario: ScenarioContract | None = None,
    ) -> ResolvedStepEnvironment:
        """Resolve hardware, ABI and features with the plans owned by the scenario."""
        request = _normalize_step_request(request)
        contract = scenario if scenario is not None else self._input_contract(request)
        return self._resolve_environment(request, contract)

    def admit_step_request(self, request: StepRequest, captures: frozenset[str]) -> None:
        """Admit a standalone device graph from its request views and resolved contracts."""
        views = tuple(view for _, group in request.requests_by_replica for view in group)
        self._admit_step_environment(request, self.resolve_environment(request), views, captures)

    def _admit_step_environment(
        self, request: StepRequest, environment: ResolvedStepEnvironment,
        views: tuple[RequestView, ...], captures: frozenset[str],
    ) -> AdmissionDecision:
        hardware = environment.hardware
        parallel = _parallel_topology(
            self.case, environment.feature_plan.parallel.sp_enabled,
            hardware.runtime_env.value.pp_layer_partition.value_or(()),
        )
        return _evaluate_stage_e_step(
            self.case, request, hardware, environment.stack_policy.stack_id, parallel,
            environment.checkpoint_quant.cache_state_abi, Slot.of(environment.feature_plan),
            tuple(view for view in views if not view.padding), captures,
        )

    def _input_contract(self, request: StepRequest) -> ScenarioContract:
        if self._scenario.present:
            return self._scenario.value
        return read_case_contract(self.case, request)

    def _resolve_environment(
        self, request: StepRequest, scenario: ScenarioContract,
    ) -> ResolvedStepEnvironment:
        quant_plan, lowering = scenario.quant_plan, scenario.lowering_plan
        case, runtime = self.case, self.case.runtime
        runtime_env = resolve_runtime_env_semantics(runtime, case.machine.arch_family)
        if self.abi_snapshot.present:
            runtime_env = replace(runtime_env, cann_version=_release(self.abi_snapshot.value))
        hardware = resolve_hardware_env(
            case.machine, usable_hbm_ratio=runtime.gpu_memory_utilization, runtime_env=Slot.of(runtime_env),
            primitive_table=self.primitive_table, calibration_bundle=self.calibration_bundle,
        )
        snapshot = (
            self.abi_snapshot.value if self.abi_snapshot.present
            else load_cann_abi_snapshot(hardware.soc_arch, runtime_env.cann_version, installed_providers=runtime_env.installed_providers)
        )
        policy = _stack_policy(case, request, scenario, lowering)
        parallel = _parallel_topology(case, "sequence_parallel" in runtime.kernels, runtime_env.pp_layer_partition.value_or(()))
        weights = resolve_checkpoint_weight_quant(case.model, hw=Slot.of(hardware), runtime_quant=case.model.quant)
        requested = _feature_request(case, scenario, request)
        fopts = self.feature_options.value_or(requested)
        fopts = replace(fopts, diffusion=fopts.diffusion if fopts.diffusion.specified else requested.diffusion, essence=fopts.essence if fopts.essence.specified else requested.essence)
        feature_plan = _seal_essence_policies(
            FeatureMechanismResolver().resolve(
                hw=hardware, weight_quant=weights, abi_snapshot=snapshot, stack_policy=policy,
                request=fopts, model=Slot.of(case.model), topology=parallel,
            ),
            requested_essence=fopts.essence.specified,
        )
        cache_abis = quant_plan.all_cache_abis()
        has_mla_latent = any(a.scope == "target" and a.component_role == "mla_latent" for a in cache_abis)
        pool_regions = paired_sfa_pool_regions(cache_abis) if case.model.cache_policy.cache_allocator == "paired_sfa" and has_mla_latent else ()
        pool_blocks: Slot[int] = EMPTY_SLOT
        kv_block_size = runtime.kv_block_size_override
        if pool_regions:
            kv_block_size = Slot.of(next(a.kv_block_size for a in cache_abis if a.scope == "target" and a.component_role == "mla_latent"))
            pool_case = replace(case, runtime=replace(runtime, kv_block_size=kv_block_size.value, recover_ssm=feature_plan.speculative.recover_ssm_enabled))
            if fopts.essence.specified:
                pool_case = _bind_case_execution_policy(pool_case, feature_plan.essence)
            pool_memory = engine_Memory(pool_case, workspace_tokens=runtime.max_num_batched_tokens)
            sp = runtime.execution_overrides.startup_memory_profile
            startup_profile = (
                Slot.of(StartupMemoryProfile(sp.value.total_hbm_bytes, sp.value.peak_activation_bytes, sp.value.non_torch_bytes))
                if sp.present else EMPTY_SLOT
            )
            blocks = pool_memory.kv_pool_blocks(
                cache_abis, pool_regions, quant_plan.prepared_weights,
                startup_profile=startup_profile,
                profile_worker_startup=stack_runtime_policy(scenario.stack_id).profile_kv_pool_startup,
            )
            pool_blocks, owners = Slot.of(blocks), {r.producer_key: r for r in pool_regions}
            cache_abis = tuple(a.with_pool_region(owners[a.producer_key], blocks) if a.producer_key in owners else a for a in cache_abis)
        cache = resolve_cache_state_abi(
            case.model, weight_quant=weights, feature_plan=Slot.of(feature_plan), hw=Slot.of(hardware), cache_quant=case.model.quant,
            parallel=runtime.parallel, kv_block_size_tokens=kv_block_size, kv_pool_num_blocks=pool_blocks, kv_pool_regions=pool_regions,
        )
        post_load = weights.post_load_weight_abi.value if weights.post_load_weight_abi.present else None
        if post_load is not None and post_load.role == "engram_table":
            post_load = replace(post_load, host_offloaded=cache.engram_residency in {"host_uva", "host_pinned"})
        quant = ResolvedCheckpointQuant(weights.model_id, weights.curated_checkpoint_id, weights.layer_bindings, cache, Slot.of(post_load) if post_load is not None else Slot())
        eff_mech = dict(scenario.stack_options.effective_mechanisms)
        stack_rev = _canonical_stack_revision(
            policy.stack_id,
            _config_text(_config_field(eff_mech, "stack_revision"), "stack_revision", runtime.stack_version),
        )
        stack_state = project_stack_state(ModelKey(case.model.name), feature_plan, stack_revision=stack_rev)
        sync_raw = _config_field(eff_mech, "qwen4_exp_length_sync")
        sync_plan: Slot[Qwen4ExpLengthSyncPlan] = (
            resolve_qwen4_exp_sync_plan(project_json(_config_record(sync_raw, "qwen4_exp_length_sync")))
            if request.phase == "decode" and sync_raw is not JsonNull.NULL else EMPTY_SLOT
        )
        return ResolvedStepEnvironment(
            hardware, quant, policy, snapshot, stack_state, Slot.of(scenario.execution_stage), scenario.digest(),
            quant_plan.plan_digest, lowering.plan_digest, feature_plan, fopts.essence, sync_plan, cache_abis,
            Slot.of(quant_plan),
        )

    def build_logical_graph(self, request: StepRequest, environment: ResolvedStepEnvironment) -> LogicalModelGraph:
        return self.resolve_invocation(request, environment=environment).logical_graph

    @memoized_operation
    def resolve_invocation(
        self, request: StepRequest, *, environment: ResolvedStepEnvironment | None = None,
        boundary: _SourceBoundary | None = None, iterations: tuple[tuple[int, IterationPlan], ...] = (),
        program: VerifiedLogicalProgram | None = None,
        request_views: Mapping[int, tuple[RequestView, ...]] = MappingProxyType({}),
        scenario: ScenarioContract | None = None,
    ) -> ResolvedInvocation:
        expected_request = request = _normalize_step_request(request)
        if scenario is None:
            scenario = self._input_contract(request)
        quant_plan, lowering = scenario.quant_plan, scenario.lowering_plan
        if environment is None:
            environment = self._resolve_environment(request, scenario)
        elif (environment.scenario_digest, environment.quant_plan_digest, environment.lowering_plan_digest) != (scenario.digest(), quant_plan.plan_digest, lowering.plan_digest):
            raise ModelingError("step_environment_contract_mismatch")
        request = _effective_step_request(self.case, request)
        cache = environment.checkpoint_quant.cache_state_abi
        case = _bind_gate_linear_output(_bind_cache_runtime(self.case, cache))
        mode, runtime_env, ctx = environment.feature_plan.moe.enable_fused_mc2, environment.hardware.runtime_env, case.runtime.stack_context
        mega = mode in {2, 3} and runtime_env.present and "cann_ops_transformer" in runtime_env.value.installed_providers
        if not ctx.hardware_sku and case.machine.sku:
            ctx = replace(ctx, hardware_sku=case.machine.sku, target_arch=ctx.target_arch or case.machine.arch_family)
        case = replace(case, runtime=replace(case.runtime, resolved_moe_comm=Slot.of(ResolvedMoeComm(mode, mega)), stack_context=ctx))
        if environment.requested_essence.specified:
            case = _bind_case_execution_policy(case, environment.feature_plan.essence)
        if request.phase == "denoise_step" and environment.feature_plan.diffusion.present:
            case = _bind_diffusion_features(case, environment.feature_plan.diffusion.value)
            scenario = replace(scenario, model=case.model)
        if program is None:
            compiler = _REGISTERED_STEP_HOOKS.compile_program
            if compiler is None:
                raise ModelingError("clean_slate_frontend_program_required")
            program, compiled_views = compiler(
                self, request, environment, Deployment(scenario, case.runtime),
                boundary=boundary, iterations=iterations,
            )
            if not request_views:
                request_views = compiled_views
        base = self._prediction.prepare_base(case, LoweringRequest(step=Slot.of(request)), scenario_contract=scenario, runtime_quant_plan=quant_plan, stack_lowering_plan=lowering)
        runtime = base.case.runtime
        if request.phase == "decode" and runtime.decode_cudagraph_capture_request_sizes:
            verify_width = max((max(v.q_len, 1 + v.draft_proposal_tokens) for v in request.requests if v.phase == "decode" and not v.padding), default=1 + resolve_speculative_proposals(runtime, phase=request.phase))
            base = replace(base, case=replace(base.case, runtime=replace(runtime, graph_capture_keys=tuple(sz * verify_width for sz in runtime.decode_cudagraph_capture_request_sizes))))
        return ResolvedInvocation(
            program, base, environment, environment.scenario_digest, expected_request,
            request_views=dict(request_views),
        )

    def _admit_verified_program(
        self, case: Case, effective_request: StepRequest, environment: ResolvedStepEnvironment,
        ranked_nodes: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...], *, request_views: Mapping[int, tuple[RequestView, ...]],
        hidden_outputs: Mapping[int, PortRef],
        boundary: _SourceBoundary | None = None, iterations: tuple[tuple[int, IterationPlan], ...] = (),
        speculative: SpeculativeContract, lowering_binding_sha256: str, ledger: Slot[SourceObligationLedger] = EMPTY_SLOT,
        state_effects: tuple[LogicalStateEffect, ...] = (), published_outputs: tuple[LogicalPublishedOutput, ...] = (),
        root_op_ids: tuple[str, ...] = (), materialized_boundary: bool = True, assemble_attention: bool = True,
    ) -> VerifiedLogicalProgram:
        count = effective_request.sequences if isinstance(effective_request.sequences, int) else sum(effective_request.sequences)
        batch = sum(len(g) for g in request_views.values()) or count
        role: DeploymentRole = operator_choice(environment.stack_policy.role, ("colocated", "pd_prefill", "pd_decode"))
        graph = LogicalModelGraph(
            case.model.name, environment.checkpoint_quant,
            _parallel_topology(case, environment.feature_plan.parallel.sp_enabled, environment.hardware.runtime_env.value.pp_layer_partition.value_or(())),
            _phase(effective_request), role, batch, effective_request.tokens, effective_request.context, speculative,
            ranked_nodes, lowering_binding_sha256=lowering_binding_sha256, state_effects=state_effects, published_outputs=published_outputs,
        )
        if assemble_attention:
            graph = _assemble_source_attention(graph)
        if ledger.present:
            resolved_ledger = ledger.value
        else:
            src_boundary = boundary if boundary is not None else StepBoundary(effective_request.phase, effective_request.tokens, effective_request.context, count, effective_request.scope)
            src_ctx = replace(ObligationDerivationContext.from_runtime(case.runtime), folded_mqsmla=environment.feature_plan.fusions.mqsmla_dsl_544_320, sample_prefill_logits=True, iterations=iterations)
            ledger_req = replace(effective_request, requests=(), requests_by_replica=tuple(sorted(request_views.items())))
            resolved_ledger = derive_source_ledger(case.model, environment.checkpoint_quant, src_ctx, ledger_req, src_boundary)
            packed = {(r, n.op_id): tuple(p.port for p in n.ports.packed_projection_slices) for r, ns in graph.nodes_by_rank for n in ns if n.ports.packed_projection_slices}
            graph = bind_logical_boundary(graph, case.model, src_ctx, ledger_req, src_boundary, packed_projection_ports=packed, hidden_outputs=hidden_outputs)
        return admit_logical_graph(graph, resolved_ledger, root_op_ids=root_op_ids, materialized_boundary=materialized_boundary)

    def admit_logical_nodes(
        self, request: StepRequest, nodes_by_rank: Iterable[tuple[int, tuple[LogicalOpNode, ...]]], *,
        environment: ResolvedStepEnvironment | None = None, request_views: Mapping[int, tuple[RequestView, ...]] = MappingProxyType({}),
        boundary: _SourceBoundary | None = None, ledger: Slot[SourceObligationLedger] = EMPTY_SLOT,
        state_effects: tuple[LogicalStateEffect, ...] = (), published_outputs: tuple[LogicalPublishedOutput, ...] = (),
        hidden_outputs: Mapping[int, PortRef] = MappingProxyType({}),
        root_op_ids: tuple[str, ...] = (), lowering_binding_sha256: str = "", materialized_boundary: bool = True,
    ) -> VerifiedLogicalProgram:
        """Native Stage-2 SSA admission accepting LogicalOpNode ranks directly."""
        request = _normalize_step_request(request)
        env = self.resolve_environment(request) if environment is None else environment
        eff = _effective_step_request(self.case, request)
        phase, views = _phase(eff), dict(request_views)
        speculative = _speculative(self.case, eff, views, env.feature_plan)
        ranked_nodes = logical_program_nodes(nodes_by_rank)
        if not ledger.present:
            cache = env.checkpoint_quant.cache_state_abi
            prepared: list[tuple[int, tuple[LogicalOpNode, ...]]] = []
            for replica, nodes in ranked_nodes:
                rep_views = v if (v := views.get(replica)) is not None else ()
                work = _bind_iteration_nodes_logical(nodes, rep_views) if any(n.semantic_kind in {"sampling", "token_commit"} for n in nodes) else nodes
                work = _prepare_stage2_rank_nodes_logical(work, rep_views)
                if any(n.source_boundary == "call" for n in work):
                    work = expand_source_calls_logical(work)
                if len(ranked_nodes) > 1:
                    work = _logical_expert_nodes_logical(work)
                prepared.append((replica, _hydrate_stage2_logical_nodes(work, phase, cache, model=self.case.model)))
            ranked_nodes = tuple(prepared)
        digest = lowering_binding_sha256 or canonical_sha256((eff, env.scenario_digest, env.quant_plan_digest, env.lowering_plan_digest, env.feature_plan))
        return self._admit_verified_program(
            self.case, eff, env, ranked_nodes, request_views=views, hidden_outputs=hidden_outputs, boundary=boundary, speculative=speculative,
            lowering_binding_sha256=digest, ledger=ledger, state_effects=state_effects, published_outputs=published_outputs,
            root_op_ids=root_op_ids, materialized_boundary=materialized_boundary, assemble_attention=not ledger.present,
        )

    def _resolve_compile_abi_resolver(self, environment: ResolvedStepEnvironment, abi_resolver: Slot[PlanAbiResolver]) -> tuple[PlanAbiResolver, PlanAbiResolver, bool]:
        base = abi_resolver.value_or(DefaultAbiCapabilityResolver(leaf_registry=self.leaf_registry))
        if type(base) is not DefaultAbiCapabilityResolver:
            return base, base, False
        if environment.feature_plan.moe.force_eplb_mode != "off" and environment.stack_policy.stack_id != StackReleasePin.IDEAL_TARGET.value:
            base = _IterationAbiResolver()
        return base, _CompileAbiResolver(base), True

    def _bind_execution(
        self, plan: PhysicalKernelPlan, program: VerifiedLogicalProgram, case: Case,
        topology: engine_Topology, views: Mapping[int, tuple[RequestView, ...]],
        scope: Literal["body", "model", "subgraph"],
    ) -> PhysicalKernelPlan:
        graph = program.graph
        capacity = _resident_capacity(case, graph, plan, views)
        envelope = seal_execution(
            plan, graph, topology, case.runtime, capacity, views, scope=scope, primitive_table=self.primitive_table,
            logical_boundary=(program.graph_payload_sha256, graph.boundary_roots),
        )
        return replace(plan, execution_envelope=Slot.of(envelope))

    def _seal_compiled_plan(
        self, plan: PhysicalKernelPlan, *, case: Case, graph: LogicalModelGraph, environment: ResolvedStepEnvironment,
        request_views: Mapping[int, tuple[RequestView, ...]], workload_request: StepRequest, stage_e_request: StepRequest,
        deployment_sha256: str, kernels_by_rank: tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...],
        capture_segments: tuple[tuple[OccurrenceKey, CaptureSegmentKey], ...], declarations: tuple[tuple[ReplayKey, PhysicalCaptureDeclaration], ...],
        cuts: tuple[tuple[ReplayKey, float], ...], sparse_span_digest: str,
    ) -> PhysicalKernelPlan:
        views = tuple((r, tuple(map(seal_request_view, reqs))) for r, reqs in sorted(request_views.items()))
        ctx = PhysicalReplayContext(
            graph.phase, graph.prompt_tokens, graph.context_tokens, graph.batch_size, graph.parallel, graph.speculative, graph.checkpoint_quant,
            tuple((r, n.op_id) for r, ns in graph.nodes_by_rank for n in ns),
            runner_io=case.runtime.model_runner_v2 and not case.runtime.submission.get("device_only"),
            graph_capture_keys=case.runtime.graph_capture_keys, graph_capture_mode=case.runtime.graph_capture_mode, role=graph.role,
            requested_feature_essence=environment.requested_essence.specified,
            primitive_table_envelope=encode_json(self.primitive_table.value.to_envelope_dict()) if self.primitive_table.present else "",
        )
        return _seal_stage_e_plan(replace(
            plan, kernels_by_rank=kernels_by_rank, resolved_deployment_sha256=deployment_sha256,
            resolved_scheduling=Slot.of((environment.hardware.dispatch_envelope, environment.feature_plan.essence.capture)),
            abi_snapshot_digest=canonical_sha256(environment.abi_snapshot),
            workload_binding_sha256=canonical_sha256((Slot.of(workload_request), views)),
            memory_bindings_sha256=canonical_sha256((graph.checkpoint_quant, plan.persistent_buffers, views)),
            sparse_span_digest=sparse_span_digest, capture_segments=capture_segments, requests_by_replica=views,
            capture_declarations=declarations, directed_wire_cuts_us=cuts, replay_context=Slot.of(ctx),
        ), self.case, stage_e_request)

    def compile_logical_program(
        self, program: VerifiedLogicalProgram, *, environment: ResolvedStepEnvironment, request: StepRequest,
        request_views: Mapping[int, tuple[RequestView, ...]] = MappingProxyType({}), abi_resolver: Slot[PlanAbiResolver] = EMPTY_SLOT,
        reuse_ranks: bool = True, resource_fusion: bool = False,
    ) -> PhysicalKernelPlan:
        """Native Stage-3 SSA entry compiling VerifiedLogicalProgram directly to PhysicalKernelPlan."""
        graph, hw = program.graph, environment.hardware
        case = _bind_gate_linear_output(_bind_cache_runtime(self.case, environment.checkpoint_quant.cache_state_abi))
        source_ranks = _apply_parallel_sharding_logical(graph.nodes_by_rank, case=case)
        source_ranks = lower_channel_allreduce(source_ranks, environment.feature_plan.parallel)
        lowered_by_nodes: dict[tuple[LogicalOpNode, ...], tuple[LogicalOpNode, ...]] = {}
        lowered_ranks: list[tuple[int, tuple[LogicalOpNode, ...]]] = []
        for r, ns in source_ranks:
            if (cached_ns := lowered_by_nodes.get(ns)) is None:
                cached_ns = _lower_rank_nodes_logical(
                    ns, case=case, hw=hw, environment=environment, resource_fusion=resource_fusion,
                )
                lowered_by_nodes[ns] = cached_ns
            lowered_ranks.append((r, cached_ns))
        lowered = tuple(lowered_ranks)
        admitted_program = (
            admit_logical_graph(
                replace(graph, nodes_by_rank=lowered), program.ledger,
                root_op_ids=tuple(dict.fromkeys((op_id for _, op_id in graph.boundary_roots if any(n.op_id == op_id for _, ns in lowered for n in ns)), True))
                if not graph.state_effects and not graph.published_outputs else (),
                materialized_boundary=True,
            )
            if lowered != graph.nodes_by_rank else program
        )
        rewritten_step: Slot[RewrittenStep] = (
            Slot.of(RewrittenStep(
                base=ResolvedBase(
                    case=case,
                    request=LoweringRequest(step=Slot.of(request)),
                    stack=EMPTY_SLOT,
                    recipe_origins=(),
                    sources=(),
                    runtime_quant_plan=environment.runtime_quant_plan,
                ),
                request_views=request_views,
                logical_nodes=graph.nodes_by_rank,
                executable_nodes=admitted_program.graph.nodes_by_rank,
            ))
            if environment.runtime_quant_plan.present else EMPTY_SLOT
        )
        base_res, resolver, rank_inv = self._resolve_compile_abi_resolver(environment, abi_resolver)
        topology = Topology(case.machine, case.runtime.parallel)
        plan = compile_logical_program(
            admitted_program, case.model, case.runtime, topology, hw, environment.stack_policy, environment.abi_snapshot, resolver,
            stack_state=Slot.of(environment.stack_state), request_views=request_views, resource_fusion=resource_fusion,
            regions=_prepared_regions(rewritten_step, case, environment.stack_policy.stack_id),
            feature_plan=Slot.of(environment.feature_plan),
            rank_invariant_ep_owner=rank_inv, reuse_ranks=reuse_ranks,
        )
        plan = self._bind_execution(plan, admitted_program, case, topology, request_views, request.scope)
        if admitted_program is not program and plan.execution_envelope.present:
            env_val = plan.execution_envelope.value
            graph_sha = logical_boundary_sha256(program.graph_payload_sha256, graph.boundary_roots)
            rebound_env = replace(
                env_val,
                logical_roots=graph.boundary_roots,
                logical_graph_payload_sha256=program.graph_payload_sha256,
            ).with_port_bindings(graph_sha, env_val.admitted_occurrences)
            plan = replace(plan, logical_graph_sha256=graph_sha, execution_envelope=Slot.of(rebound_env))
        src_nodes = {(r, n.op_id): n for r, ns in lowered for n in ns}
        caps = {(r, n.op_id): cap for r, ns in lowered for n in ns if (cap := fr.node_capture(n)).segment.present}
        kbr, segs = _project_capture_regions_core(plan.kernels_by_rank, src_nodes, caps, model=case.model, arch_family=case.machine.arch_family)
        plan = replace(plan, kernels_by_rank=kbr)
        if "enable_super_kernel" in environment.feature_plan.enabled_feature_ids:
            plan = apply_superkernel_scope_fusion(plan, hw=hw, snapshot=environment.abi_snapshot, feature_plan=environment.feature_plan, abi_resolver=base_res if isinstance(base_res, DefaultAbiCapabilityResolver) else DefaultAbiCapabilityResolver(leaf_registry=self.leaf_registry), leaf_registry=self.leaf_registry, stack_revision=stack_revision_text(environment.stack_state.stack_revision, case.runtime.stack_version))
            kbr = plan.kernels_by_rank
        return self._seal_compiled_plan(plan, case=case, graph=admitted_program.graph, environment=environment, request_views=request_views, workload_request=request, stage_e_request=request, deployment_sha256=environment.scenario_digest, kernels_by_rank=kbr, capture_segments=segs, declarations=_logical_capture_declarations(lowered, kbr), cuts=(), sparse_span_digest=_sparse_span_digest(lowered))

    @staticmethod
    def is_model_step_invocation(invocation: ResolvedInvocation) -> bool:
        return invocation.request.scope == "model" and isinstance(invocation.program.ledger.boundary, StepBoundary)

    def recompile_model_graph(self, invocation: ResolvedInvocation, transform: Callable[[int, tuple[LogicalOpNode, ...]], tuple[LogicalOpNode, ...]]) -> tuple[LogicalModelGraph, PhysicalKernelPlan]:
        if not self.is_model_step_invocation(invocation):
            raise ModelingError("model_step_graph_set_required")
        graph = replace(invocation.logical_graph, nodes_by_rank=tuple((r, transform(r, nodes)) for r, nodes in invocation.logical_graph.nodes_by_rank))
        program = admit_logical_graph(graph, invocation.program.ledger, materialized_boundary=True)
        trial = replace(invocation, program=program)
        return graph, self.compile_physical_plan(program, trial)

    def compile_physical_plan(self, program: VerifiedLogicalProgram, invocation: ResolvedInvocation, abi_resolver: Slot[PlanAbiResolver] = EMPTY_SLOT, *, rewrite_plan: tuple[RewriteRule, ...] = (), reuse_ranks: bool = True) -> PhysicalKernelPlan:
        return self.compile_invocation(program, invocation, abi_resolver, rewrite_plan=rewrite_plan, reuse_ranks=reuse_ranks).physical_plan

    @memoized_operation
    def compile_invocation(self, program: VerifiedLogicalProgram, invocation: ResolvedInvocation, abi_resolver: Slot[PlanAbiResolver] = EMPTY_SLOT, *, rewrite_plan: tuple[RewriteRule, ...] = (), reuse_ranks: bool = True) -> CompiledInvocation:
        if program is not invocation.program:
            raise ModelingError("logical_program_invocation_mismatch")
        env = invocation.environment
        hw, graph = env.hardware, program.graph
        case = invocation.base.case
        fusion = self.resource_fusion and env.feature_plan.fusions.resource_fusion
        extra_rules = (*self._prediction.rewrite.rules, *rewrite_plan)
        rewrite_names = (("resource_fusion",) if fusion else ()) + tuple(r.name for r in extra_rules)
        source_snapshot = tuple((r, expand_source_calls_logical(ns) if any(n.source_boundary == "call" for n in ns) else ns) for r, ns in graph.nodes_by_rank)
        has_pools = any(a.scope == "target" and a.component_role == "mla_latent" and a.pool_region.present for a in env.cache_state_abis)
        stack_rev = stack_revision_text(env.stack_state.stack_revision, case.runtime.stack_version)
        has_p253 = stack_rev in _P253_STACK_REVISIONS and hw.soc_arch in _NIGHTLY_SK_DAV_BY_ARCH
        flat_slab = hw.soc_arch == "A5" and env.feature_plan.essence.kv_cache.kv_pool_storage == "flat_slab"
        fused_cache: dict[int, list[tuple[tuple[LogicalOpNode, ...], tuple[LogicalOpNode, ...]]]] = {}

        def _lower_single_pass_ssa(nodes: tuple[LogicalOpNode, ...], *, run_rf: bool) -> tuple[LogicalOpNode, ...]:
            has_calls = any(n.source_boundary == "call" for n in nodes)
            if not ((run_rf and fusion) or has_calls or has_pools or has_p253):
                return nodes
            bucket = fused_cache.setdefault(len(nodes), []) if reuse_ranks else None
            if bucket is not None:
                for cached_in, cached_out in bucket:
                    if cached_in == nodes:
                        return cached_out
            cur = _causal_order_logical(apply_resource_fusion_logical(nodes, case.runtime, feature_plan=env.feature_plan)) if (run_rf and fusion) else nodes
            final = expand_source_calls_logical(cur) if (has_calls or any(n.source_boundary == "call" for n in cur)) else cur
            if has_pools:
                final = bind_iteration_cache_pool_logical(final, case.model, env.cache_state_abis, arch=hw.soc_arch, flat_slab=flat_slab)
            if has_p253:
                final = _apply_release_track_isolation_logical(final, soc_arch=hw.soc_arch, feature_plan=env.feature_plan, stack_revision=stack_rev)
            if bucket is not None:
                bucket.append((nodes, final))
            return final

        rewritten = RewritePipeline(()).rewrite_step_graphs_logical(
            invocation.base, dict(graph.nodes_by_rank), resource_fusion=False,
            request_views=invocation.request_views,
        )
        ranks_in = _apply_parallel_sharding_logical(rewritten.executable_nodes, case=case)
        ranks_in = lower_channel_allreduce(ranks_in, env.feature_plan.parallel)
        if extra_rules:
            if fusion:
                ranks_in = tuple((r, _lower_single_pass_ssa(ns, run_rf=True)) for r, ns in ranks_in)
            extra_pipe = RewritePipeline(extra_rules)
            ranks_in = tuple((r, extra_pipe._run_rules_logical(ns, invocation.base, None)) for r, ns in ranks_in)
        rviews = rewritten.request_views
        final_rows: list[tuple[int, tuple[LogicalOpNode, ...]]] = []
        for replica, rank_nodes in ranks_in:
            low_nodes = _lower_single_pass_ssa(rank_nodes, run_rf=not extra_rules)
            if env.requested_essence.specified:
                views = v if (v := rviews.get(replica)) is not None else ()
                low_nodes = bind_capture_regions_logical(low_nodes, views, case.runtime)
            final_rows.append((replica, low_nodes))
        final_logical_ranks = tuple(final_rows)
        admitted_program = (
            admit_logical_graph(
                replace(graph, nodes_by_rank=final_logical_ranks), program.ledger,
                root_op_ids=tuple(dict.fromkeys((op_id for _, op_id in graph.boundary_roots if any(n.op_id == op_id for _, ns in final_logical_ranks for n in ns)), True))
                if not graph.state_effects and not graph.published_outputs else (),
                materialized_boundary=True,
            )
            if final_logical_ranks != graph.nodes_by_rank else program
        )
        rewritten = replace(rewritten, executable_nodes=final_logical_ranks)
        base_res, resolver, rank_inv = self._resolve_compile_abi_resolver(env, abi_resolver)
        step_req = invocation.base.request.step.value if invocation.base.request.step.present else None
        topology = Topology(case.machine, case.runtime.parallel)
        plan = compile_logical_program(
            admitted_program, case.model, case.runtime, topology, hw, env.stack_policy, env.abi_snapshot, resolver,
            stack_state=Slot.of(env.stack_state), request_views=rewritten.request_views,
            resource_fusion=fusion, rewrite_names=rewrite_names,
            source_nodes=source_snapshot, regions=_prepared_regions(Slot.of(rewritten), case, env.stack_policy.stack_id),
            plan_digest=invocation.base.stack_lowering_plan.value.plan_digest, feature_plan=Slot.of(env.feature_plan),
            rank_invariant_ep_owner=rank_inv, reuse_ranks=reuse_ranks,
            persistent_buffers=_checkpoint_buffers(case, invocation.base.runtime_quant_plan.value) if admitted_program.graph.checkpoint_quant.cache_state_abi.gdn_prefill_checkpoint_enabled else (),
        )
        plan = self._bind_execution(
            plan, admitted_program, case, topology, rewritten.request_views,
            step_req.scope if step_req is not None else "model",
        )
        kbr, segs = self.project_capture_regions(plan.kernels_by_rank, final_logical_ranks, model=case.model, arch_family=case.machine.arch_family)
        plan = replace(plan, kernels_by_rank=kbr)
        if "enable_super_kernel" in env.feature_plan.enabled_feature_ids:
            plan = apply_superkernel_scope_fusion(plan, hw=hw, snapshot=env.abi_snapshot, feature_plan=env.feature_plan, abi_resolver=base_res if isinstance(base_res, DefaultAbiCapabilityResolver) else DefaultAbiCapabilityResolver(leaf_registry=self.leaf_registry), leaf_registry=self.leaf_registry, stack_revision=stack_rev)
            kbr = plan.kernels_by_rank
        decls, cuts = _physical_replay_bindings(case, final_logical_ranks, kbr, _op_capture_declarations(final_logical_ranks))
        physical = self._seal_compiled_plan(plan, case=case, graph=admitted_program.graph, environment=env, request_views=rewritten.request_views, workload_request=invocation.request, stage_e_request=invocation.base.request.step.value, deployment_sha256=invocation.resolved_deployment_sha256, kernels_by_rank=kbr, capture_segments=segs, declarations=decls, cuts=cuts, sparse_span_digest=_sparse_span_digest(final_logical_ranks))
        return CompiledInvocation(physical, case, logical_nodes=final_logical_ranks)

    expand_source_calls_logical = staticmethod(expand_source_calls_logical)

    @staticmethod
    def normalize_eager_capture(
        kernels_by_rank: tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...],
    ) -> tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...]:
        """Force all kernels to ``eager`` capture mode when step capture is disabled."""
        return tuple(
            (rank, tuple(replace(op, capture_mode="eager") if op.capture_mode != "eager" else op for op in ops))
            for rank, ops in kernels_by_rank
        )

    @staticmethod
    def project_capture_regions(
        kernels_by_rank: tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...],
        executable: _RankSource,
        *,
        model: ModelSpec | None = None,
        arch_family: str = "",
        case: Case | None = None,
        effective_scope: Literal["", "none", "full", "piecewise"] = "",
    ) -> tuple[tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...], tuple[tuple[OccurrenceKey, CaptureSegmentKey], ...]]:
        """Attach the admitted capture regions to their physical occurrences."""
        if effective_scope == "none":
            return CanonicalOriginSpine.normalize_eager_capture(kernels_by_rank), ()
        resolved_model = model if model is not None else (case.model if case is not None else None)
        resolved_arch = arch_family or (case.machine.arch_family if case is not None else "")
        ranked = tuple(_iter_rank_logical_nodes(executable))
        src = {(rep, n.op_id): n for rep, ns in ranked for n in ns}
        cap = {(rep, n.op_id): c for rep, ns in ranked for n in ns if (c := fr.node_capture(n)).segment.present}
        return _project_capture_regions_core(kernels_by_rank, src, cap, model=resolved_model, arch_family=resolved_arch)

    def project_step_capture(
        self,
        kernels_by_rank: tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...],
        executable: _RankSource,
        *,
        effective_scope: Literal["none", "full", "piecewise"] = "full",
    ) -> tuple[tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...], tuple[tuple[OccurrenceKey, CaptureSegmentKey], ...]]:
        """Project capture regions using this spine's case metadata and effective scope."""
        return self.project_capture_regions(
            kernels_by_rank,
            executable,
            case=self.case,
            effective_scope=effective_scope,
        )

    @staticmethod
    def project_and_bind_step_capture(
        physical_plan: PhysicalKernelPlan,
        executable: _RankSource,
        *,
        declarations: Mapping[ReplayKey, PhysicalCaptureDeclaration],
        case: Case,
        effective_scope: Literal["none", "full", "piecewise"],
        abi_snapshot: Slot[CannAbiSnapshot] = EMPTY_SLOT,
        feature_plan: Slot[ResolvedFeaturePlan] = NO_FEATURE_PLAN,
        hardware: Slot[ResolvedHardwareEnv] = EMPTY_SLOT,
        leaf_registry: Slot[LeafFamilyRegistry] = EMPTY_SLOT,
        stack_revision: str = "",
    ) -> tuple[PhysicalKernelPlan, tuple[tuple[OccurrenceKey, CaptureSegmentKey], ...]]:
        """Normalize or project step capture regions, optionally apply superkernel fusion, and bind replay."""
        has_superkernel = any(op.family == "super_kernel" for _, ops in physical_plan.kernels_by_rank for op in ops)
        audited_segs: tuple[tuple[OccurrenceKey, CaptureSegmentKey], ...] = ()
        if effective_scope == "none":
            audited_kbr = CanonicalOriginSpine.normalize_eager_capture(physical_plan.kernels_by_rank)
        elif has_superkernel and physical_plan.capture_segments:
            audited_kbr, audited_segs = physical_plan.kernels_by_rank, physical_plan.capture_segments
        else:
            source = {(rep, node.op_id): node for rep, nodes in executable for node in nodes}
            if source.keys() != declarations.keys():
                raise ModelingError("capture_declaration_keys_mismatch")
            audited_kbr, audited_segs = _project_capture_regions_core(
                physical_plan.kernels_by_rank, source, declarations,
                model=case.model, arch_family=case.machine.arch_family,
            )
            if (
                not has_superkernel
                and feature_plan.present
                and "enable_super_kernel" in feature_plan.value.enabled_feature_ids
                and hardware.present
                and abi_snapshot.present
            ):
                eff_registry = leaf_registry.value if leaf_registry.present else DefaultLeafFamilyRegistry()
                physical_plan = apply_superkernel_scope_fusion(
                    replace(physical_plan, kernels_by_rank=audited_kbr, capture_segments=audited_segs),
                    hw=hardware.value,
                    snapshot=abi_snapshot.value,
                    feature_plan=feature_plan.value,
                    abi_resolver=DefaultAbiCapabilityResolver(leaf_registry=eff_registry),
                    leaf_registry=eff_registry,
                    stack_revision=stack_revision,
                )
                audited_kbr = physical_plan.kernels_by_rank
        frozen, cuts = _physical_replay_bindings(
            case, executable, audited_kbr, replay_declarations(declarations.items()),
        )
        return replace(
            physical_plan, kernels_by_rank=audited_kbr, capture_segments=audited_segs,
            capture_declarations=frozen, directed_wire_cuts_us=cuts,
        ), audited_segs

    def lower_kernel(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv, registry: Slot[LeafFamilyRegistry] = EMPTY_SLOT, *, bind_native_peer: Slot[NativePeerBinder] = EMPTY_SLOT, allow_ideal: bool = False) -> LoweredLeafProgram:
        return lower_physical_kernel(op, hw, registry.value_or(self.leaf_registry), bind_native_peer=bind_native_peer if bind_native_peer.present else self.bind_native_peer, allow_ideal=allow_ideal)

    def _physical_leaf_lowerer(self, plan: PhysicalKernelPlan) -> Callable[[PhysicalKernelOp, ResolvedHardwareEnv], LoweredLeafProgram]:
        if plan.stack_id == StackReleasePin.IDEAL_TARGET.value:
            return lambda op, hw: self.lower_kernel(op, hw, allow_ideal=True)
        return self.lower_kernel

    _replay_primitive_table = staticmethod(replay_primitive_table)
    reject_diagnostic_input = staticmethod(_reject_diagnostic_input)

    def evaluate_admitted_step_plan(self, request: StepRequest, physical_plan: PhysicalKernelPlan) -> EvaluatedOriginReceipt:
        """Replay a plan whose admission identity matches this step's case."""
        _validate_case_plan(self.case, request, physical_plan)
        receipt = self.evaluate_on_machine(physical_plan, request.scope)
        _validate_receipt_plan(receipt, physical_plan, request.scope)
        return receipt

    def evaluate_on_machine(self, physical_plan: PhysicalKernelPlan, scope: ReceiptScope | None = None) -> EvaluatedOriginReceipt:
        """Replay the machine placement sealed in the physical plan."""
        return evaluate_physical_plan(physical_plan, scope=scope)

    def evaluate(
        self, physical_plan: PhysicalKernelPlan, scope: ReceiptScope | None = None, *,
        reuse_periodic_lowering: bool = True,
        accel_observer: Slot[_AccelStatusObserver] = EMPTY_SLOT,
    ) -> EvaluatedOriginReceipt:
        """Replay under INV-CASE-FREE-REPLAY and INV-PURE-BYTES-REPLAY."""
        return evaluate_physical_plan(
            physical_plan, scope=scope, reuse_replay=reuse_periodic_lowering, accel_observer=accel_observer,
        )

    def bind_machine(self, physical_plan: PhysicalKernelPlan) -> PhysicalKernelPlan:
        """Compile the same selected work and ABI against a new placement."""
        original, ctx = _validate_plan_admission(physical_plan), physical_plan.replay_context.value
        case = _bind_cache_runtime(self.case, ctx.checkpoint_quant.cache_state_abi)
        if ctx.requested_feature_essence and physical_plan.feature_plan.present:
            case = _bind_case_execution_policy(case, physical_plan.feature_plan.value.essence)
        if ctx.logical_phase == "denoise" and physical_plan.feature_plan.present and physical_plan.feature_plan.value.diffusion.present:
            case = _bind_diffusion_features(case, physical_plan.feature_plan.value.diffusion.value)
        hardware = resolve_hardware_env(case.machine, usable_hbm_ratio=case.runtime.gpu_memory_utilization, runtime_env=physical_plan.hardware_env.runtime_env, primitive_table=self.primitive_table)

        def bind_group(op: PhysicalKernelOp) -> PhysicalKernelOp:
            if not op.hccl_group.present or not hardware.fabric.present or not (tier := hardware.fabric.value.tier(op.hccl_group.value.fabric_tier)).found:
                return op
            g = op.hccl_group.value
            return replace(op, hccl_group=Slot.of(replace(g, effective_rank_peak_gbps=tier.value.aggregate_physical_peak_gbps(len(g.ranks)))))

        plan = replace(physical_plan, hardware_env=hardware, kernels_by_rank=tuple((r, tuple(bind_group(op) for op in ops)) for r, ops in physical_plan.kernels_by_rank))
        graph = LogicalModelGraph(case.model.name, ctx.checkpoint_quant, ctx.parallel, ctx.logical_phase, ctx.role, ctx.batch_size, ctx.prompt_tokens, ctx.context_tokens, ctx.speculative, ())
        views = physical_request_views(plan)
        envelope = seal_execution(
            plan, graph, Topology(case.machine, case.runtime.parallel), case.runtime,
            _resident_capacity(case, graph, plan, views), views, scope=original.replay_scope.step_scope,
            primitive_table=self.primitive_table,
        )
        key = original.five_tuple_key.value
        if key.model_checkpoint_fingerprint != compute_model_checkpoint_fingerprint(case.model):
            raise ModelingError("stage_e_rebind_requires_same_checkpoint")
        rebound_key = replace(key, hw_sku=hardware.canonical_sku, stack_pin_and_cann=_stage_e_stack_pin(case, plan.stack_id))
        if plan.stack_id != StackReleasePin.IDEAL_TARGET.value and rebound_key.stack_pin_and_cann.rpartition("+")[2] != hardware.runtime_env.value.cann_version.raw_version:
            raise ModelingError("stage_e_declared_cann_version_mismatch")
        decision = evaluate_five_tuple_admission(rebound_key, admission_mode=_stage_e_mode(case, original.admission_mode, plan.stack_id), runtime_stack=plan.stack_id, ledger=load_five_tuple_ledger())
        return replace(plan, execution_envelope=Slot.of(replace(
            envelope, replay_scope=original.replay_scope, logical_admission_sha256=original.logical_admission_sha256,
            admitted_occurrences=original.admitted_occurrences, logical_roots=original.logical_roots,
            logical_graph_payload_sha256=original.logical_graph_payload_sha256, admission_mode=decision.admission_mode,
            provenance_tier=decision.provenance_tier, five_tuple_key=Slot.of(decision.five_tuple_key),
            scope_sha256=decision.scope_sha256, ledger_sha256=decision.ledger_sha256,
        )))
