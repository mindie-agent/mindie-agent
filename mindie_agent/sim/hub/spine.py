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
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, replace
from functools import wraps
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Never, ParamSpec, TypeAlias, TypeGuard, TypeVar, Unpack

from mindie_agent.contracts.abi_signatures import DEFAULT_ABI_REGISTRY
from mindie_agent.contracts.stage_e_admission import (
    CertificationScope,
    FiveTupleKey,
    ProvenanceTier,
    SimulationAdmissionMode,
    StackReleasePin,
)
from mindie_agent.core.memo_scope import memoized_operation
from mindie_agent.sim.catalog.config import replace_declarations
from mindie_agent.sim.catalog.draft import optional_draft_spec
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
from mindie_agent.sim.compose.bindings import binding_origin
from mindie_agent.sim.compose.inputs import validate_plane1_executable_model
from mindie_agent.sim.compose.runtime import bind_prefill_cache_store, resolve_step_contracts
from mindie_agent.sim.feature_mechanisms import (
    DEFAULT_WATERFALL_CONTEXT,
    DEFAULT_WATERFALL_SEQUENCES,
    MONOTONIC_TOLERANCE_MS,
    MS_PRECISION_DIGITS,
    WATERFALL_SCHEMA,
    _build_waterfall_payload,
    _compare_pr_ablations,
    _ms_to_ns,
    _wire_record,
)
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    LayerQuantBinding,
    OccurrenceKey,
    PortName,
    ResolvedAbiCapability,
    canonical_sha256,
    state_input_node_id,
)
from mindie_agent.sim.ir.cache_abi import CacheStateABI
from mindie_agent.sim.ir.conservation import (
    FullComponentStepBoundary,
    LayerSliceBoundary,
    StepBoundary,
    SyntheticMicroGraphBoundary,
    VerifiedLogicalProgram,
    admit_logical_graph,
)
from mindie_agent.sim.ir.domain_types import (
    AbiPinBinding,
    KernelId,
    ModelKey,
    SealedStackState,
    StackBindingEntry,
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
from mindie_agent.sim.ir.leaf_linkage import StreamWaitHandle
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    LogicalOpNode,
    ParallelTopology,
    SpeculativeContract,
)
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.origin_receipt import CohortIterationPlan as CohortIterationPlan
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt, ReceiptScope, RequestCommit
from mindie_agent.sim.ir.origin_receipt import IterationEvents as IterationEvents
from mindie_agent.sim.ir.origin_receipt import MemoryBindings as MemoryBindings
from mindie_agent.sim.ir.physical_plan import (
    PersistentBufferSpec,
    PhysicalCaptureDeclaration,
    PhysicalKernelOp,
    PhysicalKernelPlan,
    PhysicalReplayContext,
    PhysicalTensorLayout,
    ReplayRequestView,
    SealedExecutionEnvelope,
)
from mindie_agent.sim.ir.stack_protocol import project_stack_state
from mindie_agent.sim.ir.total_values import (
    EMPTY_SLOT,
    JsonNull,
    JsonObject,
    JsonValue,
    Metric,
    Slot,
)
from mindie_agent.sim.prediction.body_defaults import (
    TargetGraphSet,
    consume_target_declaration,
    effective_body_declaration,
)
from mindie_agent.sim.prediction.body_defaults import (
    consume_target_declaration as engine_consume_target_declaration,
)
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
from mindie_agent.sim.prediction.execution.weight_prefetch import (
    PrefetchDecision as engine_PrefetchDecision,
)
from mindie_agent.sim.prediction.execution.weight_prefetch import (
    residency_peak as engine_residency_peak,
)
from mindie_agent.sim.prediction.frontend.driver import SourceAttentionGraphBuilder
from mindie_agent.sim.prediction.frontend.iteration import bind_iteration_cache_pool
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
from mindie_agent.sim.prediction.fusion.pool import (
    PrefetchPoolProgram as engine_PrefetchPoolProgram,
)
from mindie_agent.sim.prediction.fusion.pool import (
    ReplayProgramBook as engine_ReplayProgramBook,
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
    SubmissionPolicy,
    framework_dispatch_proxy_ms,
)
from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView
from mindie_agent.sim.prediction.runtime.leaf_lowering import (
    LeafResourceBinding,
    LoweredLeafProgram,
    NativePeerBinder,
    lower_leaf_program,
)
from mindie_agent.sim.prediction.runtime.memory_physics import (
    HbmBusSpec,
)
from mindie_agent.sim.prediction.runtime.split_barrier import (
    EAGER_MOE_DISPATCH_RECIPES as engine_EAGER_MOE_DISPATCH_RECIPES,
)
from mindie_agent.sim.prediction.sharding.local_tp import (
    local_tp_spans_dp as engine_local_tp_spans_dp,
)
from mindie_agent.sim.prediction.sharding.local_tp import (
    validate_local_projection_tp as engine_validate_local_projection_tp,
)
from mindie_agent.sim.prediction.spine import (
    PreparedStep as engine_PreparedStep,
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
from mindie_agent.sim.prediction.structure import normalize_case
from mindie_agent.sim.prediction.structure import (
    parse_case as engine_parse_case,
)
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.prediction.transforms import apply_resource_fusion
from mindie_agent.sim.primitives.loader import bind_stars_primitive_table
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.abi import AbiQueryKey
from mindie_agent.sim.schema.case import Case, reject_diagnostic_case
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_codec import (
    FrozenJsonMapping,
    FrozenJsonValue,
    JsonIdentityMemo,
    JsonIntern,
    declared_field,
    freeze_json_dedup,
)
from mindie_agent.sim.schema.json_wire import (
    encode_json,
    normalize_json_object,
    plain_json_object,
    project_json,
)
from mindie_agent.sim.schema.model_types import LayerSequence
from mindie_agent.sim.schema.operators import (
    KernelBinding,
    OpSpec,
    operator_choice,
)
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.parallel import ReshardAction
from mindie_agent.sim.schema.physical_mechanisms import MAIN_STREAM
from mindie_agent.sim.schema.scenario import ExecutionStage, ScenarioContract
from mindie_agent.sim.schema.stack import (
    STACK_HOOKS,
    AdmissionDecision,
    ManifestBinding,
    RuntimeQuantPlan,
    StackLoweringPlan,
    StackValue,
    compute_model_checkpoint_fingerprint,
    evaluate_five_tuple_admission,
    load_five_tuple_ledger,
)
from mindie_agent.sim.schema.step import (
    NS_PER_MS,
    FusedPipelineDescriptor,
    LayerCohortPlan,
    LoweringRequest,
    OpOccurrence,
    OriginStepEvaluation,
    OriginStepRow,
    RankOps,
    ResolvedBase,
    StepRequest,
    Tier,
    WorkItem,
    WorkUnit,
    coerce_stream,
    resolve_arch_family_tag,
)
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

from .abi_resolver import (
    AbiCompileKey,
    DefaultAbiCapabilityResolver,
    _release,
    load_cann_abi_snapshot,
)
from .evaluator import (
    _EMPTY_CAPTURE,
    L2ReadTemplates,
    PeriodicLeafLowering,
    RankExecutables,
    ReplayKey,
    TransportShapeMemo,
    _admit_output_ports,
    _bind_fabric,
    _bind_l2_reads,
    _capture_group,
    _capture_occurrences,
    _cohort_engine,
    _cold_read_floor,
    _cube_service_hardware,
    _directed_cuts,
    _dispatch_terms,
    _event_producers,
    _graph_task_updates,
    _l1_backend_overheads,
    _ns,
    _op_capture_declarations,
    _port_backing,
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
    event_time,
    lower_physical_kernel,
    physical_request_views,
    replay_primitive_table,
    submit_iteration_plan,
)
from .evaluator import (
    evaluate_physical_plan as evaluate_physical_plan,
)
from .feature_resolver import FeatureMechanismResolver, FeatureRequestOptions
from .graph_rewrite import (
    apply_release_track_isolation,
    bind_capture_regions,
    expand_source_calls,
    rewritten_control_edges,
)
from .graph_rewrite import rewritten_control_metadata as engine_rewritten_control_metadata
from .hardware_env import resolve_hardware_env, resolve_runtime_env_semantics
from .leaf_registry import DefaultLeafFamilyRegistry
from .lowering import (
    PlanAbiResolver,
    companion_parent_id,
    compile_plan,
    logical_rank_nodes,
    seal_execution,
    seal_request_view,
)
from .quant_resolver import resolve_cache_state_abi, resolve_checkpoint_weight_quant
from .roofline import US_PER_MS, fixpipe_rate

DeploymentRole = Literal["colocated", "pd_prefill", "pd_decode"]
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


class _CompileAbiResolver:
    """Reuse identical ABI bindings across replicas and layers of one physical plan."""

    def __init__(self, resolver: DefaultAbiCapabilityResolver) -> None:
        self._resolver = resolver
        self._bindings: dict[tuple[AbiCompileKey, str, Slot[AbiQueryKey]], ResolvedAbiCapability] = {}

    def resolve_abi(
        self, *, logical_op: LogicalOpNode, hw: ResolvedHardwareEnv,
        cann_abi_snapshot: CannAbiSnapshot, stack_policy: StackBindingPolicy,
        quant_binding: LayerQuantBinding, requested_layout: str,
        feature_plan: Slot[ResolvedFeaturePlan] = NO_FEATURE_PLAN,
        abi_query: Slot[AbiQueryKey] = EMPTY_SLOT,
        manifest_bindings: tuple[ManifestBinding, ...] = (),
    ) -> ResolvedAbiCapability:
        # The compiler holds hardware, snapshot, stack and features fixed.
        key = (
            self._resolver.compile_key(logical_op, quant_binding, stack_policy, feature_plan),
            requested_layout, abi_query,
        )
        binding = self._bindings.get(key)
        if binding is None:
            if logical_op.logical_attrs.source_recipe.value_or("") == "route_normalize" and abi_query.present:
                # The routing op budgets the row sum and division together. Its
                # native division takes one broadcast denominator per token.
                query = abi_query.value
                (output,) = query.outputs
                scores = replace(output, role="x1", quant_mode="none")
                denominator = replace(scores, role="x2", shape=(*scores.shape[:-1], 1))
                division = DEFAULT_ABI_REGISTRY.resolve(name="RealDiv")
                if division is None:
                    raise ModelingError("route_normalize_division_signature_unavailable")
                logical_op = replace(logical_op, semantic_kind=division.abi_id)
                abi_query = Slot.of(replace(query, abi_id=division.abi_id, operands=(scores, denominator),
                                            outputs=(replace(output, role="y"),)))
            binding = self._resolver.resolve_abi(
                logical_op=logical_op, hw=hw, cann_abi_snapshot=cann_abi_snapshot, stack_policy=stack_policy,
                quant_binding=quant_binding, requested_layout=requested_layout, feature_plan=feature_plan,
                abi_query=abi_query, manifest_bindings=manifest_bindings,
            )
            self._bindings[key] = binding
        return binding


class _IterationAbiResolver(DefaultAbiCapabilityResolver):
    """Bind serving graph ports that represent scheduler boundaries or aliases."""

    def resolve_abi(
        self, *, logical_op: LogicalOpNode, hw: ResolvedHardwareEnv,
        cann_abi_snapshot: CannAbiSnapshot, stack_policy: StackBindingPolicy,
        quant_binding: LayerQuantBinding, requested_layout: str,
        feature_plan: Slot[ResolvedFeaturePlan] = NO_FEATURE_PLAN,
        abi_query: Slot[AbiQueryKey] = EMPTY_SLOT,
        manifest_bindings: tuple[ManifestBinding, ...] = (),
    ) -> ResolvedAbiCapability:
        query = abi_query.value if abi_query.present else None
        attrs = logical_op.logical_attrs
        if logical_op.semantic_kind == "pp_p2p" and attrs.destination_stage.present:
            return ResolvedAbiCapability(
                "hcom_send_", "HcclSend", True, Slot(), "hccl", "auto_default", Slot(),
                upstream_source_ref="cann/hccl/send_recv",
            )
        if (logical_op.semantic_kind == "moe_gating_topk" and query is not None
                and tuple(port.role for port in query.outputs) == ("output", "weights", "ids")):
            # The primary output is an alias of the routing weights.
            scores, weights, indices = query.outputs
            shape = (*weights.shape[:-1], query.top_k)
            if (
                feature_plan.present and feature_plan.value.moe.force_eplb_mode != "off"
                and len(query.operands) == 1 and query.operands[0].role == "output"
            ):
                logits, = query.operands
                query = replace(
                    query, operands=(replace(logits, role="x", quant_mode="dense"),),
                    outputs=(replace(weights, role="y", shape=shape),
                             replace(indices, role="expert_idx", shape=shape),
                             replace(scores, role="out", dtype="fp32", shape=logits.shape)),
                )
            else:
                query = replace(query, outputs=(replace(weights, shape=shape), replace(indices, shape=shape)))
        rows = attrs.iteration_attention_join_rows.value_or(0)
        if rows and query is not None:
            activation, *other_operands = query.operands
            if activation.role == "x1" and query.outputs[0].shape[0] == rows:
                query = replace(query, operands=(replace(activation, shape=(rows, *activation.shape[1:])),
                                                 *other_operands))
        return super().resolve_abi(
            logical_op=logical_op, hw=hw, cann_abi_snapshot=cann_abi_snapshot, stack_policy=stack_policy,
            quant_binding=quant_binding, requested_layout=requested_layout, feature_plan=feature_plan,
            abi_query=Slot.of(query) if query is not None else Slot(), manifest_bindings=manifest_bindings,
        )


def _physical_replay_bindings(
    case: Case, executable: tuple[RankOps, ...], kernels_by_rank: tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...],
) -> tuple[tuple[tuple[ReplayKey, PhysicalCaptureDeclaration], ...], tuple[tuple[ReplayKey, float], ...]]:
    keys: set[ReplayKey] = set()
    declarations = _op_capture_declarations(executable)
    for _, ops in kernels_by_rank:
        for op in ops:
            replica, _, _, op_id = op.occurrence_key
            keys.add((replica, op_id))
            if (parent_id := companion_parent_id(op)) != op_id and (parent := declarations.get((replica, parent_id))) is not None:
                declarations[replica, op_id] = replace(
                    parent, requires_mutable_task_update=EMPTY_SLOT, requires_d2h_sync=EMPTY_SLOT,
                    host_sync=EMPTY_SLOT,
                )
    return tuple(sorted(declarations.items())), tuple(sorted(_directed_cuts(Slot.of(Topology(case.machine, case.runtime.parallel)), executable, keys).items()))


@dataclass(frozen=True, slots=True)
class ResolvedInvocation:
    """Explicit source program and lowering inputs for one invocation."""

    program: VerifiedLogicalProgram
    base: ResolvedBase
    graphs: TargetGraphSet | ModelGraphSet
    environment: ResolvedStepEnvironment
    resolved_deployment_sha256: str
    request: StepRequest

    @property
    def logical_graph(self) -> LogicalModelGraph:
        return self.program.graph


@dataclass(frozen=True, slots=True)
class CompiledInvocation:
    physical_plan: PhysicalKernelPlan
    case: Case
    executable: tuple[RankOps, ...]


_SourceBoundary: TypeAlias = StepBoundary | FullComponentStepBoundary | LayerSliceBoundary | SyntheticMicroGraphBoundary


def _bind_iteration_operators(rank_ops: tuple[OpSpec, ...], views: tuple[RequestView, ...]) -> tuple[OpSpec, ...]:
    """Resolve sampling aliases and request-local attention geometry."""
    phases = {view.request_id: view.phase for view in views}
    aliases: dict[str, tuple[str, ...]] = {}
    publications: dict[str, PortName] = {}
    ops: list[OpSpec] = []
    for op in rank_ops:
        deps = tuple(dict.fromkeys((parent for dep in op.deps for parent in aliases.get(dep, (dep,))), True))
        if op.family in {"sampling", "token_commit"}:
            aliases[op.op_id] = deps
            port = op.ports.published_call_output
            if port.present:
                publications.update((producer, port.value) for producer in deps)
            continue
        edges = op.ports.control_edges
        if edges.present and any(edge.predecessor.value in aliases for edge in edges.value):
            op = op.with_ports(replace(op.ports, control_edges=Slot.of(rewritten_control_edges(edges.value, aliases))))
        if op.family == "attention" and op.phase == "mixed":
            request_phases = {phases[request] for request in op.requests if request in phases}
            if len(request_phases) == 1:
                op = replace(op, phase=next(iter(request_phases)))
        ops.append(replace(op, deps=deps) if deps != op.deps else op)
    return tuple(
        op.with_ports(replace(op.ports, published_call_output=Slot.of(publications[op.op_id])))
        if op.op_id in publications else op for op in ops
    )


def _logical_expert_operators(ops: tuple[OpSpec, ...]) -> tuple[OpSpec, ...]:
    """Keep expert bank activity in the logical graph and bind exact rows in the physical plan."""
    projected = []
    for op in ops:
        if op.family != "grouped_gemm" or op.execution.fusion.fusion_role.present:
            projected.append(op)
            continue
        sharding, execution = op.sharding, op.execution
        moe, lowering = execution.moe, execution.lowering
        if sharding.ep_rank.present:
            sharding = replace(sharding, ep_rank=EMPTY_SLOT)
        ledger = moe.assignment_ledger
        if ledger.present and ledger.value.basis == "source_force_eplb_masked_integer_counts":
            # The logical weight operands read the active bank runs. Only the
            # physical grouped kernel consumes the ordered integer row counts.
            lowering = replace(lowering, matrix_group_rows=tuple(int(rows > 0) for rows in lowering.matrix_group_rows))
            moe = replace(moe, assignment_ledger=EMPTY_SLOT)
        if moe.routing_price_owner.present:
            moe = replace(moe, routing_price_owner=EMPTY_SLOT)
        if moe is not execution.moe or lowering is not execution.lowering:
            execution = replace(execution, moe=moe, lowering=lowering)
        projected.append(replace(op, sharding=sharding, execution=execution)
                         if sharding is not op.sharding or execution is not op.execution else op)
    return tuple(projected)


def _assemble_source_attention(graph: LogicalModelGraph) -> LogicalModelGraph:
    """Assemble each shared logical declaration tuple once within this invocation."""
    representatives: dict[int, int] = {}
    sources = {}
    for replica, nodes in graph.nodes_by_rank:
        sources[replica] = representatives.setdefault(id(nodes), replica)
    builder = SourceAttentionGraphBuilder()
    if len(representatives) == len(graph.nodes_by_rank):
        return builder.assemble(graph)
    unique = tuple((replica, nodes) for replica, nodes in graph.nodes_by_rank if sources[replica] == replica)
    assembled = dict(builder.assemble(replace(graph, nodes_by_rank=unique)).nodes_by_rank)
    return replace(graph, nodes_by_rank=tuple((replica, assembled[sources[replica]]) for replica, _ in graph.nodes_by_rank))


def resolve_invocation(case: Case, request: StepRequest, boundary: _SourceBoundary | None = None) -> ResolvedInvocation:
    """Resolve the request, source ledger and lowering inputs before solving."""
    return CanonicalOriginSpine(case).resolve_invocation(request, boundary=boundary)


@dataclass(frozen=True, slots=True)
class _ResourceFusion:
    case: Case
    feature_plan: ResolvedFeaturePlan
    name: str = "resource_fusion"

    def apply(self, ops: tuple[OpSpec, ...], base: ResolvedBase, /) -> tuple[OpSpec, ...]:
        return apply_resource_fusion(ops, self.case.runtime, feature_plan=self.feature_plan)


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
        capacity = int(hw.microarch.value.l2_bytes * hw.microarch.value.l2_effective_fraction)
        residency = Slot.of(AdmissionMemoryView(dict.fromkeys(ranks.values(), capacity)))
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
            leaf = replace(leaf, source=_with_launch_floor(source, envelope, cold_read_ms))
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
    complete: dict[int, float] = {}
    update_times: dict[ReplayKey, float] = {}
    for key in by_key:
        op = by_key[key]
        replica = key[0]
        ready = complete.get(replica, 0.0)
        if op.capture_mode == "eager" or replica not in complete:
            previous_host = host_times.get(replica)
            framework, host, interval, first = _dispatch_terms(
                op, lowered[key].source, hw.dispatch_envelope, policy, primitive_table,
                burst=previous_host is not None, framework_default=framework_default,
            )
            capture = lowered[key].source.lineage.capture
            raw = declarations.get(key, _EMPTY_CAPTURE)
            host_read = (capture.requires_d2h_sync or capture.blocker_reason == "host_control_flow_sync"
                         or raw.synchronizes_host)
            submitted = max(ready if synchronous or host_read else 0.0, previous_host or 0.0) + framework + host
            if framework or host or host_read:
                host_times[replica] = submitted
            admitted = max(ready, submitted)
            previous_issue = issue_times.get(replica)
            ready = admitted + (max(first, interval) if previous_issue is None or previous_issue < admitted else interval)
            issue_times[replica] = ready
            if op.capture_mode != "eager" and update_ms:
                for members in updates.get(_capture_group(op, raw), {}).values():
                    submitted += update_ms
                    update_times.update(dict.fromkeys(members, submitted))
                host_times[replica] = submitted
        ready = max(ready, update_times.get(key, 0.0))
        if op.capture_mode != "eager" and envelope is not None:
            ready += envelope.graph_task_issue_ms
        sample, cut_us, wait_ms = occurrences[key]
        complete[replica] = ready + max(wait_ms + durations[sample], cut_us / US_PER_MS)
    if replay_dies:
        return Slot.of({replica: complete[replay_dies[die]] for replica, die in rank_by_replica.items()})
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
    declared = declared_field(case.runtime.metadata, "stage_e_admission_mode")
    if declared.present:
        if declared.value == SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE.value:
            if requested == SimulationAdmissionMode.CERTIFIED_SHIPPING:
                raise ModelingError("stage_e_certified_request_conflicts_with_probe_case")
        elif declared.value != SimulationAdmissionMode.CERTIFIED_SHIPPING.value:
            raise ModelingError(f"five_tuple_invalid_case_admission_mode:{declared.value!r}")
    return requested


def _validate_stage_e_model(case: Case, request: StepRequest, stack_id: str, *, vision_boundary: bool) -> None:
    _stage_e_mode(case, request.admission_mode, stack_id)
    if stack_id == StackReleasePin.IDEAL_TARGET.value:
        return
    language_only = declared_field(case.runtime.metadata, "language_model_only").value_or(False) is True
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
    from mindie_agent.sim.compose import _stage_e_quant_class

    fingerprint = compute_model_checkpoint_fingerprint(case.model)
    quant_class = _stage_e_quant_class(case.model)
    for field, expected in (("model_checkpoint_fingerprint", fingerprint), ("effective_quant_class", quant_class)):
        if declared_field(case.runtime.metadata, field).value_or(expected) != expected:
            raise ModelingError(f"stage_e_case_identity_mismatch:{field}")
    return fingerprint, quant_class


def _stage_e_dtype_alias(token: str) -> str:
    match token:
        case "int8":
            return "c8"
        case "bfloat16":
            return "bf16"
        case "float16":
            return "fp16"
        case "float32":
            return "fp32"
        case "fp8":
            return "fp8_e4m3"
        case _:
            return token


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
    if stack_id == STACK_HOOKS.get().default_stack_id and revision in {"", "shipping"}:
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
    cache = resolve_cache_state_abi(
        case.model, weight_quant=resolved_weights, feature_plan=plan.feature_plan, hw=hw,
        cache_quant=case.model.quant, parallel=case.runtime.parallel,
        kv_block_size_tokens=case.runtime.kv_block_size_override,
    )
    quant_class = _stage_e_precision_class(weights, cache)
    if (key.family, key.model_checkpoint_fingerprint, key.effective_quant_class, key.hw_sku, key.stack_pin_and_cann) != (
        case.model.name, fingerprint, quant_class,
        case.machine.sku or case.machine.name, _stage_e_stack_pin(case, plan.stack_id),
    ):
        raise ModelingError("stage_e_admission_case_mismatch")
    if plan.workload_binding_sha256 != canonical_sha256((
        Slot.of(_normalize_step_request(request)), plan.requests_by_replica,
    )):
        raise ModelingError("stage_e_admission_workload_mismatch")
    if not request.requests and request.phase in {"prefill", "decode"}:
        effective = _effective_step_request(case, request)
        if plan.replay_context.value.requested_feature_essence:
            case = _bind_case_execution_policy(case, plan.feature_plan.value.essence)
        expected = implicit_analysis_views(
            case, request.phase, effective.tokens, request.context,
            request.sequences, request.scope, draft_prepare=request.draft_prepare,
        )
        bound = {replica: tuple(view for view in views if not view.padding) for replica, views in plan.requests_by_replica}
        if bound != {replica: tuple(map(seal_request_view, views)) for replica, views in expected.items()}:
            raise ModelingError("stage_e_admission_workload_mismatch")


def _effective_step_request(case: Case, request: StepRequest) -> StepRequest:
    if request.phase == "decode" and request.scope == "model" and not request.requests and request.tokens == 1:
        count = resolve_speculative_proposals(case.runtime, phase=request.phase)
        return replace(request, tokens=1 + count)
    return request


def _iteration_step_request(
    cohort: CohortIterationPlan[IterationPlan], admission_mode: SimulationAdmissionMode,
) -> Slot[StepRequest]:
    _reject_diagnostic_input(cohort)
    plans = cohort.plans_by_replica
    views = tuple(view for _, plan in plans for view in plan.requests)
    if not views:
        return EMPTY_SLOT
    phase: Literal["prefill", "decode"] = "prefill" if any(view.phase == "prefill" for view in views) else "decode"
    return Slot.of(StepRequest(
        phase, tokens=max(view.q_len for view in views), context=max(view.context for view in views),
        sequences=max(len(plan.requests) for _, plan in plans), scope="model", requests=views,
        chunk_id=cohort.chunk_id, pp_microbatch_id=cohort.pp_microbatch_id,
        overlap_cohort_id=cohort.overlap_cohort_id, state_version=cohort.state_version,
        workload_profile_sha256=cohort.workload_binding_sha256, admission_mode=admission_mode,
    ))


def _evaluate_stage_e_step(
    case: Case, request: StepRequest, hardware: ResolvedHardwareEnv, stack_id: str,
    parallel: ParallelTopology, cache: CacheDtypeBinding, features: Slot[ResolvedFeaturePlan],
    views: tuple[RequestView | ReplayRequestView, ...], captures: frozenset[str],
) -> AdmissionDecision:
    mode = _stage_e_mode(case, request.admission_mode, stack_id)
    pin = _stage_e_stack_pin(case, stack_id)
    if (mode == SimulationAdmissionMode.CERTIFIED_SHIPPING
            and hardware.runtime_env.value.cann_version.raw_version != pin.rpartition("+")[2]):
        raise ModelingError("stage_e_declared_cann_version_mismatch")
    phases = {view.phase for view in views}
    phase: Literal["prefill", "decode", "mixed"] = "mixed"
    if phases == {"prefill"} or (not phases and request.phase == "prefill"):
        phase = "prefill"
    elif phases == {"decode"} or (not phases and request.phase == "decode"):
        phase = "decode"
    flags = set(features.value.enabled_feature_ids) if features.present else set()
    if request.phase not in {"prefill", "decode"}:
        flags.add(request.phase)
    capture = "_and_".join(sorted(captures - {"eager"})) or "eager"
    batch = max(1, len(views))
    contexts = tuple(view.context for view in views) or (request.context,)
    decode = tuple(view.logical_q_len if view.phase == "decode" else 0 for view in views) or (
        request.tokens if request.phase == "decode" else 0,
    )
    prefill = tuple(view.logical_q_len for view in views if view.phase == "prefill") or (
        request.tokens if request.phase == "prefill" and not views else 0,
    )
    scope = CertificationScope(
        encode_json(project_json(parallel)), phase, capture, tuple(sorted(flags)), case.model.layers,
        (batch, batch), (min(contexts), max(contexts)), (min(decode), max(decode)), (min(prefill), max(prefill)),
    )
    fingerprint, weights = _stage_e_model_identity(case)
    key = FiveTupleKey(
        case.model.name, fingerprint, _stage_e_precision_class(weights, cache), hardware.canonical_sku, pin, scope,
    )
    return evaluate_five_tuple_admission(key, admission_mode=mode, runtime_stack=stack_id,
                                         ledger=load_five_tuple_ledger())


def _seal_stage_e_plan(plan: PhysicalKernelPlan, case: Case, request: StepRequest) -> PhysicalKernelPlan:
    context = plan.replay_context.value
    decision = _evaluate_stage_e_step(
        case, request, plan.hardware_env, plan.stack_id, context.parallel,
        context.checkpoint_quant.cache_state_abi, plan.feature_plan,
        tuple(view for _, group in plan.requests_by_replica for view in group if not view.padding),
        frozenset(op.capture_mode for _, ops in plan.kernels_by_rank for op in ops),
    )
    envelope = replace(
        plan.execution_envelope.value, admission_mode=decision.admission_mode, provenance_tier=decision.provenance_tier,
        five_tuple_key=Slot.of(decision.five_tuple_key), scope_sha256=decision.scope_sha256,
        ledger_sha256=decision.ledger_sha256,
    )
    return replace(plan, execution_envelope=Slot.of(envelope))


def _bind_body_residual_exit(graph: LogicalModelGraph) -> LogicalModelGraph:
    ranks = []
    for replica, nodes in graph.nodes_by_rank:
        if nodes and nodes[-1].logical_attrs.source_recipe.value_or("") == "hc_post_mix":
            nodes = (*nodes[:-1], replace(nodes[-1], is_component_exit=True))
        ranks.append((replica, nodes))
    return replace(graph, nodes_by_rank=tuple(ranks)) if tuple(ranks) != graph.nodes_by_rank else graph


def _speculative(case: Case, request: StepRequest, graph_requests: Mapping[int, tuple[RequestView, ...]], feature_plan: ResolvedFeaturePlan) -> SpeculativeContract:
    runtime = case.runtime
    views = [view for group in graph_requests.values() for view in group
             if view.phase == "decode" and not view.padding]
    proposal = max((view.draft_proposal_tokens for view in views), default=0)
    if not proposal:
        return SpeculativeContract("none", 0, 1.0)
    spec_policy = feature_plan.essence.speculative
    method = spec_policy.method if spec_policy.method != "none" else feature_plan.speculative.method
    if method not in {"mtp", "eagle3", "dflash", "dspark", "ngram", "dflash2", "draft_model"}:
        raise ModelingError(f"unsupported_speculative_method:{method}")
    spec_method: Literal["none", "mtp", "eagle3", "dflash", "dflash2", "dspark", "ngram", "draft_model"] = operator_choice(
        method, ("mtp", "eagle3", "dflash", "dspark", "ngram", "dflash2", "draft_model"),
    )
    draft_mode = spec_policy.draft_mode or feature_plan.speculative.draft_mode
    draft_kind = "dspark" if draft_mode in ("dspark", "verify", "draft_verify") or spec_method == "dflash" else spec_method
    draft = optional_draft_spec(case.model, draft_kind) if spec_method != "ngram" else None
    mean = runtime.mtp_acceptance_length
    # The kernel linkage has a numeric commit field. A structural probe
    # without an acceptance policy commits no tokens.
    accepted = min(1 + proposal, max(1.0, mean.value)) if mean.present else 0.0
    if (request.requests or not mean.present) and all(
        not view.draft_proposal_tokens or view.draft_advanced_tokens or view.draft_accepted_tokens
        for view in views
    ):
        accepted = sum(view.draft_advanced_tokens or 1 + view.draft_accepted_tokens for view in views) / len(views)
    source = dict(draft.source) if draft is not None else {}
    recurrent = feature_plan.speculative
    return SpeculativeContract(
        spec_method, proposal, accepted, source.get("checkpoint_repo") or "",
        mrv2_aligned_ssm_copy=recurrent.mrv2_enabled and recurrent.mamba_cache_mode == "align",
    )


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
    raw = options.get(field)
    return JsonNull.NULL if raw is None else raw


def _caller_pin(value: StackValue) -> str:
    if isinstance(value, str):
        return value
    config = _config_record(value, "lowering")
    return _config_text(config.get("implementation", JsonNull.NULL), "implementation")


def _stack_policy(case: Case, request: StepRequest, scenario: ScenarioContract, lowering: StackLoweringPlan) -> StackBindingPolicy:
    lowerings = _config_record(case.runtime.kernels.get("lowerings", JsonNull.NULL), "lowerings")
    pins = tuple(AbiPinBinding(selector, KernelId(pin))
                 for selector, value in lowerings.items()
                 if binding_origin(case.runtime, "lowerings", selector) == "caller"
                 and (pin := _caller_pin(value)))
    bindings = tuple(StackBindingEntry(binding.selector, KernelId(binding.recipe_id)) for binding in lowering.recipe_bindings
                     if not binding.phase.present or binding.phase.value == request.phase)
    role = scenario.deployment_mode
    if role == "pd_disaggregated":
        raise ModelingError("step_concrete_deployment_role_required")
    return StackBindingPolicy(scenario.stack_id, _phase(request), role, pins, bindings)


def _parallel_topology(case: Case, sp: bool, partition: tuple[int, ...]) -> ParallelTopology:
    parallel = case.runtime.parallel
    placement = case.machine.validate_placement(parallel)
    declared = parallel.rank_table
    if declared.present:
        rank_table = declared.value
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
        layers_per_stage, remainder = divmod(case.model.layers, parallel.pp)
        partition = tuple(layers_per_stage + (stage < remainder) for stage in range(parallel.pp))
    return parallel.resolve_topology(sp=sp, rank_table=rank_table, pp_layer_partition=partition)


def _feature_request(case: Case, scenario: ScenarioContract, request: StepRequest) -> FeatureRequestOptions:
    entries = case.runtime.metadata
    spine = _config_record(declared_field(entries, "single_spine").value_or(JsonNull.NULL), "single_spine")
    contracts = _config_record(spine.get("contract_inputs", JsonNull.NULL), "contract_inputs")
    ingress = _config_record(contracts.get("requested_options", JsonNull.NULL), "requested_options")
    options = {**dict(scenario.stack_options.requested_mechanisms), **ingress}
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
    essence = options.get("engine_feature_essence", declared_field(entries, "engine_feature_essence").value_or(JsonNull.NULL))
    if essence is not JsonNull.NULL and essence is not None and not isinstance(essence, EngineFeatureEssenceIR):
        raise ModelingError("engine_feature_essence_requires_typed_policy")
    raw_mode = _config_text(declared_field(entries, "draft_mode").value_or(JsonNull.NULL), "draft_mode").strip().lower()
    draft_mode: SpeculativeDraftMode = operator_choice(
        raw_mode,
        ("", "none", "mtp", "eagle", "eagle3", "dflash", "dflash2", "dspark", "ngram", "draft_model", "verify", "draft_verify", "custom"),
    )
    raw_method = _config_text(declared_field(entries, "spec_method").value_or(JsonNull.NULL), "spec_method").strip().lower()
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
    raw_kv_storage = _config_text(
        declared_field(entries, "kv_pool_storage").value_or(JsonNull.NULL), "kv_pool_storage", "paged",
    ).strip().lower() or "paged"
    kv_pool_storage: KvPoolStorageLayout = operator_choice(raw_kv_storage, ("paged", "flat_slab"))
    diffusion: Override[DiffusionFeatureConfig] = Override()
    if request.phase == "denoise_step":
        model = _config_record(declared_field(case.model.metadata, "dit_config").value_or(JsonNull.NULL), "dit_config")
        config = {**model, **_config_record(options.get("diffusion_options", JsonNull.NULL), "diffusion_options")}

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
    mc2_request = _config_field(options, "enable_fused_mc2")
    mc2 = _config_integer(mc2_request, "enable_fused_mc2")
    eplb = _config_text(effective.get("force_eplb_mode", JsonNull.NULL), "force_eplb_mode", "off")
    if eplb != "off":
        effective_transport = effective.get("force_eplb_transport", JsonNull.NULL)
        composed_transport = declared_field(entries, "force_eplb_transport")
        if composed_transport.present and effective_transport != composed_transport.value:
            raise ModelingError("force_eplb_stack_transport_mismatch")
    cache_mode = option_text("mamba_cache_mode") or ("align" if prefix else "none")
    mso_field = "multistream_overlap_shared_expert"
    excluded = _config_names(_config_field(options, "exclude_optimizations"), "exclude_optimizations")
    mso: Override[bool] = Override()
    if declared(mso_field):
        mso = Override.of(flag(mso_field))
    elif "shared_expert_multistream_overlap" not in excluded:
        effective_mso = effective.get(mso_field)
        route = _config_record(declared_field(entries, "moe_route").value_or(JsonNull.NULL), "moe_route")
        route_mso = route.get("effective_multistream_overlap_shared_expert")
        route_mc2 = _config_integer(
            _config_field(route, "effective_enable_fused_mc2"),
            "effective_enable_fused_mc2",
        )
        if isinstance(effective_mso, bool):
            overlap = effective_mso
        elif isinstance(route_mso, bool):
            overlap = route_mso and case.runtime.multistream_overlap_shared_expert
        else:
            overlap = case.runtime.multistream_overlap_shared_expert
        effective_mc2 = _config_integer(
            _config_field(effective, "enable_fused_mc2"),
            "enable_fused_mc2",
        )
        if overlap and not (mc2 or route_mc2 or effective_mc2):
            mso = Override.of(True)
    capture_mode = case.runtime.captured_execution_mode or case.runtime.graph_capture_mode
    return FeatureRequestOptions(
        feature_track=Override.of(scenario.stack_options.track),
        optimizations=_config_names(options.get("optimizations", JsonNull.NULL), "optimizations"),
        exclude_optimizations=excluded,
        sp=Override.of(flag("sp")) if declared("sp") else Override(),
        enable_mlapo=Override.of(flag("enable_mlapo")) if declared("enable_mlapo") else Override(),
        enable_fused_mc2=Override.of(operator_choice(mc2, (0, 1, 2, 3))) if mc2_request not in (None, JsonNull.NULL) else Override(),
        multistream_overlap_shared_expert=mso,
        graph_capture_mode=Override.of(capture_mode),
        force_eplb_mode=operator_choice(eplb, ("off", "sp_mc2", "mc2_tp", "dp_ep")),
        speculative=SpeculativeRecurrentFeatureConfig(
            method=operator_choice(method, ("none", "mtp", "eagle3", "dflash", "dflash2", "ngram", "dspark", "custom", "draft_model")),
            draft_mode=draft_mode,
            num_speculative_tokens=count,
            recover_ssm_enabled=bool(count and case.runtime.recover_ssm),
            mamba_cache_dtype=parse_mamba_cache_dtype(option_text("mamba_cache_dtype") or "auto"),
            mamba_ssm_cache_dtype=parse_mamba_cache_dtype(option_text("mamba_ssm_cache_dtype") or "auto"),
            mamba_cache_mode=operator_choice(cache_mode, ("none", "align")),
            gdn_internal_prefill_checkpoints=flag("gdn_internal_prefill_checkpoints"),
            use_eagle_block_drop=flag("use_eagle_block_drop"),
            num_hash_lookahead_tokens=option_integer("num_hash_lookahead_tokens"),
        ),
        serving=ServingAndOffloadFeatureConfig(
            enable_prefix_caching=prefix, use_ubatching=flag("use_ubatching"),
            kv_pool_storage=kv_pool_storage,
        ),
        diffusion=diffusion,
        essence=Override.of(essence) if isinstance(essence, EngineFeatureEssenceIR) else Override(),
    )


_FeaturePlanT = TypeVar("_FeaturePlanT", bound=ResolvedFeaturePlan)


def _seal_essence_policies(
    feature_plan: _FeaturePlanT, *, requested_essence: bool,
) -> _FeaturePlanT:
    """Synchronize resolved speculative and KV-storage policies onto feature_plan.essence."""
    essence = feature_plan.essence
    kv_cache = essence.kv_cache
    if not requested_essence and feature_plan.serving.kv_pool_storage != kv_cache.kv_pool_storage:
        kv_cache = replace(kv_cache, kv_pool_storage=feature_plan.serving.kv_pool_storage)
    spec_cfg = feature_plan.speculative
    spec_policy = essence.speculative
    if (
        not requested_essence
        and spec_policy.method == "none"
        and (spec_cfg.method != "none" or spec_cfg.draft_mode or spec_cfg.num_speculative_tokens > 0)
    ):
        spec_policy = SpeculativeExecutionPolicy(
            method=spec_cfg.method,
            draft_mode=spec_cfg.draft_mode,
            num_speculative_tokens=spec_cfg.num_speculative_tokens,
            acceptance_mode="uniform_geometric",
            use_eagle_block_drop=spec_cfg.use_eagle_block_drop,
            num_hash_lookahead_tokens=spec_cfg.num_hash_lookahead_tokens,
            prompt_lookup_min_max=(spec_cfg.prompt_lookup_min, spec_cfg.prompt_lookup_max),
            recover_recurrent_state_enabled=spec_cfg.recover_ssm_enabled,
            cube_speculative_verify=spec_cfg.wy_cube_speculative_verify,
        )
    if kv_cache is essence.kv_cache and spec_policy is essence.speculative:
        return feature_plan
    return replace(feature_plan, essence=replace(essence, kv_cache=kv_cache, speculative=spec_policy))


def _bind_microbatch_schedule(case: Case, schedule: MicrobatchSchedulePolicy) -> Case:
    return replace(case, runtime=replace(case.runtime, pp_microbatches=schedule.pp_microbatches))


_KDA_PACKED_BF16_COLUMN_ALIGNMENT = 16


def _bind_packed_kda_allocation(op: OpSpec) -> OpSpec:
    precision = op.precision_abi
    if (op.recipe != "linear_qkvbfg_a" or not precision.present
            or precision.value.weight_dtype != "bf16"
            or not op.ports.packed_projection_slices or len(op.local_shape) != 3):
        return op
    rows, columns, reduction = op.local_shape
    padding = -columns % _KDA_PACKED_BF16_COLUMN_ALIGNMENT
    if not padding:
        return op
    shape = (rows, columns + padding, reduction)
    weights = padding * reduction * int(dtype_bytes(precision.value.weight_dtype)) if rows else 0
    outputs = rows * padding * dtype_bytes(precision.value.output_dtype)
    flops = 2.0 * rows * shape[1] * reduction
    quant = op.quant
    return replace(
        op, local_shape=shape, launch_shape=shape, flops=flops,
        matrix_flops_typed=tuple(replace(term, flops=flops) for term in op.matrix_flops_typed),
        hbm_bytes=op.hbm_bytes + weights + outputs, mte2_bytes=op.mte2_bytes + weights,
        mte3_bytes=op.mte3_bytes + outputs,
        quant=replace(quant,
                      packed_weight_bytes=Slot.of(quant.packed_weight_bytes.value + weights),
                      weight_payload_bytes=Slot.of(quant.weight_payload_bytes.value + weights)),
    )


def _bind_candidate_ports(ops: tuple[OpSpec, ...]) -> tuple[OpSpec, ...]:
    candidates = tuple(op for op in ops if op.recipe == "candidate_blocks")
    if not candidates:
        return ops
    by_id = {op.op_id: op for op in ops}
    bound: dict[str, OpSpec] = {}
    for candidate in candidates:
        selection_id, = candidate.deps
        selection = by_id[selection_id]
        kernels = selection.execution.kernels
        indexer = kernels.value.sparse_indexer if kernels.present else EMPTY_SLOT
        if (indexer.present and indexer.value.fused_topk and not indexer.value.return_values
                and selection.quant.selection_output_dtype.present and not selection.ports.tensor_outputs):
            geometry = indexer.value
            bound[selection_id] = replace(
                selection, quant=replace(selection.quant, output_dtype=selection.quant.selection_output_dtype),
                ports=replace(selection.ports, output_shape=Slot.of((geometry.query_tokens, geometry.topk_items))),
            )
        # The grouping call writes the candidate blocks and each row's length.
        outputs = candidate.ports.tensor_outputs
        if all(port.port.value != "output" for port in outputs):
            blocks = TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of(candidate.local_shape))
            bound[candidate.op_id] = candidate.with_ports(replace(candidate.ports, tensor_outputs=(blocks, *outputs)))
    return tuple(bound.get(op.op_id, op) for op in ops)


def _bind_gate_linear_output(case: Case) -> Case:
    if (case.machine.arch_family.upper() != "A3" or case.model.activation_dtype != "bf16"
            or declared_field(case.model.metadata, "cache_allocator").value_or("") != "paired_sfa"
            or not any(layer.residual_block_size and layer.attention == "kda" for layer in case.model.layer_plans)):
        return case
    layers = LayerSequence.from_layers(
        replace(layer, router_dtype="bf16", router_output_dtype="fp32")
        if layer.ffn == "moe" and not layer.router_output_dtype
        else layer for layer in case.model.layer_plans
    )
    return replace(case, model=replace(case.model, layer_plans=layers))


def _bind_default_speculative_companion(case: Case) -> Case:
    """Upgrade an unpinned DSpark catalog placeholder to the stack's registered default companion."""
    if not case.model.auxiliary.present or not case.model.auxiliary.value.dspark.present:
        return case
    draft = case.model.auxiliary.value.dspark.value
    if draft.checkpoint_repo:
        return case
    entries = case.runtime.metadata
    raw_method = _config_text(declared_field(entries, "spec_method").value_or(JsonNull.NULL), "spec_method").strip().lower()
    raw_mode = _config_text(declared_field(entries, "draft_mode").value_or(JsonNull.NULL), "draft_mode").strip().lower()
    if raw_method != "dspark" and raw_mode not in {"dspark", "verify", "draft_verify"} and not case.runtime.dspark.present:
        return case
    default_stack = STACK_HOOKS.get().default_stack_id
    stack_id = _config_text(declared_field(entries, "stack_id").value_or(JsonNull.NULL), "stack_id", default_stack) or default_stack
    attach = STACK_HOOKS.get().runtime_policy(stack_id).speculation.attach_companion
    if not attach.present:
        return case
    proposals = max(1, resolve_speculative_proposals(case.runtime, phase="decode"))
    upgraded = attach.value(
        case.model, "dspark", hw_family=case.machine.arch_family, tp=case.runtime.parallel.tp, proposals=proposals,
    )
    return replace(case, model=upgraded) if upgraded is not case.model else case


def _bind_case_execution_policy(case: Case, policy: EngineFeatureEssenceIR) -> Case:
    case = _bind_microbatch_schedule(case, policy.microbatch)
    return replace(case, runtime=replace(case.runtime, engine_feature_essence=Slot.of(policy)))


def _bind_cache_runtime(case: Case, cache: CacheDtypeBinding) -> Case:
    case = bind_prefill_cache_store(case, cache)
    if cache.kv_pool_num_blocks.present and cache.kv_block_size_tokens != case.runtime.kv_block_size:
        return replace(case, runtime=replace(case.runtime, kv_block_size=cache.kv_block_size_tokens))
    return case


def _bind_diffusion_features(case: Case, features: DiffusionFeatureConfig) -> Case:
    entries = case.runtime.metadata
    spine = _config_record(declared_field(entries, "single_spine").value_or(JsonNull.NULL), "single_spine")
    contracts = _config_record(spine.get("contract_inputs", JsonNull.NULL), "contract_inputs")
    requested = _config_record(contracts.get("requested_options", JsonNull.NULL), "requested_options")
    previous = _config_record(requested.get("diffusion_options", JsonNull.NULL), "diffusion_options")
    options: JsonObject = {
        **{name: project_json(value) for name, value in previous.items()},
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
    declared = _config_record(declared_field(case.model.metadata, "dit_config").value_or(JsonNull.NULL), "dit_config")
    default_degree = _config_integer(declared.get("cfg_parallel", JsonNull.NULL), "cfg_parallel", 1)
    cfg_degree = _config_integer(previous.get("cfg_parallel", JsonNull.NULL), "cfg_parallel", default_degree)
    if features.cfg_parallel and cfg_degree > 1:
        options["cfg_parallel"] = cfg_degree
    requested["diffusion_options"] = options
    contracts["requested_options"] = project_json(requested)
    spine["contract_inputs"] = project_json(contracts)
    updated = replace_declarations(entries, {"single_spine": project_json(spine)})
    return replace(case, runtime=replace(case.runtime, metadata=updated))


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
_Task = TypeVar("_Task")
_R = TypeVar("_R")


if TYPE_CHECKING:
    from mindie_agent.sim.compose import (
        FeatureTrackComposeOptions,
        _CaseRecord,
        _HardwareInput,
        _ModelInput,
        _StackInput,
    )
    from mindie_agent.sim.feature_mechanisms import _WireValue
    from mindie_agent.sim.prediction.disaggregated.serving import (
        PdReplayOptions,
        _PdPredictionResult,
    )
    from mindie_agent.sim.prediction.frontend.leaf_replay import LeafReplayPrograms
    from mindie_agent.sim.prediction.operator_analysis import ModelGraphSet


def _pinned_track_options(
    ship_case: _CaseRecord, compose_options: FeatureTrackComposeOptions,
) -> FeatureTrackComposeOptions:
    """Reuse shipping precision and cache options across comparison tracks."""
    pinned = compose_options.copy()
    runtime = _wire_record(ship_case["runtime"])
    runtime_fields = _wire_record(runtime["metadata"])
    spine = _wire_record(runtime_fields["single_spine"])
    if "quant" not in pinned:
        model = _wire_record(ship_case["model"])
        quant = model.get("quant")
        if spine.get("checkpoint_origin") == "verified_checkpoint_descriptor" and spine.get("checkpoint_id"):
            pinned["quant"] = "auto"
        elif isinstance(quant, Mapping):
            pinned["quant"] = normalize_json_object(quant)
        else:
            pinned["quant"] = "bf16"
    contract = _wire_record(spine.get("contract_inputs", {}))
    requested = _wire_record(contract.get("requested_options", {}))
    kv_dtype = requested.get("kv_cache_dtype")
    if "kv_cache_dtype" not in pinned and isinstance(kv_dtype, str) and kv_dtype:
        pinned["kv_cache_dtype"] = kv_dtype
    indexer_dtype = requested.get("indexer_kv_dtype")
    if "indexer_kv_dtype" not in pinned and isinstance(indexer_dtype, str) and indexer_dtype:
        pinned["indexer_kv_dtype"] = indexer_dtype
    return pinned


def _is_rank_groups(value: FrozenJsonValue) -> TypeGuard[tuple[tuple[int, ...], ...]]:
    return isinstance(value, tuple) and all(
        isinstance(group, tuple) and all(isinstance(rank, int) for rank in group)
        for group in value
    )


def project_origin_step(
    case: Case, request: StepRequest, environment: ResolvedStepEnvironment | None,
    plan: PhysicalKernelPlan, receipt: EvaluatedOriginReceipt, /, *,
    executable: tuple[RankOps, ...], primitive_table: PrimitiveTable | None,
    scenario_digest: str | None = None, tier: Tier = "mainline", rewrite_digest: str = "",
    pipelines: tuple[FusedPipelineDescriptor, ...] = (),
) -> OriginStepEvaluation:
    """[Cohesive-Pipeline] Project evaluated occurrences onto the sealed plan structure."""
    _validate_receipt_plan(receipt, plan, request.scope)
    plan_sha = plan.physical_plan_sha256
    from mindie_agent.sim.prediction.collectives.protocol import (
        EVALUATED_TRANSPORT_RECEIPT_SCHEMA,
        _build_receipt_invocation_id,
    )
    from mindie_agent.sim.prediction.collectives.topology import Topology
    from mindie_agent.sim.prediction.frontend.ports import (
        _COLLECTIVE_FAMILIES,
        DirectedTransportProjection,
        project_directed_transport_obligations,
        project_rank_reshard_actions,
    )

    arch_family = resolve_arch_family_tag(case)
    if rewrite_digest and plan.rewrite_plan_digest != rewrite_digest:
        raise ModelingError("origin_evaluation_rewrite_mismatch")
    op_specs = {(entry.replica, op.op_id): op for entry in executable for op in entry.ops}
    kernels = {op.occurrence_key: op for _, ops in plan.kernels_by_rank for op in ops}
    occurrences = {key: OpOccurrence.from_rank_key(key) for key in kernels}
    local_occurrences = {(replica, rank, op_id): occurrence
                         for (replica, _, rank, op_id), occurrence in occurrences.items()}
    caller_occurrences = {(replica, op_id): occurrence
                          for (replica, _, _, op_id), occurrence in occurrences.items()}
    reshard_by_caller: dict[tuple[int, str], ReshardAction] = {}
    obs_by_caller: dict[tuple[int, str], FrozenJsonMapping] = {}
    parallel = case.runtime.parallel
    p_width = max(1, int(parallel.tp) * int(parallel.pcp))
    dies = case.machine.dies
    topo: Topology | None = None
    ep_projections: dict[tuple[Hashable, ...], DirectedTransportProjection] = {}
    interned_transport: JsonIntern = {}
    frozen_transport: JsonIdentityMemo = {}

    def freeze_receipt(raw: Mapping[str, _TransportValue | FrozenJsonValue]) -> FrozenJsonMapping:
        value = freeze_json_dedup(project_json(raw), intern=interned_transport, id_memo=frozen_transport)
        assert isinstance(value, FrozenJsonMapping)
        return value

    def project_action(op: OpSpec, source_rank: int) -> ReshardAction | None:
        return project_rank_reshard_actions((op,), parallel=parallel, source_rank=source_rank).get(op.op_id)

    def project_transport(op: OpSpec, replica: int) -> tuple[ReshardAction | None, FrozenJsonMapping | None]:
        assert topo is not None
        rec = project_directed_transport_obligations(
            (op,), topology=topo, replica=replica, ep_projections=ep_projections,
        ).get(op.op_id)
        if rec is None:
            return None, None
        raw = rec["receipt"]
        frozen = (
            freeze_receipt(raw)
            if raw is not None and raw["schema"] == EVALUATED_TRANSPORT_RECEIPT_SCHEMA
            else None
        )
        return rec["reshard"], frozen

    action_memo = TransportShapeMemo(project_action)
    transport_memo = TransportShapeMemo(project_transport)
    for entry in executable:
        ops = entry.ops
        if not ops:
            continue
        rep_int = int(entry.replica)
        stage_ranks = {}
        for s_op in ops:
            if not (s_op.family in _COLLECTIVE_FAMILIES or (s_op.link_bytes > 0.0 and s_op.family != "barrier")):
                continue
            stg = int(s_op.stage)
            if stg not in stage_ranks:
                rank_idx = (rep_int * parallel.pp + stg) * p_width
                stage_ranks[stg] = int(dies[rank_idx].rank) if 0 <= rank_idx < len(dies) else 0
            caller = rep_int, s_op.op_id
            act, template_id = action_memo.resolve(s_op, stage_ranks[stg])
            if act is not None and caller in caller_occurrences:
                reshard_by_caller[caller] = act if template_id == s_op.op_id else replace(act, op_id=s_op.op_id)
        if not case.machine.links:
            continue
        missing = [
            s_op for s_op in ops
            if s_op.family != "barrier" and (
                float(s_op.link_bytes or 0.0) > 0.0
                or s_op.family in _COLLECTIVE_FAMILIES
                or s_op.family == "megamoe" or s_op.execution.moe.megamoe_geometry.present
            )
        ]
        if not missing:
            continue
        if topo is None:
            topo = Topology(case.machine, parallel)
        for s_op in missing:
            caller = rep_int, s_op.op_id
            (action, obs), template_id = transport_memo.resolve(s_op, rep_int)
            if caller not in caller_occurrences:
                continue
            if action is not None and caller not in reshard_by_caller:
                reshard_by_caller[caller] = action if template_id == s_op.op_id else replace(action, op_id=s_op.op_id)
            if obs is not None:
                if template_id != s_op.op_id:
                    # Ordinary plans derive the communicator from the action's op ID.
                    stage, axis = obs["stage"], obs["group_axis"]
                    collective, coset, groups = obs["collective"], obs["coset_id"], obs["groups"]
                    assert isinstance(stage, int) and isinstance(axis, str)
                    assert isinstance(collective, str) and isinstance(coset, str)
                    assert _is_rank_groups(groups)
                    invocation_id = _build_receipt_invocation_id(
                        op_id=s_op.op_id, replica=rep_int, stage=stage, group_axis=axis,
                        collective=collective, communicator_id=s_op.op_id, coset_id=coset,
                        groups=groups,
                    )
                    obs = FrozenJsonMapping({**obs, "op_id": s_op.op_id, "communicator_id": s_op.op_id,
                                             "invocation_id": invocation_id})
                obs_by_caller[caller] = obs
    rows = []
    bindings: dict[ResolvedAbiCapability, Slot[KernelBinding]] = {}
    projected_work: dict[tuple[Hashable, ...], tuple[WorkItem, ...]] = {}
    projected_specs: dict[tuple[int, int, bool | None], tuple[OpSpec, OpSpec]] = {}
    for ordinal, evaluated in enumerate(receipt.kernels):
        op = kernels[evaluated.occurrence_key]
        replica, _, rank, op_id = evaluated.occurrence_key
        caller = replica, op_id
        abi = op.abi_binding
        output = next(iter(op.outputs or op.inputs), None)
        dtype = output.dtype if output is not None else ""
        issued = evaluated.issued_work.value_or(op.declared_work)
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
        spec = op_specs.get(caller)
        spec_from_table = spec is not None
        if spec is None:
            shape = output.physical_shape if output is not None else ()
            spec = OpSpec(op_id=op_id, family=op.family, phase=request.phase,
                          stage=evaluated.occurrence_key[1], layer=-1, requests=(),
                          semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
                          recipe=abi.implementation_id, dtype=dtype, precision_abi=EMPTY_SLOT)
        if abi not in bindings:
            binding = resolve_operator_kernel_binding(
                spec, family=op.family, implementation=abi.implementation_id,
                arch_family=arch_family, abi=abi,
            )
            bindings[abi] = EMPTY_SLOT if binding is None else Slot.of(binding)
        binding_slot = bindings[abi]
        capture = evaluated.capture_lineage
        captured = capture.value.capture.effective_capture_mode != "eager" if capture.present else None
        spec_capture = spec.capture
        if captured is not None:
            declaration = spec.capture_replay
            spec_capture = Slot.of(replace(declaration, graph_captured=Slot.of(captured)))
        if spec_from_table:
            spec_key = (id(spec), id(binding_slot), captured)
            if (cached_spec := projected_specs.get(spec_key)) is None:
                cached_spec = projected_specs[spec_key] = (
                    spec,
                    replace(spec, kernel_binding=binding_slot, capture=spec_capture),
                )
            spec = cached_spec[1]
        else:
            spec = replace(spec, kernel_binding=binding_slot, capture=spec_capture)
        stream = MAIN_STREAM if op.stream_id == 0 else coerce_stream(Slot.of(f"stream:{op.stream_id}"))
        start_ms = evaluated.start_ns / NS_PER_MS if evaluated.end_ns else evaluated.start_us / US_PER_MS
        end_ms = (evaluated.end_ns / NS_PER_MS if evaluated.end_ns
                  else start_ms + evaluated.duration_us / US_PER_MS)
        occ = occurrences[evaluated.occurrence_key]
        # The inherited row annotation predates frozen transport receipts.
        row = OriginStepRow(
            occ, ordinal, op.family, abi.implementation_id,
            tuple(source for dep in (*op.data_deps, *op.control_deps)
                  if (source := (local_occurrences.get((replica, rank, dep))
                                 or caller_occurrences.get((replica, dep)))) is not None),
            stream, output.physical_shape if output is not None else (), dtype, work,
            Metric.unobserved(), Metric.present(start_ms), Metric.present(end_ms),
            kernel_binding=binding_slot, recipe=abi.implementation_id, op_spec=Slot.of(spec),
            transport_obligations=EMPTY_SLOT if (raw_transport_obligations := obs_by_caller.get(caller)) is None else Slot.of(raw_transport_obligations),
            reshard_action=EMPTY_SLOT if (raw_reshard_action := reshard_by_caller.get(caller)) is None else Slot.of(raw_reshard_action),
            evaluated_kernel=evaluated, physical_kernel=op,
        )
        rows.append(row)
    return OriginStepEvaluation(
        plan_sha, request, tier, receipt.summary.step_span_ns / NS_PER_MS,
        tuple(rows), pipelines, effective_case=Slot.of(case), primitive_table=EMPTY_SLOT if primitive_table is None else Slot.of(primitive_table),
        stack_id=plan.stack_id,
        execution_stage=environment.execution_stage if environment else EMPTY_SLOT,
        scenario_digest=scenario_digest if scenario_digest is not None else (
            environment.scenario_digest if environment else ""
        ),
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

    CanonicalPlan = engine_CanonicalPlan
    DEFAULT_SLA_SCENARIOS = engine_DEFAULT_SLA_SCENARIOS
    EAGER_MOE_DISPATCH_RECIPES = engine_EAGER_MOE_DISPATCH_RECIPES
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
    Topology = engine_Topology
    VALID_HOST_DIRECTIONS = engine_VALID_HOST_DIRECTIONS
    add_prefetch = staticmethod(engine_add_prefetch)
    apply_incoming_controls = staticmethod(engine_apply_incoming_controls)
    apply_prefetch_rewrite = staticmethod(engine_apply_prefetch_rewrite)
    assert_timing_supported = staticmethod(engine_assert_timing_supported)
    bind_capture_regions = staticmethod(bind_capture_regions)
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
    register_recipe = staticmethod(engine_register_recipe)
    replay_native_cohort = staticmethod(engine_replay_native_cohort)
    replay_operator_costs = staticmethod(engine_replay_operator_costs)
    residency_peak = staticmethod(engine_residency_peak)
    resolve_cohorts = staticmethod(engine_resolve_cohorts)
    resolve_operator_kernel_binding = staticmethod(engine_resolve_operator_kernel_binding)
    resolve_speculative_tokens = staticmethod(engine_resolve_speculative_tokens)
    resolve_step_transport_obligations = staticmethod(engine_resolve_step_transport_obligations)
    rewritten_control_metadata = staticmethod(engine_rewritten_control_metadata)
    settle_prefetch_rewrite = staticmethod(engine_settle_prefetch_rewrite)
    step_transport_bound_ms = staticmethod(engine_step_transport_bound_ms)
    units_for_pool = staticmethod(engine_units_for_pool)
    validate_local_projection_tp = staticmethod(engine_validate_local_projection_tp)
    vram_max_sequences_per_dp = staticmethod(engine_vram_max_sequences_per_dp)
    wave_breakdown_from_report = staticmethod(engine_wave_breakdown_from_report)

    project_origin_step = staticmethod(project_origin_step)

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
        from mindie_agent.sim.prediction.frontend.leaf_replay import LeafReplayPrograms

        return LeafReplayPrograms(CanonicalOriginSpine.replay_recipes(declarations, overrides=overrides), case)

    def __init__(
        self, case: Case, *, abi_snapshot: Slot[CannAbiSnapshot] = EMPTY_SLOT,
        resource_fusion: bool = True, calibration_bundle: Slot[str | Path] = EMPTY_SLOT,
        primitive_table: Slot[PrimitiveTable] = EMPTY_SLOT,
        leaf_registry: Slot[LeafFamilyRegistry] = EMPTY_SLOT,
        feature_options: Slot[FeatureRequestOptions] = EMPTY_SLOT,
        bind_native_peer: Slot[NativePeerBinder] = EMPTY_SLOT,
    ) -> None:
        _reject_diagnostic_input(case)
        self.case = _bind_default_speculative_companion(normalize_case(case))
        self.abi_snapshot = abi_snapshot
        self.resource_fusion = resource_fusion
        self.calibration_bundle = calibration_bundle
        self.leaf_registry = leaf_registry.value if leaf_registry.present else DefaultLeafFamilyRegistry()
        self.feature_options = feature_options
        self.bind_native_peer = bind_native_peer
        self.primitive_table = primitive_table if primitive_table.present else self.primitive_table_for_call()
        self._prediction = default_spine()

    @staticmethod
    def _evaluate_sla_step(case: Case, request: StepRequest) -> EvaluatedOriginReceipt:
        spine = CanonicalOriginSpine(case)
        invocation = spine.resolve_invocation(request)
        physical = spine.compile_physical_plan(invocation.program, invocation)
        return spine.evaluate(physical, request.scope)

    @staticmethod
    def analyze_network_efficiency(
        case: Case, request: StepRequest, *, primitive_table: Slot[PrimitiveTable] = EMPTY_SLOT,
    ) -> tuple[PhysicalKernelPlan, EvaluatedOriginReceipt, tuple[RankOps, ...]]:
        """Evaluate the canonical step for the network efficiency projection."""
        spine = CanonicalOriginSpine(case, primitive_table=primitive_table)
        invocation = spine.resolve_invocation(request)
        compiled = spine.compile_invocation(invocation.program, invocation)
        return compiled.physical_plan, spine.evaluate(compiled.physical_plan), compiled.executable

    @staticmethod
    def compare_feature_tracks(
        model: _ModelInput, hardware: _HardwareInput = "a3", *,
        runtime_stack: _StackInput | None = None,
        phase: str = "decode", tokens: int = 1, context: int = DEFAULT_WATERFALL_CONTEXT,
        sequences: int = DEFAULT_WATERFALL_SEQUENCES, scope: str = "model", ablate_prs: bool = True,
        admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
        **compose_options: Unpack[FeatureTrackComposeOptions],
    ) -> dict[str, _WireValue]:
        """Compare the four feature tracks using their canonical step receipts."""
        from mindie_agent.sim.compose import compose_case
        from mindie_agent.sim.prediction.network.peaks import _validate_geometry
        from mindie_agent.sim.schema.stack import STACK_HOOKS

        _validate_geometry(phase, tokens, context, sequences, scope)
        request = StepRequest(
            "prefill" if phase == "prefill" else "decode", tokens=tokens, context=context,
            sequences=sequences, scope="body" if scope == "body" else "model",
            admission_mode=admission_mode,
        )

        def compose(track: str, options: FeatureTrackComposeOptions) -> _CaseRecord:
            return compose_case(
                model, hardware=hardware, runtime_stack=runtime_stack,
                feature_track=track, _stack_phase=phase, admission_mode=admission_mode, **options,
            )

        def evaluate(case: _CaseRecord) -> EvaluatedOriginReceipt:
            parsed = CanonicalOriginSpine.parse_case(case)
            engine_assert_timing_supported(parsed, entry="analyze_network_efficiency")
            return CanonicalOriginSpine.analyze_network_efficiency(parsed, request)[1]

        shipping = compose("shipping", compose_options)
        pinned = _pinned_track_options(shipping, compose_options)
        reports: dict[str, Mapping[str, _WireValue]] = {}
        analyses: dict[str, dict[str, float]] = {}
        step_ns: dict[str, int] = {}
        roof_ms = 0.0
        for track in ("eager", "shipping", "proposed", "target"):
            case = shipping if track == "shipping" else compose(track, pinned)
            runtime_fields = _wire_record(_wire_record(case["runtime"])["metadata"])
            reports[track] = _wire_record(runtime_fields.get("feature_track_report", {}))
            receipt = evaluate(case)
            summary = receipt.summary
            step_ns[track] = summary.step_span_ns
            analyses[track] = {
                "operator_sum_ms": sum(kernel.duration_us / US_PER_MS for kernel in receipt.kernels),
                "total_hbm_bytes": float(sum(kernel.hbm_total_bytes for kernel in receipt.kernels)),
                "network_mbu": summary.mbu,
                "network_cube_mfu": summary.mfu,
                "network_vec_mfu": summary.vec_mfu,
                "network_link_util": summary.link_util,
                "network_roofline_efficiency": summary.overlap_efficiency,
            }
            if track == "target":
                roof_ms = (max(summary.l_star_critical_path_us, summary.l_star_resource_cut_us)
                           or summary.l_star_step_us) / US_PER_MS

        def measure(
            *, feature_track: str, optimizations: tuple[str, ...] = (),
            exclude_optimizations: tuple[str, ...] = (),
        ) -> int:
            options = pinned.copy()
            if optimizations:
                options["optimizations"] = optimizations
            if exclude_optimizations:
                options["exclude_optimizations"] = exclude_optimizations
            return evaluate(compose(feature_track, options)).summary.step_span_ns

        ship_ns, prop_ns = step_ns["shipping"], step_ns["proposed"]
        pr_ablations, loo_ablations = (
            _compare_pr_ablations(reports["proposed"], ship_ns, prop_ns, measure=measure)
            if ablate_prs and reports["proposed"].get("unmerged_pr_mechanisms")
            else ([], [])
        )
        roof_ns = _ms_to_ns(roof_ms)
        tolerance = _ms_to_ns(MONOTONIC_TOLERANCE_MS)
        eager_monotonic = step_ns["eager"] + tolerance >= ship_ns
        target_ns = step_ns["target"]
        waterfall = _build_waterfall_payload(
            analyses=analyses, reports=reports, step_ns=step_ns,
            roof_ns=roof_ns, roof_1p0_ms=roof_ms,
            pr_ablations=pr_ablations, loo_ablations=loo_ablations,
        )
        return {
            "schema": WATERFALL_SCHEMA,
            "model": _wire_record(shipping["model"])["name"],
            "hardware_sku": _wire_record(shipping["machine"])["sku"],
            "runtime_stack": reports["shipping"].get("stack") or STACK_HOOKS.get().default_stack_id,
            "repository": reports["shipping"].get("repository", ""),
            "geometry": {"phase": phase, "tokens": tokens, "context": context, "sequences": sequences, "scope": scope},
            "monotonic_verified": (
                eager_monotonic and ship_ns + tolerance >= prop_ns
                and prop_ns + tolerance >= target_ns and target_ns + tolerance >= roof_ns
            ),
            "eager_vs_shipping_monotonic": eager_monotonic,
            "waterfall": plain_json_object(normalize_json_object(waterfall)),
            "efficiency_reference": {
                "physical_ideal_ms": round(roof_ms, MS_PRECISION_DIGITS),
                "basis": "physical_1p0x_critical_path_roofline",
            },
        }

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

            request = step.value
            environment = self._resolve_environment(
                request, *self._ingest_step_contracts(request, serving_iteration=True),
            )
            runtime = self.case.runtime
            if environment.requested_essence.specified:
                runtime = replace(runtime, engine_feature_essence=Slot.of(environment.feature_plan.essence))
            policy = GraphPolicy()
            captures = frozenset(f"aclgraph_{scope}" for plan in plans.values()
                                 if (scope := policy.select(plan.requests, runtime)[1]) != "none")
            return Slot.of(self._admit_step_environment(request, environment, request.requests, captures))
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
        """Submit assigned replica views on the serving clock.

        A participant in this placement gates its own stage. A participant
        outside the placement is an upstream handoff for the entire cohort.
        """
        binding = self._compile_iteration(cohort, admission_mode)
        if not binding.present:
            return IterationEvents((), (), (), ())
        physical = binding.value
        _validate_plan_admission(physical)
        plans = cohort.plans_by_replica
        physical = replace(
            physical, memory_bindings_sha256=canonical_sha256((physical.memory_bindings_sha256, memory)),
        )
        kernels = tuple(kernel for _, group in physical.kernels_by_rank for kernel in group)
        if not clock.present:
            # Independent probes use the same typed plan, with no shared-clock bindings.
            submitted = self._submit_independent(physical, kernels, primitive_table=self._replay_primitive_table(physical))
            latest: dict[int, Event] = {}
            for (replica, _), event in submitted.completion.items():
                if replica not in latest or event_time(event) > event_time(latest[replica]):
                    latest[replica] = event
            return IterationEvents(tuple(sorted(latest.items())), (), (), ())
        engine = clock.value
        die_map = dict(cohort.die_map)
        if len(die_map) != len(cohort.die_map):
            raise ModelingError("cohort_die_map_invalid")
        placement = dict(physical.execution_envelope.value.placement_physics.stage_ranks)
        stages = {(replica, stage) for replica, stage, _, _ in (kernel.occurrence_key for kernel in kernels)}
        ranks_by_stage = {key: placement[key] for key in stages}
        local_ranks = {rank for ranks in ranks_by_stage.values() for rank in ranks}
        namespace = (f"{cohort.pool_id}:{cohort.instance_id}:{cohort.state_version}:"
                     f"{cohort.chunk_id}:{cohort.pp_microbatch_id}:{cohort.overlap_cohort_id}:")
        lower = self._bind_iteration_engine(engine, physical, kernels, die_map, local_ranks)
        placed_dies = set(die_map.values())
        releases = {die: f"participant:{die}" for die in participant_events if die in placed_dies}
        handoffs = tuple(event for die, event in participant_events.items() if die not in placed_dies)
        stage_dies = {key: tuple(die_map[rank] for rank in ranks) for key, ranks in ranks_by_stage.items()}

        def lower_with_participant_wait(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LoweredLeafProgram:
            leaf = lower(op, hw)
            # A representative shard covers the ranks of its own stage.
            # Native peer cohorts retain their separate per-rank launches.
            replica, stage, die, _ = op.occurrence_key
            dies = (die,) if leaf.source.native_peer.present else stage_dies[replica, stage]
            if not any(rank in releases for rank in dies):
                return leaf
            overlap = leaf.source.stream_overlap
            waits = tuple(
                StreamWaitHandle(releases[rank], overlap.stream_id, overlap.stream_domain, wait_kind="host_sync")
                for rank in dies if rank in releases
            )
            overlap = replace(overlap, wait_events=(*overlap.wait_events, *waits))
            return replace(leaf, source=replace(leaf.source, stream_overlap=overlap))

        submitted = submit_iteration_plan(
            physical, kernels, lower_with_participant_wait, runner_step=False,
            primitive_table=self._replay_primitive_table(physical), engine=Slot.of(engine), die_map=Slot.of(die_map),
            external_events={name: participant_events[die] for die, name in releases.items()},
            predecessor_events=(*predecessor_events, *handoffs), namespace=namespace,
        )
        by_replica: dict[int, list[Event]] = {replica: [] for replica, plan in plans if plan.requests}
        by_die: dict[int, list[Event]] = {}
        for key, event in submitted.completion.items():
            replica, stage, _, _ = submitted.occurrences[key].occurrence_key
            by_replica.setdefault(replica, []).append(event)
            # Canonical plans price one representative shard per replica stage.
            for rank in ranks_by_stage[replica, stage]:
                by_die.setdefault(die_map[rank], []).append(event)
        completions = tuple((replica, engine.submit(f"{namespace}replica:{replica}:complete", after=events))
                            for replica, events in sorted(by_replica.items()))
        by_replica_completion = dict(completions)
        commits = tuple(RequestCommit(view.request_id, by_replica_completion[replica])
                        for replica, plan in plans for view in plan.requests if view.samples and not view.padding)
        ranks = tuple((die, engine.submit(f"{namespace}die:{die}:complete", after=events))
                      for die, events in sorted(by_die.items()))
        return IterationEvents(completions, commits, ranks, ())

    def _submit_independent(
        self, physical: PhysicalKernelPlan, kernels: tuple[PhysicalKernelOp, ...], *,
        primitive_table: Slot[PrimitiveTable],
    ) -> _SubmittedIteration:
        lower = self._physical_leaf_lowerer(physical)
        reuse = type(self) is CanonicalOriginSpine and type(self.leaf_registry) is DefaultLeafFamilyRegistry
        replay_lower = PeriodicLeafLowering(lower, self.leaf_registry) if reuse else lower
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

    def _measure_periodic(
        self, measure: Callable[
            [CanonicalOriginSpine, Slot[Never], Slot[Never], Slot[Never]], Slot[dict[int, float]],
        ],
    ) -> Slot[dict[int, float]]:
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
        if len(set(die_map.values())) != len(die_map) or any(type(die) is not int or die < 0 for die in die_map.values()):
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
            die = mapped(rank)
            group = op.hccl_group.value if op.hccl_group.present else None
            op = replace(op, occurrence_key=(replica, stage, die, op_id),
                         hccl_group=Slot.of(replace(group, ranks=tuple(map(mapped, group.ranks)))) if group else Slot.empty())
            leaf = lower(op, hw)
            lowered[op.occurrence_key] = leaf
            _, bound = _bind_fabric(hw, op, leaf, resources)
            buses.update((bus.die, bus) for bus in bound.buses)
        physical_resources = (
            *resources.values(),
            *(_resource(pipe, rate, hw.microarch, prefix=f"die:{die}:")
              for die in dies for pipe, rate in rates.items()),
            *(Resource(f"die:{die}:{pipe}", 1.0)
              for die in dies for pipe in ("framework_dispatch", "host_dispatch")),
        )
        physical_pools = {f"die:{die}:{pool}": size for die in dies for pool, size in pools.items()}
        physical_units = {f"die:{die}:{pool}": count for die in dies for pool, count in units.items()}
        engine.extend(physical_resources, pools=physical_pools, pool_units=physical_units)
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

    def resolve_environment(self, request: StepRequest) -> ResolvedStepEnvironment:
        request = _normalize_step_request(request)
        return self._resolve_environment(request, *self._ingest_step_contracts(request))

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

    def _ingest_step_contracts(
        self, request: StepRequest, *, serving_iteration: bool = False, boundary: _SourceBoundary | None = None,
    ) -> tuple[ScenarioContract, RuntimeQuantPlan, StackLoweringPlan]:
        # A split replay can measure prefill without a standalone TTFT target.
        unconstrained_prefill = (
            serving_iteration and not self.case.slo.ttft_ms.present
            and declared_field(self.case.runtime.metadata, "deployment_role").value_or("") == "pd_prefill"
        )
        case = self.case
        if case.runtime.stack_version:
            fields = case.runtime.metadata
            spine = _config_record(declared_field(fields, "single_spine").value_or(JsonNull.NULL), "single_spine")
            if "contract_inputs" in spine:
                inputs = _config_record(spine["contract_inputs"], "contract_inputs")
                options = (
                    _config_record(inputs["requested_options"], "requested_options")
                    if "requested_options" in inputs else {}
                )
                options["stack_revision"] = case.runtime.stack_version
                inputs["requested_options"] = project_json(options)
                spine["contract_inputs"] = project_json(inputs)
                case = replace(case, runtime=replace(case.runtime, metadata=replace_declarations(
                    fields, {"single_spine": project_json(spine)},
                )))
        with bind_stars_primitive_table(self.primitive_table):
            contracts = resolve_step_contracts(
                case, request, deployment_mode_origin="serving_pool" if unconstrained_prefill else "api_argument",
            )
        _validate_stage_e_model(
            self.case, request, contracts[0].stack_id,
            vision_boundary=isinstance(boundary, (FullComponentStepBoundary, LayerSliceBoundary))
            and boundary.component == "vision_encoder",
        )
        return contracts

    def _resolve_environment(
        self, request: StepRequest, scenario: ScenarioContract,
        quant_plan: RuntimeQuantPlan, lowering: StackLoweringPlan,
    ) -> ResolvedStepEnvironment:
        case = self.case
        runtime = case.runtime
        runtime_env = resolve_runtime_env_semantics(runtime, case.machine.arch_family)
        if self.abi_snapshot.present:
            runtime_env = replace(runtime_env, cann_version=_release(self.abi_snapshot.value))
        hardware = resolve_hardware_env(
            case.machine, usable_hbm_ratio=runtime.gpu_memory_utilization, runtime_env=Slot.of(runtime_env),
            primitive_table=self.primitive_table, calibration_bundle=self.calibration_bundle,
        )
        snapshot = self.abi_snapshot.value if self.abi_snapshot.present else load_cann_abi_snapshot(
            hardware.soc_arch, runtime_env.cann_version, installed_providers=runtime_env.installed_providers,
        )
        policy = _stack_policy(case, request, scenario, lowering)
        parallel = _parallel_topology(case, "sequence_parallel" in runtime.kernels,
                                      runtime_env.pp_layer_partition.value_or(()))
        weights = resolve_checkpoint_weight_quant(case.model, hw=Slot.of(hardware), runtime_quant=case.model.quant)
        requested = _feature_request(case, scenario, request)
        feature_options = self.feature_options.value_or(requested)
        feature_options = replace(
            feature_options, diffusion=feature_options.diffusion if feature_options.diffusion.specified else requested.diffusion,
            essence=feature_options.essence if feature_options.essence.specified else requested.essence,
        )
        feature_plan = FeatureMechanismResolver().resolve(
            hw=hardware, weight_quant=weights, abi_snapshot=snapshot, stack_policy=policy,
            request=feature_options, model=Slot.of(case.model), topology=parallel,
        )
        feature_plan = _seal_essence_policies(
            feature_plan, requested_essence=feature_options.essence.specified,
        )
        cache_abis = quant_plan.all_cache_abis()
        pool_regions = (
            paired_sfa_pool_regions(cache_abis)
            if declared_field(case.model.metadata, "cache_allocator").value_or("") == "paired_sfa"
            and any(abi.scope == "target" and abi.component_role == "mla_latent" for abi in cache_abis)
            else ()
        )
        pool_blocks: Slot[int] = EMPTY_SLOT
        kv_block_size = runtime.kv_block_size_override
        if pool_regions:
            kv_block_size = Slot.of(next(
                abi.kv_block_size for abi in cache_abis
                if abi.scope == "target" and abi.component_role == "mla_latent"
            ))
            spec = feature_plan.speculative
            pool_case = replace(case, runtime=replace(
                runtime, kv_block_size=kv_block_size.value, recover_ssm=spec.recover_ssm_enabled,
            ))
            if feature_options.essence.specified:
                pool_case = _bind_case_execution_policy(pool_case, feature_plan.essence)
            pool_memory = engine_Memory(pool_case, workspace_tokens=runtime.max_num_batched_tokens)
            receipt = declared_field(runtime.metadata, "startup_memory_profile")
            startup_profile: Slot[StartupMemoryProfile] = EMPTY_SLOT
            if receipt.present:
                profile = _config_record(receipt.value, "startup_memory_profile")
                fields = ("total_hbm_bytes", "peak_activation_bytes", "non_torch_bytes")
                if any(field not in profile for field in fields):
                    raise ModelingError("startup_memory_profile_missing_byte_counts")
                startup_profile = Slot.of(StartupMemoryProfile(*(
                    _config_integer(profile[field], field) for field in fields
                )))
            blocks = pool_memory.kv_pool_blocks(
                cache_abis, pool_regions, quant_plan.prepared_weights, startup_profile=startup_profile,
                profile_worker_startup=STACK_HOOKS.get().runtime_policy(scenario.stack_id).profile_kv_pool_startup,
            )
            pool_blocks = Slot.of(blocks)
            owners = {region.producer_key: region for region in pool_regions}
            cache_abis = tuple(
                abi.with_pool_region(owners[abi.producer_key], blocks) if abi.producer_key in owners else abi
                for abi in cache_abis
            )
        cache = resolve_cache_state_abi(case.model, weight_quant=weights, feature_plan=Slot.of(feature_plan),
                                        hw=Slot.of(hardware), cache_quant=case.model.quant, parallel=runtime.parallel,
                                        kv_block_size_tokens=kv_block_size,
                                        kv_pool_num_blocks=pool_blocks, kv_pool_regions=pool_regions)
        post_load = weights.post_load_weight_abi.value if weights.post_load_weight_abi.present else None
        if post_load is not None and post_load.role == "engram_table":
            post_load = replace(post_load, host_offloaded=cache.engram_residency in {"host_uva", "host_pinned"})
        quant = ResolvedCheckpointQuant(weights.model_id, weights.curated_checkpoint_id, weights.layer_bindings,
                                        cache, Slot.of(post_load) if post_load is not None else Slot())
        stack_state = project_stack_state(
            ModelKey(case.model.name), feature_plan,
            stack_revision=_config_text(
                declared_field(scenario.stack_options.effective_mechanisms, "stack_revision").value_or(JsonNull.NULL),
                "stack_revision", runtime.stack_version,
            ),
        )
        sync_plan: Slot[Qwen4ExpLengthSyncPlan] = EMPTY_SLOT
        sync = declared_field(scenario.stack_options.effective_mechanisms, "qwen4_exp_length_sync")
        if request.phase == "decode" and sync.present:
            sync_plan = resolve_qwen4_exp_sync_plan(project_json(_config_record(sync.value, "qwen4_exp_length_sync")))
        return ResolvedStepEnvironment(
            hardware, quant, policy, snapshot, stack_state, Slot.of(scenario.execution_stage),
            scenario.digest(), quant_plan.plan_digest, lowering.plan_digest, feature_plan, feature_options.essence,
            sync_plan, cache_abis,
        )

    def build_logical_graph(self, request: StepRequest, environment: ResolvedStepEnvironment) -> LogicalModelGraph:
        return self.resolve_invocation(request, environment=environment).logical_graph

    @memoized_operation
    def resolve_invocation(
        self, request: StepRequest, *,
        environment: ResolvedStepEnvironment | None = None, boundary: _SourceBoundary | None = None,
        iterations: tuple[tuple[int, IterationPlan], ...] = (),
    ) -> ResolvedInvocation:
        expected_request = request = _normalize_step_request(request)
        scenario, quant_plan, lowering = self._ingest_step_contracts(
            request, serving_iteration=bool(iterations), boundary=boundary,
        )
        if environment is None:
            environment = self._resolve_environment(request, scenario, quant_plan, lowering)
        elif (environment.scenario_digest, environment.quant_plan_digest, environment.lowering_plan_digest) != (
            scenario.digest(), quant_plan.plan_digest, lowering.plan_digest,
        ):
            raise ModelingError("step_environment_contract_mismatch")
        request = _effective_step_request(self.case, request)
        cache = environment.checkpoint_quant.cache_state_abi
        case = _bind_gate_linear_output(_bind_cache_runtime(self.case, cache))
        mode = environment.feature_plan.moe.enable_fused_mc2
        runtime_env = environment.hardware.runtime_env
        mega = mode in {2, 3} and runtime_env.present and "cann_ops_transformer" in runtime_env.value.installed_providers
        case = replace(case, runtime=replace(
            case.runtime, resolved_moe_comm=Slot.of(ResolvedMoeComm(mode, mega)),
        ))
        if environment.requested_essence.specified:
            case = _bind_case_execution_policy(case, environment.feature_plan.essence)
        if request.phase == "denoise_step" and environment.feature_plan.diffusion.present:
            case = _bind_diffusion_features(case, environment.feature_plan.diffusion.value)
        base = self._prediction.prepare_base(
            case, LoweringRequest(step=Slot.of(request)), scenario_contract=scenario,
            runtime_quant_plan=quant_plan, stack_lowering_plan=lowering,
        )
        runtime = base.case.runtime
        if request.phase == "decode" and runtime.decode_cudagraph_capture_request_sizes:
            verify_width = max((max(view.q_len, 1 + view.draft_proposal_tokens)
                                for view in request.requests if view.phase == "decode" and not view.padding),
                               default=1 + resolve_speculative_proposals(runtime, phase=request.phase))
            capture_keys = tuple(size * verify_width for size in runtime.decode_cudagraph_capture_request_sizes)
            base = replace(base, case=replace(base.case, runtime=replace(runtime, graph_capture_keys=capture_keys)))
        if iterations:
            effective, selection = effective_body_declaration(
                base.case, request.phase, tokens=request.tokens, scope=request.scope,
            )
            iteration_base = replace(base, case=effective, request=LoweringRequest(iterations=iterations))
            realized = self._prediction.rewrite.apply(iteration_base)
            operators = {
                entry.replica: _bind_iteration_operators(entry.ops, realized.request_views[entry.replica])
                for entry in realized.logical
            }
            graphs: TargetGraphSet | ModelGraphSet = TargetGraphSet(operators, kernels=effective.runtime.kernels,
                                    selection=selection, scope=request.scope)
            graphs.request_views = realized.request_views
            if not environment.requested_essence.specified:
                from mindie_agent.sim.prediction.graph import GraphPolicy

                graph_policy = GraphPolicy()
                for replica, rank_ops in graphs.items():
                    _, replay_scope = graph_policy.select(graphs.request_views[replica], base.case.runtime)
                    if replay_scope != "none":
                        first, *remaining = rank_ops
                        declaration = first.capture_replay
                        scope = op_enums.parse_graph_replay_scope(replay_scope)
                        graphs[replica] = (first.with_capture(replace(declaration, graph_replay_scope=Slot.of(scope))), *remaining)
        else:
            graphs = self._prediction.rewrite.build_step_graphs(base)
        for replica, rank_ops in graphs.items():
            rank_ops = graphs[replica] = _bind_candidate_ports(tuple(map(_bind_packed_kda_allocation, rank_ops)))
            state_inputs = tuple(
                op for op in rank_ops if op.family == "barrier" and op.recipe == "state_input_ready"
                and op.layer == -1 and op.deps == ("iteration_input",)
            )
            if state_inputs:
                carries = {
                    state_input_node_id(view.previous_state_publication).value for view in graphs.request_views[replica]
                    if not view.padding and view.previous_state_publication
                }
                consumed = {dep for op in rank_ops for dep in op.deps}
                unused = {op.op_id for op in state_inputs if op.op_id in carries - consumed}
                # A carried handle with no reader has no operation in this isolated step.
                graphs[replica] = tuple(op for op in rank_ops if op.op_id not in unused)
        policy = environment.stack_policy
        resolved_deployment_sha256 = environment.scenario_digest
        lowering_binding_sha256 = canonical_sha256({
            "request": request,
            "request_views": tuple(sorted(graphs.request_views.items())),
            "iterations": tuple((replica, plan.to_dict()) for replica, plan in sorted(iterations)),
            "case": base.case.to_dict(),
            "resolved_deployment_sha256": resolved_deployment_sha256,
            "feature_plan": environment.feature_plan,
            "selection": graphs.default_selection,
            "hardware": environment.hardware,
            "abi_snapshot": environment.abi_snapshot,
            "stack_policy": (policy.stack_id, policy.phase, policy.role, policy.caller_pins, policy.stack_bindings),
            "quant_plan_digest": environment.quant_plan_digest,
            "lowering_plan_digest": environment.lowering_plan_digest,
            **({"qwen4_exp_length_sync": environment.qwen4_exp_length_sync.value}
               if environment.qwen4_exp_length_sync.present else {}),
            "has_requested_essence": environment.requested_essence.specified,
        })
        ledger_request = replace(request, requests=(), requests_by_replica=tuple(sorted(graphs.request_views.items())))
        count = request.sequences if isinstance(request.sequences, int) else sum(request.sequences)
        source_boundary = boundary if boundary is not None else StepBoundary(
            request.phase, request.tokens, request.context, count, request.scope,
        )
        source_context = replace(
            ObligationDerivationContext.from_runtime(base.case.runtime),
            folded_mqsmla=environment.feature_plan.fusions.mqsmla_dsl_544_320,
            sample_prefill_logits=True,
            iterations=iterations,
        )
        ledger = derive_source_ledger(
            base.case.model, environment.checkpoint_quant, source_context, ledger_request, source_boundary,
        )
        phase = _phase(request)
        batch = sum(len(views) for views in graphs.request_views.values())
        speculative = _speculative(base.case, request, graphs.request_views, environment.feature_plan)
        ranks = tuple((replica, expand_source_calls(tuple(ops), runtime.kernels))
                      for replica, ops in sorted(graphs.items()))
        logical_ranks = ((replica, _logical_expert_operators(ops)) for replica, ops in ranks) if len(ranks) > 1 else ranks
        logical_graph = _assemble_source_attention(LogicalModelGraph(
            base.case.model.name, environment.checkpoint_quant,
            _parallel_topology(base.case, environment.feature_plan.parallel.sp_enabled,
                               environment.hardware.runtime_env.value.pp_layer_partition.value_or(())),
            phase, environment.stack_policy.role, batch,
            request.tokens, request.context, speculative,
            tuple(logical_rank_nodes(
                logical_ranks, phase, cache, model=base.case.model, speculative_tokens=speculative.num_speculative_tokens,
                bind_iteration_joins=bool(iterations),
            )),
            lowering_binding_sha256=lowering_binding_sha256,
        ))
        logical_graph = bind_logical_boundary(
            logical_graph, base.case.model, source_context, ledger_request, source_boundary,
            packed_projection_ports={
                (replica, op.op_id): tuple(part.port for part in op.ports.packed_projection_slices)
                for replica, ops in ranks for op in ops if op.ports.packed_projection_slices
            },
        )
        if request.scope == "body":
            # The body publishes the ordinary hidden state and the expanded
            # residual stream state consumed by the next component.
            logical_graph = _bind_body_residual_exit(logical_graph)
        program = admit_logical_graph(logical_graph, ledger, materialized_boundary=True)
        return ResolvedInvocation(program, base, graphs, environment, resolved_deployment_sha256, expected_request)

    def compile_physical_plan(
        self, program: VerifiedLogicalProgram, invocation: ResolvedInvocation,
        abi_resolver: Slot[PlanAbiResolver] = EMPTY_SLOT,
        *,
        rewrite_plan: tuple[RewriteRule, ...] = (),
        reuse_ranks: bool = True,
    ) -> PhysicalKernelPlan:
        return self.compile_invocation(program, invocation, abi_resolver, rewrite_plan=rewrite_plan,
                                       reuse_ranks=reuse_ranks).physical_plan

    @memoized_operation
    def compile_invocation(
        self, program: VerifiedLogicalProgram, invocation: ResolvedInvocation,
        abi_resolver: Slot[PlanAbiResolver] = EMPTY_SLOT, *, rewrite_plan: tuple[RewriteRule, ...] = (),
        reuse_ranks: bool = True,
    ) -> CompiledInvocation:
        if program is not invocation.program:
            raise ModelingError("logical_program_invocation_mismatch")
        logical_graph = program.graph
        execution = invocation
        hw = invocation.environment.hardware
        environment = execution.environment
        case = consume_target_declaration(execution.base.case, execution.graphs)
        fusion = self.resource_fusion and environment.feature_plan.fusions.resource_fusion
        rules = (*self._prediction.rewrite.rules, *rewrite_plan)
        source_snapshot = tuple(
            RankOps(replica, expand_source_calls(tuple(ops), case.runtime.kernels))
            for replica, ops in sorted(execution.graphs.items())
        )
        if fusion:
            rules = (_ResourceFusion(case, environment.feature_plan), *rules)
        pipeline = RewritePipeline(rules)
        rewritten = pipeline.rewrite_step_graphs(
            execution.base, execution.graphs, resource_fusion=False,
        )
        def lower_calls(entry: RankOps) -> RankOps:
            ops = expand_source_calls(entry.ops, case.runtime.kernels)
            ops = bind_iteration_cache_pool(
                ops, case.model, environment.cache_state_abis,
                arch=hw.soc_arch,
                flat_slab=hw.soc_arch == "A5"
                and environment.feature_plan.essence.kv_cache.kv_pool_storage == "flat_slab",
            )
            ops = apply_release_track_isolation(
                ops,
                soc_arch=hw.soc_arch,
                feature_plan=environment.feature_plan,
                stack_revision=stack_revision_text(environment.stack_state.stack_revision, case.runtime.stack_version),
            )
            if environment.requested_essence.specified:
                ops = self.bind_capture_regions(ops, rewritten.request_views.get(entry.replica, ()), case.runtime)
            return replace(entry, ops=ops)

        rewritten = replace(rewritten, executable=tuple(lower_calls(entry) for entry in rewritten.executable))
        graph = logical_graph
        base_resolver = abi_resolver.value_or(DefaultAbiCapabilityResolver(leaf_registry=self.leaf_registry))
        resolver: PlanAbiResolver = base_resolver
        rank_invariant_ep_owner = type(base_resolver) is DefaultAbiCapabilityResolver
        if type(base_resolver) is DefaultAbiCapabilityResolver:
            if (environment.feature_plan.moe.force_eplb_mode != "off"
                    and environment.stack_policy.stack_id != StackReleasePin.IDEAL_TARGET.value):
                base_resolver = _IterationAbiResolver()
            resolver = _CompileAbiResolver(base_resolver)
        plan = compile_plan(
            program, rewritten, case, hw, environment.stack_policy,
            environment.abi_snapshot, resolver,
            resource_fusion=fusion,
            source_snapshot=source_snapshot,
            rewrite_names=tuple(rule.name for rule in pipeline.rules), feature_plan=Slot.of(environment.feature_plan),
            rank_invariant_ep_owner=rank_invariant_ep_owner,
            reuse_ranks=reuse_ranks,
            primitive_table=self.primitive_table,
            persistent_buffers=(_checkpoint_buffers(case, invocation.base.runtime_quant_plan.value)
                                if graph.checkpoint_quant.cache_state_abi.gdn_prefill_checkpoint_enabled else ()),
        )
        kernels_by_rank, capture_segments = self.project_capture_regions(plan.kernels_by_rank, rewritten.executable)
        plan = replace(plan, kernels_by_rank=kernels_by_rank)
        views = tuple(
            (replica, tuple(map(seal_request_view, requests)))
            for replica, requests in sorted(rewritten.request_views.items())
        )
        sparse_spans = tuple(
            (
                entry.replica, op.op_id, op.execution.attention.sparse_mode,
                op.execution.attention.indexed_attention_geometry, op.execution.attention.scorer_geometry,
                op.execution.attention.lightning_indexer_work, op.execution.attention.quant_indexer_work,
                op.execution.memory.sparse_kv_offload, op.ports.topk_ids_producer, op.quant.topk_ids_dtype,
            )
            for entry in rewritten.executable for op in entry.ops
            if (
                op.execution.attention.sparse_mode.present
                or op.execution.attention.indexed_attention_geometry.present
                or op.execution.attention.scorer_geometry.present
                or op.execution.attention.lightning_indexer_work.present
                or op.execution.attention.quant_indexer_work.present
                or op.execution.memory.sparse_kv_offload.present
                or op.ports.topk_ids_producer.present
                or op.quant.topk_ids_dtype.present
            )
        )
        declarations, cuts = _physical_replay_bindings(case, rewritten.executable, kernels_by_rank)
        context = PhysicalReplayContext(
            graph.phase, graph.prompt_tokens, graph.context_tokens, graph.batch_size, graph.parallel,
            graph.speculative, graph.checkpoint_quant,
            tuple((replica, node.op_id) for replica, nodes in graph.nodes_by_rank for node in nodes),
            runner_io=case.runtime.model_runner_v2 and not case.runtime.submission.get("device_only"),
            graph_capture_keys=case.runtime.graph_capture_keys, graph_capture_mode=case.runtime.graph_capture_mode,
            role=graph.role, requested_feature_essence=environment.requested_essence.specified,
            primitive_table_envelope=encode_json(self.primitive_table.value.to_envelope_dict()) if self.primitive_table.present else "",
        )
        physical = replace(
            plan, kernels_by_rank=kernels_by_rank, resolved_deployment_sha256=invocation.resolved_deployment_sha256,
            resolved_scheduling=Slot.of((hw.dispatch_envelope, environment.feature_plan.essence.capture)),
            abi_snapshot_digest=canonical_sha256(environment.abi_snapshot),
            workload_binding_sha256=canonical_sha256((Slot.of(invocation.request), views)),
            memory_bindings_sha256=canonical_sha256((graph.checkpoint_quant, plan.persistent_buffers, views)),
            sparse_span_digest=canonical_sha256(sparse_spans),
            capture_segments=capture_segments, requests_by_replica=views,
            capture_declarations=declarations, directed_wire_cuts_us=cuts,
            replay_context=Slot.of(context),
        )
        physical = _seal_stage_e_plan(physical, self.case, execution.base.request.step.value)
        return CompiledInvocation(physical, case, rewritten.executable)

    @staticmethod
    def compile_rewrite_variant(
        invocation: ResolvedInvocation, rewritten: RankExecutables, case: Case, original: PhysicalKernelPlan,
        primitive_table: Slot[PrimitiveTable],
    ) -> PhysicalKernelPlan:
        if not isinstance(rewritten, RewrittenStep):
            raise ModelingError("rewrite_applied_origin_prepared_step_required")
        environment = invocation.environment
        variant = compile_plan(
            invocation.program, rewritten, case, original.hardware_env, environment.stack_policy,
            environment.abi_snapshot, DefaultAbiCapabilityResolver(leaf_registry=DefaultLeafFamilyRegistry()),
            resource_fusion=False,
            demand_snapshot=original.pre_contraction_demand,
            rewrite_names=("verified_applied_plan",), feature_plan=original.feature_plan,
            primitive_table=primitive_table,
            persistent_buffers=tuple(buffer for buffer in original.persistent_buffers
                                     if buffer.role == "gdn_prefill_checkpoint_workspace"),
        )
        admitted = original.execution_envelope.value
        envelope = replace(
            variant.execution_envelope.value, admission_mode=admitted.admission_mode,
            provenance_tier=admitted.provenance_tier, five_tuple_key=admitted.five_tuple_key,
            scope_sha256=admitted.scope_sha256, ledger_sha256=admitted.ledger_sha256,
        )
        return replace(variant, execution_envelope=Slot.of(envelope))

    @staticmethod
    def bind_rewrite_residual_norm(
        case: Case, ops: tuple[OpSpec, ...], targets: set[str],
    ) -> tuple[tuple[OpSpec, ...], Mapping[str, frozenset[str]]]:
        from mindie_agent.sim.prediction.frontend.norm_quant_rewrite import residual_norm
        from mindie_agent.sim.prediction.program.implementation_audit import (
            capture_segment_key,
            nested_boundary,
        )

        segments = {op.op_id: (True, segment) for op in ops if (segment := capture_segment_key(op)) is not None}
        fused = residual_norm(ops, case.runtime, capture_state=segments, targets=targets)
        bindings = {
            op.op_id: frozenset(value for value in members if isinstance(value, str))
            for op in fused if op.op_id in targets
            if isinstance(members := nested_boundary(op).get("replaced_occurrences"), (tuple, list))
        }
        return tuple(fused), bindings

    expand_source_calls = staticmethod(expand_source_calls)

    @staticmethod
    def bind_capture_replay(
        plan: PhysicalKernelPlan, case: Case, executable: tuple[RankOps, ...],
    ) -> PhysicalKernelPlan:
        declarations, cuts = _physical_replay_bindings(case, executable, plan.kernels_by_rank)
        return replace(plan, capture_declarations=declarations, directed_wire_cuts_us=cuts)

    @staticmethod
    def project_capture_regions(
        kernels_by_rank: tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...],
        executable: tuple[RankOps, ...],
    ) -> tuple[tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...],
               tuple[tuple[OccurrenceKey, CaptureSegmentKey], ...]]:
        """Attach the admitted capture regions to their physical occurrences."""
        capture = {}
        for entry in executable:
            for op in entry.ops:
                declaration = op.capture_replay
                if declaration.segment.present:
                    capture[entry.replica, op.op_id] = declaration
        segments: list[tuple[OccurrenceKey, CaptureSegmentKey]] = []
        ranks = []
        for rank, kernels in kernels_by_rank:
            bound = []
            for kernel in kernels:
                replica = kernel.occurrence_key[0]
                binding = capture.get((replica, companion_parent_id(kernel)))
                if binding is not None:
                    mode = binding.mode.value_or(kernel.capture_mode)
                    if mode != kernel.capture_mode:
                        kernel = replace(kernel, capture_mode=mode)
                    if mode != "eager":
                        segments.append((kernel.occurrence_key, binding.segment.value))
                bound.append(kernel)
            ranks.append((rank, tuple(bound)))
        return tuple(ranks), tuple(segments)

    def lower_kernel(
        self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv, registry: Slot[LeafFamilyRegistry] = EMPTY_SLOT, *,
        bind_native_peer: Slot[NativePeerBinder] = EMPTY_SLOT, allow_ideal: bool = False,
    ) -> LoweredLeafProgram:
        return lower_physical_kernel(
            op, hw, registry.value_or(self.leaf_registry),
            bind_native_peer=bind_native_peer if bind_native_peer.present else self.bind_native_peer,
            allow_ideal=allow_ideal,
        )

    def _physical_leaf_lowerer(
        self, plan: PhysicalKernelPlan,
    ) -> Callable[[PhysicalKernelOp, ResolvedHardwareEnv], LoweredLeafProgram]:
        if plan.stack_id == StackReleasePin.IDEAL_TARGET.value:
            return lambda op, hw: self.lower_kernel(op, hw, allow_ideal=True)
        return self.lower_kernel

    _replay_primitive_table = staticmethod(replay_primitive_table)
    reject_diagnostic_input = staticmethod(_reject_diagnostic_input)

    def evaluate_admitted_step_plan(
        self, request: StepRequest, physical_plan: PhysicalKernelPlan,
    ) -> EvaluatedOriginReceipt:
        """Replay a plan whose admission identity matches this step's case."""
        _validate_case_plan(self.case, request, physical_plan)
        receipt = self.evaluate_on_machine(physical_plan, request.scope)
        _validate_receipt_plan(receipt, physical_plan, request.scope)
        return receipt

    def evaluate_on_machine(
        self, physical_plan: PhysicalKernelPlan, scope: ReceiptScope | None = None,
    ) -> EvaluatedOriginReceipt:
        """Replay the machine placement sealed in the physical plan."""
        return evaluate_physical_plan(physical_plan, scope=scope)

    def evaluate(
        self, physical_plan: PhysicalKernelPlan, scope: ReceiptScope | None = None, *,
        reuse_periodic_lowering: bool = False,
    ) -> EvaluatedOriginReceipt:
        """Replay under INV-CASE-FREE-REPLAY and INV-PURE-BYTES-REPLAY."""
        return evaluate_physical_plan(physical_plan, scope=scope, reuse_replay=reuse_periodic_lowering)


    def bind_machine(self, physical_plan: PhysicalKernelPlan) -> PhysicalKernelPlan:
        """Compile the same selected work and ABI against a new placement."""
        case = self.case
        original = _validate_plan_admission(physical_plan)
        context = physical_plan.replay_context.value
        case = _bind_cache_runtime(case, context.checkpoint_quant.cache_state_abi)
        if context.requested_feature_essence and physical_plan.feature_plan.present:
            case = _bind_case_execution_policy(case, physical_plan.feature_plan.value.essence)
        if context.logical_phase == "denoise" and physical_plan.feature_plan.present and physical_plan.feature_plan.value.diffusion.present:
            case = _bind_diffusion_features(case, physical_plan.feature_plan.value.diffusion.value)
        hardware = resolve_hardware_env(
            case.machine, usable_hbm_ratio=case.runtime.gpu_memory_utilization,
            runtime_env=physical_plan.hardware_env.runtime_env, primitive_table=self.primitive_table,
        )

        def bind_group(op: PhysicalKernelOp) -> PhysicalKernelOp:
            if not op.hccl_group.present or not hardware.fabric.present:
                return op
            group = op.hccl_group.value
            tier = hardware.fabric.value.tier(group.fabric_tier)
            if not tier.found:
                return op
            return replace(op, hccl_group=Slot.of(replace(
                group, effective_rank_peak_gbps=tier.value.aggregate_physical_peak_gbps(len(group.ranks)),
            )))

        plan = replace(
            physical_plan, hardware_env=hardware,
            kernels_by_rank=tuple((rank, tuple(bind_group(op) for op in ops))
                                  for rank, ops in physical_plan.kernels_by_rank),
        )
        graph = LogicalModelGraph(
            case.model.name, context.checkpoint_quant, context.parallel, context.logical_phase, context.role,
            context.batch_size, context.prompt_tokens, context.context_tokens, context.speculative, (),
        )
        envelope = seal_execution(
            plan, graph, case, physical_request_views(plan), scope=original.replay_scope.step_scope,
            primitive_table=self.primitive_table,
        )
        key = original.five_tuple_key.value
        if key.model_checkpoint_fingerprint != compute_model_checkpoint_fingerprint(case.model):
            raise ModelingError("stage_e_rebind_requires_same_checkpoint")
        rebound_key = replace(key, hw_sku=hardware.canonical_sku, stack_pin_and_cann=_stage_e_stack_pin(case, plan.stack_id))
        if (plan.stack_id != StackReleasePin.IDEAL_TARGET.value
                and rebound_key.stack_pin_and_cann.rpartition("+")[2] != hardware.runtime_env.value.cann_version.raw_version):
            raise ModelingError("stage_e_declared_cann_version_mismatch")
        decision = evaluate_five_tuple_admission(
            rebound_key, admission_mode=_stage_e_mode(case, original.admission_mode, plan.stack_id),
            runtime_stack=plan.stack_id, ledger=load_five_tuple_ledger(),
        )
        return replace(plan, execution_envelope=Slot.of(replace(
            envelope, replay_scope=original.replay_scope, logical_admission_sha256=original.logical_admission_sha256,
            admitted_occurrences=original.admitted_occurrences, logical_roots=original.logical_roots,
            logical_graph_payload_sha256=original.logical_graph_payload_sha256,
            admission_mode=decision.admission_mode, provenance_tier=decision.provenance_tier,
            five_tuple_key=Slot.of(decision.five_tuple_key), scope_sha256=decision.scope_sha256,
            ledger_sha256=decision.ledger_sha256,
        )))
